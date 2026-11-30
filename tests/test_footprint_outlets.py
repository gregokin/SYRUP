"""Opt-in footprint export faces (`exterior_face_elevation_m`): authored source-only, NOT executed by the author.

Synthetic arrays only (no saved simulation payload). The pure layers (topology, geometry, CPU lateral core, pond transport,
audit masks) are self-contained; the Numba / CUDA parity and the native lifecycle closure tests skip when their optional
dependency or the shared native builders are not importable. See docs/footprint_outlets.md.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from maple_syrup import pond_network as pn
from maple_syrup import pond_transport as pt
from maple_syrup.experimental_hydrology import (
    CpuSurfaceRouter,
    HydraulicControl,
    HydraulicState,
    build_local_inertial_geometry,
)
from maple_syrup.pond_bed import steepest_d4_descent
from maple_syrup.pond_hydraulics import PondLedger, metadata_routing_graph
from maple_syrup.pond_network import OutletFace, PondNetworkError, build_pond_topology, update_pond_topology
from maple_syrup.routing import GRAVITY_M_S2
from maple_syrup.surface_routing import SurfaceState

NY = NX = 5
DX = 2.0
NODATA = -9999.0
HOLE = (2, 2)
# the four D4 faces from an ACTIVE donor into the one excluded cell, each with its OWN exterior elevation
HOLE_FACES = {(2, 1, 0, 1): 0.90, (2, 3, 0, -1): 0.80, (1, 2, 1, 0): 0.70, (3, 2, -1, 0): 0.60}
RING_FACE = (0, 0, -1, 0)  # a bbox-exterior face of the same footprint


def bed(hole_value=NODATA):
    """`(full, active, friction)`: a gently tilted bed, a HIGH ring (nothing is downhill by accident) and one excluded
    interior cell that stores `hole_value` (the nodata sentinel: reading it as an elevation would be a huge false drop)."""
    full = np.full((NY + 2, NX + 2), 50.0)
    r, c = np.indices((NY, NX))
    full[1:-1, 1:-1] = 1.0 + 0.01 * r + 0.02 * c
    active = np.ones((NY, NX), dtype=bool)
    active[HOLE] = False
    full[HOLE[0] + 1, HOLE[1] + 1] = hole_value
    return full, active, np.full((NY, NX), 0.5)


def footprint(faces=None, **kw):
    full, active, friction = bed()
    faces = dict(HOLE_FACES) if faces is None else faces
    return build_pond_topology(full, active, friction, DX, list(faces), nodata_value=NODATA,
                               exterior_face_elevation_m=faces, **kw)


def ring_only():
    full, active, friction = bed()
    full[0, 1] = 0.5  # a genuine stepped-down ring cell below (0, 0)
    return full, active, friction, build_pond_topology(full, active, friction, DX, [RING_FACE], nodata_value=NODATA)


# --- defaults: refusal, byte / identity parity ------------------------------------------------------------------------
def test_default_refuses_an_interior_outlet_and_keeps_the_historical_identities():
    full, active, friction = bed()
    with pytest.raises(PondNetworkError, match="interior"):
        build_pond_topology(full, active, friction, DX, [(2, 1, 0, 1)], nodata_value=NODATA)
    with pytest.raises(Exception, match="interior"):
        build_local_inertial_geometry(full, active, friction, DX, [(2, 1, 0, 1)])

    full, active, friction, topo = ring_only()
    same = build_pond_topology(full, active, friction, DX, [RING_FACE], nodata_value=NODATA, exterior_face_elevation_m=None)
    assert topo.exterior_face_elevation_m is None and not topo.footprint_outlets and topo.exterior_elevation_by_face() == {}
    assert topo.geometry.open_face_exterior_elevation_m is None
    for name in ("identity_sha256", "source_sha256", "topology_sha256"):
        assert getattr(topo, name) == getattr(same, name)
    assert "exterior_face_elevation_m" not in topo.summary()
    # the HISTORICAL digest recipes, recomputed independently: the opt-in machinery added nothing to them
    assert topo.identity_sha256 == pn._digest(pn._IDENTITY_SCHEMA, active, friction, DX, (RING_FACE,), NODATA)
    g = topo.geometry
    h = hashlib.sha256(b"maple_syrup.experimental_geometry.v1")
    for a in (full, active, friction):
        h.update(f"{a.dtype}{a.shape}".encode())
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(repr((DX, sorted(g.open_faces))).encode())
    assert g.input_sha256 == h.hexdigest()
    net = pt.face_network_from_pond_topology(topo)
    h = hashlib.sha256(pt._SCHEMA)
    for a in (active, np.asarray(g.fx_type), np.asarray(g.fy_type)):
        h.update(f"{a.dtype}{a.shape}".encode())
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(repr(DX).encode())
    assert net.input_sha256 == h.hexdigest()
    # the default transport network still refuses a type-2 face next to an excluded cell
    fp = footprint()
    with pytest.raises(pt.TransportError, match="EXTERIOR"):
        pt.face_network_from_geometry(np.array(fp.active), np.array(fp.geometry.fx_type), np.array(fp.geometry.fy_type), DX)


def test_default_lateral_core_is_unchanged_on_a_masked_grid():
    """Without the opt-in the active-only continuity rule is not taken: an independent unmasked evaluation is bit-equal."""
    _full, active, _friction, topo = ring_only()
    router = CpuSurfaceRouter("local_inertial", metadata_routing_graph(topo), geometry=topo.geometry,
                              control=HydraulicControl())
    depth = np.where(active, 0.01 + 0.001 * np.arange(NY * NX).reshape(NY, NX), 0.0)
    state = router.initial_state(depth)
    for _ in range(3):
        step = router.step(state, 0.25)
        qx, qy = step.used_flux_m2_s["x"], step.used_flux_m2_s["y"]
        expected = state.depth_m - ((0.25 / DX) * ((qx[:, 1:] - qx[:, :-1]) + (qy[1:, :] - qy[:-1, :])))
        np.testing.assert_array_equal(step.state.depth_m, expected)
        assert step.state.depth_m[HOLE] == 0.0
        state = step.state


# --- the opt-in representation ------------------------------------------------------------------------------------------
def test_active_to_inactive_faces_in_all_four_directions_with_distinct_values_on_one_excluded_cell():
    full, active, friction = bed()
    topo = footprint()
    assert topo.footprint_outlets
    assert topo.outlets == tuple(sorted(OutletFace(*f) for f in HOLE_FACES))
    assert topo.exterior_face_elevation_m == tuple(HOLE_FACES[o.as_tuple()] for o in topo.outlets)
    assert len(set(topo.exterior_face_elevation_m)) == 4  # four DIFFERENT values around the SAME excluded cell
    # nothing was written into the bed: the excluded cell still stores its own (nodata) value
    np.testing.assert_array_equal(topo.source_z_full, full)
    assert topo.source_z_full[HOLE[0] + 1, HOLE[1] + 1] == NODATA
    g = topo.geometry
    assert (g.fx_type[2, 2], g.fx_sign[2, 2]) == (2, 1) and (g.fx_type[2, 3], g.fx_sign[2, 3]) == (2, -1)
    assert (g.fy_type[2, 2], g.fy_sign[2, 2]) == (2, 1) and (g.fy_type[3, 2], g.fy_sign[3, 2]) == (2, -1)
    assert int(np.count_nonzero(g.fx_type == 2) + np.count_nonzero(g.fy_type == 2)) == 4
    z = full[1:-1, 1:-1]
    kb_by_face = {f[:4]: f[5] for f in g.open_faces}
    kb_array = {(2, 1, 0, 1): g.fx_kb[2, 2], (2, 3, 0, -1): g.fx_kb[2, 3], (1, 2, 1, 0): g.fy_kb[2, 2], (3, 2, -1, 0): g.fy_kb[3, 2]}
    for face, z_ext in HOLE_FACES.items():  # the EXISTING normal-flow k_b formula on the explicit drop
        expected = float(np.sqrt(8.0 * GRAVITY_M_S2 * ((z[face[0], face[1]] - z_ext) / DX) / 0.5))
        assert kb_by_face[face] == expected == kb_array[face]
    assert g.open_face_exterior_elevation_m == tuple(HOLE_FACES[f[:4]] for f in g.open_faces)
    # a sequence aligned to the SORTED outlets is the same topology as the mapping
    again = build_pond_topology(full, active, friction, DX, list(HOLE_FACES), nodata_value=NODATA,
                                exterior_face_elevation_m=topo.exterior_face_elevation_m)
    assert again.identity_sha256 == topo.identity_sha256 and again.topology_sha256 == topo.topology_sha256
    # the values are part of the identity, the geometry digest and the topology digest
    other = footprint({**HOLE_FACES, (2, 1, 0, 1): 0.85})
    assert other.identity_sha256 != topo.identity_sha256 and other.topology_sha256 != topo.topology_sha256
    assert other.geometry.input_sha256 != g.input_sha256 and other.source_sha256 == topo.source_sha256
    # mixed bbox-exterior + excluded-cell faces under ONE opt-in; the ring cell behind an explicit face is not read
    mixed = footprint({**HOLE_FACES, RING_FACE: 0.25})
    assert mixed.geometry.fy_type[0, 0] == 2 and mixed.geometry.fy_sign[0, 0] == -1 and mixed.source_z_full[0, 1] == 50.0
    # topographic slope: the explicit face value, never the nodata cell behind the face
    slope, aspect = steepest_d4_descent(topo.source_z_full, np.asarray(topo.active), DX, topo.outlets,
                                        exterior_face_elevation_m=topo.exterior_face_elevation_m)
    assert slope[2, 1] == (z[2, 1] - 0.90) / DX and aspect[2, 1] == 2
    assert slope[1, 2] == (z[1, 2] - 0.70) / DX and aspect[1, 2] == 1
    assert slope[HOLE] == 0.0 and aspect[HOLE] == 0 and float(slope.max()) < 1.0


def test_validation_immutability_defaults_and_no_invented_slope():
    full, active, friction = bed()
    z = full[1:-1, 1:-1]

    def build(faces, exterior, **kw):
        return build_pond_topology(full, active, friction, DX, faces, nodata_value=NODATA,
                                   exterior_face_elevation_m=exterior, **kw)

    with pytest.raises(PondNetworkError, match="ACTIVE"):  # active-to-active designated outlet
        build([(0, 0, 0, 1)], {(0, 0, 0, 1): 0.1})
    face = (2, 1, 0, 1)
    for bad in (float(z[2, 1]), float(z[2, 1]) + 0.5, math.nan, math.inf, -math.inf):  # flat, uphill, non-finite
        with pytest.raises(PondNetworkError):
            build([face], {face: bad})
    for bad in (True, "0.5", None):
        with pytest.raises(PondNetworkError):
            build([face], {face: bad})
    with pytest.raises(PondNetworkError, match="nodata"):
        build([face], {face: NODATA})
    with pytest.raises(PondNetworkError):  # a declared face without a value
        build(list(HOLE_FACES), {face: 0.9})
    with pytest.raises(PondNetworkError):  # a value for an undeclared face
        build([face], {face: 0.9, (2, 3, 0, -1): 0.8})
    with pytest.raises(PondNetworkError):  # misaligned sequence
        build([face], (0.9, 0.8))
    with pytest.raises(PondNetworkError):  # unsupported container (no silent coercion)
        build([face], np.array([0.9]))
    values = dict(HOLE_FACES)
    topo = build(list(HOLE_FACES), values)
    values[face] = -1.0e6  # the caller's mapping is not retained
    assert type(topo.exterior_face_elevation_m) is tuple and topo.exterior_face_elevation_m[topo.outlets.index(OutletFace(*face))] == 0.90
    with pytest.raises(dataclasses.FrozenInstanceError):
        topo.exterior_face_elevation_m = None
    with pytest.raises(PondNetworkError):  # an outlet subset without the matching value subset is never rebound silently
        dataclasses.replace(topo, outlets=topo.outlets[:1])
    with pytest.raises(PondNetworkError):
        dataclasses.replace(topo, exterior_face_elevation_m=list(topo.exterior_face_elevation_m))
    # no bed, ring or excluded elevation was changed and no cell was activated
    np.testing.assert_array_equal(topo.source_z_full, full)
    np.testing.assert_array_equal(topo.active, active)
    assert not topo.geometry.active[HOLE] and not topo.outlet_connected[HOLE]
    # an EMPTY opt-in stays an opt-in (closed domain), distinct from the default identity
    empty = build([], {}, allow_closed_components=True)
    assert empty.exterior_face_elevation_m == () and empty.footprint_outlets
    assert empty.identity_sha256 != build_pond_topology(full, active, friction, DX, [], nodata_value=NODATA,
                                                        allow_closed_components=True).identity_sha256


# --- hydraulics: the existing type-2 normal outflow at a footprint face --------------------------------------------------
def _router(backend, topo):
    control = HydraulicControl(friction_treatment="implicit_quadratic")
    if backend == "numpy":
        return np, CpuSurfaceRouter("local_inertial", metadata_routing_graph(topo), geometry=topo.geometry, control=control)
    if backend == "numba":
        pytest.importorskip("numba")
        from maple_syrup.experimental_numba import NumbaSurfaceRouter

        return np, NumbaSurfaceRouter("local_inertial", metadata_routing_graph(topo), geometry=topo.geometry, control=control)
    cp = pytest.importorskip("cupy")
    try:
        float(cp.zeros(1).sum())
    except Exception as exc:  # no usable device in this environment (a router failure below is NOT skipped)
        pytest.skip(f"no usable CUDA device: {type(exc).__name__}: {exc}")
    from maple_syrup.experimental_cuda import CudaSurfaceRouter

    return cp, CudaSurfaceRouter("local_inertial", metadata_routing_graph(topo, cp), geometry=topo.geometry, control=control)


def _host(a):
    return np.asarray(a.get()) if hasattr(a, "get") else np.asarray(a)


def _evolve(backend, topo, n_steps=25, dt=0.2):
    xp, router = _router(backend, topo)
    active = np.asarray(topo.active)
    depth0 = np.where(active, 0.02 + 0.0005 * np.arange(NY * NX).reshape(NY, NX), 0.0)
    state = router.initial_state(xp.asarray(depth0))
    exports, first = [], None
    for _ in range(n_steps):
        step = router.step(state, dt)
        first = step if first is None else first
        exports.append(float(step.export_m3))
        assert float(_host(step.state.depth_m)[HOLE]) == 0.0  # the excluded cell never receives exported water
        state = step.state
    return depth0, first, _host(state.depth_m), exports


def test_cpu_normal_outflow_through_footprint_faces_closes_the_water_budget():
    topo = footprint()
    depth0, first, depth1, exports = _evolve("numpy", topo)
    g = topo.geometry
    qx, qy = first.used_flux_m2_s["x"], first.used_flux_m2_s["y"]
    # the unchanged type-2 law q = k_b h_donor^(3/2), outward from the ACTIVE donor
    for (r, c, dr, dc), (q, kb) in {(2, 1, 0, 1): (qx[2, 2], g.fx_kb[2, 2]), (2, 3, 0, -1): (qx[2, 3], g.fx_kb[2, 3]),
                                    (1, 2, 1, 0): (qy[2, 2], g.fy_kb[2, 2]), (3, 2, -1, 0): (qy[3, 2], g.fy_kb[3, 2])}.items():
        h = depth0[r, c]
        assert q == (dr + dc) * ((np.sqrt(h) * h) * kb) and q * (dr + dc) > 0.0
    outward = float(qx[2, 2] - qx[2, 3] + qy[2, 2] - qy[3, 2])
    assert exports[0] > 0.0 and exports[0] == pytest.approx(0.2 * DX * outward, rel=1e-14)
    assert all(e > 0.0 for e in exports)
    area = DX * DX
    v0, v1, out = area * depth0.sum(), area * depth1.sum(), math.fsum(exports)
    assert abs((v0 - v1) - out) <= 64 * np.finfo(float).eps * len(exports) * v0  # round-off only; nothing waived
    assert depth1[HOLE] == 0.0 and np.all(depth1[np.asarray(topo.active)] >= 0.0)
    # the event's own water ledger (`PondLedger`) closes per cell and globally with the excluded cell untouched
    _xp, router = _router("numpy", topo)
    state = router.initial_state(depth0)
    pond = SimpleNamespace(xp=np, shape=topo.shape, topology=topo)
    zeros = np.zeros(topo.shape)
    ledger = PondLedger(pond, HydraulicState(0.0, depth0, zeros))
    legacy = PondLedger(SimpleNamespace(xp=np, shape=topo.shape, topology=dataclasses.replace(topo, exterior_face_elevation_m=None)),
                        HydraulicState(0.0, depth0, zeros))
    assert ledger.footprint and not legacy.footprint
    for _ in range(5):
        step = router.step(state, 0.2)
        column = SimpleNamespace(rain_m=zeros, intake_m=zeros, saturation_return_m=zeros, drainage_m=zeros)
        accepted = SimpleNamespace(step=SimpleNamespace(column=column, face_volume_m3=step.face_volume_m3, export_m3=step.export_m3),
                                   state=SimpleNamespace(t_s=step.state.t_s))
        ledger.add(accepted)
        legacy.add(accepted)
        state = step.state
    end = HydraulicState(state.t_s, state.depth_m, zeros)
    closed = ledger.closure(end)
    assert closed.closes and closed.inactive_unchanged and closed.export_m3 > 0.0
    assert closed.surface_cell_residual_m3[HOLE] == 0.0
    # the unmasked full-grid divergence would book the export INTO the excluded cell: the opt-in mask is what is consistent
    assert not legacy.closure(end).closes


@pytest.mark.parametrize("backend", ["numba", "cuda"])
def test_compiled_backends_use_the_same_face_law_and_active_only_continuity(backend):
    topo = footprint({**HOLE_FACES, RING_FACE: 0.25})
    _d0, ref_first, ref_depth, ref_exports = _evolve("numpy", topo)
    _d0, first, depth, exports = _evolve(backend, topo)
    for axis in ("x", "y"):
        np.testing.assert_allclose(_host(first.used_flux_m2_s[axis]), ref_first.used_flux_m2_s[axis], rtol=2e-12, atol=1e-14)
    np.testing.assert_allclose(depth, ref_depth, rtol=2e-12, atol=1e-14)
    np.testing.assert_allclose(exports, ref_exports, rtol=2e-12, atol=1e-14)
    assert depth[HOLE] == 0.0 and all(e > 0.0 for e in exports)


# --- sediment: class-conserved export at the active donor, nothing owned by the excluded cell ---------------------------
def test_transport_exports_through_an_inactive_edge_face_and_the_excluded_cell_owns_nothing():
    from maple_syrup.characteristic_transport import PhaseState
    from maple_syrup.pond_event import composite_mobile_balance

    topo = footprint()
    net = pt.face_network_from_pond_topology(topo)
    flat = lambda r, c: r * NX + c  # noqa: E731
    hole = flat(*HOLE)
    east, north, west, south = 0, 1, 2, 3  # pt.DIRECTIONS
    outlet_dir, open_dir = np.asarray(net.outlet_dir), np.asarray(net.open_dir)
    assert outlet_dir[flat(2, 1), east] and outlet_dir[flat(2, 3), west] and outlet_dir[flat(1, 2), north] and outlet_dir[flat(3, 2), south]
    assert int(outlet_dir.sum()) == 4 and net.n_outlet_faces == 4
    assert not open_dir[hole].any() and not outlet_dir[hole].any() and not np.asarray(net.outlet_cell_flat)[hole]
    assert np.asarray(net.neighbor)[flat(2, 1), east] == flat(2, 1)  # an outlet has no interior receiver
    np.testing.assert_array_equal(np.asarray(net.fx_sign), np.asarray(topo.geometry.fx_sign, dtype=np.float64))
    np.testing.assert_array_equal(np.asarray(net.fy_sign), np.asarray(topo.geometry.fy_sign, dtype=np.float64))
    assert net.input_sha256 != pt.face_network(np.array(topo.active), DX).input_sha256

    nc, nb, dt = 2, 4, 2.0
    donor = (2, 1)
    vx, vy = np.zeros((NY, NX + 1)), np.zeros((NY + 1, NX))
    vx[2, 2] = 3.0  # the donor's ACTUAL water volume through its east face, toward the excluded cell (leaving the domain)
    active3 = np.asarray(topo.active)[..., None]
    velocity = np.where(active3, 0.5, 0.0) * np.ones((1, 1, nc))  # Courant v dt / dx = 0.5
    rate, settle = np.zeros((NY, NX, nc)), np.zeros((NY, NX, nc), dtype=bool)
    pickup = np.zeros((NY, NX, nc))
    pickup[donor] = (1.0, 2.5)
    mobile = np.zeros((NY, NX, nc))
    phase = pt.empty_phase_state((NY, NX), nc, nb, DX, xp=np)
    exported = np.zeros(nc)
    for k in range(4):
        p = pickup if k == 0 else np.zeros_like(pickup)
        step = pt.pond_transport_step(net, mobile, phase, p, velocity, rate, settle, vx, vy, dt)
        tr = step.transport
        export = np.asarray(tr.export_request_kg)
        assert not export[HOLE].any() and not np.asarray(tr.mobile_after_transfer_kg)[HOLE].any()
        assert not np.asarray(tr.internal_transfer_in_kg)[HOLE].any() and not np.asarray(tr.deposition_request_kg)[HOLE].any()
        assert not np.delete(export.reshape(-1, nc), flat(*donor), axis=0).any()  # export is requested at the donor only
        np.testing.assert_array_equal(np.asarray(tr.x_face_net_kg)[2, 2], export[donor])  # outward (+east) crossing
        # per cell/class audit: consistent with the excluded cell under the opt-in mask, violated by the full-grid form
        remaining = np.asarray(step.mobile_remaining_kg)
        kw = dict(mobile_old=mobile, mobile_new=remaining, pick_wet=p, pick_splash=np.zeros_like(p),
                  dep_wet=np.asarray(tr.deposition_request_kg), dep_splash=np.zeros_like(p),
                  wet={"x_net": tr.x_face_net_kg, "y_net": tr.y_face_net_kg, "x_gross": tr.x_face_gross_kg,
                       "y_gross": tr.y_face_gross_kg, "mobile_before": mobile, "mobile_after_transfer": tr.mobile_after_transfer_kg,
                       "before": step.mobile_before_kg, "internal_in": tr.internal_transfer_in_kg,
                       "internal_out": tr.internal_transfer_out_kg, "n_substeps": 1, "n_bins": nb})
        assert float(np.max(composite_mobile_balance(np, active=np.asarray(topo.active), **kw)["excess"])) <= 0.0
        if export.any():
            assert float(np.max(composite_mobile_balance(np, **kw)["excess"])) > 0.0
        exported += export.sum(axis=(0, 1))
        assert isinstance(step.phase_after, PhaseState)
        mobile, phase = remaining, step.phase_after
    np.testing.assert_allclose(exported, pickup[donor], rtol=1e-14, atol=0.0)  # every class left, class by class
    assert not mobile.any()


# --- refresh --------------------------------------------------------------------------------------------------------------
def test_refresh_retains_the_fixed_exterior_values_and_still_refuses_an_uphill_face():
    topo = footprint()
    full = np.array(topo.source_z_full)
    small = full.copy()
    small[1, 1] -= 1e-4
    below = update_pond_topology(topo, small, 1e-3)
    assert not below.refreshed and below.topology is topo
    moved = full.copy()
    moved[1, 1] -= 0.05  # an ordinary active cell (0, 0): a genuine net-elevation refresh
    update = update_pond_topology(topo, moved, 1e-3)
    new = update.topology
    assert update.refreshed and new.generation == topo.generation + 1
    assert new.exterior_face_elevation_m == topo.exterior_face_elevation_m and new.outlets == topo.outlets
    assert new.identity_sha256 == topo.identity_sha256 and new.topology_sha256 != topo.topology_sha256
    assert new.geometry.open_face_exterior_elevation_m == topo.geometry.open_face_exterior_elevation_m
    assert new.source_z_full[HOLE[0] + 1, HOLE[1] + 1] == NODATA
    lowered = full.copy()
    lowered[3, 2] -= 0.05  # the donor (2, 1) drops while its exterior stays fixed: the drop changes, the value does not
    kept = update_pond_topology(topo, lowered, 1e-3).topology
    assert kept.exterior_face_elevation_m == topo.exterior_face_elevation_m
    assert kept.geometry.fx_kb[2, 2] == float(np.sqrt(8.0 * GRAVITY_M_S2 * ((lowered[3, 2] - 0.90) / DX) / 0.5))
    uphill = full.copy()
    uphill[3, 2] = 0.89  # below its fixed exterior elevation 0.90: no reversal, no minimum slope, a refusal
    with pytest.raises(PondNetworkError, match="positive"):
        update_pond_topology(topo, uphill, 1e-3)
    assert topo.exterior_face_elevation_m == tuple(HOLE_FACES[o.as_tuple()] for o in topo.outlets)  # input untouched


# --- lifecycle closure (native fixtures of the wind-handoff suite) ------------------------------------------------------
def _wind_builders():
    tests = Path(__file__).resolve().parent
    for name in ("phase2_wind_handoff", "phase2_floating_lifecycle_checkpoint", "phase2_floating_event_daily_bridge",
                 "phase2_floating_event_lifecycle", "phase2_floating_daily", "phase2_floating_checkpoint", "phase2_floating_pond",
                 "phase2_native_floating_soil", "phase2_floating_continued_checkpoint", "phase2_floating_context_checkpoint",
                 "pond_event", "pond_windowed"):
        path = str(tests / name)
        if path not in sys.path:
            sys.path.append(path)
    return pytest.importorskip("wind_builders")


def test_closure_before_an_event_subsets_the_fixed_values_and_preserves_inventories_and_clock():
    wb = _wind_builders()
    from maple_syrup import floating_boundary_outlets as bo
    from maple_syrup import floating_event_lifecycle as lc
    from maple_syrup import floating_wind_handoff as wh
    from maple_syrup.pond_bed import native_commit
    from maple_syrup.pond_event import PondEvent

    ns = wb.build(base=0.20, bottom="closed", saturation=0.3, depth=0.001)
    orig = ns.original
    ny, nx = orig.shape
    z = np.asarray(orig.source_bed_m)
    faces = [(r, nx - 1, 0, 1) for r in range(ny)]
    exterior = {f: float(z[f[0], f[1]]) - 1e-5 for f in faces}  # fixed values a hair below each donor
    topo = build_pond_topology(np.array(orig.source_z_full), np.array(orig.active), np.array(orig.friction), orig.dx_m, faces,
                               nodata_value=orig.nodata_value, allow_closed_components=True, exterior_face_elevation_m=exterior)

    def factory(v, carried=None, schedule=None):
        return PondEvent(ns.ctx, None, ns.ev0.sediment, ns.ev0.schedule if schedule is None else schedule,
                         topo if carried is None else carried, control=ns.ev0.control, policy=ns.ev0.policy, floating_vertical=v)

    ns.factory = factory
    ns.lin, ns.b, ns.wctx = wh.start_wind_boundary(ns.owner, ns.bed, factory, bed_context=ns.ctx, limits=wb.LIMITS,
                                                    available_bytes_fn=wb.AVAIL)
    child = wb.child_move(ns.b.bed, ns.ctx, src=(1, nx - 1), dst=(1, nx - 2), dz_m=1e-4)  # the donor drops below its exterior
    child = native_commit(child, ns.ctx, 120.0, force=True).state
    wb.wind(ns, child)
    old = ns.b
    assert old.routing[0].exterior_face_elevation_m == topo.exterior_face_elevation_m
    snap = wb.snapshot(old)
    quota = dict(available_bytes_fn=wb.AVAIL, memory_budget_bytes=1 << 28)
    assert bo.MAX_CELLS == 16384 and bo.MAX_CELLS_CEILING >= 95319
    for bad in (True, 0, bo.MAX_CELLS_CEILING + 1, 1.0e4):
        with pytest.raises(lc.LifecycleError):
            bo.close_uphill_boundary_outlets(ns.lin, old, ns.ctx, max_cells=bad, **quota)
    with pytest.raises(lc.LifecycleError):  # an explicit smaller admission is honoured, never treated as completion
        bo.close_uphill_boundary_outlets(ns.lin, old, ns.ctx, max_cells=ny * nx - 1, **quota)
    assert ns.lin.head is old
    new, receipt = bo.close_uphill_boundary_outlets(ns.lin, old, ns.ctx, max_cells=bo.MAX_CELLS_CEILING, **quota)
    closed = (1, nx - 1, 0, 1)
    assert receipt["changed"] and [tuple(f) for f in receipt["closed_faces"]] == [closed]
    assert receipt["water_exchange_m3"] == receipt["sediment_exchange_kg"] == receipt["elapsed_s"] == 0
    rebuilt = new.routing[0]
    assert rebuilt.outlets == tuple(sorted(OutletFace(*f) for f in faces if f != closed))
    assert rebuilt.exterior_face_elevation_m == tuple(exterior[o.as_tuple()] for o in rebuilt.outlets)  # the SAME fixed values
    assert rebuilt.generation == old.routing[0].generation + 1 and rebuilt.identity_sha256 != old.routing[0].identity_sha256
    for name in ("root", "bed", "surface_depth_m", "ledger", "cursor", "pending_forcing", "storm_match", "provenance"):
        assert getattr(new, name) is getattr(old, name)
    assert new.role == old.role and new.t_s == old.t_s and new.seq == old.seq + 1
    after = wb.snapshot(new)
    for key in ("W", "t", "J", "I", "D", "H", "vox", "act", "ledger", "t_s", "col", "op", "gen"):  # W/J/I, depth, bed, clock
        if isinstance(snap[key], np.ndarray):
            np.testing.assert_array_equal(snap[key], after[key], err_msg=key)
        else:
            assert snap[key] == after[key], key
    qx = snap["qx"].copy()
    qx[1, nx] = 0.0  # only the closed face's instantaneous flux is zeroed
    np.testing.assert_array_equal(after["qx"], qx)
    np.testing.assert_array_equal(after["qy"], snap["qy"])
    again, r2 = bo.close_uphill_boundary_outlets(ns.lin, new, ns.ctx, **quota)
    assert again is new and not r2["changed"] and again.routing[0].outlets == rebuilt.outlets  # nothing reopens
    occ, state = lc.begin_occurrence(ns.lin, new, ns.factory, available_bytes_fn=wb.AVAIL)
    assert state.topology is rebuilt and state.t_s == new.t_s
    assert state.topology.exterior_face_elevation_m == rebuilt.exterior_face_elevation_m


@pytest.mark.parametrize("backend", ["numpy", "cuda"])
def test_actual_native_pond_event_exports_at_interior_footprint_and_closes_both_budgets(backend):
    """Root integration regression: actual MAPLE bed exchange and complete PondEvent steps, no mocked transport."""
    from maple.core.backend import to_device_tree
    from maple.core.boundaries import AxisBoundary, BoundaryKind
    from maple.core.parameters.geometry import GeometrySpec
    from maple.core.parameters.grain_classes import resolve_grain_classes
    from maple.core.parameters.avalanching import AvalanchingSpec
    from maple.core.parameters.topographic_commit import TopographicCommitSpec
    from maple.core.types.fixed_base import fixed_base_state_from_elevation
    from maple.core.types.domain import domain_state_from_valid_mask
    from maple.core.types.voxel import zeros_voxel_column_state
    from maple.core.types.water import WaterState
    from maple.core.types.sediment_ledger import zeros_sediment_ledger_state
    from maple.core.types.sediment_availability import sediment_availability_state_from_active_layer
    from maple.core.types.topographic_commit import committed_elevation_m
    from maple.surface.voxels.transfer import deposit_surface_mixture_batch
    from maple.surface.active_layer.initialization import initialize_active_layer_from_voxels
    from maple.surface.topographic_commit.initialization import initial_committed_topography_state_from_physical_state
    from maple_syrup.sediment_bed import BedState, BedContext
    from maple_syrup import sediment_physics as sp
    from maple_syrup.infiltration import column_parameters
    from maple_syrup.pond_event import PondEvent, PondEventControl
    from maple_syrup.experimental_storm import ExperimentalControl
    from maple_syrup.rainfall import constant_rainfall
    xp = np
    if backend == "cuda":
        xp = pytest.importorskip("cupy")
        try:
            xp.zeros(1)
        except Exception as exc:
            pytest.skip(f"no usable CUDA device: {exc}")
    valid = np.ones((5, 5), bool)
    valid[2, 2] = False
    periodic = AxisBoundary(kind=BoundaryKind.PERIODIC)
    g = GeometrySpec(nx=5, ny=5, dx_m=.5, dy_m=.5, boundary_x=periodic, boundary_y=periodic,
                     voxel_dz_m=.1, bulk_density_kg_m3=1250., active_layer_thickness_m=.002,
                     surface_edge_policy='closed')
    gc = resolve_grain_classes([dict(class_id='sand', diameter_m=.0002,
                                    particle_density_kg_m3=2650., is_aggregate=False)])
    base = fixed_base_state_from_elevation(np.full(valid.shape, 1400.), source='imported', source_label='synthetic')
    domain = domain_state_from_valid_mask(valid, boundary_x=BoundaryKind.PERIODIC, boundary_y=BoundaryKind.PERIODIC)
    column = zeros_voxel_column_state(5, 5, 6, 1)
    mass = np.where(valid, .3*g.bulk_density_kg_m3*.25, 0.)[..., None]
    column, _ = deposit_surface_mixture_batch(column, mass, g, 1e-12)
    column, active, _ = initialize_active_layer_from_voxels(column, g, 1e-12)
    committed = initial_committed_topography_state_from_physical_state(column, active, g, 1e-12, fixed_base=base)
    mobile = np.zeros((5, 5, 1))
    mobile[2, 1, 0] = .001  # initial suspended inventory, counted by the actual event audit
    bed = BedState(column, active, WaterState(np.where(valid, .02, 0.), mobile),
                   zeros_sediment_ledger_state(5, 5, 1), committed,
                   sediment_availability_state_from_active_layer(active.mass_kg, np.where(valid, 1., 0.)[..., None]))
    ctx = BedContext(g, gc, 1e-12, TopographicCommitSpec(), AvalanchingSpec(enabled=False),
                     np.where(valid, 1., 0.)[..., None], fixed_base=base, domain=domain)
    z = np.asarray(committed_elevation_m(committed))
    full = np.full((7, 7), -9999.)
    full[1:-1, 1:-1][valid] = z[valid]
    faces = {(2, 1, 0, 1): float(z[2, 1])-.1, (2, 3, 0, -1): float(z[2, 3])-.1,
             (1, 2, 1, 0): float(z[1, 2])-.1, (3, 2, -1, 0): float(z[3, 2])-.1}
    topo = build_pond_topology(full, valid, np.full(valid.shape, 5.), .5, list(faces),
                               nodata_value=-9999., exterior_face_elevation_m=faces)
    bed, ctx = to_device_tree(bed, xp), to_device_tree(ctx, xp)
    fullmap = lambda v: xp.full(valid.shape, v, dtype=xp.float64)
    params = column_parameters(model='fixed_ksat', ksat_m_per_s=fullmap(0.), suction_m=fullmap(.01),
                               drainage_parameter=fullmap(0.), theta_sat=fullmap(.4),
                               soil_thickness_m=fullmap(.3), active_mask=xp.asarray(valid))
    sed = sp.sediment_physics_parameters(diameter_m=np.array([.0002]),
        raindrop_a=np.array(sp.PLOT1_RAINDROP_A)[[-1]], raindrop_b=np.array(sp.PLOT1_RAINDROP_B)[[-1]],
        raindrop_c=np.array(sp.PLOT1_RAINDROP_C)[[-1]], raindrop_max_depth_mm=np.array(sp.PLOT1_RAINDROP_MAX_MM)[[-1]],
        raindrop_depth_attenuation_per_cm=np.array(sp.LEGACY_RAINDROP_DEPTH_ATTENUATION_PER_CM)[[-1]],
        particle_density_g_cm3=sp.PLOT1_PARTICLE_DENSITY_G_CM3,
        active_layer_sensitivity_mm=sp.PLOT1_ACTIVE_LAYER_SENSITIVITY_MM, ke_model=sp.PLOT1_KE_MODEL, xp=xp)
    event = PondEvent(ctx, params, sed, constant_rainfall(0., 5., 360.), topo,
                      control=PondEventControl(backend=backend, time=ExperimentalControl(max_dt_s=.01)), splash=None)
    initial = event.initial_state(bed, xp.zeros(valid.shape))
    result = event.evolve(initial, 5., max_steps=1000)
    assert result.reached_target
    audit = event.audit(result.state)
    assert audit['water']['closes'] and audit['sediment']['closes']
    assert audit['water']['export_m3'] > 0.
    assert sum(audit['sediment']['export_wet_kg']) > 0.
    assert _host(result.state.hydraulic.depth_m)[2, 2] == 0.
    assert not _host(result.state.bed.water.mobile_mass_by_cell_class_kg)[2, 2].any()
    assert not _host(result.state.bed.voxel_column.mass_kg)[2, 2].any()
    assert not _host(result.state.bed.active_layer.mass_kg)[2, 2].any()
