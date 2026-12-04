"""Opt-in donor limiter WITH the floating (layered) vertical (CPU: NumPy and Numba). Covers: limiter- and backend-aware step-memory admission (limiter-off numbers unchanged, refusal atomic,
stale shape refused), the stale-momentum dry-cell activation on the ACTUAL native floating vertical (limiter off = genuine negative-depth rejection, donor = accepted with a combined-outflow cap and
one set of limited face fluxes feeding momentum / continuity / ledger / export), immutability of the accepted snapshot, and an integrated native lake with the full native water/class audits.
CUDA is refused by the gate (hardware evidence outstanding); a CUDA test lives in the GPU suite and is not run here."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pond_momentum_damping"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2_floating_pond"))
import damp_builders as db  # noqa: E402

from maple_syrup import floating_pond as fp  # noqa: E402
from maple_syrup import native_floating_soil as nfs  # noqa: E402
from maple_syrup.experimental_hydrology import HydraulicControl, HydraulicStepRejected  # noqa: E402
from maple_syrup.pond_event import DONOR_FLOATING_BACKENDS, PondEventError  # noqa: E402
from maple_syrup.surface_routing import estimate_surface_memory  # noqa: E402


@pytest.fixture(params=["numpy", "numba"])
def backend(request):
    if request.param == "numba":
        pytest.importorskip("numba")
    return request.param


def ctl(limiter):
    return HydraulicControl(friction_treatment="implicit_quadratic", limiter=limiter)


def stale_state(ev, st):
    """The accepted lake state with a nearly dry cell (1, 1) that still carries outgoing east momentum: the thin-film/stale-momentum situation of the MASY water_2 failure."""
    h = st.hydraulic
    depth, qx = np.array(h.depth_m), np.array(h.qx_m2_s)
    depth[1, 1] = 1e-9
    qx[1, 2] = 0.02
    return dataclasses.replace(h, depth_m=depth, qx_m2_s=qx)


def test_donor_with_a_floating_vertical_now_constructs_on_cpu_and_default_off_is_unchanged(backend):
    assert DONOR_FLOATING_BACKENDS == ("numpy", "numba", "cuda")
    for limiter in ("off", "donor"):
        ev, st, vert = db.lake(control=ctl(limiter), backend=backend)
        assert ev.control.hydraulic.limiter == limiter
        assert st.hydraulic.depth_m.shape == (3, 5)


def test_gate_source_order_refuses_unsupported_backend_and_typed_surfaces_before_bind_shape():
    import inspect

    from maple_syrup import pond_event as pe

    src = inspect.getsource(pe.PondEvent.__init__)
    i_gate = src.index("DONOR_FLOATING_BACKENDS")
    i_typed = src.index("is_method5_control(self.control.hydraulic) or is_implicit_pressure_control(self.control.hydraulic):", src.index('getattr(self.control.hydraulic, "limiter", "off") != "off"'))
    i_bind = src.index("floating_vertical.bind_shape")
    assert i_typed < i_gate < i_bind  # both refusals precede the shape binding / memory admission


def test_step_memory_off_is_the_unchanged_historical_bound_and_donor_never_smaller(backend):
    ev, st, vert = db.lake(control=ctl("off"), backend=backend)
    shape = (3, 5)
    historical = int(estimate_surface_memory("local_inertial", shape, backend="numpy", limiter="off", reserve_bytes=0).step_allocation_bytes)
    assert vert._bound_kinds == {"router": historical} and vert.surface_step_bytes == historical
    off_step_bytes = vert.step_bytes
    vert.bind_shape(shape, ctl("donor"))
    donor_model = int(estimate_surface_memory("local_inertial", shape, backend=backend, limiter="donor", reserve_bytes=0).step_allocation_bytes)
    assert vert._bound_kinds == {"router": historical, "router:donor": max(historical, donor_model)}
    assert vert.surface_step_bytes == max(historical, donor_model) >= historical
    assert vert.step_bytes >= off_step_bytes  # conservative maximum over every bound kind; never smaller than the limiter-off bound
    vert.bind_shape(shape, ctl("donor"))  # same shape and kind again: a no-op
    assert set(vert._bound_kinds) == {"router", "router:donor"}


def test_a_donor_bind_refused_by_memory_is_atomic_and_a_stale_shape_is_refused(backend):
    ev, st, vert = db.lake(control=ctl("off"), backend=backend)
    before = (dict(vert._bound_kinds), vert.surface_kind, vert.surface_step_bytes, vert.step_bytes, vert.shape)
    saved = vert.available_bytes_fn
    vert.available_bytes_fn = lambda: 1
    with pytest.raises(nfs.NativeFloatingMemoryError):
        vert.bind_shape((3, 5), ctl("donor"))
    vert.available_bytes_fn = saved
    assert (dict(vert._bound_kinds), vert.surface_kind, vert.surface_step_bytes, vert.step_bytes, vert.shape) == before  # nothing published by the refusal
    with pytest.raises(fp.FloatingPondError):
        vert.bind_shape((4, 4), ctl("donor"))  # another grid on an already bound vertical
    with pytest.raises(fp.FloatingPondError, match="limiter"):
        vert.bind_shape((3, 5), SimpleNamespace(limiter="clip"))  # an unknown limiter is refused, never mapped to a model


def test_stale_momentum_dry_cell_off_rejects_donor_accepts_with_one_limited_flux_set(backend):
    results = {}
    for limiter in ("off", "donor"):
        ev, st, vert = db.lake(control=ctl(limiter), backend=backend)
        solver = ev._cache.pond.solver
        h2 = stale_state(ev, st)
        snap = tuple(np.array(a, copy=True) for a in (h2.depth_m, h2.soil_water_m, h2.qx_m2_s, h2.qy_m2_s))
        rain = np.zeros(h2.depth_m.shape)
        if limiter == "off":
            for dt in (0.05, 0.01):
                with pytest.raises(HydraulicStepRejected, match="negative depth"):
                    solver.step(rain, h2, dt)
            outs = None
        else:
            outs = solver.step(rain, h2, 0.05)
        # an off rejection and an accepted donor step both leave the accepted-state arrays exactly as they were
        assert all(np.array_equal(a, b) for a, b in zip(snap, (h2.depth_m, h2.soil_water_m, h2.qx_m2_s, h2.qy_m2_s)))
        results[limiter] = outs
    out = results["donor"]
    assert out.limited_cells == 1 and out.limited_volume_m3 > 0.0
    d = np.asarray(out.state.depth_m)
    assert np.all(d >= 0.0)
    dx = 0.5
    # the ONE limited flux set: the stored momentum is the used flux; the face volumes the ledger/transport read are dt*dx*q of that same flux
    qx, qy = np.asarray(out.state.qx_m2_s), np.asarray(out.state.qy_m2_s)
    assert np.array_equal(qx, np.asarray(out.used_flux_m2_s["x"])) and np.array_equal(qy, np.asarray(out.used_flux_m2_s["y"]))
    assert np.array_equal(np.asarray(out.face_volume_m3["x"]), 0.05 * dx * qx)
    # combined outgoing volume of every cell over ALL its faces is within the water it held after the vertical stage (the cap is on the combined outflow, not per face)
    out_v = 0.05 * dx * (np.maximum(-qx[:, :-1], 0) + np.maximum(qx[:, 1:], 0) + np.maximum(-qy[:-1, :], 0) + np.maximum(qy[1:, :], 0))
    hold = (np.asarray(out.state.depth_m) + (0.05 / dx) * ((qx[:, 1:] - qx[:, :-1]) + (qy[1:, :] - qy[:-1, :]))) * dx * dx  # post-vertical pool recovered from continuity
    assert np.all(out_v <= hold * (1 + 1e-12) + 1e-30)
    # water: closed lake, no rain, no export; the surface lost exactly what the soil gained (bit-level ledger of the step)
    surf_change = (d.sum() - np.asarray(h2.depth_m).sum()) * dx * dx
    soil_change = (np.asarray(out.state.soil_water_m).sum() - np.asarray(h2.soil_water_m).sum()) * dx * dx
    assert abs(surf_change + soil_change + float(out.export_m3)) < 1e-12 * max(1.0, abs(surf_change))  # closed lake, no rain: surface loss == soil gain


def test_integrated_native_lake_donor_equals_off_and_closes_the_native_audits(backend):
    """No cell is limited in the native lake, so donor must equal off bit for bit; the full native water/class audits close for the donor event."""
    final = {}
    for limiter in ("off", "donor"):
        ev, st, vert = db.lake(control=ctl(limiter), backend=backend)
        q = ev.evolve(st, 60.0, stop_when_quiet=True)
        assert q.quiet_ready
        hnd = ev.settle_retaining_water(q.state)
        audit = ev.audit(hnd.state)
        assert audit["water"]["closes"] and audit["sediment"]["closes"]
        s = hnd.state.hydraulic
        final[limiter] = (np.array(s.depth_m), np.array(s.soil_water_m), np.array(s.qx_m2_s), np.array(s.qy_m2_s), np.array(hnd.terminal_deposition_kg))
    for a, b in zip(final["off"], final["donor"]):
        assert np.array_equal(a, b)
