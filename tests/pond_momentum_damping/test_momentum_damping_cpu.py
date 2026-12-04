"""q-centred numerical momentum damping (de Almeida et al. 2012) of the local-inertial solver: validation, independent stencil
arithmetic, the theta == 1 original-arithmetic branch, masks/boundaries/orientation, conservation, identity and control sealing,
NumPy reference vs compiled Numba. Fresh candidate tests; no existing helper is changed."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from momentum_helpers import DX, damped, geometry_of, graph_of, plain, random_case

from maple_syrup import experimental_hydrology as eh
from maple_syrup import pond_checkpoint as pc
from maple_syrup.experimental_hydrology import (
    DampedHydraulicControl,
    ExperimentalHydrologyError,
    HydraulicControl,
    HydraulicStepRejected,
    centred_face_momentum,
    damped_control,
    local_inertial_surface_core,
)
from maple_syrup.surface_routing import build_surface_router

THETAS = (1.0, 0.9, 0.8, 0.7)


# --- validation / identity -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [True, False, 0.69, 1.0000001, 0.0, -1.0, float("nan"), float("inf"), "0.9", None, 2, np.bool_(True)])
def test_invalid_theta_is_refused(bad):
    with pytest.raises(ExperimentalHydrologyError):
        DampedHydraulicControl(momentum_weight=bad).validated()
    with pytest.raises(ExperimentalHydrologyError):
        damped_control(bad)


@pytest.mark.parametrize("ok", [0.7, 0.75, 0.9, 1.0, 1, np.float64(0.8)])
def test_admitted_range_is_inclusive(ok):
    assert DampedHydraulicControl(momentum_weight=ok).validated().momentum_weight == ok


def test_plain_control_is_unchanged_and_damped_is_distinct():
    assert [f.name for f in dataclasses.fields(HydraulicControl)] == ["cfl_max", "limiter", "friction_treatment"]  # old positional constructor/fields/digests
    assert HydraulicControl(0.4, "donor", "lagged").momentum_weight == 1.0
    assert "momentum" not in repr(HydraulicControl())
    assert damped_control(1.0) == HydraulicControl() and type(damped_control(1.0)) is HydraulicControl
    d9, d8 = damped(0.9), damped(0.8)
    assert d9 != HydraulicControl(friction_treatment="implicit_quadratic") and d9 != d8
    assert "momentum_weight=0.9" in repr(d9)
    digests = {pc._digest_of(c) for c in (plain(), d9, d8, damped(1.0))}
    assert len(digests) == 4  # canonical checkpoint digest separates every control, including explicit theta=1 from the plain one


def test_explicit_kinematic_solver_refuses_damping():
    z = np.zeros((5, 5))
    graph = graph_of(z)
    with pytest.raises(ExperimentalHydrologyError, match="momentum_weight"):
        eh.CpuSurfaceRouter("explicit", graph, control=damped(0.9, friction_treatment="lagged"))


# --- independent stencil arithmetic ----------------------------------------------------------------------------------------
def reference_centred(q, ftype, theta, axis):
    out = q.copy()
    half = (1.0 - theta) / 2.0
    for idx in np.ndindex(q.shape):
        if ftype[idx] != 1:
            continue
        lo = list(idx); hi = list(idx)
        lo[axis] -= 1; hi[axis] += 1
        own = q[idx]
        qm = q[tuple(lo)] if lo[axis] >= 0 and ftype[tuple(lo)] == 1 else own
        qp = q[tuple(hi)] if hi[axis] < q.shape[axis] and ftype[tuple(hi)] == 1 else own
        out[idx] = theta * own + half * (qm + qp)
    return out


@pytest.mark.parametrize("theta", THETAS[1:])
def test_stencil_matches_an_independent_loop_on_both_axes(theta):
    _g, geo, _z, _h, qx, qy = random_case(3)
    for q, t, axis in ((qx, geo.fx_type, 1), (qy, geo.fy_type, 0)):
        assert np.array_equal(centred_face_momentum(q, t, theta, axis), reference_centred(q, t, theta, axis))


@pytest.mark.parametrize("theta", THETAS[1:])
def test_alternating_momentum_is_damped_by_two_theta_minus_one_and_constant_is_kept(theta):
    t = np.ones((3, 12), dtype=np.int8)
    q = np.tile(np.where(np.arange(12) % 2 == 0, 1.0, -1.0), (3, 1)) * 1e-3
    c = centred_face_momentum(q, t, theta, 1)
    assert np.allclose(c[:, 1:-1], (2.0 * theta - 1.0) * q[:, 1:-1], rtol=1e-15, atol=0)
    u = np.full((3, 12), 2e-3)
    cu = centred_face_momentum(u, t, theta, 1)
    assert np.allclose(cu, u, rtol=4e-16, atol=0)  # a uniform field (incl. the wall-adjacent faces: own-q substitution) is kept to rounding
    assert np.array_equal(centred_face_momentum(np.zeros((3, 12)), t, theta, 1), np.zeros((3, 12)))


def test_non_interior_neighbours_never_import_momentum_and_rows_do_not_wrap():
    t = np.array([[0, 1, 1, 2, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=np.int8)
    q = np.array([[9.0, 1.0, 2.0, 7.0, 3.0, 4.0, 9.0], [1.0, 0, 0, 0, 0, 0, 5.0]])
    c = centred_face_momentum(q, t, 0.8, 1)
    assert c[0, 1] == pytest.approx(0.8 * 1.0 + 0.1 * (1.0 + 2.0), rel=1e-15)  # closed left neighbour -> own q
    assert c[0, 2] == pytest.approx(0.8 * 2.0 + 0.1 * (1.0 + 2.0), rel=1e-15)  # outlet right neighbour -> own q
    assert c[0, 4] == pytest.approx(0.8 * 3.0 + 0.1 * (3.0 + 4.0), rel=1e-15)
    assert c[0, 0] == 9.0 and c[0, 3] == 7.0 and c[0, 6] == 9.0  # non-interior faces untouched
    assert c[1, 0] == pytest.approx(0.8 * 1.0 + 0.1 * (1.0 + 0.0), rel=1e-15) and c[1, 6] == pytest.approx(0.8 * 5.0 + 0.1 * (0.0 + 5.0), rel=1e-15)  # row ends do not read the neighbouring row


def test_theta_one_never_enters_the_stencil(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("stencil must not run at theta == 1")
    monkeypatch.setattr(eh, "centred_face_momentum", boom)
    _g, geo, _z, h, qx, qy = random_case(1)
    for c in (plain(), damped_control(1.0, friction_treatment="implicit_quadratic")):
        eh.local_inertial_surface_core(geo, c, h, qx, qy, 0.05, 0.05, check_depth=True)


# --- physics through the actual core ---------------------------------------------------------------------------------------
def step(geo, control, h, qx, qy, dt=0.05):
    return local_inertial_surface_core(geo, control, h, qx, qy, dt, dt, check_depth=True)


@pytest.mark.parametrize("theta", THETAS[1:])
def test_lake_at_rest_stays_exactly_at_rest(theta):
    rng = np.random.default_rng(5)
    z_full = 0.05 * rng.random((7, 8))
    graph, geo = geometry_of(z_full)
    z = z_full[1:-1, 1:-1]
    h = np.maximum(0.06 - z, 0.0)
    r = step(geo, damped(theta), h, np.zeros(geo.fx_type.shape), np.zeros(geo.fy_type.shape))
    assert not np.any(r.state.qx_m2_s) and not np.any(r.state.qy_m2_s) and np.array_equal(r.state.depth_m, h)
    for lag in ("lagged", "implicit_quadratic"):
        r = step(geo, damped(theta, lag), h, np.zeros(geo.fx_type.shape), np.zeros(geo.fy_type.shape))
        assert not np.any(r.state.qx_m2_s) and not np.any(r.state.qy_m2_s)


@pytest.mark.parametrize("theta", THETAS[1:])
def test_two_unconnected_pools_exchange_nothing_through_a_dry_wall(theta):
    z_full = np.zeros((5, 9))
    z_full[:, 5] = 0.5  # wall column (cell column 4)
    graph, geo = geometry_of(z_full)
    h = np.zeros((3, 7)); h[:, :4] = 0.01; h[:, 5:] = 0.01
    qx = np.zeros(geo.fx_type.shape); qx[1, 2] = 3e-4  # momentum only in the left pool
    base = step(geo, damped(theta), h, qx, np.zeros(geo.fy_type.shape))
    qx2 = qx.copy(); qx2[1, 2] = 0.0
    other = step(geo, damped(theta), h, qx2, np.zeros(geo.fy_type.shape))
    # right-pool faces (x index >= 5) are bit-identical whatever the left pool carried
    assert np.array_equal(base.state.qx_m2_s[:, 5:], other.state.qx_m2_s[:, 5:])


def transpose_geometry(z_full):
    return geometry_of(np.ascontiguousarray(z_full.T))


@pytest.mark.parametrize("theta", THETAS[1:])
def test_x_y_reflection_symmetry(theta):
    rng = np.random.default_rng(11)
    z_full = 0.02 * rng.random((8, 8)); z_full[:, 0] = z_full[:, -1] = z_full[0] = z_full[-1] = 0.3
    graph, geo = geometry_of(z_full)
    z = z_full[1:-1, 1:-1]
    h = np.maximum(0.03 - z, 0.0)
    qx = np.where(geo.fx_type == 1, 1e-4 * rng.standard_normal(geo.fx_type.shape), 0.0)
    qy = np.where(geo.fy_type == 1, 1e-4 * rng.standard_normal(geo.fy_type.shape), 0.0)
    a = step(geo, damped(theta), h, qx, qy)
    graph_t, geo_t = transpose_geometry(z_full)
    b = step(geo_t, damped(theta), np.ascontiguousarray(h.T), np.ascontiguousarray(qy.T), np.ascontiguousarray(qx.T))
    assert np.array_equal(a.state.depth_m, b.state.depth_m.T)
    assert np.array_equal(a.state.qx_m2_s, b.state.qy_m2_s.T) and np.array_equal(a.state.qy_m2_s, b.state.qx_m2_s.T)


@pytest.mark.parametrize("shape", [(1, 1), (1, 6), (6, 1), (2, 2), (3, 2)])
@pytest.mark.parametrize("theta", [0.7, 0.9])
def test_isolated_and_narrow_grids_are_valid(shape, theta):
    ny, nx = shape
    z_full = np.zeros((ny + 2, nx + 2))
    graph, geo = geometry_of(z_full)
    h = np.full(shape, 0.01); h.flat[0] = 0.02
    r = step(geo, damped(theta), h, np.zeros(geo.fx_type.shape), np.zeros(geo.fy_type.shape))
    assert abs(r.budget_residual_m3) < 1e-18 and r.state.depth_m.sum() == pytest.approx(h.sum(), rel=1e-14)


@pytest.mark.parametrize("theta", THETAS[1:])
def test_outlet_face_unchanged_and_water_is_conserved_with_an_outlet(theta):
    graph, geo, z, h, qx, qy = random_case(7, open_south=True)
    ref = step(geo, plain(), h, qx, qy)
    got = step(geo, damped(theta), h, qx, qy)
    out = geo.fy_type == 2
    assert out.any()
    assert np.array_equal(ref.state.qy_m2_s[out], got.state.qy_m2_s[out])  # normal-flow law of the outlet is not damped
    assert abs(got.budget_residual_m3) <= 1e-12 * max(abs(got.export_m3), 1e-12) + 1e-18
    vol = float(np.sum(got.state.depth_m - h)) * DX * DX
    assert vol + got.export_m3 == pytest.approx(0.0, abs=1e-18 + 1e-12 * abs(got.export_m3))
    assert not np.any(got.state.qx_m2_s[geo.fx_type == 0])  # closed faces stay zero
    assert not np.any(got.state.qy_m2_s[geo.fy_type == 0])


def test_old_state_is_never_modified_and_no_input_aliasing():
    graph, geo, z, h, qx, qy = random_case(9)
    h0, qx0, qy0 = h.copy(), qx.copy(), qy.copy()
    step(geo, damped(0.8), h, qx, qy)
    assert np.array_equal(h, h0) and np.array_equal(qx, qx0) and np.array_equal(qy, qy0)


def test_genuine_rejection_with_inputs_intact():
    graph, geo, z, h, qx, qy = random_case(2, dry_fraction=0.0)
    h = np.where(geo.active, 0.5, 0.0)  # large depth: gravity CFL refuses at a big dt
    h0, qx0, qy0 = h.copy(), qx.copy(), qy.copy()
    for c in (plain(), damped(0.8)):
        with pytest.raises(HydraulicStepRejected):
            local_inertial_surface_core(geo, c, h, qx, qy, 5.0, 5.0, check_depth=True)
    assert np.array_equal(h, h0) and np.array_equal(qx, qx0) and np.array_equal(qy, qy0)


def test_cfl_and_ledger_semantics_are_the_original_ones():
    graph, geo, z, h, qx, qy = random_case(4)
    a, b = step(geo, plain(), h, qx, qy), step(geo, damped(0.7), h, qx, qy)
    assert a.cfl_kind == b.cfl_kind and a.max_cfl > 0 and b.max_cfl > 0  # same gravity-wave CFL quantity, based on face depth
    assert math.isfinite(a.max_cfl) and math.isfinite(b.max_cfl)


# --- compiled Numba against the NumPy reference (identical input single steps) -----------------------------------------------
@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("friction", ["lagged", "implicit_quadratic"])
@pytest.mark.parametrize("open_south", [False, True])
def test_numba_single_step_matches_numpy_bitwise(theta, friction, open_south):
    pytest.importorskip("numba")
    graph, geo, z, h, qx, qy = random_case(13, open_south=open_south)
    control = damped_control(theta, friction_treatment=friction)
    ref = local_inertial_surface_core(geo, control, h, qx, qy, 0.04, 0.04, check_depth=True)
    router = build_surface_router("local_inertial", graph, backend="numba", geometry=geo, control=control)
    got = router.step(eh.SurfaceState(0.0, h, qx, qy), 0.04)
    assert got.implementation == "numba"
    for name in ("depth_m", "qx_m2_s", "qy_m2_s"):
        assert np.array_equal(getattr(ref.state, name), getattr(got.state, name)), name
    assert np.array_equal(ref.velocity_m_s, got.velocity_m_s)
    for k in ("x", "y"):
        assert np.array_equal(ref.face_volume_m3[k], got.face_volume_m3[k]) and np.array_equal(ref.face_flow_depth_m[k], got.face_flow_depth_m[k])
    assert ref.max_cfl == got.max_cfl and ref.export_m3 == got.export_m3


def test_numba_control_is_sealed_and_tampering_is_refused_before_compiled_call():
    pytest.importorskip("numba")
    graph, geo, z, h, qx, qy = random_case(13)
    router = build_surface_router("local_inertial", graph, backend="numba", geometry=geo, control=damped(0.8))
    with pytest.raises(AttributeError):
        router.control = damped(0.7)
    for bad in (damped(0.7), plain(), dataclasses.replace(damped(0.8), momentum_weight=0.2), dataclasses.replace(damped(0.8), momentum_weight=True)):
        object.__setattr__(router, "control", bad)
        with pytest.raises(ExperimentalHydrologyError):
            router.step(eh.SurfaceState(0.0, h, qx, qy), 0.04)


def test_numba_describe_and_explicit_refusal():
    pytest.importorskip("numba")
    graph, geo, z, h, qx, qy = random_case(13)
    r = build_surface_router("local_inertial", graph, backend="numba", geometry=geo, control=damped(0.8))
    assert r.describe()["control"]["momentum_weight"] == 0.8
    assert build_surface_router("local_inertial", graph, backend="numba", geometry=geo, control=plain()).describe()["control"]["momentum_weight"] == 1.0
    with pytest.raises(ExperimentalHydrologyError, match="momentum_weight"):
        build_surface_router("explicit", graph, backend="numba", control=damped(0.8, friction_treatment="lagged"))


def test_numpy_router_describe_carries_theta():
    graph, geo, *_ = random_case(13)
    r = build_surface_router("local_inertial", graph, backend="numpy", geometry=geo, control=damped(0.9))
    assert r.describe()["control"]["momentum_weight"] == 0.9
