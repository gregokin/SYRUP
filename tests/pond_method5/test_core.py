"""Core tests of the literal method-5 Pond hydraulics (graph, placement, step, distinctions, rebase)."""
from __future__ import annotations

import numpy as np
import pytest

from maple_syrup.experimental_hydrology import (
    ExperimentalHydrologyError,
    HydraulicState,
    stage_face_diagnostics,
)
from maple_syrup.pond_hydraulics import PondHydraulicsError, build_pond_hydraulics, uniform_rain_rate
from maple_syrup.pond_method5 import (
    Method5Error,
    Method5HydraulicControl,
    Method5Step,
    build_method5_graph,
    build_method5_pond,
)
from maple_syrup.pond_network import build_pond_topology
from maple_syrup.storm import StormControl, StormState, coupled_step

from m5_helpers import DX, four_direction_topology, params_for, plane_topology

BACKENDS = ["numpy", "numba"]


def make(topology, backend="numpy", ksat=0.0, control=None):
    if backend == "numba":
        pytest.importorskip("numba")
    return build_pond_hydraulics(topology, params_for(topology, ksat=ksat), backend=backend,
                                 control=control or Method5HydraulicControl())


def R(pond, rate):
    return uniform_rain_rate(pond, rate)


def wet_state(pond, depth=0.01):
    d = np.full(pond.topology.shape, depth)
    d[0, 0] = 2 * depth
    return pond.initial_state(d, np.zeros(pond.topology.shape))


def brute_force_aspect(topo):
    """Independent steepest strictly-lower D4 receiver over active cells and DECLARED ring faces (order N,E,S,W, first of equal drops)."""
    z = np.asarray(topo.source_z_full)
    ny, nx = topo.shape
    declared = {(o.row, o.col, o.d_row, o.d_col) for o in topo.outlets}
    out = np.zeros((ny, nx), dtype=int)
    for r in range(ny):
        for c in range(nx):
            if not topo.active[r, c]:
                continue
            best, code = 0.0, 0
            for (dr, dc), k in (((1, 0), 1), ((0, 1), 2), ((-1, 0), 3), ((0, -1), 4)):
                rr, cc = r + dr, c + dc
                ok = (0 <= rr < ny and 0 <= cc < nx and topo.active[rr, cc]) or (r, c, dr, dc) in declared
                if ok and (z[r + 1, c + 1] - z[rr + 1, cc + 1]) > best:
                    best, code = z[r + 1, c + 1] - z[rr + 1, cc + 1], k
            out[r, c] = code
    return out


def test_graph_directions_outlets_and_receivers_match_an_independent_brute_force():
    topo = four_direction_topology()
    g = build_method5_graph(topo)
    asp = np.asarray(g.aspect)
    expected = brute_force_aspect(topo)
    assert np.array_equal(asp, expected) and (expected > 0).all()
    assert {1, 2, 3, 4} <= set(np.unique(asp).tolist())
    # the four declared outlet cells (south, west, east, north edge centres) and ONLY those export, each in its own outward direction
    outlet = np.asarray(g.outlet)
    assert outlet.shape == topo.shape and set(map(tuple, np.argwhere(outlet).tolist())) == {(0, 1), (1, 0), (1, 2), (2, 1)}
    assert asp[0, 1] == 3 and asp[1, 0] == 4 and asp[1, 2] == 2 and asp[2, 1] == 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_placement_signs_and_bijection(backend):
    pond = make(four_direction_topology(), backend)
    st = wet_state(pond)
    s = pond.solver
    q = s.place.gather(st.qx_m2_s, st.qy_m2_s)
    assert np.all(q >= 0) and q.max() > 0
    ex, ey = s.place.scatter(q)
    assert np.array_equal(ex, st.qx_m2_s) and np.array_equal(ey, st.qy_m2_s)
    # exactly one nonzero face per wet cell, signed by the direction
    nz = np.count_nonzero(st.qx_m2_s) + np.count_nonzero(st.qy_m2_s)
    assert nz == np.count_nonzero(q)
    # outlet cells: east outlet (1,2) -> qx[1,3] > 0 ; west outlet (1,0) -> qx[1,0] < 0; north (2,1) -> qy[3,1] > 0; south (0,1) -> qy[0,1] < 0
    assert st.qx_m2_s[1, 3] > 0 and st.qx_m2_s[1, 0] < 0 and st.qy_m2_s[3, 1] > 0 and st.qy_m2_s[0, 1] < 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_step_equals_direct_coupled_step_and_closes_water(backend):
    topo = plane_topology()
    pond = make(topo, backend, ksat=1e-6)
    st = wet_state(pond)
    rain, dt = 1e-6, 0.05
    step = pond.solver.step(R(pond, rain), st, dt)
    assert isinstance(step, Method5Step)
    s = pond.solver
    ref = coupled_step(s.graph, s.params, R(pond, rain), StormState(0.0, st.depth_m, st.soil_water_m, s.place.gather(st.qx_m2_s, st.qy_m2_s)), dt, s._storm_control)
    assert np.array_equal(step.state.depth_m, ref.route.depth_m)
    assert np.array_equal(step.state.soil_water_m, ref.column.soil_water_m)
    assert np.array_equal(s.place.gather(step.state.qx_m2_s, step.state.qy_m2_s), ref.route.discharge_m2_s)
    # inputs untouched
    assert step.state.t_s == dt and st.t_s == 0.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_three_face_quantities_are_distinct_and_consistent(backend):
    pond = make(plane_topology(), backend)
    st = wet_state(pond)
    dt = 0.05
    step = pond.solver.step(R(pond, 0.0), st, dt)
    for k in ("x", "y"):
        vol, qold, qnew, mean = step.face_volume_m3[k], step.q_old_face_m2_s[k], step.used_flux_m2_s[k], step.mean_flux_m2_s[k]
        assert np.allclose(vol, DX * dt * 0.5 * (qold + qnew), rtol=1e-12, atol=1e-18)
        assert np.allclose(mean, vol / (DX * dt), rtol=1e-12, atol=1e-18)
    qnew = step.used_flux_m2_s["x"]
    mean = step.mean_flux_m2_s["x"]
    assert not np.allclose(qnew, mean) and np.any(qnew != mean)  # the labels genuinely differ
    stg = stage_face_diagnostics(step)
    assert np.array_equal(step.used_flux_m2_s["x"], step.state.qx_m2_s)
    # face speed = q_new / h_flow = k sqrt(h_flow) for the (only) outflow face of each cell
    u = stg["face_velocity_m_s"]["x"]
    assert np.all(u >= 0) and np.all(np.isfinite(u))
    assert np.allclose(u[step.face_flow_depth_m["x"] > 0],
                       (step.used_flux_m2_s["x"] / np.where(step.face_flow_depth_m["x"] > 0, step.face_flow_depth_m["x"], 1))[step.face_flow_depth_m["x"] > 0])


def test_numpy_numba_equivalence():
    pytest.importorskip("numba")
    topo = plane_topology()
    a, b = make(topo, "numpy", 1e-6), make(topo, "numba", 1e-6)
    sa, sb = wet_state(a), wet_state(b)
    for _ in range(5):
        ra, rb = a.solver.step(R(a, 2e-6), sa, 0.05), b.solver.step(R(b, 2e-6), sb, 0.05)
        sa, sb = ra.state, rb.state
        assert np.allclose(sa.depth_m, sb.depth_m, rtol=0, atol=1e-12)
        assert np.allclose(sa.qx_m2_s, sb.qx_m2_s, rtol=1e-10, atol=1e-14)
        assert ra.export_m3 == pytest.approx(rb.export_m3, rel=1e-10, abs=1e-18)


def test_water_ledger_closes_with_export_and_infiltration():
    topo = plane_topology()
    pond = make(topo, "numpy", 1e-6)
    st = wet_state(pond)
    rain, dt = 1e-5, 0.05
    area = DX * DX
    v0 = st.depth_m.sum() * area + st.soil_water_m.sum() * area
    step = pond.solver.step(R(pond, rain), st, dt)
    v1 = step.state.depth_m.sum() * area + step.state.soil_water_m.sum() * area
    rain_vol = rain * dt * area * topo.active.sum()
    assert v1 - v0 == pytest.approx(rain_vol - step.export_m3, abs=1e-12)


def test_validation_refuses_non_method5_states():
    pond = make(plane_topology())
    s = pond.solver
    st = wet_state(pond)
    bad = np.array(st.qx_m2_s, copy=True)
    bad[0, 1] = 0.1  # flux on an interior face that is not an out-face carrying this cell... (west-pointing sign on an east cell)
    with pytest.raises(ExperimentalHydrologyError):
        s.validate_state(HydraulicState(st.t_s, st.depth_m, st.soil_water_m, bad, st.qy_m2_s))
    neg = np.array(st.qx_m2_s, copy=True)
    idx = np.argwhere(neg > 0)[0]
    neg[tuple(idx)] *= -1
    with pytest.raises(ExperimentalHydrologyError):
        s.validate_state(HydraulicState(st.t_s, st.depth_m, st.soil_water_m, neg, st.qy_m2_s))
    inconsistent = np.array(st.qx_m2_s, copy=True)
    inconsistent[tuple(idx)] *= 1.5
    with pytest.raises(ExperimentalHydrologyError):
        s.validate_state(HydraulicState(st.t_s, st.depth_m, st.soil_water_m, inconsistent, st.qy_m2_s))
    with pytest.raises(ExperimentalHydrologyError):
        s.step(R(pond, 0.0), HydraulicState(st.t_s, st.depth_m, st.soil_water_m, inconsistent, st.qy_m2_s), 0.05)


def test_rejected_step_raises_before_any_result_and_mutates_nothing():
    from maple_syrup.experimental_hydrology import HydraulicStepRejected

    pond = make(plane_topology(drop=0.2))
    st = wet_state(pond, depth=0.05)
    before = (st.depth_m.copy(), st.qx_m2_s.copy())
    with pytest.raises(HydraulicStepRejected):
        pond.solver.step(R(pond, 0.0), st, 50.0)
    assert np.array_equal(before[0], st.depth_m) and np.array_equal(before[1], st.qx_m2_s)


def test_dt_and_state_type_errors():
    pond = make(plane_topology())
    st = wet_state(pond)
    for bad in (0.0, -1.0, float("nan"), True):
        with pytest.raises(ExperimentalHydrologyError):
            pond.solver.step(R(pond, 0.0), st, bad)
    with pytest.raises(ExperimentalHydrologyError):
        pond.solver.step(R(pond, 0.0), object(), 0.05)


def test_rebase_rederives_q_on_new_graph_and_keeps_water_time():
    topo_a = plane_topology(drop=0.02)
    topo_b = plane_topology(drop=0.05)
    pa, pb = make(topo_a), make(topo_b)
    st = wet_state(pa)
    st = pa.solver.step(R(pa, 0.0), st, 0.05).state
    with pytest.raises(ExperimentalHydrologyError):
        pb.solver.validate_state(st)  # stale q is invalid on the new graph (k differs)
    out = pb.solver.rebase_state(st)
    pb.solver.validate_state(out)
    assert np.array_equal(out.depth_m, st.depth_m) and np.array_equal(out.soil_water_m, st.soil_water_m)
    assert out.t_s == st.t_s and out.next_dt_cap_s == st.next_dt_cap_s


def test_refusals():
    topo = plane_topology()
    p = params_for(topo)
    with pytest.raises(Method5Error):
        build_method5_pond(topo, p, backend="cuda", control=Method5HydraulicControl())
    with pytest.raises(Method5Error):
        build_method5_pond(topo, p, backend="numpy", control=object())
    with pytest.raises(PondHydraulicsError):
        build_pond_hydraulics(topo, p, backend="numpy", control=Method5HydraulicControl(), graph=object())
    for bad in (Method5HydraulicControl(courant_max=0.0), Method5HydraulicControl(bisection_iterations=0),
                Method5HydraulicControl(root_tolerance_m=-1.0), Method5HydraulicControl(courant_max=True)):
        with pytest.raises(Method5Error):
            bad.validated()
    # low friction
    low = plane_topology(friction=0.05)
    with pytest.raises(Method5Error):
        build_method5_graph(low)
    # flat/sink terrain without a declared outlet: refused, never filled
    z = np.full((5, 5), 1.0)
    full = np.full((7, 7), 9.0)
    full[1:-1, 1:-1] = z
    closed = build_pond_topology(full, np.ones((5, 5), bool), np.full((5, 5), 2.0), DX, [], allow_closed_components=True)
    with pytest.raises(Method5Error):
        build_method5_graph(closed)
