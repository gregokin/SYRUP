"""C1 corrections: q_old after run-on, truthful stage string, public rebind, inactive cells, an actual direction-changing refresh with
restart, and a graph failure at refresh. No conditional-True assertions."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

_TESTS = Path(__file__).resolve().parents[1]
for _p in (str(_TESTS / "pond_event"), str(_TESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m5_helpers import DX, params_for, plane_topology  # noqa: E402
from pond_checkpoint.pond_fixture import IDENTITY, assert_tree_equal, fingerprint  # noqa: E402
from pond_helpers import east_outlets, host, initial, make_bed, make_event, make_topology, move_mass  # noqa: E402

from maple_syrup.experimental_hydrology import ExperimentalHydrologyError, stage_face_diagnostics  # noqa: E402
from maple_syrup.experimental_storm import ExperimentalControl  # noqa: E402
from maple_syrup.pond_bed import steepest_d4_descent  # noqa: E402
from maple_syrup.pond_checkpoint import load_pond_checkpoint, save_pond_checkpoint  # noqa: E402
from maple_syrup.pond_event import PondEventControl  # noqa: E402
from maple_syrup.pond_hydraulics import build_pond_hydraulics, rebind_pond, uniform_rain_rate  # noqa: E402
from maple_syrup.pond_method5 import Method5Error, Method5HydraulicControl  # noqa: E402
from maple_syrup.pond_network import OutletFace, build_pond_topology  # noqa: E402
from maple_syrup.rainfall import constant_rainfall  # noqa: E402
from maple_syrup.storm import StormState, coupled_step  # noqa: E402

THRESHOLD = 0.00075


# ---- run-on branches -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_q_old_is_the_route_q_old_after_runon_and_volume_is_trapezoidal(backend):
    if backend == "numba":
        pytest.importorskip("numba")
    topo = plane_topology(ny=3, nx=5)
    ksat = np.full(topo.shape, 0.0)
    ksat[0, :] = 1.0        # row 0: empty soil absorbs the whole film (complete run-on branch)
    ksat[1, :] = 1.0e-3     # row 1: soil nearly full (0.005 m of room left) absorbs only part of the film (partial)
    #                          row 2: ksat 0 and rain 0 (no run-on: intake <= rain)
    pond = build_pond_hydraulics(topo, params_for(topo, ksat=ksat), backend=backend, control=Method5HydraulicControl())
    s = pond.solver
    soil = np.zeros(topo.shape)
    soil[1, :] = np.asarray(pond.params.storage_max_m)[1, :] - 0.005
    st = pond.initial_state(np.full(topo.shape, 0.01), soil)
    dt = 0.05
    rate = uniform_rain_rate(pond, 0.0)
    step = s.step(rate, st, dt)
    ref = coupled_step(s.graph, s.params, rate, StormState(0.0, st.depth_m, st.soil_water_m, s.place.gather(st.qx_m2_s, st.qy_m2_s)), dt,
                       s._storm_control)
    assert (int(ref.n_complete_runon), int(ref.n_partial_runon), int(ref.n_no_runon)) == (5, 5, 5)  # all three branches really occur
    qold = s.place.gather(step.q_old_face_m2_s["x"], step.q_old_face_m2_s["y"])
    carried = s.place.gather(step.carried_q_face_m2_s["x"], step.carried_q_face_m2_s["y"])
    assert np.array_equal(qold, np.asarray(ref.route.old_discharge_m2_s))
    assert np.array_equal(carried, s.place.gather(st.qx_m2_s, st.qy_m2_s))
    assert np.all(qold[0] == 0.0) and np.all(carried[0] > 0.0)              # complete: 0 vs carried
    assert np.array_equal(qold[2], carried[2])                              # no run-on: carried kept
    assert np.all(qold[1] > 0.0) and np.all(qold[1] < carried[1])           # partial: recomputed from the reduced depth
    for k in ("x", "y"):
        assert np.allclose(step.face_volume_m3[k], DX * dt * 0.5 * (step.q_old_face_m2_s[k] + step.used_flux_m2_s[k]), rtol=1e-12, atol=1e-18)
        assert np.allclose(step.mean_flux_m2_s[k] * DX * dt, step.face_volume_m3[k], rtol=1e-12, atol=1e-18)
    # the face volumes are exactly the route's (non-negative outflow of each cell) volumes
    vol_cells = s.place.gather(step.face_volume_m3["x"], step.face_volume_m3["y"])
    assert np.array_equal(vol_cells, np.asarray(ref.route.face_volume_m3))


def test_stage_note_is_method_specific_and_old_controls_keep_theirs():
    topo = plane_topology()
    pond = build_pond_hydraulics(topo, params_for(topo), backend="numpy", control=Method5HydraulicControl())
    st = pond.initial_state(np.full(topo.shape, 0.01), np.zeros(topo.shape))
    step = pond.solver.step(uniform_rain_rate(pond, 0.0), st, 0.05)
    note = stage_face_diagnostics(step)["stage"]
    assert "bisection" in note and "h_flow" in note and "q_new" in note and "post rain/infiltration" not in note
    # an old (local-inertial) step has no stage_note and keeps the historical text
    from maple_syrup.pond_hydraulics import step_once

    old = build_pond_hydraulics(topo, params_for(topo), backend="numpy")
    ost = old.initial_state(np.full(topo.shape, 0.01), np.zeros(topo.shape))
    ostep = step_once(old, uniform_rain_rate(old, 0.0), ost, 0.05).step
    assert not hasattr(ostep, "stage_note")
    assert stage_face_diagnostics(ostep)["stage"].startswith("post rain/infiltration")


# ---- inactive cells --------------------------------------------------------------------------------------------------------
def test_inactive_cells_stay_zero_and_carry_nothing():
    cols = np.arange(5, dtype=float)[None, :]
    z = 0.5 + 0.02 * (4 - cols) + np.zeros((3, 1))
    full = np.full((5, 7), 9.0)
    full[1:-1, 1:-1] = z
    outlets = [(r, 4, 0, 1) for r in range(3)]
    for r, c, dr, dc in outlets:
        full[r + 1 + dr, c + 1 + dc] = z[r, c] - 0.02
    active = np.ones((3, 5), bool)
    active[0, 0] = False  # the highest corner, nobody descends into it
    topo = build_pond_topology(full, active, np.full((3, 5), 2.0), DX, [OutletFace(*o) for o in outlets])
    pond = build_pond_hydraulics(topo, params_for(topo, ksat=1e-6), backend="numpy", control=Method5HydraulicControl())
    depth = np.where(active, 0.01, 0.0)
    st = pond.initial_state(depth, np.zeros((3, 5)))
    step = pond.solver.step(uniform_rain_rate(pond, 1e-5), st, 0.05)
    h = step.state.depth_m
    assert h[0, 0] == 0.0 and step.state.soil_water_m[0, 0] == 0.0
    assert step.state.qx_m2_s[0, 0] == 0.0 and step.state.qx_m2_s[0, 1] == 0.0 and step.state.qy_m2_s[0, 0] == 0.0
    assert step.velocity_m_s[0, 0] == 0.0
    # water closes over ACTIVE cells only (rain on active cells)
    area = DX * DX
    v0 = (st.depth_m.sum() + st.soil_water_m.sum()) * area
    v1 = (h.sum() + step.state.soil_water_m.sum()) * area
    assert v1 - v0 == pytest.approx(1e-5 * 0.05 * area * active.sum() - step.export_m3, abs=1e-12)


# ---- public rebind -----------------------------------------------------------------------------------------------------------
def test_public_rebind_rebases_method5_and_validation_never_repairs():
    ta, tb = plane_topology(drop=0.02), plane_topology(drop=0.05)
    assert ta.identity_sha256 == tb.identity_sha256
    pa = build_pond_hydraulics(ta, params_for(ta), backend="numpy", control=Method5HydraulicControl())
    st = pa.solver.step(uniform_rain_rate(pa, 0.0), pa.initial_state(np.full(ta.shape, 0.01), np.zeros(ta.shape)), 0.05).state
    new, out = rebind_pond(pa, tb, st)
    assert new.graph_kind == "method5"
    new.solver.validate_state(out)
    assert out is not st and np.array_equal(out.depth_m, st.depth_m) and np.array_equal(out.soil_water_m, st.soil_water_m)
    assert out.t_s == st.t_s and out.next_dt_cap_s == st.next_dt_cap_s
    assert not np.array_equal(out.qx_m2_s, st.qx_m2_s)  # q was re-derived, k changed
    with pytest.raises(ExperimentalHydrologyError):      # the stale state itself is never accepted as valid
        new.solver.validate_state(st)


# ---- an actual direction-changing refresh, restart, and graph failure -------------------------------------------------------
def terrain():
    """3 x 4 surface falling east, with cell (1,1) having a near-tie between east (drop 0.020) and south (drop 0.0185)."""
    z = np.zeros((3, 4))
    for c in range(4):
        z[1, c] = z[2, c] = 0.26 - 0.02 * c
        z[0, c] = 0.2415 - 0.02 * c
    return z


def quiet_spec():
    from maple.core.parameters.topographic_commit import TopographicCommitSpec

    return TopographicCommitSpec(commit_interval_s=1.0e9, active_layer_turnover_fraction_trigger=0.9, pending_elevation_trigger_m=THRESHOLD)


def m5_event(bed, ctx, topo, rain=0.0):
    ctl = PondEventControl(backend="numpy", hydraulic=Method5HydraulicControl(),
                           time=ExperimentalControl(max_dt_s=0.1, min_dt_s=1.0 / 1024.0, max_retries=12, max_steps=50_000))
    return make_event(bed, ctx, topo, control=ctl, schedule=constant_rainfall(0.0, 5.0, rain))


def fresh():
    bed, ctx = make_bed(terrain(), depth=0.003, spec=quiet_spec())
    topo = make_topology(bed, east_outlets(3, 4), drop=0.02)
    return m5_event(bed, ctx, topo, rain=30.0), bed, ctx, topo


def test_direction_change_refresh_rebases_preserves_water_time_and_restarts_exactly(tmp_path):
    event, bed, ctx, topo0 = fresh()
    _, asp0 = steepest_d4_descent(topo0.source_z_full, topo0.active, DX, topo0.outlets)
    assert asp0[1, 1] == 2
    state = event.evolve(initial(event, bed), 0.3).state
    moved = replace(state, bed=move_mass(move_mass(state.bed, ctx, (2, 2), (1, 2), 0.0020), ctx, (0, 0), (0, 0), 0.0))
    out = event.step(moved, 0.0, 0.1)
    assert out.record.refreshed and out.state.topology.generation == 1
    _, asp1 = steepest_d4_descent(out.state.topology.source_z_full, out.state.topology.active, DX, out.state.topology.outlets)
    assert asp1[1, 1] == 3, "the refresh must demonstrably change the D4 direction of a cell"
    assert (asp0 != asp1).any()
    rt = event._check_state(out.state)
    rt.pond.solver.validate_state(out.state.hydraulic)
    # rebase keeps depth / soil / time: the same step WITHOUT the rebase differs only in q
    pre = replace(out.state.hydraulic, qx_m2_s=np.zeros_like(out.state.hydraulic.qx_m2_s), qy_m2_s=np.zeros_like(out.state.hydraulic.qy_m2_s))
    re = rt.pond.solver.rebase_state(pre)
    assert np.array_equal(re.qx_m2_s, out.state.hydraulic.qx_m2_s) and np.array_equal(re.qy_m2_s, out.state.hydraulic.qy_m2_s)
    assert np.array_equal(re.depth_m, out.state.hydraulic.depth_m) and re.t_s == out.state.hydraulic.t_s
    assert event.audit(out.state)["water"]["closes"] is True
    # restart AFTER the direction change: bitwise continuation
    s = event.evolve(out.state, out.state.t_s + 0.2).state
    path = save_pond_checkpoint(tmp_path / "ck", s, event, IDENTITY)
    e2, _, _, _ = fresh()
    loaded = load_pond_checkpoint(path, e2, IDENTITY)
    assert_tree_equal(s, loaded)
    a = event.evolve(s, s.t_s + 0.3).state
    b = e2.evolve(loaded, loaded.t_s + 0.3).state
    assert_tree_equal(a, b)
    assert a.topology.generation == 1


def pit_terrain():
    """Like `terrain()` but with only 1.5 mm of fall at (1,2): lowering it by ~1.9 mm creates a pit."""
    z = terrain()
    z[1, 3] = 0.2185
    z[2, 3] = 0.2185
    z[0, 2], z[0, 3] = 0.2184, 0.2183
    return z


def test_graph_failure_at_refresh_publishes_nothing():
    from maple_syrup.pond_network import PondNetworkError

    bed, ctx = make_bed(pit_terrain(), depth=0.003, spec=quiet_spec())
    topo = make_topology(bed, east_outlets(3, 4), drop=0.02)
    event = m5_event(bed, ctx, topo)
    state = event.evolve(initial(event, bed), 0.2).state
    bad = replace(state, bed=move_mass(state.bed, ctx, (1, 2), (2, 2), 0.0019))  # (1,2) now has no strictly lower neighbour
    before = fingerprint(bad)
    with pytest.raises((Method5Error, PondNetworkError)):  # whichever layer refuses the unsupported refreshed terrain; never a silent fill
        event.step(bad, 0.0, 0.1)
    assert fingerprint(bad) == before  # the input owner state is unchanged: nothing mutated, nothing published
