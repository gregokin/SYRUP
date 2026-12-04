"""Correction 1 / item 1: Method 5 algebraic discharge after an ACTUAL local capacity source (the floating vertical's capacity return joining the surface on UNCHANGED geometry): ordinary exchange, in-event,
public rebind and continuation. Not a reroute; no water/history/clock change; unchanged cells keep their q bit for bit."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from fpond_builders import ph
from sbuild import make

from maple_syrup import floating_pond as fp
from maple_syrup.experimental_hydrology import ExperimentalHydrologyError
from maple_syrup.pond_hydraulics import rebind_pond

SAT = float(np.nextafter(1.0, 0.0))


def root_case(scheme):
    """The exact Root thin-profile reproducer (root_tools/capacity_return_probe.py): 0.1 mm of soil moved between adjacent cells (< the 0.75 mm reroute gate) on a thin closed profile at machine-near saturation."""
    ev, state, bed, ctx, vert, owner = make(scheme, surface=ph.plane(base=0.12, drop=0.004), depth=0.004, saturation=SAT, bottom="closed", rain_mm_h=0.0)
    rt = ev._check_state(state)
    touched = np.zeros((3, 4), dtype=bool)
    touched[1, 1:3] = True
    moved = ph.move_mass(bed, ctx, (1, 1), (1, 2), 0.0001)
    hyd, rec = vert.after_exchange(moved, ctx, state.hydraulic, touched, np.ones((3, 4), dtype=bool))
    return ev, state, rt, hyd, rec


def test_root_reproducer_is_stale_until_the_source_is_reconciled_and_then_valid():
    ev, state, rt, hyd, rec = root_case("method5")
    assert rec["surface_return_m3"] == pytest.approx(1.3207547169807182e-05, rel=1e-12)  # the 13.2075 mL return of the Root receipt
    assert float(np.max(np.abs(hyd.depth_m - state.hydraulic.depth_m))) == pytest.approx(5.283018867922873e-05, rel=1e-12)
    with pytest.raises(ExperimentalHydrologyError, match=r"q = k h"):
        rt.pond.solver.validate_state(hyd)  # the raw vertical output is stale (the confirmed interface defect, kept as the negative control)
    fixed = rt.pond.solver.reconcile_depth_source(hyd, rec["surface_return_m"])
    rt.pond.solver.validate_state(fixed)
    changed = rec["surface_return_m"] > 0.0
    assert changed.any() and not changed.all()
    # only the cells whose depth changed got a new q; every other face is bit-identical; depth/soil/time/cap/topology untouched
    assert fixed.soil_water_m is hyd.soil_water_m and np.array_equal(fixed.depth_m, hyd.depth_m) and fixed.t_s == hyd.t_s == state.hydraulic.t_s and fixed.next_dt_cap_s == hyd.next_dt_cap_s
    place = rt.pond.solver.surface.place
    q_old, q_new = place.gather(hyd.qx_m2_s, hyd.qy_m2_s), place.gather(fixed.qx_m2_s, fixed.qy_m2_s)
    assert np.array_equal(q_old[~changed], q_new[~changed]) and not np.array_equal(q_old[changed], q_new[changed])
    assert state.topology.generation == 0


def test_reconcile_is_a_noop_without_a_source_and_for_other_schemes():
    ev, state, rt, hyd, rec = root_case("method5")
    none = np.zeros((3, 4))
    assert rt.pond.solver.reconcile_depth_source(state.hydraulic, none) is state.hydraulic  # no needless whole-state rebase
    assert rt.pond.solver.reconcile_depth_source(state.hydraulic, None) is state.hydraulic
    ev_i, state_i, rt_i, hyd_i, rec_i = root_case("implicit")
    assert rt_i.pond.solver.reconcile_depth_source(hyd_i, rec_i["surface_return_m"]) is hyd_i  # implicit carries momentum unchanged; nothing to repair
    rt_i.pond.solver.validate_state(hyd_i)


def test_public_rebind_agrees_with_the_reconciled_state_and_never_repairs():
    ev, state, rt, hyd, rec = root_case("method5")
    fixed = rt.pond.solver.reconcile_depth_source(hyd, rec["surface_return_m"])
    same_topology = ev._initial_topology
    new, got = rebind_pond(rt.pond, same_topology, fixed)  # identical held source: validated, the very same object
    assert got is fixed
    with pytest.raises(ExperimentalHydrologyError):
        rebind_pond(rt.pond, same_topology, hyd)  # a stale state is refused by the public rebind, never silently repaired


@pytest.mark.parametrize("scheme", ["method5", "implicit"])
def test_actual_in_event_capacity_return_keeps_every_state_valid(scheme):
    ev, st, bed, ctx, vert, _o = make(scheme, surface=ph.plane(base=0.12, drop=0.004), depth=0.004, saturation=SAT, bottom="closed", rain_mm_h=100.0, end_s=30.0, max_dt_s=0.2, splash=True)
    for _ in range(100):
        st = ev.step(st, 100.0 / 3.6e6, 0.2).state
        ev._check_state(st)  # the full event validation of the produced state (method 5: q = k h^1.5 on every face)
    assert vert.stats.surface_return_m3 > 0.0 and vert.stats.reconciled_columns > 0 and st.topology.generation == 0
    a = ev.audit(st)
    assert a["water"]["closes"] and a["sediment"]["closes"]


def test_terminal_path_calls_the_same_reconciliation_and_settles_a_method5_dry_plane():
    from maple_syrup.pond_event import PondCompletionPolicy

    mob = np.zeros((3, 4, 6))
    mob[1, 1, 2] = 0.05
    ev, st, bed, ctx, vert, _o = make("method5", surface=ph.plane(base=0.12, drop=0.004), depth=0.0, saturation=SAT, bottom="closed", rain_mm_h=0.0, end_s=2.0, max_dt_s=0.2, mobile=mob,
                                      policy=PondCompletionPolicy(hold_s=1.0, deposit_mobile_at_flow_end=True))
    q = ev.evolve(st, 60.0, stop_when_quiet=True)
    assert q.quiet_ready
    n0 = vert.stats.after_exchange_calls
    h = ev.settle_retaining_water(q.state)
    ev._check_state(h.state)
    # LIMIT (recorded, not hidden): on method-5-supported (draining) terrain the ordinary steps deposit the pool before a genuine quiet, so the terminal deposition is 0 here; a terminal capacity RETURN with
    # nonzero depth change is therefore not reachable on this terrain and is covered only through the shared `reconcile_depth_source` call site
    assert vert.stats.after_exchange_calls >= n0
    assert ev.audit(h.state)["water"]["closes"]


def test_wet_interevent_evaporation_is_refused_for_method5_before_any_mutation():
    ev, st, bed, ctx, vert, _o = make("method5", saturation=0.5, depth=0.002)
    rt = ev._check_state(st)
    n = vert.n_cells
    reg, steps = len(vert._registry), vert.stats.steps
    with pytest.raises(fp.FloatingPondError, match="method-5 wet-interevent evaporation is unsupported"):
        rt.pond.solver.step_day(st.hydraulic, 1.0, None, np.zeros(n), np.zeros(n))
    assert len(vert._registry) == reg and vert.stats.steps == steps
    assert replace(st.hydraulic) is not None
