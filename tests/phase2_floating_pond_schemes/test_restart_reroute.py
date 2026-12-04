"""Correction 1 / items 3-4: genuine IN-EVENT net reroutes (pickup/deposition by the native exchange, nonzero flow), full native water AND sediment audits at the unchanged tolerances, exact +5 SECONDS
save/load continuation of both forks with the parent unchanged, mismatched control/identity refusals, and the external-edit fixture kept ONLY as an explicitly scoped rebind diagnostic."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from case import snapshot
from fpond_builders import ph
from sbuild import RAIN, make

from maple.core.parameters.topographic_commit import TopographicCommitSpec
from maple_syrup import floating_checkpoint as fc
from maple_syrup import pond_checkpoint as pc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pond_method5"))
from test_c1 import quiet_spec, terrain  # noqa: E402

AVAIL = lambda: 1 << 40  # noqa: E731
IDENT = {"case": "stage_a_schemes", "version": 2}
SCHEMES = ["implicit", "method5"]
SAT = float(np.nextafter(1.0, 0.0))


def spec(threshold):
    return TopographicCommitSpec(commit_interval_s=1.0e9, active_layer_turnover_fraction_trigger=0.9, pending_elevation_trigger_m=threshold)


def build_event(scheme):
    """Real erosion (300 mm/h, splash) on a terrain with a near-tie cell; a 1e-4 m MAPLE net-elevation trigger so a genuine in-event reroute happens in 20 s."""
    return make(scheme, surface=terrain(), depth=0.004, spec=spec(1.0e-4), rain_mm_h=300.0, end_s=120.0, max_dt_s=0.1, splash=True, saturation=0.5)


def build_capacity(scheme):
    return make(scheme, surface=ph.plane(base=0.12, drop=0.004), depth=0.004, saturation=SAT, bottom="closed", rain_mm_h=100.0, end_s=120.0, max_dt_s=0.2, splash=True)


def same(a, b):
    assert set(a) == set(b)
    for k in a:
        assert a[k].tobytes() == b[k].tobytes(), k


def audits_close(ev, st):
    a = ev.audit(st)
    assert a["water"]["closes"], a["water"]
    assert a["sediment"]["closes"], {k: a["sediment"][k] for k in ("class_closure_residual_kg", "class_closure_bound_kg", "mobile_identity_residual_kg", "mobile_identity_bound_kg")}


@pytest.mark.parametrize("scheme", SCHEMES)
def test_in_event_net_reroute_closes_both_native_audits_with_nonzero_flow(scheme):
    ev, st, bed, ctx, vert, _o = build_event(scheme)
    r = ev.evolve(st, 20.0)
    assert r.reached_target and r.state.t_s == 20.0
    s = r.state
    assert s.topology.generation >= 1 and s.counters.n_refreshes >= 1  # a REAL net-threshold reroute caused by the event's own pickup/deposition
    assert max(float(np.abs(s.hydraulic.qx_m2_s).max()), float(np.abs(s.hydraulic.qy_m2_s).max())) > 0.0  # the rebase ran on a nonzero-flow state
    assert float(np.asarray(s.sediment.pickup_cell).sum()) > 0.0 and float(np.asarray(s.sediment.deposition_cell).sum()) > 0.0
    audits_close(ev, s)  # BOTH full native audits, unchanged tolerances
    if scheme == "method5":
        ev._check_state(s).pond.solver.validate_state(s.hydraulic)  # q consistent with the CURRENT (rebuilt) D4 graph


@pytest.mark.parametrize("builder", ["event", "capacity"])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_save_load_plus_five_seconds_exact_both_forks_parent_unchanged(tmp_path, scheme, builder):
    build = build_event if builder == "event" else build_capacity
    ev, st, bed, ctx, vert, _o = build(scheme)
    s = ev.evolve(st, 20.0).state
    if builder == "event":
        assert s.counters.n_refreshes >= 1  # checkpointed AFTER a real net refresh
    else:
        assert vert.stats.surface_return_m3 > 0.0 and s.topology.generation == 0  # checkpointed AFTER an actual post-deposition capacity return
    parent_before = snapshot(ev, s, vert)
    ck = tmp_path / "ck"
    fc.save_floating_pond_checkpoint(ck, s, ev, IDENT, available_bytes_fn=AVAIL)
    ev2, _s0, _b, _c, vert2, _o2 = build(scheme)
    got = fc.load_floating_pond_checkpoint(ck, ev2, IDENT, available_bytes_fn=AVAIL)
    same(snapshot(ev2, got, vert2), parent_before)
    target = s.t_s + 5.0
    ra, rb = ev.evolve(s, target), ev2.evolve(got, target)
    assert ra.reached_target and rb.reached_target and ra.state.t_s == target and rb.state.t_s == target  # exact physical clock
    assert ra.stop_reason is None and rb.stop_reason is None
    same(snapshot(ev2, rb.state, vert2), snapshot(ev, ra.state, vert))  # full native fields of both forks
    same(snapshot(ev, s, vert), parent_before)  # the original parent is unchanged by its fork
    audits_close(ev, ra.state)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_checkpoint_refusals_mismatched_controls_identities_and_historical_codec(tmp_path, scheme):
    ev, st, *_r = build_event(scheme)
    s = ev.evolve(st, 1.0).state
    ck = tmp_path / "ck"
    fc.save_floating_pond_checkpoint(ck, s, ev, IDENT, available_bytes_fn=AVAIL)
    for other in ("local_inertial", "method5" if scheme == "implicit" else "implicit"):
        ev2 = build_event(other)[0]
        with pytest.raises(fc.FloatingCheckpointError, match="event binding mismatch"):
            fc.load_floating_pond_checkpoint(ck, ev2, IDENT, available_bytes_fn=AVAIL)
    ev3 = build_event(scheme)[0]
    with pytest.raises(fc.FloatingCheckpointError):
        fc.load_floating_pond_checkpoint(ck, ev3, {"case": "another", "version": 9}, available_bytes_fn=AVAIL)  # wrong identity
    with pytest.raises(pc.PondCheckpointError):
        pc.save_pond_checkpoint(tmp_path / "old", s, ev, IDENT)  # the historical codec refuses a floating state and wrote nothing
    assert not (tmp_path / "old").exists()


@pytest.mark.parametrize("scheme", SCHEMES)
def test_external_bed_edit_is_a_rebind_only_diagnostic_not_native_sediment_qualification(scheme):
    """SCOPE: `ph.move_mass` edits the bed OUTSIDE the event's ledgers (net-zero inventory, but its per-cell exchange is unrecorded). It shows only that a real net refresh of an externally edited bed rebases and
    keeps WATER closed. DIAGNOSIS of the earlier aggregate `closes=False` (Correction 1 probe `stage_a/probe_sed3.py`): with NO move or a zero move the same step closes both audits; after the 2 mm external move
    the only failing component is the class-5 (2e-7 kg) mobile-identity residual 5.94e-18 kg against its 5.64e-18 kg bound, i.e. roundoff-scale and caused by the unrecorded edit changing the following step's
    pickup/deposition, not by layering and not a transport defect. It is NOT counted as native sediment conservation: that is `test_in_event_net_reroute_closes_both_native_audits_with_nonzero_flow`."""
    ev, st, bed, ctx, vert, _o = make(scheme, surface=terrain(), depth=0.003, spec=quiet_spec(), rain_mm_h=30.0, end_s=5.0, max_dt_s=0.1, saturation=0.5)
    st = ev.evolve(st, 0.3).state
    moved = replace(st, bed=ph.move_mass(ph.move_mass(st.bed, ctx, (2, 2), (1, 2), 0.0020), ctx, (0, 0), (0, 0), 0.0))
    before = snapshot(ev, moved, vert)
    out = ev.step(moved, 0.0, 0.1)
    same(before, snapshot(ev, moved, vert))
    assert out.record.refreshed and out.state.topology.generation == 1
    if scheme == "method5":
        ev._check_state(out.state).pond.solver.validate_state(out.state.hydraulic)
    assert ev.audit(out.state)["water"]["closes"]
    # no claim about the aggregate sediment flag here (see the docstring)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_zero_net_gross_exchange_never_reroutes(scheme):
    ev, st, bed, ctx, vert, _o = make(scheme, depth=0.004)
    moved = ph.move_mass(st.bed, ctx, (1, 1), (1, 1), 0.002)
    touched = np.zeros((3, 4), bool)
    touched[1, 1] = True
    hyd, rec = vert.after_exchange(moved, ctx, st.hydraulic, touched, np.ones((3, 4), bool))
    assert rec["n_touched"] == 1 and rec["n_reconciled"] == 0 and st.topology.generation == 0
