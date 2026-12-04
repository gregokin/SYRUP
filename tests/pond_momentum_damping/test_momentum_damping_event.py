"""Pond-event level checks of the q-centred momentum control: separable event identity, same-source restart continuation, refusal of a
different theta BEFORE mutation, default-identity unchanged, real settlement/recession accounting on the native communicating lake."""
from __future__ import annotations

import damp_builders as db
import numpy as np
import pytest
from case import AVAIL, IDENT, snapshot

from maple_syrup import floating_checkpoint as fc
from maple_syrup import floating_resume as fr
from maple_syrup.pond_event import PondEvent, PondEventControl

REFUSE = (fc.PondCheckpointError, fr.FloatingResumeError)


def settled(ev, st):
    q = ev.evolve(st, 60.0, stop_when_quiet=True)
    assert q.quiet_ready
    h = ev.settle_retaining_water(q.state)
    assert h.status == "requires_recession"
    return h.state


def same(a, b):
    assert set(a) == set(b)
    for k in a:
        assert a[k].tobytes() == b[k].tobytes(), k


def test_default_event_identity_is_untouched_and_theta_changes_it():
    ev0, *_ = db.lake(theta=None)
    ev1, *_ = db.lake(theta=1.0)  # damped_control(1.0) is the plain control: identical event identity
    assert ev0.config_sha256 == ev1.config_sha256
    ids = {db.lake(theta=t)[0].config_sha256 for t in (None, 0.9, 0.8, 0.7)}
    assert len(ids) == 4
    assert "momentum_weight" not in repr(PondEventControl())  # historical repr (and so config hash input) unchanged


def test_same_source_same_theta_restart_continues_bit_exactly_and_other_theta_is_refused(tmp_path):
    ev, st, vert = db.lake(theta=0.9)
    st = settled(ev, st)
    ck = tmp_path / "ck"
    fc.save_floating_pond_checkpoint(ck, st, ev, IDENT, available_bytes_fn=AVAIL)
    ref = st
    for _ in range(5):
        ref = ev.step(ref, 0.0, 0.2).state  # genuine rain-0 recession steps with the damped solver
    ev2, _s0, vert2 = db.lake(theta=0.9)
    got = fc.load_floating_pond_checkpoint(ck, ev2, IDENT, available_bytes_fn=AVAIL)
    same(snapshot(ev2, got, vert2), snapshot(ev, st, vert))
    cont = got
    for _ in range(5):
        cont = ev2.step(cont, 0.0, 0.2).state
    same(snapshot(ev2, cont, vert2), snapshot(ev, ref, vert))
    for other in (0.8, None, 1.0):
        evo, _s, _v = db.lake(theta=other)
        with pytest.raises(REFUSE):
            fc.load_floating_pond_checkpoint(ck, evo, IDENT, available_bytes_fn=AVAIL)


def test_undamped_checkpoint_is_refused_by_a_damped_event(tmp_path):
    ev, st, _vert = db.lake(theta=None)
    st = settled(ev, st)
    ck = tmp_path / "ck"
    fc.save_floating_pond_checkpoint(ck, st, ev, IDENT, available_bytes_fn=AVAIL)
    evd, _s, _v = db.lake(theta=0.9)
    with pytest.raises(REFUSE):
        fc.load_floating_pond_checkpoint(ck, evd, IDENT, available_bytes_fn=AVAIL)
    ev3, _s, vert3 = db.lake(theta=None)
    fc.load_floating_pond_checkpoint(ck, ev3, IDENT, available_bytes_fn=AVAIL)  # the same-source undamped restart still works


@pytest.mark.parametrize("theta", [None, 0.9, 0.7])
def test_native_lake_first_quiet_terminal_deposition_and_audits(theta):
    ev, st, _vert = db.lake(theta=theta)
    q = ev.evolve(st, 60.0, stop_when_quiet=True)
    assert q.quiet_ready and q.state.t_s == pytest.approx(3.0)
    h = ev.settle_retaining_water(q.state)
    assert float(np.asarray(h.terminal_deposition_kg).sum()) == pytest.approx(0.1, rel=1e-12)  # real native terminal deposition
    audit = ev.audit(h.state)
    assert audit["water"]["closes"] and audit["sediment"]["closes"]
    assert not np.any(np.asarray(h.state.bed.water.mobile_mass_by_cell_class_kg))


def test_unsaturated_first_quiet_refusal_baseline_and_damped_behaviour():
    """Undamped: the documented negative control (not quiet at 60 s, settlement refused with state unchanged). Damped theta 0.9: MEASURED
    to reach a genuine continuous quiet hold (a numerical-damping effect on the first-quiet metric, not a changed gate); whatever the
    outcome, a quiet claim must be followed by a genuine, audited settlement, and a non-quiet one by a typed refusal."""
    from maple_syrup.pond_event import PondEventIncomplete

    ev, st, _vert = db.lake(theta=None, saturation=0.999999)
    q = ev.evolve(st, 60.0, stop_when_quiet=True)
    assert not q.quiet_ready
    with pytest.raises(PondEventIncomplete):
        ev.settle_retaining_water(q.state)
    evd, std, _v = db.lake(theta=0.9, saturation=0.999999)
    qd = evd.evolve(std, 60.0, stop_when_quiet=True)
    if qd.quiet_ready:
        h = evd.settle_retaining_water(qd.state)
        audit = evd.audit(h.state)
        assert audit["water"]["closes"] and audit["sediment"]["closes"]
    else:
        with pytest.raises(PondEventIncomplete):
            evd.settle_retaining_water(qd.state)


@pytest.fixture(params=["numpy", "numba"])
def backend(request):
    if request.param == "numba":
        pytest.importorskip("numba")
    return request.param


def test_theta09_hold60_actual_completed_retained_handoff_and_near_completion_restart(tmp_path, backend):
    """Real native MAPLE communicating lake, DEFAULT 60 s hold, strict gates unchanged: first quiet, real terminal deposition, genuine recession to a
    continuous 60 s quiet hold (stop_when_quiet, NOT a time bound), actual COMPLETE retained handoff with full water/sediment audits; a same-source
    checkpoint taken just before completion (state after the first quiet-capable step window) continues bit-exactly to the same completion."""
    from maple_syrup.pond_event import PondCompletionPolicy

    ev, st, vert = db.lake(theta=0.9, hold_s=60.0, backend=backend)
    assert ev.policy.hold_s == 60.0 and ev.policy.max_unit_discharge_m2_s == PondCompletionPolicy().max_unit_discharge_m2_s  # unchanged gates
    first = ev.evolve(st, 600.0, stop_when_quiet=True)
    assert first.quiet_ready and first.stop_reason == "quiet" and first.state.t_s < 600.0
    bed0 = np.array(st.topology.source_bed_m)
    settled_h = ev.settle_retaining_water(first.state)
    assert settled_h.status == "requires_recession"
    assert float(np.asarray(settled_h.terminal_deposition_kg).sum()) == pytest.approx(0.1, rel=1e-12)
    s0 = settled_h.state
    # near-completion checkpoint: evolve to the quiet-capable instant minus a few steps' worth of time, save, then finish from both copies
    rec = ev.evolve(s0, s0.t_s + 4800.0, stop_when_quiet=True)
    assert rec.quiet_ready and rec.stop_reason == "quiet" and rec.state.t_s - s0.t_s < 4800.0  # genuine quiet, not the bound
    t_done = rec.state.t_s
    pre = ev.evolve(s0, t_done - 2.0)  # ~2 s before the completing instant (cheap: one extra re-run of the recession)
    ck = tmp_path / "ck"
    fc.save_floating_pond_checkpoint(ck, pre.state, ev, IDENT, available_bytes_fn=AVAIL)
    ref = ev.evolve(pre.state, pre.state.t_s + 4800.0, stop_when_quiet=True)  # the SAME interrupted path the restart takes (an interrupted evolve snaps steps, so it is not byte-equal to the uninterrupted one)
    assert ref.quiet_ready and ref.stop_reason == "quiet"
    done = ev.settle_retaining_water(ref.state)
    assert done.complete
    q = ref.state.quiet
    assert q.ready and ref.state.t_s - q.since_s >= 60.0  # continuous quiet hold actually held
    ok, metrics = ev.quiet_metrics(done.state)
    assert ok, metrics
    audit = ev.audit(done.state)
    assert audit["water"]["closes"] and audit["sediment"]["closes"]
    assert not np.any(np.asarray(done.state.bed.water.mobile_mass_by_cell_class_kg))
    assert done.state.sediment.n_terminal_native_calls == 1
    # actual MAPLE bed vs held hydraulic surface are separate: deposit lowers/raises the native surface; held geometry changes only past the net trigger
    from maple_syrup import sediment_bed as sb
    native_change = float(np.abs(np.asarray(sb.current_routing_surface_m(done.state.bed, ev.context)) - np.asarray(sb.current_routing_surface_m(st.bed, ev.context))).max())
    assert native_change > 0.0  # the 0.1 kg terminal deposit is a real native bed change
    assert float(np.abs(np.asarray(done.state.topology.source_bed_m) - bed0).max()) <= 0.00075  # held geometry below the rerouting trigger
    # same-source restart near completion reproduces the completion exactly
    ev2, _s0, vert2 = db.lake(theta=0.9, hold_s=60.0, backend=backend)
    got = fc.load_floating_pond_checkpoint(ck, ev2, IDENT, available_bytes_fn=AVAIL)
    same(snapshot(ev2, got, vert2), snapshot(ev, pre.state, vert))
    rec2 = ev2.evolve(got, got.t_s + 4800.0, stop_when_quiet=True)
    assert rec2.quiet_ready and rec2.state.t_s == ref.state.t_s
    done2 = ev2.settle_retaining_water(rec2.state)
    assert done2.complete
    same(snapshot(ev2, done2.state, vert2), snapshot(ev, done.state, vert))
