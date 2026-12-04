"""Event-level tests of the literal method-5 hydraulics inside `PondEvent` (actual MAPLE bed, native transport/commit/audit,
net-elevation refresh with q rebase, checkpoint, refusals). Reuses the pond_event / pond_checkpoint fixtures unchanged."""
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

from pond_checkpoint.pond_fixture import IDENTITY, assert_tree_equal  # noqa: E402
from pond_helpers import east_outlets, host, initial, make_bed, make_event, make_topology, move_mass, plane  # noqa: E402

from maple_syrup.experimental_hydrology import HydraulicControl  # noqa: E402
from maple_syrup.experimental_storm import ExperimentalControl  # noqa: E402
from maple_syrup.pond_bed import native_commit  # noqa: E402
from maple_syrup.pond_checkpoint import PondCheckpointError, load_pond_checkpoint, save_pond_checkpoint  # noqa: E402
from maple_syrup.pond_event import PondEventControl, PondEventError  # noqa: E402
from maple_syrup.pond_method5 import Method5HydraulicControl  # noqa: E402
from maple_syrup.rainfall import constant_rainfall  # noqa: E402

THRESHOLD = 0.00075


def quiet_spec(threshold=THRESHOLD):
    from maple.core.parameters.topographic_commit import TopographicCommitSpec

    return TopographicCommitSpec(commit_interval_s=1.0e9, active_layer_turnover_fraction_trigger=0.9,
                                 pending_elevation_trigger_m=threshold)


def m5_control(backend="numpy", hydraulic=None, max_dt_s=0.1):
    return PondEventControl(backend=backend, hydraulic=hydraulic or Method5HydraulicControl(),
                            time=ExperimentalControl(max_dt_s=max_dt_s, min_dt_s=1.0 / 1024.0, max_retries=12, max_steps=50_000))


def case(backend="numpy", *, depth=0.003, rain_mm_h=0.0, spec=None, hydraulic=None, ksat=0.0):
    bed, ctx = make_bed(plane(), depth=depth, spec=spec)
    topo = make_topology(bed, east_outlets(3, 4), drop=0.02)
    event = make_event(bed, ctx, topo, control=m5_control(backend, hydraulic), ksat=ksat,
                       schedule=constant_rainfall(0.0, 5.0, rain_mm_h))
    return event, initial(event, bed), ctx


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_wet_event_runs_and_water_and_sediment_close(backend):
    if backend == "numba":
        pytest.importorskip("numba")
    event, state, _ = case(backend, depth=0.003, rain_mm_h=60.0)
    out = event.evolve(state, 1.0)
    s = out.state
    assert s.counters.n_accepted_steps > 5 and s.t_s > 0
    assert float(np.abs(host(s.hydraulic.qx_m2_s)).max() + np.abs(host(s.hydraulic.qy_m2_s)).max()) > 0.0
    audit = event.audit(s)
    assert audit["water"]["closes"], audit["water"]
    assert audit["water"]["export_m3"] > 0.0
    sed = audit["sediment"]
    assert sed["closes"] is True
    resid, bound = np.asarray(sed["class_closure_residual_kg"]), sed["class_closure_bound_kg"]
    assert resid.shape == (6,) and np.all(np.abs(resid) <= bound)  # every grain class, MAPLE's own bound
    assert np.all(np.abs(np.asarray(sed["mobile_identity_residual_kg"])) <= np.asarray(sed["mobile_identity_bound_kg"]))
    event._check_state(s)  # the validated state belongs to the rebuilt solver


def test_numpy_numba_event_agree():
    pytest.importorskip("numba")
    ea, sa, _ = case("numpy", rain_mm_h=60.0)
    eb, sb, _ = case("numba", rain_mm_h=60.0)
    ra, rb = ea.evolve(sa, 0.5).state, eb.evolve(sb, 0.5).state
    np.testing.assert_allclose(host(ra.hydraulic.depth_m), host(rb.hydraulic.depth_m), rtol=0, atol=1e-11)
    np.testing.assert_allclose(host(ra.hydraulic.qx_m2_s), host(rb.hydraulic.qx_m2_s), rtol=1e-9, atol=1e-13)


def test_actual_net_refresh_rebases_q_and_conserves_water():
    event, state, ctx = case(spec=quiet_spec(), depth=0.003)
    first = event.evolve(state, 0.3).state
    assert first.topology.generation == 0
    moved = replace(first, bed=move_mass(first.bed, ctx, (1, 1), (1, 2), 0.0013))
    out = event.step(moved, 0.0, 0.1)
    assert out.record.refreshed and out.state.topology.generation == 1
    rt = event._check_state(out.state)
    rt.pond.solver.validate_state(out.state.hydraulic)  # consistent with the NEW graph, no stale-flux acceptance
    # the rebase happened on the NEW graph: q = k_new h^1.5 on the carried depth
    ref = rt.pond.solver.initial_state(np.array(host(out.state.hydraulic.depth_m)), np.array(host(out.state.hydraulic.soil_water_m)))
    np.testing.assert_array_equal(host(out.state.hydraulic.qx_m2_s), ref.qx_m2_s)
    np.testing.assert_array_equal(host(out.state.hydraulic.qy_m2_s), ref.qy_m2_s)
    assert event.audit(out.state)["water"]["closes"]
    # a step without refresh in the same run leaves generation untouched
    plain = event.evolve(out.state, out.state.t_s + 0.3).state
    assert plain.topology.generation == 1


def test_forced_commit_alone_never_rebases_or_reroutes():
    event, state, ctx = case(spec=quiet_spec(), depth=0.003)
    s0 = event.evolve(state, 0.3).state
    bed = move_mass(s0.bed, ctx, (1, 1), (1, 2), 0.0003)
    s1 = replace(s0, bed=native_commit(bed, ctx, 0.05, force=True).state)
    out = event.step(s1, 0.0, 0.1)
    assert not out.record.refreshed and out.state.topology is s1.topology


def test_checkpoint_roundtrip_after_refresh_and_options_mismatch(tmp_path):
    event, state, ctx = case(spec=quiet_spec(), depth=0.003, rain_mm_h=30.0)
    s = event.evolve(state, 0.3).state
    s = replace(s, bed=move_mass(s.bed, ctx, (1, 1), (1, 2), 0.0013))
    s = event.step(s, 0.0, 0.1).state
    assert s.topology.generation == 1
    path = save_pond_checkpoint(tmp_path / "ck", s, event, IDENTITY)

    def fresh(**kw):
        e, _, _ = case(spec=quiet_spec(), depth=0.003, rain_mm_h=30.0, **kw)
        return e

    loaded = load_pond_checkpoint(path, fresh(), IDENTITY)
    assert_tree_equal(s, loaded)
    a = event.evolve(s, s.t_s + 0.3).state
    b = fresh().evolve(loaded, loaded.t_s + 0.3).state
    assert_tree_equal(a, b)
    # options mismatch: different method-5 numerical options, and a local-inertial control, are refused
    with pytest.raises(PondCheckpointError):
        load_pond_checkpoint(path, fresh(hydraulic=Method5HydraulicControl(courant_max=0.5)), IDENTITY)
    with pytest.raises(PondCheckpointError):
        load_pond_checkpoint(path, fresh(hydraulic=HydraulicControl(friction_treatment="implicit_quadratic")), IDENTITY)


def test_default_and_method5_option_digests_differ_and_old_control_unchanged():
    from maple_syrup.pond_checkpoint import _digest_of  # the codec's own digest (class name + fields)

    old = PondEventControl()
    assert isinstance(old.hydraulic, HydraulicControl)
    assert _digest_of(old, schema="x") != _digest_of(m5_control(), schema="x")
    assert _digest_of(m5_control(), schema="x") != _digest_of(m5_control(hydraulic=Method5HydraulicControl(courant_max=0.9)), schema="x")


def test_unsupported_paths_refused_before_any_owner_mutation():
    for bad in (PondEventControl(backend="cuda", hydraulic=Method5HydraulicControl(), bed_storage="windowed"),
                PondEventControl(hydraulic=Method5HydraulicControl(), bed_storage="windowed")):
        with pytest.raises(PondEventError):
            bad.validated()
    PondEventControl(backend="cuda", hydraulic=Method5HydraulicControl()).validated()  # Stage B lifts the old CUDA refusal of the control (the CUDA solver exists; windowed stays refused)
    bed, ctx = make_bed(plane(), depth=0.0)
    topo = make_topology(bed, east_outlets(3, 4), drop=0.02)
    with pytest.raises(PondEventError):  # floating vertical + method5
        from maple_syrup.pond_event import PondEvent

        class _F:
            pass

        make_event(bed, ctx, topo, control=m5_control(), floating_vertical=_F())
    # a flat terrain is refused at construction (no fake filling)
    flat_bed, flat_ctx = make_bed(np.full((3, 4), 0.2), depth=0.0)
    flat = make_topology(flat_bed, east_outlets(3, 4), drop=0.02)
    with pytest.raises(Exception) as err:
        make_event(flat_bed, flat_ctx, flat, control=m5_control()).initial_state(flat_bed, np.zeros((3, 4)))
    assert "method" in str(err.value).lower() or "sink" in str(err.value).lower() or "flat" in str(err.value).lower()
