"""Stage A: the original communicating layered lake with the implicit option (native gates unchanged), method 5 refusing it, terminal settlement + checkpoint continuation, and the surface-only memory model."""
from __future__ import annotations

import gc
import tracemalloc

import numpy as np
import pytest
from case import snapshot
from fpond_builders import ph
from sbuild import make

from maple_syrup import floating_checkpoint as fc
from maple_syrup import floating_pond as fp
from maple_syrup.pond_event import PondCompletionPolicy

AVAIL = lambda: 1 << 40  # noqa: E731
IDENT = {"case": "stage_a_lake", "version": 1}
SAT_NEAR = float(np.nextafter(1.0, 0.0))


def lake(scheme, *, comm=True, sat=SAT_NEAR, hold=1.0):
    z = ph.basin() - 0.08
    if not comm:
        z[1, 1] = z[1, 3] = 0.14
    mob = np.zeros((3, 5, 6))
    mob[1, 2, 2] = 1.0e-1
    return make(scheme, surface=z, depth=np.maximum(0.135 - z, 0.0), mobile=mob, closed=True, bottom="closed", saturation=sat, rain_mm_h=0.0, end_s=2.0, max_dt_s=1.0,
                policy=PondCompletionPolicy(hold_s=hold, deposit_mobile_at_flow_end=True))


def same(a, b):
    assert set(a) == set(b)
    for k in a:
        assert a[k].tobytes() == b[k].tobytes(), k


def test_original_communicating_lake_implicit_quiet_settle_recession_complete_and_restart(tmp_path):
    ev, st, bed, ctx, vert, _o = lake("implicit")
    q = ev.evolve(st, 60.0, stop_when_quiet=True)
    assert q.quiet_ready
    h = ev.settle_retaining_water(q.state)  # actual terminal deposition through the native bed, then the genuine capacity reconcile
    assert h.status == "requires_recession" and h.reason == "floating_terminal_capacity_reconciled/v1" and float(np.asarray(h.state.sediment.deposited_terminal).sum()) > 0.0
    assert h.accounting["final_audit"]["water"]["closes"] and h.accounting["final_audit"]["sediment"]["closes"]
    ck = tmp_path / "ck"
    fc.save_floating_pond_checkpoint(ck, h.state, ev, IDENT, available_bytes_fn=AVAIL)  # strict restart AFTER the settlement
    ev2, _s, _b, _c, vert2, _o2 = lake("implicit")
    got = fc.load_floating_pond_checkpoint(ck, ev2, IDENT, available_bytes_fn=AVAIL)
    same(snapshot(ev2, got, vert2), snapshot(ev, h.state, vert))
    ra = ev.evolve(h.state, float(h.state.t_s) + 300.0, stop_when_quiet=True)  # the genuine recession: a bounded TEST window, quiet is asserted, never assumed
    rb = ev2.evolve(got, float(got.t_s) + 300.0, stop_when_quiet=True)
    assert ra.quiet_ready and rb.quiet_ready
    same(snapshot(ev2, rb.state, vert2), snapshot(ev, ra.state, vert))
    done = ev.settle_retaining_water(ra.state)
    assert done.complete
    a = ev.audit(done.state)
    assert a["water"]["closes"] and a["sediment"]["closes"]


def test_unmodified_local_inertial_lake_is_unchanged_and_not_quiet_in_a_short_window():
    """The baseline is NOT altered: after the settlement the unchanged local-inertial option still carries ~1e-7 m2/s (the documented open issue); recorded only, no claim about its eventual decay."""
    ev, st, *_r = lake("local_inertial")
    q = ev.evolve(st, 60.0, stop_when_quiet=True)
    h = ev.settle_retaining_water(q.state)
    r = ev.evolve(h.state, float(h.state.t_s) + 100.0, stop_when_quiet=True)
    assert not r.quiet_ready
    assert max(float(np.abs(r.state.hydraulic.qx_m2_s).max()), float(np.abs(r.state.hydraulic.qy_m2_s).max())) > 1e-10


def test_saturation_0_999999_first_quiet_is_distinct():
    ev, st, *_r = lake("local_inertial", sat=0.999999)
    q = ev.evolve(st, 60.0, stop_when_quiet=True)
    assert not q.quiet_ready  # the original named negative control keeps its native refusal


def test_isolated_single_cell_control_completes_for_both_hydraulic_options():
    for scheme in ("local_inertial", "implicit"):
        ev, st, *_r = lake(scheme, comm=False)
        q = ev.evolve(st, 60.0, stop_when_quiet=True)
        h = ev.settle_retaining_water(q.state)
        r = ev.evolve(h.state, float(h.state.t_s) + 600.0, stop_when_quiet=True)
        assert r.quiet_ready and ev.settle_retaining_water(r.state).complete


def test_method5_refuses_the_lake_terrain_truthfully():
    with pytest.raises(Exception) as err:
        ev, st, *_r = lake("method5")
        ev._check_state(st)
    assert any(w in str(err.value).lower() for w in ("outlet", "sink", "flat", "unsupported", "descent", "closed"))


@pytest.mark.parametrize("scheme", ["implicit", "method5"])
@pytest.mark.parametrize("shape", [(3, 4), (3, 10), (3, 20)])
def test_surface_only_memory_model_bounds_the_traced_solver_peaks(scheme, shape):
    """Warm `solver.step` peak <= the declared stage + surface step bytes; the solver CONSTRUCTION (static tables / D4 graph) peak <= the documented static bytes. Host tracemalloc of the vertical + surface solver only
    (the sediment/bed stages of the old event body are not part of this model, as in the accepted bucket test)."""
    from maple_syrup.floating_pond import _FloatingSolver

    z = ph.plane(ny=shape[0], nx=shape[1], drop=0.001)
    ev, st, bed, ctx, vert, _o = make(scheme, surface=z, depth=0.004)
    model = fp.estimate_alt_surface_bytes(scheme, shape)
    assert vert.surface_kind == scheme and vert.surface_step_bytes == model["peak_bytes"]
    st = ev.step(st, 100.0 / 3.6e6, 0.2).state  # warm (compiled kernels, caches)
    solver = ev._cache.pond.solver
    gc.collect()
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    out = solver.step(ev.rain_scale * (100.0 / 3.6e6), st.hydraulic, 0.2)
    p_step = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    assert out is not None and 0 < p_step <= vert.stage_step_bytes + model["step_bytes"], (p_step, vert.stage_step_bytes, model)
    gc.collect()
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    new = _FloatingSolver(vert, ev._initial_topology, ev.control.hydraulic)
    p_build = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    assert new is not None and 0 < p_build <= model["static_bytes"], (p_build, model)


def test_one_byte_short_surface_admission_refuses_before_allocation():
    from maple_syrup import native_floating_soil as nfs

    ev, st, bed, ctx, vert, owner = make("implicit")
    need = vert.retained_bytes + 3 * vert.payload_bytes + vert.stage_step_bytes + vert.surface_step_bytes + vert.reserve_bytes
    vert2 = fp.FloatingPondVertical(make("implicit")[5], available_bytes_fn=lambda: 1 << 40)
    vert2.available_bytes_fn = lambda: need - 1  # the reader is consulted at bind time; one byte short must refuse
    with pytest.raises(nfs.NativeFloatingMemoryError):
        vert2.bind_shape((3, 4), ev.control.hydraulic)
    assert vert2.shape is None  # nothing bound, nothing allocated
