"""Stage B coupled layered/bucket controls on the REAL device: rejection purity, malformed-input refusals, counted host transfers, real in-event reroute at MAPLE's DEFAULT 0.00075 m trigger, capacity return,
valid masks, atomic kind binding and one-byte-short admissions (device and host pools separately). SYRUP_RELEASE_GPU=1 on a free GPU0 only."""
from __future__ import annotations

import contextlib
import sys

import numpy as np
import pytest
from fpond_builders import ph
from gbuild import RAIN, assert_close, bucket, cupy, digest, fields, host, layered, needs_gpu, run
from test_c1 import terrain

from maple_syrup import floating_pond as fp
from maple_syrup.experimental_hydrology import HydraulicStepRejected

pytestmark = needs_gpu
SCHEMES = ["implicit", "method5"]
SAT = float(np.nextafter(1.0, 0.0))
REJECT_DT = {"implicit": 50.0, "method5": 500.0}  # a step far beyond the gravity-wave CFL / the method-5 Courant bound (the CPU rejects the same steps)


@contextlib.contextmanager
def count_reads():
    """Count EVERY counted device->host read made through `to_host` / `to_float` / `to_bool` / `to_int` (all bindings in loaded maple/maple_syrup modules) and the largest array read."""
    import maple.core.backend as be

    log = {"calls": 0, "bytes": 0, "largest": 0}
    names = [n for n in ("to_host", "to_float", "to_bool", "to_int") if hasattr(be, n)]
    originals, patches = {}, []
    for n in names:
        originals[n] = getattr(be, n)

        def make(fn):
            def wrapped(x, *a, **k):
                nbytes = int(getattr(x, "nbytes", 8))
                log["calls"] += 1
                log["bytes"] += nbytes
                log["largest"] = max(log["largest"], nbytes)
                return fn(x, *a, **k)
            return wrapped
        w = make(originals[n])
        for mod in list(sys.modules.values()):
            if mod is None or not getattr(mod, "__name__", "").startswith(("maple", "maple_syrup")):
                continue
            if getattr(mod, n, None) is originals[n]:
                patches.append((mod, n))
                setattr(mod, n, w)
    try:
        yield log
    finally:
        for mod, n in patches:
            setattr(mod, n, originals[n])


@pytest.mark.parametrize("scheme", SCHEMES)
def test_rejection_leaves_everything_unchanged_layered(scheme):
    ev, st, bed, ctx, vert, _o = layered(scheme, depth=0.003, rain_mm_h=300.0, splash=True)
    st = run(ev, st, 4, rate=300.0 / 3.6e6)
    before, reg, steps = digest(fields(ev, st, vert)), len(vert._registry), vert.stats.steps
    with pytest.raises(HydraulicStepRejected):
        ev.step(st, 300.0 / 3.6e6, REJECT_DT[scheme])  # CFL / Courant rejection by the SURFACE algorithm after the vertical stage ran
    assert digest(fields(ev, st, vert)) == before and len(vert._registry) == reg and vert.stats.steps == steps
    assert ev.step(st, 300.0 / 3.6e6, 0.2).state.t_s > st.t_s  # the same state still steps


@pytest.mark.parametrize("scheme", SCHEMES)
def test_rejection_leaves_everything_unchanged_bucket(scheme):
    ev, st, bed, ctx = bucket(scheme, depth=0.003, rain_mm_h=300.0, ksat=2e-6)
    st = run(ev, st, 4, rate=300.0 / 3.6e6)
    before = digest(fields(ev, st))
    with pytest.raises(HydraulicStepRejected):
        ev.step(st, 300.0 / 3.6e6, REJECT_DT[scheme])
    assert digest(fields(ev, st)) == before


def test_implicit_nonconvergence_is_a_rejection_not_a_clipped_state():
    from dataclasses import replace

    from maple_syrup.pond_implicit_pressure import ImplicitPressureHydraulicControl
    from sbuild import CONTROLS

    ev, st, bed, ctx, vert, _o = layered("implicit", depth=0.003, rain_mm_h=300.0, splash=True)
    st = run(ev, st, 2, rate=300.0 / 3.6e6)
    solver = ev._check_state(st).pond.solver
    solver.surface.control = ImplicitPressureHydraulicControl(max_sweeps=1)
    before = digest(fields(ev, st, vert))
    with pytest.raises(HydraulicStepRejected, match="nonlinear solve rejected"):
        ev.step(st, 300.0 / 3.6e6, 0.2)
    assert digest(fields(ev, st, vert)) == before


@pytest.mark.parametrize("scheme", SCHEMES)
def test_malformed_buffers_are_refused_before_any_kernel(scheme):
    from dataclasses import replace

    cp = cupy()
    ev, st, bed, ctx, vert, _o = layered(scheme, depth=0.003)
    solver = ev._check_state(st).pond.solver
    h = st.hydraulic
    from maple_syrup.pond_implicit_pressure import ImplicitPressureError
    from maple_syrup.pond_method5 import Method5Error

    typed = ImplicitPressureError if scheme == "implicit" else Method5Error
    for bad in (replace(h, depth_m=np.asarray(host(h.depth_m))),  # a NumPy array where CuPy is required
                replace(h, depth_m=h.depth_m.astype(np.float32)),  # wrong dtype
                replace(h, qx_m2_s=h.qx_m2_s[:, :-1])):  # wrong shape
        with pytest.raises(typed, match="exact cupy.ndarray|dtype|shape"):  # the TYPED refusal (not any exception, not a CUDA runtime failure); kernel-launch proof in test_c2_gpu.py
            solver.surface.validate_state(bad)
    assert cp is not None


@pytest.mark.parametrize("scheme", SCHEMES)
def test_real_in_event_reroute_at_the_default_trigger_counts_only(scheme):
    """Stage B's version of this test compared fields with a WIDENED rtol 1e-6 / atol 1e-9 and is NOT an original-bound pass (kept in the sealed `stage_b/capsules/final-18db…`). Correction 2: this test asserts only
    the reroute count/generation/audits at MAPLE's DEFAULT 0.00075 m trigger on the near-tie terrain; the ORIGINAL-contract field comparison is `test_c2_gpu.py::test_default_trigger_reroute_on_a_well_separated_terrain_at_
    the_original_contract`, and the near-tie field differences are recorded by `..._DIAGNOSTIC_records_actual_differences...` (no field bound claimed)."""
    kw = dict(surface=terrain(), depth=0.004, rain_mm_h=600.0, end_s=400.0, max_dt_s=0.2, splash=True, saturation=0.5)
    cev, cst, _b, cctx, cvert, _o = layered(scheme, backend="numpy", **kw)
    gev, gst, _b, gctx, gvert, _o = layered(scheme, backend="cuda", **kw)
    assert float(cctx.topographic_commit_spec.pending_elevation_trigger_m) == 0.00075 == float(gctx.topographic_commit_spec.pending_elevation_trigger_m)
    cst, gst = cev.evolve(cst, 150.0).state, gev.evolve(gst, 150.0).state
    assert cst.counters.n_refreshes >= 1 and gst.counters.n_refreshes == cst.counters.n_refreshes and gst.topology.generation == cst.topology.generation
    for ev, st in ((cev, cst), (gev, gst)):
        a = ev.audit(st)
        assert a["water"]["closes"] and a["sediment"]["closes"]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_capacity_return_in_event_and_root_reproducer(scheme):
    ev, st, bed, ctx, vert, _o = layered(scheme, surface=ph.plane(base=0.12, drop=0.004), depth=0.004, saturation=SAT, bottom="closed", rain_mm_h=100.0, end_s=60.0, splash=True)
    for _ in range(100):
        st = ev.step(st, RAIN, 0.2).state
        ev._check_state(st)  # full validation of every produced state (method 5: q = k h^1.5 on the rebuilt device graph)
    assert vert.stats.surface_return_m3 > 0.0 and vert.stats.reconciled_columns > 0 and st.topology.generation == 0
    a = ev.audit(st)
    assert a["water"]["closes"] and a["sediment"]["closes"]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_valid_masked_domain_on_device(scheme):
    mask = np.ones((3, 4), bool)
    mask[2, :] = False
    depth = np.where(mask, 0.001, 0.0)
    ev, st, bed, ctx, vert, _o = layered(scheme, backend="cuda", mask=mask, outlets=ph.east_outlets(3, 4)[:2], depth=depth, saturation=0.5, splash=True)
    w0 = host(vert.current_payload(st.hydraulic.soil_water_m).state.water_m)
    act0 = host(st.bed.active_layer.mass_kg)
    st = run(ev, st, 30)
    flat = (~mask).reshape(-1)
    assert np.array_equal(w0[:, flat], host(vert.current_payload(st.hydraulic.soil_water_m).state.water_m)[:, flat])
    assert np.array_equal(act0[~mask], host(st.bed.active_layer.mass_kg)[~mask])
    assert float(host(st.hydraulic.depth_m)[~mask].sum()) == 0.0
    a = ev.audit(st)
    assert a["water"]["closes"] and a["sediment"]["closes"]


def test_kind_binding_is_atomic_and_one_byte_short_refuses_on_each_pool():
    from maple_syrup import floating_soil_layers_cuda as fcu
    from sbuild import CONTROLS

    cp = cupy()
    ev, st, bed, ctx, vert, owner = layered("implicit", backend="cuda", depth=0.003)
    before = (vert.shape, vert.surface_kind, vert.surface_step_bytes, vert.step_bytes, dict(vert._bound_kinds))
    dev_need, host_need = fp.estimate_cuda_surface_bytes("method5", (3, 4))
    base = vert.retained_bytes + 3 * vert.payload_bytes + vert.stage_step_bytes + vert.reserve_bytes
    full = base + max(dev_need, *vert._bound_kinds.values())
    real_dev, real_host = vert.quota["available_bytes_fn"], vert.quota["host_available_bytes_fn"]
    w0 = host(vert.current_payload(st.hydraulic.soil_water_m).state.water_m)
    # device pool one byte short (+ the single reserve counted once by admit)
    vert.quota["available_bytes_fn"] = lambda: full - 1
    with pytest.raises(Exception, match="available|needs"):
        vert.bind_shape((3, 4), CONTROLS["method5"]())
    assert (vert.shape, vert.surface_kind, vert.surface_step_bytes, vert.step_bytes, dict(vert._bound_kinds)) == before  # atomic: nothing published
    vert.quota["available_bytes_fn"] = real_dev
    # host pool one byte short
    hneed = vert.host_op_bytes + max(host_need, *vert._bound_host.values()) + 65536
    vert.quota["host_available_bytes_fn"] = lambda: hneed - 1
    with pytest.raises(Exception, match="available|needs"):
        vert.bind_shape((3, 4), CONTROLS["method5"]())
    assert (vert.shape, vert.surface_kind, vert.surface_step_bytes, vert.step_bytes, dict(vert._bound_kinds)) == before
    vert.quota["host_available_bytes_fn"] = real_host
    vert.bind_shape((3, 4), CONTROLS["method5"]())  # retry with the real readers admits
    assert vert.surface_kind == "method5" and set(vert._bound_kinds) >= {"implicit", "method5"}
    assert np.array_equal(w0, host(vert.current_payload(st.hydraulic.soil_water_m).state.water_m)) and owner.is_current
    assert fcu is not None and cp is not None


@pytest.mark.parametrize("scheme", ["method5"])
def test_method5_refuses_the_pond_terrain_and_wet_interevent_evaporation(scheme):
    z = ph.basin() - 0.08
    with pytest.raises(Exception) as err:
        ev, st, *_ = layered(scheme, backend="cuda", surface=z, closed=True, depth=np.maximum(0.135 - z, 0.0), bottom="closed")
        ev._check_state(st)
    assert any(w in str(err.value).lower() for w in ("outlet", "sink", "flat", "unsupported", "descent", "closed"))
    ev, st, bed, ctx, vert, _o = layered(scheme, backend="cuda", depth=0.002)
    solver = ev._check_state(st).pond.solver
    cp = cupy()
    n = vert.n_cells
    with pytest.raises(fp.FloatingPondError, match="method-5 wet-interevent evaporation is unsupported"):
        solver.step_day(st.hydraulic, 1.0, None, cp.zeros(n), cp.zeros(n))


def test_windowed_with_the_new_controls_stays_refused_and_cpu_default_unchanged():
    from maple_syrup.pond_event import PondEventControl, PondEventError
    from sbuild import CONTROLS

    for scheme in SCHEMES:
        with pytest.raises(PondEventError, match="dense bed only"):
            PondEventControl(backend="cuda", hydraulic=CONTROLS[scheme](), bed_storage="windowed").validated()
        PondEventControl(backend="cuda", hydraulic=CONTROLS[scheme]()).validated()
