"""Correction 2 GPU controls (WRITTEN, NOT RUN at delivery: no GPU until correction2_GPU_RELEASE.json). SYRUP_RELEASE_GPU=1 on the free GPU0 only.

Covers: (1) the default-trigger reroute at the ORIGINAL contract on a WELL-SEPARATED terrain plus the near-tie terrain as an explicit non-asserting DIAGNOSTIC that records the actual field differences;
(2) typed malformed-input refusals with proof that no raw-pointer kernel ran, and the metadata-only device-id tamper control; (3) one-byte-short admission of the standalone surface solvers, the standalone BUCKET
solvers and the hot steps on each pool with atomic retry; (4) transfer provenance on a grid much larger than any declared packet; (5) oriented/degenerate/masked surface controls against the CPU; (6) the bucket
default-trigger reroute and exact +5 s restart through the existing CuPy-capable checkpoint codec."""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pytest
from fpond_builders import ph
from gbuild import RAIN, assert_original_contract, bucket, cupy, digest, fields, host, layered, needs_gpu, run
from otopo import cases, masked
from test_c1 import terrain

from maple_syrup import pond_cuda_guard as G
from maple_syrup.experimental_hydrology import HydraulicStepRejected  # noqa: F401
from maple_syrup.floating_soil_layers import FloatingMemoryError
from maple_syrup.floating_soil_layers_cuda import PY_ALLOWANCE_BYTES
from maple_syrup.infiltration import ColumnStep
from maple_syrup.pond_implicit_pressure import ImplicitPressureError, ImplicitPressureHydraulicControl
from maple_syrup.pond_method5 import Method5Error, Method5HydraulicControl

pytestmark = needs_gpu
SCHEMES = ["implicit", "method5"]
DIAG_DIR = os.environ.get("C2_DIAG_DIR")
ERR = {"implicit": ImplicitPressureError, "method5": Method5Error}


def diff_report(cpu: dict, gpu: dict) -> dict:
    """Actual per-field differences at the ORIGINAL contract (soil/history rtol 2e-12 atol 1e-14, canonical depth bitwise, hydraulics/sediment rtol 1e-9 atol 1e-12)."""
    rep = {}
    for k in sorted(cpu):
        a, b = np.asarray(cpu[k], dtype=np.float64) if cpu[k].dtype.kind == "f" else cpu[k], gpu[k]
        if a.dtype.kind != "f":
            rep[k] = {"bitwise": bool(a.tobytes() == np.asarray(b).tobytes())}
            continue
        d = np.abs(np.asarray(b, dtype=np.float64) - a)
        where = np.unravel_index(int(np.argmax(d)), d.shape) if d.size else ()
        rtol, atol = ((2e-12, 1e-14) if k in ("W", "J", "I") else (1e-9, 1e-12))
        rep[k] = {"max_abs": float(d.max()) if d.size else 0.0, "max_rel": float((d / np.maximum(np.abs(a), 1e-300)).max()) if d.size else 0.0, "argmax": [int(i) for i in where],
                  "within_original_contract": bool(np.all(d <= atol + rtol * np.abs(a))), "rtol": rtol, "atol": atol}
    return rep


def record(name: str, payload: dict) -> None:
    if DIAG_DIR:
        Path(DIAG_DIR).mkdir(parents=True, exist_ok=True)
        (Path(DIAG_DIR) / f"{name}.json").write_text(json.dumps(payload, indent=1))
    print(f"[c2-record] {name}: {json.dumps(payload)[:2000]}")


def trajectory(ev, st, vert, horizon=150.0, every=10.0):
    """Evolve in `every`-second slices, recording the net-reroute count at each slice (branch timing)."""
    refresh_clock = []
    t = 0.0
    while t < horizon:
        t = min(horizon, t + every)
        st = ev.evolve(st, t).state
        refresh_clock.append((t, int(st.counters.n_refreshes), int(st.topology.generation)))
    return st, refresh_clock


@pytest.mark.parametrize("scheme", SCHEMES)
def test_default_trigger_reroute_on_a_well_separated_terrain_at_the_original_contract(scheme):
    """Pure eastward fall, no near-tie cell, native erosion only, MAPLE's DEFAULT 0.00075 m trigger (no spec override, nothing injected). The ORIGINAL bounds are asserted (no widening)."""
    z = ph.plane(ny=3, nx=4, drop=0.02, base=0.20)
    kw = dict(surface=z, depth=0.004, rain_mm_h=600.0, end_s=400.0, max_dt_s=0.2, splash=True, saturation=0.5)
    cev, cst, _b, cctx, cvert, _o = layered(scheme, backend="numpy", **kw)
    gev, gst, _b, gctx, gvert, _o = layered(scheme, backend="cuda", **kw)
    assert float(cctx.topographic_commit_spec.pending_elevation_trigger_m) == 0.00075 == float(gctx.topographic_commit_spec.pending_elevation_trigger_m)
    cst, ctraj = trajectory(cev, cst, cvert)
    gst, gtraj = trajectory(gev, gst, gvert)
    cf, gf = fields(cev, cst, cvert), fields(gev, gst, gvert)
    rep = diff_report(cf, gf)
    record(f"separated_{scheme}", {"cpu_refresh_clock": ctraj, "gpu_refresh_clock": gtraj, "canonical_depth_bitwise": bool(cf["D"].tobytes() == gf["D"].tobytes()), "differences": rep})
    assert cst.counters.n_refreshes >= 1 and gtraj == ctraj  # the same reroute count AND timing
    assert max(float(np.abs(host(gst.hydraulic.qx_m2_s)).max()), float(np.abs(host(gst.hydraulic.qy_m2_s)).max())) > 0.0
    assert_original_contract(cf, gf)  # the ORIGINAL contract: depth/q/soil/history/bed/mobile fields (canonical-depth bitwise status recorded above, not asserted)
    for ev, st in ((cev, cst), (gev, gst)):
        a = ev.audit(st)
        assert a["water"]["closes"] and a["sediment"]["closes"]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_near_tie_default_trigger_DIAGNOSTIC_records_actual_differences_and_asserts_no_field_bound(scheme):
    """EXPLICIT NON-PASSING-CLAIM diagnostic (the Stage B version of this test used a widened 1e-6/1e-9 bound and is not an original-bound pass): the near-tie terrain may separate different D4 branches. This test only
    RECORDS the actual per-field differences and the reroute clock of both backends; it asserts that each backend's own native audits close and nothing about cross-backend field closeness."""
    kw = dict(surface=terrain(), depth=0.004, rain_mm_h=600.0, end_s=400.0, max_dt_s=0.2, splash=True, saturation=0.5)
    cev, cst, _b, _c, cvert, _o = layered(scheme, backend="numpy", **kw)
    gev, gst, _b, _c, gvert, _o = layered(scheme, backend="cuda", **kw)
    cst, ctraj = trajectory(cev, cst, cvert)
    gst, gtraj = trajectory(gev, gst, gvert)
    rep = diff_report(fields(cev, cst, cvert), fields(gev, gst, gvert))
    record(f"neartie_{scheme}", {"cpu_refresh_clock": ctraj, "gpu_refresh_clock": gtraj, "same_reroute_timing": ctraj == gtraj, "differences": rep})
    for ev, st in ((cev, cst), (gev, gst)):
        a = ev.audit(st)
        assert a["water"]["closes"] and a["sediment"]["closes"]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# typed refusals + proof that no raw kernel ran
# ---------------------------------------------------------------------------------------------------------------------------------------------
class KernelTripwire:
    """Counts every launch of the solver's raw kernels; the malformed-input controls require ZERO launches."""

    def __init__(self, solver, scheme, monkeypatch):
        self.launches = 0
        s = solver.surface
        if scheme == "implicit":
            for name, fn in list(s.kernels.items()):
                def make(f):
                    def wrapped(*a, **k):
                        self.launches += 1
                        return f(*a, **k)
                    return wrapped
                monkeypatch.setitem(s.kernels, name, make(fn))
        else:
            import maple_syrup.pond_method5_cuda as pmc

            orig = pmc.route_step

            def counted(*a, **k):
                self.launches += 1
                return orig(*a, **k)
            monkeypatch.setattr(pmc, "route_step", counted)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_malformed_inputs_are_typed_refusals_and_no_kernel_ran(scheme, monkeypatch):
    from dataclasses import replace

    cp = cupy()
    ev, st, bed, ctx, vert, _o = layered(scheme, depth=0.003, splash=True)
    st = run(ev, st, 2)
    solver = ev._check_state(st).pond.solver
    trip = KernelTripwire(solver, scheme, monkeypatch)
    h = st.hydraulic
    bad_states = {"numpy_array": replace(h, depth_m=np.asarray(host(h.depth_m))), "float32": replace(h, depth_m=h.depth_m.astype(np.float32)), "wrong_shape_qx": replace(h, qx_m2_s=h.qx_m2_s[:, :-1]),
                  "noncontiguous": replace(h, soil_water_m=cp.asfortranarray(h.soil_water_m))}
    err = ERR[scheme]
    for label, bad in bad_states.items():
        with pytest.raises(err, match="exact cupy.ndarray|dtype|shape|C-contiguous"):
            solver.surface.validate_state(bad)
    col = ColumnStep(0.2, h.depth_m.copy(), h.soil_water_m.copy(), cp.zeros(h.depth_m.shape), cp.zeros(h.depth_m.shape), cp.zeros(h.depth_m.shape), cp.zeros(h.depth_m.shape))
    bad_cols = {"float32_rain": replace(col, rain_m=col.rain_m.astype(np.float32)), "numpy_intake": replace(col, intake_m=np.zeros(h.depth_m.shape)), "wrong_shape": replace(col, drainage_m=cp.zeros((1, 1)))}
    for label, badc in bad_cols.items():
        with pytest.raises(err, match="exact cupy.ndarray|dtype|shape|C-contiguous"):
            solver.surface.surface_step(badc, h, 0.2)
    assert trip.launches == 0, "a raw-pointer kernel ran on a malformed input"


@pytest.mark.parametrize("scheme", SCHEMES)
def test_device_id_tamper_is_refused_by_metadata_before_any_kernel(scheme, monkeypatch):
    """Metadata-only tamper control (no other GPU context is created): the gate's device-id decision is forced to see a foreign device id; the solver must refuse with its typed error before any kernel."""
    ev, st, bed, ctx, vert, _o = layered(scheme, depth=0.003)
    solver = ev._check_state(st).pond.solver
    trip = KernelTripwire(solver, scheme, monkeypatch)
    real = G.metadata_problem
    monkeypatch.setattr(G, "metadata_problem", lambda array, *, dtype, shape, device_id: real(array, dtype=dtype, shape=shape, device_id=device_id + 1))
    with pytest.raises(ERR[scheme], match="device .* the solver's device"):
        solver.surface.validate_state(st.hydraulic)
    assert trip.launches == 0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# admission: standalone surface + standalone BUCKET constructors and hot steps, one byte short on each pool, atomic retry
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _standalone(scheme, topo, **quota):
    from maple_syrup import pond_implicit_cuda as pic
    from maple_syrup import pond_method5_cuda as pmc

    if scheme == "implicit":
        return pic.build_implicit_pressure_cuda_surface(topo, ImplicitPressureHydraulicControl(), **quota)
    return pmc.build_method5_cuda_surface(topo, Method5HydraulicControl(), **quota)


def _bucket_params(topo, cp):
    from maple_syrup.infiltration import column_parameters

    full = lambda v: cp.full(topo.shape, float(v))  # noqa: E731
    return column_parameters(model="fixed_ksat", ksat_m_per_s=full(0.0), suction_m=full(0.01), drainage_parameter=full(0.0), theta_sat=full(0.4), soil_thickness_m=full(0.3), active_mask=cp.asarray(topo.active))


def _models(scheme, shape):
    from maple_syrup import pond_implicit_cuda as pic
    from maple_syrup import pond_method5_cuda as pmc

    if scheme == "implicit":
        m = pic.static_model_bytes(shape)
        return m["device_static_bytes"], m["host_staging_peak_bytes"], pic.step_model_bytes(shape), 8 * (8 + 20)
    m = pmc.model_bytes(shape)
    return m["device_static_bytes"], m["host_staging_peak_bytes"], m["device_step_bytes"], 4096


@pytest.mark.parametrize("kind", ["surface", "bucket"])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_standalone_constructor_admits_one_byte_short_on_each_pool_atomically(scheme, kind):
    from maple_syrup.pond_hydraulics import build_pond_hydraulics
    from otopo import oriented

    cp = cupy()
    topo = oriented(3, 5, "east")
    dev, hst, _step, _pkt = _models(scheme, topo.shape)
    host_need = hst + PY_ALLOWANCE_BYTES
    ctl = ImplicitPressureHydraulicControl() if scheme == "implicit" else Method5HydraulicControl()

    params = _bucket_params(topo, cp) if kind == "bucket" else None  # the caller's own parameter arrays are allocated BEFORE the measured refusals

    def build(**q):
        if kind == "surface":
            return _standalone(scheme, topo, **q)
        return build_pond_hydraulics(topo, params, backend="cuda", control=ctl, quota=q)

    pool = cp.get_default_memory_pool()
    for label, q in (("device", {"available_bytes_fn": lambda: dev - 1, "host_available_bytes_fn": lambda: 1 << 40}),
                     ("host", {"available_bytes_fn": lambda: 1 << 40, "host_available_bytes_fn": lambda: host_need - 1})):
        used0 = pool.used_bytes()
        with pytest.raises(FloatingMemoryError, match="available"):
            build(**q)
        assert pool.used_bytes() == used0, f"{label}: a refused construction left device allocations (admission must precede every owned array)"
    ok = build(available_bytes_fn=lambda: dev, host_available_bytes_fn=lambda: host_need)  # exact need: admitted (the retry after the refusals)
    assert ok is not None


@pytest.mark.parametrize("kind", ["surface", "bucket"])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_hot_step_admits_one_byte_short_on_each_pool_and_the_state_survives(scheme, kind):
    from maple_syrup.pond_hydraulics import build_pond_hydraulics
    from otopo import oriented

    cp = cupy()
    topo = oriented(3, 5, "east")
    dev, hst, step_dev, pkt = _models(scheme, topo.shape)
    ctl = ImplicitPressureHydraulicControl() if scheme == "implicit" else Method5HydraulicControl()
    big = {"available_bytes_fn": lambda: 1 << 40, "host_available_bytes_fn": lambda: 1 << 40}
    if kind == "surface":
        solver = _standalone(scheme, topo, **big)
        surf = solver
    else:
        pond = build_pond_hydraulics(topo, _bucket_params(topo, cp), backend="cuda", control=ctl, quota=big)
        solver = pond.solver
        surf = solver
    depth, zero = cp.full(topo.shape, 0.004), cp.zeros(topo.shape)
    state = surf.initial_state(depth.copy(), zero.copy())
    col = ColumnStep(0.05, depth.copy(), zero.copy(), zero.copy(), zero.copy(), zero.copy(), zero.copy())

    def advance():
        return surf.surface_step(col, state, 0.05) if kind == "surface" else solver.step(cp.zeros(topo.shape), state, 0.05)

    advance()  # warm
    before = digest({"d": host(state.depth_m), "qx": host(state.qx_m2_s), "qy": host(state.qy_m2_s)})
    host_need = pkt + PY_ALLOWANCE_BYTES
    for label, patch in (("device", {"available_bytes_fn": lambda: step_dev - 1}), ("host", {"host_available_bytes_fn": lambda: host_need - 1})):
        saved = dict(surf.quota)
        surf.quota.update(patch)
        with pytest.raises(FloatingMemoryError, match="available"):
            advance()
        surf.quota.update(saved)
        assert digest({"d": host(state.depth_m), "qx": host(state.qx_m2_s), "qy": host(state.qy_m2_s)}) == before, label
    assert advance() is not None  # retry with the real readers


# ---------------------------------------------------------------------------------------------------------------------------------------------
# transfers on a grid much larger than any packet
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _read_log():
    import contextlib

    import maple.core.backend as be

    @contextlib.contextmanager
    def cm():
        log = []
        names = [n for n in ("to_host", "to_float", "to_bool", "to_int") if hasattr(be, n)]
        originals = {n: getattr(be, n) for n in names}
        patches = []

        def make(n, fn):
            def wrapped(x, *a, **k):
                site = [f"{Path(f.filename).name}:{f.lineno}:{f.name}" for f in traceback.extract_stack(limit=8) if "maple_syrup" in f.filename or f.filename.endswith("gbuild.py")][-1:]
                log.append({"fn": n, "shape": list(getattr(x, "shape", ())), "dtype": str(getattr(x, "dtype", "")), "nbytes": int(getattr(x, "nbytes", 8)), "site": site[0] if site else "?"})
                return fn(x, *a, **k)
            return wrapped
        for n in names:
            w = make(n, originals[n])
            for mod in list(sys.modules.values()):
                if mod is not None and getattr(mod, "__name__", "").startswith(("maple", "maple_syrup")) and getattr(mod, n, None) is originals[n]:
                    patches.append((mod, n))
                    setattr(mod, n, w)
        try:
            yield log
        finally:
            for mod, n in patches:
                setattr(mod, n, originals[n])
    return cm()


@pytest.mark.parametrize("scheme", ["local_inertial", "implicit", "method5"])
def test_transfers_on_N600_are_fixed_small_packets_cold_and_warm_separately(scheme):
    z = ph.plane(ny=3, nx=200, drop=0.0002)
    N = 3 * 200  # the default 0.30 m probe column is too short for 200 columns: n_voxels=12 below (a bed-builder parameter only)
    with _read_log() as cold:
        ev, st, bed, ctx, vert, _o = layered(scheme, backend="cuda", surface=z, outlets=ph.east_outlets(3, 200), depth=0.003, rain_mm_h=100.0, splash=True, n_voxels=12)
        st = ev.step(st, RAIN, 0.2).state  # first step: kernels/contexts
    st = run(ev, st, 3)
    with _read_log() as warm:
        for _ in range(10):
            st = ev.step(st, RAIN, 0.2).state
    sizes = sorted({r["nbytes"] for r in warm})
    sites = {}
    for r in warm:
        key = (r["site"], tuple(r["shape"]), r["dtype"], r["nbytes"])
        sites[key] = sites.get(key, 0) + 1
    summary = {"N": N, "field_bytes": N * 8, "cold_calls": len(cold), "cold_bytes": sum(r["nbytes"] for r in cold), "cold_largest": max((r["nbytes"] for r in cold), default=0), "warm_calls_per_step": len(warm) / 10,
               "warm_bytes_per_step": sum(r["nbytes"] for r in warm) / 10, "warm_largest": max(sizes), "warm_distinct_sizes": sizes,
               "warm_sites": [{"site": k[0], "shape": list(k[1]), "dtype": k[2], "nbytes": k[3], "calls_per_step": v / 10} for k, v in sorted(sites.items(), key=lambda kv: -kv[1])]}
    record(f"transfers_N600_{scheme}", summary)
    assert summary["warm_largest"] <= 512 and summary["warm_largest"] * 8 < summary["field_bytes"], "the largest warm read must be a small fixed packet, far below a whole N-field (4800 B)"
    assert not any(r["shape"] and int(np.prod(r["shape"])) >= N for r in warm), "an N-element array was read in the hot path"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# oriented / degenerate / masked GPU-vs-CPU surface controls (raw indices on every face orientation)
# ---------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name,topo", cases(), ids=[n for n, _ in cases()])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_oriented_and_degenerate_surfaces_match_the_cpu(scheme, name, topo):
    from maple_syrup.pond_implicit_pressure import build_implicit_pressure_surface
    from maple_syrup.pond_method5 import build_method5_surface

    cp = cupy()
    shape = topo.shape
    if scheme == "method5" and shape == (1, 1):
        with pytest.raises(Method5Error, match="edge rule"):
            _standalone(scheme, topo)  # the refusal is raised by the HOST build before any device array exists
        return
    cpu = build_implicit_pressure_surface(topo, backend="numpy", control=ImplicitPressureHydraulicControl()) if scheme == "implicit" else build_method5_surface(topo, backend="numpy", control=Method5HydraulicControl())
    gpu = _standalone(scheme, topo)
    depth, zero = np.full(shape, 0.004), np.zeros(shape)
    sc, sg = cpu.initial_state(depth.copy(), zero.copy()), gpu.initial_state(cp.asarray(depth), cp.asarray(zero))
    for _ in range(5):
        colc = ColumnStep(0.05, sc.depth_m.copy(), zero.copy(), zero.copy(), zero.copy(), zero.copy(), zero.copy())
        colg = ColumnStep(0.05, sg.depth_m.copy(), cp.asarray(zero), cp.asarray(zero), cp.asarray(zero), cp.asarray(zero), cp.asarray(zero))
        a, b = cpu.surface_step(colc, sc, 0.05), gpu.surface_step(colg, sg, 0.05)
        sc, sg = a.state, b.state
        np.testing.assert_allclose(host(sg.depth_m), sc.depth_m, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(host(sg.qx_m2_s), sc.qx_m2_s, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(host(sg.qy_m2_s), sc.qy_m2_s, rtol=1e-9, atol=1e-12)
    assert float(np.abs(host(sg.qx_m2_s)).sum() + np.abs(host(sg.qy_m2_s)).sum()) > 0.0


def test_masked_faces_surface_matches_the_cpu_for_implicit():
    from maple_syrup.pond_implicit_pressure import build_implicit_pressure_surface

    cp = cupy()
    topo = masked()
    shape = topo.shape
    cpu = build_implicit_pressure_surface(topo, backend="numpy", control=ImplicitPressureHydraulicControl())
    gpu = _standalone("implicit", topo)
    depth = np.where(topo.active, 0.004, 0.0)
    zero = np.zeros(shape)
    sc, sg = cpu.initial_state(depth.copy(), zero.copy()), gpu.initial_state(cp.asarray(depth), cp.asarray(zero))
    for _ in range(5):
        colc = ColumnStep(0.05, sc.depth_m.copy(), zero.copy(), zero.copy(), zero.copy(), zero.copy(), zero.copy())
        colg = ColumnStep(0.05, sg.depth_m.copy(), cp.asarray(zero), cp.asarray(zero), cp.asarray(zero), cp.asarray(zero), cp.asarray(zero))
        a, b = cpu.surface_step(colc, sc, 0.05), gpu.surface_step(colg, sg, 0.05)
        sc, sg = a.state, b.state
    np.testing.assert_allclose(host(sg.depth_m), sc.depth_m, rtol=1e-9, atol=1e-12)
    assert np.all(host(sg.qy_m2_s)[2:4, :] == 0.0) and float(host(sg.depth_m)[~topo.active].sum()) == 0.0  # no flow across the inactive row


# ---------------------------------------------------------------------------------------------------------------------------------------------
# BUCKET: default-trigger reroute + exact +5 s restart through the existing CuPy-capable checkpoint codec
# ---------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scheme", SCHEMES)
def test_bucket_default_trigger_reroute_matches_cpu_and_restarts_exactly_plus_5s(scheme, tmp_path):
    from pond_fixture import IDENTITY, assert_tree_equal, fingerprint

    from maple_syrup import pond_checkpoint as pc

    z = ph.plane(ny=3, nx=4, drop=0.02, base=0.20)
    kw = dict(surface=z, depth=0.004, rain_mm_h=600.0, end_s=600.0, splash=True, ksat=2e-6)
    cev, cst, _b, cctx = bucket(scheme, backend="numpy", **kw)
    gev, gst, _b, gctx = bucket(scheme, backend="cuda", **kw)
    assert float(gctx.topographic_commit_spec.pending_elevation_trigger_m) == 0.00075
    cst, gst = cev.evolve(cst, 150.0).state, gev.evolve(gst, 150.0).state
    assert cst.counters.n_refreshes >= 1 and gst.counters.n_refreshes == cst.counters.n_refreshes and gst.topology.generation == cst.topology.generation
    rep = diff_report(fields(cev, cst), fields(gev, gst))
    record(f"bucket_default_trigger_{scheme}", {"differences": rep})
    assert_original_contract(fields(cev, cst), fields(gev, gst))  # ORIGINAL contract
    for ev, st in ((cev, cst), (gev, gst)):
        a = ev.audit(st)
        assert a["water"]["closes"] and a["sediment"]["closes"]
    # restart: save the CUDA state with the existing codec, load into a fresh CUDA event of the original case, exactly +5 s, parent unchanged
    parent_fp = fingerprint(gst)
    ck = tmp_path / "ck"
    pc.save_pond_checkpoint(ck, gst, gev, IDENTITY)
    gev2, _s, _b, _c = bucket(scheme, backend="cuda", **kw)
    got = pc.load_pond_checkpoint(ck, gev2, IDENTITY)
    assert fingerprint(got) == parent_fp  # full native state restored
    target = gst.t_s + 5.0
    ra, rb = gev.evolve(gst, target), gev2.evolve(got, target)
    assert ra.reached_target and rb.reached_target and ra.state.t_s == target and rb.state.t_s == target
    assert_tree_equal(ra.state, rb.state)
    assert fingerprint(gst) == parent_fp  # the original parent is unchanged by its fork
