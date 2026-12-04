"""ACTUAL GPU PondEvent donor limiter with the floating (layered) vertical on the real device (SYRUP_RELEASE_GPU=1, free GPU0 only; serialized worker). The native communicating lake (closed profile bottom) is
built on the device with the genuine native floating owner / FloatingPondVertical / PondEvent. Checks: limiter/backend-aware device + host admission, OFF genuine negative-depth rejection vs ON accepted cap
on the stale-momentum dry cell, one limited face-flux set, water and class audits of a full native lake event, and CPU/GPU agreement within the existing contracts."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2_floating_pond_schemes"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pond_event"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2_floating_pond_schemes_cuda"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pond_momentum_damping"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2_floating_pond"))
from gbuild import cupy, host, needs_gpu  # noqa: E402
from fpond_builders import AVAIL, config, native_bed, ph  # noqa: E402

from maple_syrup import floating_pond as fp  # noqa: E402
from maple_syrup import native_floating_soil as nfs  # noqa: E402
from maple_syrup.experimental_hydrology import HydraulicControl, HydraulicStepRejected  # noqa: E402
from maple_syrup.experimental_storm import ExperimentalControl  # noqa: E402
from maple_syrup.pond_event import PondCompletionPolicy, PondEvent, PondEventControl  # noqa: E402
from maple_syrup.rainfall import constant_rainfall  # noqa: E402
from maple_syrup.sediment_physics import plot1_sediment_parameters  # noqa: E402

pytestmark = needs_gpu
NEAR = float(np.nextafter(1.0, 0.0))


def ctl(limiter):
    return HydraulicControl(friction_treatment="implicit_quadratic", limiter=limiter)


def lake(backend, limiter):
    """The native communicating three-cell lake (3x5, closed profile bottom, 0.1 kg mobile sediment) on `backend` with the explicit hydraulic limiter."""
    z = ph.basin() - 0.08
    depth = np.maximum(0.135 - z, 0.0)
    mob = np.zeros((3, 5, 6))
    mob[1, 2, 2] = 1.0e-1
    bed, ctx = ph.make_bed(z, depth=depth, mobile=mob)
    topo = ph.make_topology(bed, [], allow_closed=True)
    if backend == "cuda":
        from maple.core.backend import to_device, to_device_tree

        from maple_syrup import floating_soil_layers_cuda as fcu

        cp = cupy()
        dbed = to_device_tree(bed, cp)
        dctx = dataclasses.replace(ctx, initial_available_fraction=to_device(ctx.initial_available_fraction, cp))
        owner = nfs.initialize_native_floating_soil(native_bed(dbed, dctx), config(backend="cuda", bottom="closed"), initial_relative_saturation=NEAR)
        vert = fp.FloatingPondVertical(owner, available_bytes_fn=fcu.device_reader(cp))
        xp, bed_use, ctx_use = cp, dbed, dctx
    else:
        owner = nfs.initialize_native_floating_soil(native_bed(bed, ctx), config(backend=backend, bottom="closed"), initial_relative_saturation=NEAR, available_bytes_fn=AVAIL)
        vert = fp.FloatingPondVertical(owner, available_bytes_fn=AVAIL)
        xp, bed_use, ctx_use = np, bed, ctx
    pc = PondEventControl(backend=backend, time=ExperimentalControl(max_dt_s=1.0, min_dt_s=1.0 / 1024.0, max_retries=12, max_steps=50_000), hydraulic=ctl(limiter))
    ev = PondEvent(ctx_use, None, plot1_sediment_parameters(xp=xp), constant_rainfall(0.0, 2.0, 0.0), topo, control=pc, policy=PondCompletionPolicy(hold_s=1.0, deposit_mobile_at_flow_end=True), splash=None, floating_vertical=vert)
    return ev, ev.initial_state(bed_use, vert.initial_soil_water()), vert, xp


def stale(st, xp):
    h = st.hydraulic
    depth, qx = xp.array(h.depth_m, copy=True), xp.array(h.qx_m2_s, copy=True)
    depth[1, 1] = 1e-9
    qx[1, 2] = 0.02
    return dataclasses.replace(h, depth_m=depth, qx_m2_s=qx)


def test_cuda_admission_is_limiter_and_backend_aware_with_a_separate_host_pool():
    ev, st, vert, xp = lake("cuda", "off")
    assert vert.backend == "cuda" and set(vert._bound_kinds) == {"router"}
    off_bytes, off_host = vert.surface_step_bytes, dict(vert._bound_host)
    vert.bind_shape((3, 5), ctl("donor"))
    assert set(vert._bound_kinds) == {"router", "router:donor"}
    assert vert.surface_step_bytes >= off_bytes
    assert vert._bound_host["router:donor"] > off_host["router"]  # the donor router's host packet/object pool is counted separately
    before = (dict(vert._bound_kinds), vert.step_bytes)
    with pytest.raises(fp.FloatingPondError):
        vert.bind_shape((4, 4), ctl("donor"))
    assert (dict(vert._bound_kinds), vert.step_bytes) == before


def test_cuda_stale_momentum_off_rejects_donor_accepts_and_matches_cpu():
    got = {}
    for limiter in ("off", "donor"):
        ev, st, vert, xp = lake("cuda", limiter)
        solver = ev._cache.pond.solver
        h2 = stale(st, xp)
        snap = [host(a).copy() for a in (h2.depth_m, h2.soil_water_m, h2.qx_m2_s, h2.qy_m2_s)]
        rain = xp.zeros(h2.depth_m.shape)
        if limiter == "off":
            for dt in (0.05, 0.01):
                with pytest.raises(HydraulicStepRejected, match="negative depth"):
                    solver.step(rain, h2, dt)
        else:
            out = solver.step(rain, h2, 0.05)
            got["gpu"] = out
        assert all(np.array_equal(a, host(b)) for a, b in zip(snap, (h2.depth_m, h2.soil_water_m, h2.qx_m2_s, h2.qy_m2_s)))  # accepted snapshot untouched
    out = got["gpu"]
    ce, cst, cvert, _ = lake("numpy", "donor")
    cout = ce._cache.pond.solver.step(np.zeros((3, 5)), stale(cst, np), 0.05)
    assert int(out.limited_cells) == 1 == cout.limited_cells
    assert float(out.limited_volume_m3) == pytest.approx(cout.limited_volume_m3, rel=1e-9, abs=1e-30)
    np.testing.assert_allclose(host(out.state.depth_m), cout.state.depth_m, rtol=1e-9, atol=1e-12)
    qx, qy = host(out.state.qx_m2_s), host(out.state.qy_m2_s)
    assert np.array_equal(qx, host(out.used_flux_m2_s["x"])) and np.array_equal(qy, host(out.used_flux_m2_s["y"]))  # ONE limited flux set
    assert host(out.state.depth_m).min() >= 0.0


def test_cuda_native_lake_event_donor_closes_water_and_class_audits_and_matches_cpu():
    res = {}
    for backend in ("cuda", "numpy"):
        ev, st, vert, xp = lake(backend, "donor")
        q = ev.evolve(st, 60.0, stop_when_quiet=True)
        assert q.quiet_ready
        h = ev.settle_retaining_water(q.state)
        audit = ev.audit(h.state)
        assert audit["water"]["closes"] and audit["sediment"]["closes"]
        res[backend] = (host(h.state.hydraulic.depth_m), host(h.state.hydraulic.soil_water_m), host(h.terminal_deposition_kg))
    for a, b in zip(res["cuda"], res["numpy"]):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)
