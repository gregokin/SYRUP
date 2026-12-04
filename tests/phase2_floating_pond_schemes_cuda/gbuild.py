"""Stage B builders: the SAME terrains/forcing as the CPU scheme suites on the real CUDA device (bucket column and floating/layered vertical). Only meaningful with SYRUP_RELEASE_GPU=1 on a free GPU0."""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest
from fpond_builders import AVAIL, NC, config, native_bed, ph
from sbuild import CONTROLS

GPU = os.environ.get("SYRUP_RELEASE_GPU") == "1"
needs_gpu = pytest.mark.skipif(not GPU, reason="Stage B GPU tests: set SYRUP_RELEASE_GPU=1 on the qualification host (free GPU0)")
RAIN = 100.0 / 3.6e6


def cupy():
    backend = pytest.importorskip("maple.core.backend")
    if not backend.gpu_execution_available():
        pytest.skip("no CUDA device")
    return backend.cupy_module()


def host(a):
    from maple.core.backend import to_host

    return np.asarray(to_host(a))


def control(scheme, backend, max_dt_s=0.2, **kw):
    from maple_syrup.experimental_storm import ExperimentalControl
    from maple_syrup.pond_event import PondEventControl

    return PondEventControl(backend=backend, hydraulic=CONTROLS[scheme](), time=ExperimentalControl(max_dt_s=max_dt_s, min_dt_s=1.0 / 1024.0, max_retries=12, max_steps=50_000), **kw)


def layered(scheme, *, backend="cuda", surface=None, depth=0.0, saturation=0.5, rain_mm_h=100.0, end_s=100.0, splash=False, max_dt_s=0.2, closed=False, mobile=None, policy=None, mask=None,
            spec=None, outlets=None, bottom="open", reserve_bytes=0, n_voxels=None, **cfg_kw):
    """`(event, state, bed, ctx, vertical, owner)` of the layered vertical on `backend` ("cuda" device bed / "numpy"|"numba" host bed) with the typed hydraulic option `scheme`."""
    from maple.core.backend import to_device, to_device_tree

    from maple_syrup import floating_pond as fp
    from maple_syrup import floating_soil_layers_cuda as fcu
    from maple_syrup import native_floating_soil as nfs
    from maple_syrup.pond_event import PondEvent
    from maple_syrup.rainfall import constant_rainfall
    from maple_syrup.sediment_physics import plot1_sediment_parameters
    from maple_syrup.splash import splash_parameters

    z = ph.plane() if surface is None else surface
    bed, ctx = ph.make_bed(z, depth=depth, mobile=mobile, spec=spec, n_voxels=n_voxels)
    topo = ph.make_topology(bed, [], allow_closed=True) if closed else ph.make_topology(bed, ph.east_outlets(*z.shape) if outlets is None else outlets, drop=0.02, active=mask)
    if backend == "cuda":
        from dataclasses import replace

        cp = cupy()
        dbed = to_device_tree(bed, cp)
        dctx = replace(ctx, initial_available_fraction=to_device(ctx.initial_available_fraction, cp))
        owner = nfs.initialize_native_floating_soil(native_bed(dbed, dctx, mask), config(backend="cuda", bottom=bottom, **cfg_kw), initial_relative_saturation=saturation)
        vert = fp.FloatingPondVertical(owner, available_bytes_fn=fcu.device_reader(cp), reserve_bytes=reserve_bytes)
        xp = cp
        bed_use, ctx_use = dbed, dctx
    else:
        owner = nfs.initialize_native_floating_soil(native_bed(bed, ctx, mask), config(backend=backend, bottom=bottom, **cfg_kw), initial_relative_saturation=saturation, available_bytes_fn=AVAIL)
        vert = fp.FloatingPondVertical(owner, available_bytes_fn=AVAIL)
        xp, bed_use, ctx_use = np, bed, ctx
    sp = splash_parameters(np.linspace(0.4, 3.0, NC), xp=xp) if splash else None
    ev = PondEvent(ctx_use, None, plot1_sediment_parameters(xp=xp), constant_rainfall(0.0, end_s, rain_mm_h), topo, control=control(scheme, backend, max_dt_s), policy=policy, splash=sp, floating_vertical=vert)
    return ev, ev.initial_state(bed_use, vert.initial_soil_water()), bed_use, ctx_use, vert, owner


def bucket(scheme, *, backend="cuda", surface=None, depth=0.003, rain_mm_h=100.0, end_s=100.0, splash=False, ksat=0.0, max_dt_s=0.2, spec=None, outlets=None, mask=None):
    """`(event, state)` of the BUCKET column on `backend` with the typed option."""
    from maple_syrup.rainfall import constant_rainfall

    be = SimpleNamespace(hydraulics=backend, xp=cupy() if backend == "cuda" else np)
    xp = be.xp
    z = ph.plane() if surface is None else surface
    bed, ctx = ph.make_bed(z, depth=depth, xp=xp, spec=spec)
    topo = ph.make_topology(bed, ph.east_outlets(*z.shape) if outlets is None else outlets, drop=0.02, active=mask)
    ev = ph.make_event(bed, ctx, topo, backend=be, schedule=constant_rainfall(0.0, end_s, rain_mm_h), splash=splash, ksat=ksat, control=control(scheme, backend, max_dt_s))
    return ev, ph.initial(ev, bed, xp), bed, ctx


def north_plane(ny=4, nx=3, drop=0.02, base=0.20):
    """Surface falling NORTH (rows increase downhill toward the last row)... row 0 is south; the plane falls toward row ny-1 so the y faces carry the flow."""
    rows = np.arange(ny, dtype=np.float64)[:, None]
    return base + drop * (ny - 1 - rows) + np.zeros((1, nx))


def north_outlets(ny, nx):
    return [(ny - 1, c, 1, 0) for c in range(nx)]


def run(ev, st, n, rate=RAIN, dt=0.2):
    for _ in range(n):
        st = ev.step(st, rate, dt).state
    return st


def fields(ev, st, vert=None):
    out = {"depth": host(st.hydraulic.depth_m), "soil": host(st.hydraulic.soil_water_m), "qx": host(st.hydraulic.qx_m2_s), "qy": host(st.hydraulic.qy_m2_s),
           "mobile": host(st.bed.water.mobile_mass_by_cell_class_kg), "active_layer": host(st.bed.active_layer.mass_kg)}
    if vert is not None:
        p = vert.current_payload(st.hydraulic.soil_water_m)
        out.update(W=host(p.state.water_m), J=host(p.history.wetting_m), I=host(p.history.cumulative_intake_m), D=host(p.depth_m))
    return out


def assert_close(cpu, gpu):
    """The existing contracts, not widened: soil water/history rtol 2e-12 atol 1e-14; hydraulics and sediment rtol 1e-9 atol 1e-12."""
    for k in ("W", "J", "I"):
        if k in cpu:
            np.testing.assert_allclose(gpu[k], cpu[k], rtol=2e-12, atol=1e-14, err_msg=k)
    if "D" in cpu:
        assert gpu["D"].tobytes() == cpu["D"].tobytes(), "canonical depth must be bitwise"
    for k in ("depth", "soil", "qx", "qy", "mobile", "active_layer"):
        np.testing.assert_allclose(gpu[k], cpu[k], rtol=1e-9, atol=1e-12, err_msg=k)


def digest(fd):
    import hashlib

    h = hashlib.sha256()
    for k in sorted(fd):
        h.update(k.encode() + np.ascontiguousarray(fd[k]).tobytes())
    return h.hexdigest()


def assert_original_contract(cpu, gpu):
    """The ORIGINAL numeric contract of the instructions on every field (soil water/history rtol 2e-12 atol 1e-14; surface depth, face flux, bed and mobile rtol 1e-9 atol 1e-12). The canonical depth `D` is compared at the
    sediment/bed contract (1e-9/1e-12) and its bitwise status is RECORDED by the caller, not asserted (a one-ulp hydraulic difference changes the eroded mass, hence D, by a few ulp)."""
    for k in ("W", "J", "I"):
        if k in cpu:
            np.testing.assert_allclose(gpu[k], cpu[k], rtol=2e-12, atol=1e-14, err_msg=k)
    for k in ("depth", "soil", "qx", "qy", "mobile", "active_layer") + (("D",) if "D" in cpu else ()):
        np.testing.assert_allclose(gpu[k], cpu[k], rtol=1e-9, atol=1e-12, err_msg=k)


def own_bed_canonical_depth(ev, st, vert, backend):
    """INDEPENDENT canonical depth of ALL cells read from THIS state's actual native bed on the SAME backend (never the payload itself): CPU = `native_floating_soil.read_canonical_depth` over a `NativeBed` wrapper of
    the CURRENT `state.bed` and the owner's config; CUDA = `floating_pond_cuda.dense_canonical_depth(vertical, state.bed, event.context, all flat cells)`. Returns a host float64 `(N,)` array."""
    ny, nx = ev.shape
    N = ny * nx
    if backend == "cuda":
        from maple_syrup import floating_pond_cuda as fpc

        cp = cupy()
        return host(fpc.dense_canonical_depth(vert, st.bed, ev.context, cp.arange(N, dtype=np.int64)))
    from maple_syrup import native_floating_soil as nfs

    ctx = ev.context
    nb = nfs.NativeBed(st.bed.voxel_column, st.bed.active_layer, ctx.geometry, ctx.grain_classes, ctx.mass_resolution_kg, np.ones((ny, nx), bool))
    return nfs.read_canonical_depth(nb, vert.config, np.arange(N, dtype=np.int64), np.zeros(N), available_bytes_fn=AVAIL)


def assert_payload_depth_is_the_own_bed_canonical_depth(ev, st, vert, backend):
    """Payload `D` must be BITWISE the canonical depth of this state's own native bed on the same backend, for every active cell (untouched cells included)."""
    payload_d = host(vert.current_payload(st.hydraulic.soil_water_m).depth_m).reshape(-1)
    ref = own_bed_canonical_depth(ev, st, vert, backend)
    active = np.ones(ref.shape, bool)
    assert payload_d[active].tobytes() == ref[active].tobytes(), f"payload canonical depth differs from the own native bed: max |diff| {float(np.abs(payload_d - ref).max())!r}"
    return float(np.abs(payload_d - ref).max())
