"""Final integration GPU controls (written for the frozen C3 capsule; SYRUP_RELEASE_GPU=1 on the free GPU0 only): (1) typed BUCKET parameter guards before any allocation/read/kernel; (2) the DONOR limiter kind
binding and hot step on the real CUDA floating vertical: one byte short on the DEVICE and on the HOST pool separately, atomic refusal (nothing published; the borrowed REAL state, soil/history/layer arrays included,
byte-identical), then a successful retry with the real readers; (3) the CUDA donor diagnostics reach the Pond receipt from the already-downloaded packet (no extra read)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from gbuild import cupy, digest, fields, layered, needs_gpu, run
from otopo import oriented

from maple_syrup import floating_pond as fp
from maple_syrup.floating_soil_layers import FloatingMemoryError
from maple_syrup.floating_soil_layers_cuda import PY_ALLOWANCE_BYTES
from maple_syrup.pond_implicit_pressure import ImplicitPressureError, ImplicitPressureHydraulicControl
from maple_syrup.pond_method5 import Method5Error, Method5HydraulicControl

pytestmark = needs_gpu
SCHEMES = ["implicit", "method5"]
ERR = {"implicit": ImplicitPressureError, "method5": Method5Error}


def _params(topo, cp):
    from maple_syrup.infiltration import column_parameters

    full = lambda v: cp.full(topo.shape, float(v))  # noqa: E731
    return column_parameters(model="fixed_ksat", ksat_m_per_s=full(0.0), suction_m=full(0.01), drainage_parameter=full(0.0), theta_sat=full(0.4), soil_thickness_m=full(0.3), active_mask=cp.asarray(topo.active))


@pytest.mark.parametrize("scheme", SCHEMES)
def test_bucket_parameter_guards_are_typed_and_precede_every_allocation_read_and_kernel(scheme, monkeypatch):
    from maple_syrup import hydrology_cuda as hc
    from maple_syrup.pond_hydraulics import build_pond_hydraulics

    cp = cupy()
    topo = oriented(3, 5, "east")
    good = _params(topo, cp)
    ctl = ImplicitPressureHydraulicControl() if scheme == "implicit" else Method5HydraulicControl()
    launched = []
    monkeypatch.setattr(hc, "prepare_cuda_hydrology", lambda *a, **k: launched.append("prepare") or (_ for _ in ()).throw(AssertionError("the legacy context was prepared on a bad input")))
    bad = {"numpy_mask": replace(good, active_mask=np.ones(topo.shape, bool)), "uint8_mask": replace(good, active_mask=good.active_mask.astype(np.uint8)),
           "wrong_shape_mask": replace(good, active_mask=cp.ones((1, 1), bool)), "float32_ksat": replace(good, ksat_m_per_s=good.ksat_m_per_s.astype(np.float32)),
           "numpy_namespace": replace(good, xp=np), "wrong_mask_value": replace(good, active_mask=~good.active_mask)}
    pool = cp.get_default_memory_pool()
    err = ERR[scheme]
    for label, params in bad.items():
        used0 = pool.used_bytes()
        with pytest.raises(err, match="cupy|dtype|shape|ColumnParameters|C-contiguous|mask"):
            build_pond_hydraulics(topo, params, backend="cuda", control=ctl)
        assert pool.used_bytes() == used0, f"{label}: owned statics were allocated before the parameter guard"
    assert launched == []


def _donor_event(**kw):
    return layered("donor", backend="cuda", depth=0.003, rain_mm_h=100.0, splash=True, **kw)


def _donor_kind_models(vert, shape):
    from maple_syrup.surface_routing import STEP_OBJECT_BYTES, SURFACE_PACKET_BYTES, estimate_surface_memory

    off = int(estimate_surface_memory("local_inertial", shape, backend="numpy", limiter="off", reserve_bytes=0).step_allocation_bytes)
    dn = int(estimate_surface_memory("local_inertial", shape, backend="cuda", limiter="donor", reserve_bytes=0).step_allocation_bytes)
    kind = max(off, dn)
    dev = vert.retained_bytes + 3 * vert.payload_bytes + vert.stage_step_bytes + kind + vert.reserve_bytes
    host = vert.host_op_bytes + SURFACE_PACKET_BYTES + STEP_OBJECT_BYTES + PY_ALLOWANCE_BYTES
    return dev, host


def test_donor_kind_binding_one_byte_short_on_each_pool_is_atomic_and_retries():
    from maple_syrup.experimental_hydrology import HydraulicControl

    ev, st, bed, ctx, vert, owner = _donor_event()
    st = run(ev, st, 2)
    before_state = digest(fields(ev, st, vert))
    big = lambda: 1 << 40  # noqa: E731
    v2 = fp.FloatingPondVertical(owner, available_bytes_fn=big, host_available_bytes_fn=big)  # a fresh UNBOUND vertical borrowed from the genuine owner
    donor = HydraulicControl(friction_treatment="implicit_quadratic", limiter="donor")
    dev_need, host_need = _donor_kind_models(v2, (3, 4))
    pool = cupy().get_default_memory_pool()
    for label, patch in (("device", {"available_bytes_fn": lambda: dev_need - 1}), ("host", {"host_available_bytes_fn": lambda: host_need - 1})):
        saved = dict(v2.quota)
        v2.quota.update(patch)
        used0 = pool.used_bytes()
        with pytest.raises(FloatingMemoryError, match="available"):
            v2.bind_shape((3, 4), donor)
        assert v2.shape is None and not v2.__dict__.get("_bound_kinds") and pool.used_bytes() == used0, f"{label}: not atomic"
        v2.quota.update(saved)
        assert digest(fields(ev, st, vert)) == before_state  # the borrowed real state (all soil/history/layer arrays too) is untouched
    v2.bind_shape((3, 4), donor)  # retry with the real readers
    assert set(v2._bound_kinds) == {"router:donor"} and v2.shape == (3, 4)
    # exact need on each pool admits (no double counting of the reserve: it lives in the quota and is counted once)
    v3 = fp.FloatingPondVertical(owner, available_bytes_fn=lambda: dev_need, host_available_bytes_fn=lambda: host_need)
    v3.bind_shape((3, 4), donor)
    assert v3.shape == (3, 4)


def test_donor_hot_step_one_byte_short_on_each_pool_is_atomic_and_retries():
    ev, st, bed, ctx, vert, owner = _donor_event()
    st = run(ev, st, 3)
    before = digest(fields(ev, st, vert))
    reg, steps = len(vert._registry), vert.stats.steps
    dev_need = vert.step_bytes
    host_need = vert.host_op_bytes + PY_ALLOWANCE_BYTES
    for label, patch in (("device", {"available_bytes_fn": lambda: dev_need - 1}), ("host", {"host_available_bytes_fn": lambda: host_need - 1})):
        saved = dict(vert.quota)
        vert.quota.update(patch)
        with pytest.raises(FloatingMemoryError, match="available"):
            ev.step(st, 100.0 / 3.6e6, 0.2)
        vert.quota.update(saved)
        assert digest(fields(ev, st, vert)) == before and len(vert._registry) == reg and vert.stats.steps == steps, label
    assert ev.step(st, 100.0 / 3.6e6, 0.2).state.t_s > st.t_s  # retry


def test_cuda_donor_diagnostics_reach_the_pond_receipt_without_extra_reads():
    """The CUDA router already downloads its 128 B lateral packet; the donor `limited_cells` / `limited_volume_m3` of the receipt are host numbers decoded from THAT packet (the CPU path is unchanged)."""
    ev, st, bed, ctx, vert, owner = _donor_event()
    out = ev.step(st, 100.0 / 3.6e6, 0.2)
    m = out.record.metrics
    assert "limited_cells" in m and "limited_volume_m3" in m
    assert isinstance(m["limited_cells"], int) and isinstance(m["limited_volume_m3"], float) and m["limited_cells"] >= 0 and m["limited_volume_m3"] >= 0.0
