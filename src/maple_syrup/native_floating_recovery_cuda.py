"""N1: the CUDA staging half of `native_floating_soil.initialize_native_floating_soil_from_saved_state` (legacy PHYSICAL recovery of a saved accepted W/J/I). Written WITHOUT a GPU: nothing here was executed on a device.

This module MINTS NOTHING and owns no capability: the owning public API in `native_floating_soil` calls `preflight_cuda` BEFORE the unchanged cold initialization and `stage_cuda` after it, and performs the mint itself.
No initialization, property, reconcile or kernel code is copied or altered here; the two physical arrays are built only by the public native factories.

* `preflight_cuda`: the CURRENT device is gated FIRST (before any reader, metadata read of device data or transfer); then the bed metadata/packing (`nfs._check_bed`), the device of every native bed array
  (`native_floating_soil_cuda._check_devices`), the EXACT metadata of the saved arrays (resident CuPy float64, C-contiguous, `W (L, N)`, `J (N,)`, `I (N,)`, on the gated device; a host array, a scalar history, another
  dtype/shape/device are typed refusals: no implicit transfer), and ONE composed two-pool admission: the accepted initialization model (`estimate_cuda_memory(None, bed, ...)`) plus the recovery terms
  (`recovery_terms_cuda`). Host and device pools are never summed; each reserve is counted once by the shared `fcu.admit`.
* `stage_cuda`: the owner's device is gated again; `floating_soil_layers.floating_continued_state` validates the saved water ON THE DEVICE against the column of the CURRENT canonical depth (resident state check: finite,
  `>= 0`, capacity, rock slots exactly 0; ONE 32-byte packet) and owns a private device-to-device copy; `floating_matrix_infiltration.floating_matrix_history` validates J and I on the device (finite, `>= 0` on every
  cell; one 8-byte diagnostic each) and owns private copies. The copies are then proven BITWISE equal to the saved arrays and non-aliasing (per layer `uint64` views: an N-byte device temporary and ONE counted 1-byte
  read per row). No host mirror of W/J/I exists at any point.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from maple_syrup import floating_matrix_infiltration as fm
from maple_syrup import floating_soil_layers as fsl
from maple_syrup import floating_soil_layers_cuda as fcu
from maple_syrup import native_floating_soil_cuda as ncuda

__all__ = ["preflight_cuda", "recovery_terms_cuda", "stage_cuda"]


def _nfs():
    from maple_syrup import native_floating_soil as nfs

    return nfs


def recovery_terms_cuda(n_layers: int, n_cells: int) -> dict:
    """Payload bytes the recovery adds ON TOP of the cold initialization model (whose own cold W/state/history stay live until the end of the call). DEVICE: the recovered state's private copy (`state_copy` outputs) and
    its resident check packet, the two history copies and their diagnostics (`history` outputs + scratch) and one N-byte comparison temporary. HOST: the check/diagnostic packets and the `L + 2` counted 1-byte verdicts
    (8 bytes each as host scalars)."""
    from maple_syrup import floating_matrix_infiltration_cuda as fmc

    L, N = int(n_layers), int(n_cells)
    copy = fcu.operation_terms("state_copy", L, N)
    check = fcu.operation_terms("state_check", L, N)
    hist = fmc.operation_terms("history", L, N)
    device = int(copy["outputs"]) + int(check["scratch"]) + int(hist["outputs"]) + int(hist["scratch"]) + N
    host = int(check["host"]) + int(hist["host"]) + 8 * (L + 2)
    return {"device": device, "host": host}


def _saved_array(cp: Any, dev: int, name: str, a: Any, shape: tuple) -> None:
    nfs = _nfs()
    if type(a) is not cp.ndarray or a.dtype != cp.float64 or not a.flags.c_contiguous or tuple(int(n) for n in a.shape) != shape:
        raise nfs.NativeFloatingError(f"{name} must be exactly a resident C-contiguous float64 CuPy array of shape {shape} for the cuda owner (no host array, scalar, other dtype or implicit transfer)")
    if int(a.device.id) != dev:
        raise nfs.NativeFloatingError(f"{name} lives on device {int(a.device.id)} but the current device is {dev}; no implicit transfer")


def preflight_cuda(bed: Any, config: Any, *, water_m: Any, wetting_m: Any, cumulative_intake_m: Any, quota: dict, batch_cells: Any) -> dict:
    """Gate, metadata and the composed two-pool admission of a CUDA saved-state recovery (module docstring). Returns the scalar plan; allocates, reads and transfers nothing."""
    nfs = _nfs()
    cp = fcu._rc().require_cuda()
    dev = fcu.gate_device(cp, None)  # the CURRENT device before anything else
    N, _V, _K, C = nfs._check_bed(bed, config)
    ncuda._check_devices(bed, dev)
    L = int(config.layers.n_layers)
    for name, a, shape in (("water_m", water_m, (L, N)), ("wetting_m", wetting_m, (N,)), ("cumulative_intake_m", cumulative_intake_m, (N,))):
        _saved_array(cp, dev, name, a, shape)
    model = ncuda.estimate_cuda_memory(None, bed, config, batch_cells=batch_cells, reserve_bytes=quota["reserve_bytes"], host_reserve_bytes=quota["host_reserve_bytes"])
    extra = recovery_terms_cuda(L, N)
    device_payload = int(model["device_payload_bytes"]) + extra["device"]
    host_payload = int(model["host_payload_bytes"]) + extra["host"]
    fcu.admit(cp, dev, device_payload, host_payload, quota, "native floating CUDA saved-state recovery")  # adds each pool's reserve (and the host allowance) exactly once
    return {"n_cells": int(N), "n_active": int(C), "device_id": int(dev), "device_required_bytes": device_payload + fcu._count(quota["reserve_bytes"], "reserve_bytes"),
            "host_required_bytes": host_payload + fcu.PY_ALLOWANCE_BYTES + fcu._count(quota["host_reserve_bytes"], "host_reserve_bytes")}


def _same_bits(cp: Any, a: Any, b: Any) -> bool:
    """Exact bit equality of two resident float64 rows of one shape: an N-byte device temporary and ONE counted 1-byte read."""
    from maple.core.backend import to_host

    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    return bool(np.asarray(to_host(cp.array_equal(a.view(cp.uint64), b.view(cp.uint64)))))


def stage_cuda(cold: Any, *, water_m: Any, wetting_m: Any, cumulative_intake_m: Any, t_s: float, quota: dict) -> tuple:
    """`(state, history)` of the recovered owner on the cold owner's column/operator (module docstring). Pure with respect to the saved arrays and the cold owner; a refusal returns nothing."""
    from maple.core.backend import arrays_share_memory

    nfs = _nfs()
    cp = fcu._rc().require_cuda()
    fcu.gate_device(cp, cold.column.device_id)  # the owner's device must still be the CURRENT device
    state = fsl.floating_continued_state(cold.column, water_m, t_s, **quota)
    hist = fm.floating_matrix_history(cold.matrix_op, wetting_m=wetting_m, cumulative_intake_m=cumulative_intake_m, **quota)
    for name, src, own in (("water_m", water_m, state.water_m), ("wetting_m", wetting_m, hist.wetting_m), ("cumulative_intake_m", cumulative_intake_m, hist.cumulative_intake_m)):
        if own is src or arrays_share_memory(own, src):
            raise nfs.NativeFloatingError(f"internal: the recovered {name} aliases the caller's saved array (the owner must hold a private device copy)")
        rows = ((own, src),) if own.ndim == 1 else ((own[k], src[k]) for k in range(int(own.shape[0])))
        for a, b in rows:
            if not _same_bits(cp, a, b):
                raise nfs.NativeFloatingError(f"internal: the recovered {name} is not bitwise the saved {name}")
    return state, hist
