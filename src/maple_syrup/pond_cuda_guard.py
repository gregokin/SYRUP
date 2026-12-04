"""Shared guards of the two CUDA pond solvers (Correction 2): per-array device METADATA checks before any reduction or raw-pointer kernel, the optional memory quota of the standalone/bucket constructors, and the
counted cold upload helper. Importing this module never imports CuPy.

Metadata gate. `check_array` verifies, in this order and BEFORE any array reduction, operation or kernel launch: the exact CuPy array type, dtype, shape, C-contiguity and the ACTUAL `array.device.id` against the
solver's device. A violation is a typed refusal raised by the caller's error class; nothing is read from the device, no peer access or migration is attempted, and no CUDA error is used as validation. The
decision itself (`metadata_problem`) is a pure function of attributes so a metadata-only tamper control can test it without a second physical GPU. NOT implemented (documented limit): content fingerprints of the
static device tables (they would need a whole-table host transfer; the existing CUDA router fingerprints are of the same metadata kind: pointer, shape, dtype).

Admission. `quota_of` builds the `fcu.admit` quota dict (device and host readers, reserves, optional budgets; the real default readers apply when a reader is None). `admit` calls the existing
`floating_soil_layers_cuda.admit` (current device FIRST, device and host pools separately, reserves counted once, 64 KiB interpreter allowance on the host side) BEFORE any owned allocation.
"""
from __future__ import annotations

from typing import Any

import numpy as np

QUOTA_KEYS = ("available_bytes_fn", "reserve_bytes", "host_available_bytes_fn", "host_reserve_bytes", "memory_budget_bytes", "host_memory_budget_bytes")


def metadata_problem(array: Any, *, dtype: Any, shape: tuple | None, device_id: int) -> str | None:
    """None when the array's dtype, shape, C-contiguity and device id are the required ones, else the first violation (pure attribute reads; no device access)."""
    if np.dtype(array.dtype) != np.dtype(dtype):
        return f"dtype {np.dtype(array.dtype).name}, required {np.dtype(dtype).name}"
    if shape is not None and tuple(array.shape) != tuple(shape):
        return f"shape {tuple(array.shape)}, required {tuple(shape)}"
    if not array.flags.c_contiguous:
        return "not C-contiguous"
    dev = int(array.device.id)
    if dev != int(device_id):
        return f"lives on CUDA device {dev}, the solver's device is {int(device_id)} (no peer access or migration)"
    return None


def check_array(cp: Any, array: Any, name: str, *, dtype: Any, shape: tuple | None, device_id: int, error: type[Exception]) -> None:
    """Typed refusal BEFORE any operation on `array` (see the module docstring)."""
    if type(array) is not cp.ndarray:
        raise error(f"{name} must be an exact cupy.ndarray, got {type(array).__name__} (refused before any kernel or reduction)")
    problem = metadata_problem(array, dtype=dtype, shape=shape, device_id=device_id)
    if problem is not None:
        raise error(f"{name}: {problem} (refused before any kernel or reduction)")


def quota_of(**kw: Any) -> dict:
    """The admission quota of a standalone/bucket constructor; unknown keys are refused, absent readers mean the real default readers."""
    bad = set(kw) - set(QUOTA_KEYS)
    if bad:
        raise TypeError(f"unknown quota argument(s) {sorted(bad)}; allowed {QUOTA_KEYS}")
    return {k: kw.get(k, 0 if k.endswith("reserve_bytes") else None) for k in QUOTA_KEYS}


def admit(cp: Any, device_id: int, device_bytes: int, host_bytes: int, quota: dict | None, what: str) -> int:
    """Gate the device, then admit the DEVICE and HOST requirements from their own readers (reserves once) BEFORE any owned allocation. Raises the existing floating memory/soil errors."""
    from maple_syrup import floating_soil_layers_cuda as fcu

    return fcu.admit(cp, device_id, int(device_bytes), int(host_bytes), quota_of(**(quota or {})), what)


def to_device_counted(cp: Any, host_array: np.ndarray, dtype: Any) -> Any:
    """A COLD upload through MAPLE's counted `to_device` (visible to the transfer counters), with the dtype fixed and asserted (raw-pointer kernels read it as that type)."""
    from maple.core.backend import to_device

    arr = np.ascontiguousarray(host_array, dtype=dtype)
    out = to_device(arr, cp)
    if out.dtype != np.dtype(dtype) or not out.flags.c_contiguous:
        raise TypeError(f"counted upload produced {out.dtype}, required {np.dtype(dtype).name} contiguous")
    return out


def precheck_bucket_params(params: Any, topology: Any, *, error: type[Exception]) -> Any:
    """Cold validation of the BUCKET `ColumnParameters` BEFORE any owned static allocation and before any read: class, namespace, then the metadata (exact CuPy type, dtype, shape, C-contiguity, ACTUAL device id)
    of every parameter array including the active mask; only then is the mask read, through MAPLE's counted `to_host`, and compared with the topology's. Returns the CuPy module. Scope: this guards the INPUT
    parameters only; the legacy `hydrology_cuda.prepare_cuda_hydrology` context and the column stage's own temporaries remain outside the declared surface admission (no whole-bucket memory bound is claimed)."""
    from maple.core.backend import to_host

    from maple_syrup import routing_cuda
    from maple_syrup.infiltration import ColumnParameters

    if not isinstance(params, ColumnParameters):
        raise error("the CUDA bucket solver needs ColumnParameters")
    cp = routing_cuda._cupy()
    if params.xp is not cp:
        raise error("the CUDA bucket solver needs CuPy ColumnParameters (params.xp is not the CuPy module)")
    did = routing_cuda._current_device_id(cp)
    shape = tuple(topology.shape)
    for name in ("ksat_m_per_s", "suction_m", "drainage_parameter", "theta_sat", "soil_thickness_m", "storage_max_m"):
        check_array(cp, getattr(params, name), f"params.{name}", dtype=np.float64, shape=shape, device_id=did, error=error)
    if params.lambda_m_per_s is not None:
        check_array(cp, params.lambda_m_per_s, "params.lambda_m_per_s", dtype=np.float64, shape=shape, device_id=did, error=error)
    check_array(cp, params.active_mask, "params.active_mask", dtype=np.bool_, shape=shape, device_id=did, error=error)
    if not np.array_equal(np.asarray(to_host(params.active_mask)), np.asarray(topology.active)):
        raise error("column and topology shape/active mask must match")
    return cp
