"""N2: the native ACCEPTED-BOUNDARY checkpoint of a bare Dense CUDA floating lineage. AUTHOR-WRITTEN, NOT RUN ON A DEVICE (Root qualifies it on hardware). Importing this module never imports CuPy.

PROFILE `maple-syrup-accepted-boundary-checkpoint/1-cuda` is a NEW named file profile. It is NOT a variant of the historical H0 held-context, `/7 /8`, continued-origin or lifecycle `/2-cuda` profiles: none of their
codecs, schemas, validators, defaults or refusals is touched, read or written here, and they keep refusing `property_mode="supplied_final"` and a changed outlet identity. No `VerifiedRestore`, `VerifiedFloatingInputsCuda`
or other token of an old profile is produced; no old file is rewritten; `start_wind_boundary` (the dry-only start) is never called.

WHAT A FILE HOLDS (one directory, published atomically, manifest sealed LAST)
  accepted_boundary_checkpoint.json   strict closed manifest: profile/schema, caller identity, the SOURCE PAIR of the imported packages, the CUDA kernel/ABI descriptor, the CuPy build / CUDA runtime / device class,
                                      dimensions, the complete native config record, the root identities, the bed holder census, the routing record (current topology statics + digests, the ORIGINAL topology's digests,
                                      the closure history), the lifecycle head record (role, seq, clock, lifetime ledger, provenance), the `WindContext.record()`, array tables, file table, a closed native receipt.
  native_bed.npz                      the FULL native bed: every array field of the actual MAPLE `VoxelColumnState` / `ActiveLayerState` / `SedimentAvailabilityState` / `WaterState` (field census of the bound dataclasses;
                                      scalars in the manifest) and the ledger + committed topography through the accepted `pond_checkpoint._native_encode` (all scalar fields incl. `last_commit_time_s`, `commit_count`,
                                      `largest_residual_kg`).
  boundary_state.npz                  the complete `NativeFloatingConfig` arrays (incl. every override map: `supplied_final` is preserved exactly), the root column's RAW field-capacity / saturation maps in their own
                                      layout, the sealed host mask / edges / canonical depth D, Ks, the CURRENT W `(L, N)`, J, I, the face fluxes, the held routing source, the current topology's full source / mask /
                                      friction and the full true `PondDatum`.

SAVE (`save_accepted_boundary_checkpoint_cuda`): strict metadata arguments and the head's eligibility (genuine complete bare `Boundary`: no Occurrence, DailyHold, pending recession, pending/matched storm, cursor,
vegetation, preferential operator, Windowed bed: explicit refusals before any mutation) -> the CURRENT-device gate FIRST (before any reader or array) -> the live `WindContext` proof and the original/current outlet relation
(metadata) -> path checks -> ONE two-pool admission from metadata -> the cold native carrier (a PRIVATE vertical from the root, the caller's static factory, the actual `PondEvent.continued_state`: the ONLY caller callback,
before every validation below) -> head re-check -> the native bed validators at the boundary clock, the already-committed predicate, the canonical-depth check, bitwise host/device record checks, the rebuilt-topology
digests, the lifecycle water identity -> ONE cold chunked counted download -> staged files, audits, fsync, sealed manifest, directory fsync, atomic no-replace publication, parent fsync. A save never moves the head,
integrates, commits, reroutes, resets or advances a clock; a failure publishes nothing and leaves the source untouched.

LOAD (`load_accepted_boundary_checkpoint_cuda`): `expected_manifest_sha256` is REQUIRED. Strict metadata arguments -> the CURRENT-device gate FIRST (the caller's `expected_device_id`) -> explicit two-pool quota -> stage-0
admission of the manifest read -> strict bounded manifest, closed keys, seal == expected, profile, identity, SOURCE PAIR, kernel/ABI descriptor, runtime/device class, analytic array tables -> the composed two-pool admission
-> file hashes, ZIP central-directory and `.npy` header audits (stored members only, bounded count and bytes) -> bounded `np.load` -> the native config through `native_floating_config` (sha reproduced, `supplied_final`
included) -> the root column / operator through `native_floating_soil_cuda._device_column` / `_device_op` (content identities reproduced exactly: no texture, provider or property recalculation) -> W through
`floating_continued_state`, J/I through `floating_matrix_history` -> the bed through the actual MAPLE dataclass constructors and `pond_checkpoint._native_decode`, placed by MAPLE's counted `to_device_tree` -> the current
topology through the actual `build_pond_topology` with the stored generation (digests compared) and the ORIGINAL relation re-checked against the caller's independently supplied generation-0 topology -> the native bed
validators and the already-committed predicate at the saved clock -> the wind-record pre-check -> `floating_event_lifecycle.restore_accepted_boundary_lineage` (the OWNING factory: root minted, the native
`continued_state` carrier, the codec's canonical-depth / descriptor / post-factory integrity callback, the Boundary minted, the fresh lineage's head installed LAST) -> `restore_wind_context_cuda`.

ROUTING RULE. The file stores the CURRENT topology (source, mask, friction, dx, nodata, outlets, fixed exterior face elevations, generation, digests), the held source and the datum. The ORIGINAL generation-0 topology is
never stored as arrays and never substituted by the carried one: the caller supplies it and it must satisfy, at save and at load: shape / dx / nodata / mask / friction bitwise equal; current outlets a subset of the
original's; every surviving face's fixed exterior elevation bitwise the original's; the removed faces exactly the union of the closure history's `closed_faces`; `datum.initial_full_m` bitwise the original source. Closed
faces never reopen (the established close-only policy; no new boundary rule is introduced here).

LIMITS (stated, not hidden): same device id, device class, CUDA runtime and CuPy build as the writer; the fixed native device layouts (`_device_column`: scalar residual, cell FC/SAT, shared interface); scalar vegetation
law; scalar holder fields are restored as plain Python scalars of equal value; no pending storm / recession / day / vegetation / preferential / Windowed state; no scheduler envelope (the caller's) and no legacy NPZ import.
MEMORY: declared payload arithmetic from metadata (both pools, reserves and the 64 KiB allowance counted once by `fcu.admit`); the vertical / column / operator factories keep their own nested admissions. Transfers are the
cold chunked `d2h` of every saved array at save, and MAPLE's counted `to_device` / `to_device_tree` plus two bounded streamed integrity passes at load. Nothing here runs per step."""
# ruff: noqa: BLE001  (a native failure inside a validation stage becomes one typed refusal of this container; memory errors keep their own class)
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import stat
import tempfile
import weakref
from pathlib import Path
from typing import Any

import numpy as np

from maple_syrup import floating_event_lifecycle as lc
from maple_syrup import pond_checkpoint as pc
from maple_syrup.checkpoint import DEFAULT_MAX_CHECKPOINT_BYTES

__all__ = ["ARRAY_FILES", "MANIFEST_KEYS", "MANIFEST_NAME", "PROFILE", "RECEIPT_KEYS", "RECEIPT_SCHEMA", "SCHEMA", "AcceptedBoundaryCheckpointError", "AcceptedBoundaryImage", "AcceptedBoundaryRestore",
           "accepted_boundary_load_need_bytes_cuda", "capture_accepted_boundary_image_cuda", "load_accepted_boundary_checkpoint_cuda", "read_accepted_boundary_manifest", "restore_accepted_boundary_image_cuda",
           "save_accepted_boundary_checkpoint_cuda"]

PROFILE = "maple-syrup-accepted-boundary-checkpoint/1-cuda"
SCHEMA = "maple_syrup.accepted_boundary_checkpoint.cuda.v1"
RECEIPT_SCHEMA = "maple_syrup.accepted_boundary_checkpoint_receipt.cuda.v1"
MANIFEST_NAME = "accepted_boundary_checkpoint.json"
BED_NAME = "native_bed.npz"
STATE_NAME = "boundary_state.npz"
ARRAY_FILES = (BED_NAME, STATE_NAME)
IMAGE_KEYS = frozenset({"dims", "config", "root", "bed", "routing", "head", "wind_context"})
MANIFEST_KEYS = IMAGE_KEYS | {"profile", "schema", "identity", "source", "kernel", "runtime", "array_backend", "hydraulic_backend", "bed_storage", "arrays", "files", "receipt", "manifest_sha256"}
RECEIPT_KEYS = frozenset({"schema", "profile", "kind", "n_arrays", "payload_bytes", "admitted_device_bytes", "admitted_host_bytes", "batch_cells", "transfers", "scope"})
RUNTIME_KEYS = frozenset({"cupy", "cuda_runtime", "device_name", "compute_capability"})
MAX_MANIFEST_BYTES = 16 * 1024**2
MAX_ARRAYS = 512
MAX_CLOSURE_BYTES = 4 * 1024**2
MAX_BATCH_CELLS = 1 << 20
BUFFER_BYTES = (1 << 20) + (1 << 16)
COLD_ALLOWANCE_BYTES = 3 * 1024**2
SCOPE = "bare Dense CUDA accepted boundary; cold carrier only; no integration, commit, reroute, reset or clock advance; no pending storm/recession/day, vegetation, preferential or Windowed state"
_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,63}$")
_HOLDERS = (("voxel_column", "vox", "maple.core.types.voxel", "VoxelColumnState"), ("active_layer", "act", "maple.core.types.active_layer", "ActiveLayerState"),
            ("sediment_availability", "avl", "maple.core.types.sediment_availability", "SedimentAvailabilityState"), ("water", "wat", "maple.core.types.water", "WaterState"))
_CFG_SCALARS = ("bulk_density_kg_m3", "theta_residual", "theta_evaporation_stress", "evaporation_factor", "matrix_conductivity_m_s", "matrix_suction_m", "matrix_vegetation_factor", "initial_wetting_m",
                "initial_cumulative_intake_m", "latent_saturated_conductivity_m_s")
_CFG_OPTIONAL = ("matrix_conductivity_m_s", "latent_saturated_conductivity_m_s")
_CFG_ARRAYS = (("cfg_grain_texture", "grain_texture"), ("cfg_organic_matter_percent", "organic_matter_percent"), ("cfg_latent_theta_field_capacity", "latent_theta_field_capacity"),
               ("cfg_latent_theta_saturation", "latent_theta_saturation"), ("cfg_diffusivity_m2_s", "diffusivity_m2_s"))
_OVERRIDE_PREFIX = "cfg_override__"
_CLOSURE_REQUIRED = ("policy", "changed", "closed_faces", "time_s_hex", "generation_before", "generation_after", "topology_before", "topology_after", "source_before", "source_after")
_TOPOLOGY_KEYS = frozenset({"shape", "dx_m_hex", "nodata_hex", "outlets", "exterior_hex", "generation", "identity_sha256", "source_sha256", "topology_sha256", "n_closed_components"})
_ORIGINAL_KEYS = frozenset({"generation", "identity_sha256", "source_sha256", "topology_sha256", "outlets", "exterior_hex"})


class AcceptedBoundaryCheckpointError(lc.LifecycleError):
    """Typed narrow refusal of the accepted-boundary checkpoint (a `LifecycleError`). Raised before anything is published or installed."""


@dataclasses.dataclass(frozen=True, eq=False)
class AcceptedBoundaryImage:
    """TRANSPARENT host image of one accepted boundary (no authority): the closed metadata sections `IMAGE_KEYS` and the two host array tables exactly as a file stores them."""

    meta: dict
    bed_arrays: dict
    state_arrays: dict


@dataclasses.dataclass(frozen=True, eq=False)
class AcceptedBoundaryRestore:
    """Result of a restore: the fresh lineage, its accepted head `Boundary`, the genuine rebuilt `WindContext` and the sealed manifest digest (None for an in-memory image restore)."""

    lineage: Any
    head: Any
    wind_context: Any
    manifest_sha256: Any


# Transparent dataclasses carry no completion authority. Only an unchanged
# genuine capture or an externally authenticated file may enter the owning
# lifecycle restore. These are NEW, process-local, single-use proofs; none of
# the historical restore/capability tokens is fabricated or weakened.
_CAPTURED_IMAGES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_RESTORE_PARTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _image_digest(image: Any) -> str:
    h = hashlib.sha256(pc._json_dumps(image.meta).encode())
    for label, arrays in (("bed", image.bed_arrays), ("state", image.state_arrays)):
        h.update(label.encode())
        for name in sorted(arrays):
            a = arrays[name]
            if type(a) is not np.ndarray or a.dtype.hasobject or not a.flags.c_contiguous:
                _fail("a captured image requires contiguous plain host arrays")
            h.update(pc._json_dumps([name, a.dtype.str, list(a.shape)]).encode())
            raw = memoryview(a).cast("B")
            for offset in range(0, len(raw), BUFFER_BYTES):
                h.update(raw[offset:offset + BUFFER_BYTES])
    return h.hexdigest()


def _parts_digest(cp: Any, parts: Any, bed_context: Any, original: Any) -> str:
    from maple_syrup import floating_wind_handoff_cuda as whc

    # Includes actual host topology/datum/config bytes and every prepared law
    # field, in addition to resident arrays. Cached sha256 fields alone cannot
    # authenticate a host array changed by the caller's event factory.
    return whc._integrity(cp, (parts, bed_context, original))


def _claim_restored_parts(parts: Any) -> Any:
    proof = _RESTORE_PARTS.get(parts)
    if proof is None or proof["claimed"]:
        _fail("accepted-boundary parts have no unused authenticated completion proof")
    proof["claimed"] = True
    return proof


def _consume_restored_parts(parts: Any, proof: Any) -> None:
    if _RESTORE_PARTS.get(parts) is not proof or not proof["claimed"]:
        _fail("the accepted-boundary completion proof is not current")
    try:
        if _parts_digest(proof["cp"], parts, proof["context"], proof["original"]) != proof["digest"]:
            _fail("post-factory integrity failed: restored physical or static state changed; no head was installed")
    finally:
        _RESTORE_PARTS.pop(parts, None)


def _fail(message: str) -> None:
    raise AcceptedBoundaryCheckpointError(message)


@contextlib.contextmanager
def _typed(what: str):
    """Re-type a native refusal of one validation stage as this container's (memory errors keep their own class; the caller's factory is never called inside this scope)."""
    from maple_syrup import subsurface as ss

    try:
        yield
    except AcceptedBoundaryCheckpointError:
        raise
    except (MemoryError, ss.SubsurfaceMemoryError):
        raise
    except Exception as exc:
        raise AcceptedBoundaryCheckpointError(f"{what}: {exc}") from None


# ---------------------------------------------------------------------------------------------------------------------------------------------
# small strict helpers (pure host; no device)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _hexf(value: Any) -> str:
    v = float(value)
    if not math.isfinite(v):
        _fail("a non-finite scalar cannot be saved")
    return v.hex()


def _unhex(value: Any, name: str) -> float:
    if type(value) is not str or len(value) > 64:
        _fail(f"{name} must be a float hex string")
    try:
        v = float.fromhex(value)
    except (ValueError, OverflowError):
        _fail(f"{name} is not a float hex string")
    if not math.isfinite(v) or v.hex() != value:
        _fail(f"{name} is not a canonical finite float hex string")
    return v


def _sha(value: Any, name: str) -> str:
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        _fail(f"{name} must be a 64-hex lower-case digest")
    return value


def _nat(value: Any, name: str, lo: int = 0) -> int:
    if type(value) is not int or value < lo:
        _fail(f"{name} must be a plain int >= {lo}, got {value!r}")
    return value


def _keys(value: Any, keys: Any, what: str) -> dict:
    if type(value) is not dict or set(value) != set(keys):
        got = sorted(value) if type(value) is dict else type(value).__name__
        _fail(f"{what}: closed key set mismatch (expected {sorted(keys)}, got {got})")
    return value


def _quota(available_bytes_fn: Any, reserve_bytes: Any, host_available_bytes_fn: Any, host_reserve_bytes: Any, memory_budget_bytes: Any, host_memory_budget_bytes: Any) -> dict:
    """The EXPLICIT two-pool quota: real callable readers, positive plain-int budgets, non-negative plain-int reserves (nothing is defaulted to an unlimited pool)."""
    if not callable(available_bytes_fn) or not callable(host_available_bytes_fn):
        _fail("explicit real device AND host available-bytes readers are required (available_bytes_fn, host_available_bytes_fn)")
    for name, v in (("memory_budget_bytes", memory_budget_bytes), ("host_memory_budget_bytes", host_memory_budget_bytes)):
        if type(v) is not int or v < 1:
            _fail(f"{name} must be an explicit positive plain int byte budget, got {v!r}")
    for name, v in (("reserve_bytes", reserve_bytes), ("host_reserve_bytes", host_reserve_bytes)):
        if type(v) is not int or v < 0:
            _fail(f"{name} must be a plain int >= 0, got {v!r}")
    return {"memory_budget_bytes": memory_budget_bytes, "reserve_bytes": reserve_bytes, "available_bytes_fn": available_bytes_fn, "host_memory_budget_bytes": host_memory_budget_bytes,
            "host_reserve_bytes": host_reserve_bytes, "host_available_bytes_fn": host_available_bytes_fn}


def _batch(value: Any) -> int:
    if type(value) is not int or not 1 <= value <= MAX_BATCH_CELLS:
        _fail(f"batch_cells must be a plain int in [1, {MAX_BATCH_CELLS}], got {value!r}")
    return value


def _limit(value: Any) -> int:
    if type(value) is not int or value < 1:
        _fail(f"max_bytes must be a positive plain int byte bound, got {value!r}")
    return value


def _identity(identity: Any) -> dict:
    try:
        return pc._canonical_identity(identity)
    except pc.PondCheckpointError as exc:
        _fail(str(exc))
    return {}


def _source_pair() -> dict:
    try:
        return pc.pond_checkpoint_source_pair()
    except pc.PondCheckpointError as exc:
        _fail(str(exc))
    return {}


def _kernel() -> dict:
    from maple_syrup import floating_held_context_cuda as fhc

    return fhc.kernel_descriptor()


def _cold_bytes() -> int:
    from maple_syrup import floating_resume as fr

    return max(int(fr._cold_source_bytes()), COLD_ALLOWANCE_BYTES)


def _faces(value: Any, what: str) -> list:
    if type(value) is not list:
        _fail(f"{what} must be a list of [row, col, d_row, d_col] faces")
    out = []
    for face in value:
        if type(face) not in (list, tuple) or len(face) != 4 or any(type(n) is not int for n in face):
            _fail(f"{what}: an outlet face must be four plain ints")
        out.append([int(n) for n in face])
    if len({tuple(f) for f in out}) != len(out):
        _fail(f"{what}: an outlet face is listed twice")
    return out


def _closure_records(history: Any) -> list:
    """Canonical strict-JSON copy of the caller's closure history: an ordered list/tuple of the NATIVE receipts of `floating_boundary_outlets.close_uphill_boundary_outlets` (required keys `_CLOSURE_REQUIRED`; extra native keys
    are kept verbatim). Metadata only; bounded."""
    from maple_syrup import floating_boundary_outlets as fbo

    if type(history) not in (list, tuple):
        _fail("closure_history must be a list/tuple of native outlet-closure receipts (an empty list when no face was ever closed)")
    out, last = [], None
    for rec in history:
        if type(rec) is not dict or not set(_CLOSURE_REQUIRED) <= set(rec):
            _fail(f"a closure receipt must be a dict holding at least {_CLOSURE_REQUIRED}")
        c = _identity(rec)
        faces = _faces(c["closed_faces"], "closure receipt closed_faces")
        if c["policy"] != fbo.POLICY or type(c["changed"]) is not bool or c["changed"] != bool(faces):
            _fail("a closure receipt is not a native close-only receipt (policy / changed / closed_faces disagree)")
        gb, ga = _nat(c["generation_before"], "generation_before"), _nat(c["generation_after"], "generation_after")
        if ga != gb + (1 if c["changed"] else 0) or (last is not None and gb < last):
            _fail("the closure history generations are not ordered native closure steps")
        last = ga
        _unhex(c["time_s_hex"], "closure time_s_hex")
        for k in ("topology_before", "topology_after", "source_before", "source_after"):
            _sha(c[k], f"closure {k}")
        out.append(c)
    if len(pc._json_dumps(out).encode()) > MAX_CLOSURE_BYTES:
        _fail("the closure history exceeds its bounded size")
    return out


def _topology_meta(top: Any) -> dict:
    ext = top.exterior_face_elevation_m
    return {"shape": [int(top.shape[0]), int(top.shape[1])], "dx_m_hex": _hexf(top.dx_m), "nodata_hex": None if top.nodata_value is None else _hexf(top.nodata_value),
            "outlets": [list(o.as_tuple()) for o in top.outlets], "exterior_hex": None if ext is None else [float(v).hex() for v in ext], "generation": int(top.generation),
            "identity_sha256": top.identity_sha256, "source_sha256": top.source_sha256, "topology_sha256": top.topology_sha256, "n_closed_components": int(top.n_closed_components)}


def _rebuild_topology(meta: dict, source: np.ndarray, active: np.ndarray, friction: np.ndarray) -> Any:
    """The current topology through the ACTUAL native builder on the stored held source and static inputs (no threshold or reroute logic), the stored generation preserved; every digest and the outlet / exterior /
    closed-component facts must equal the stored ones."""
    from maple_syrup.pond_network import build_pond_topology

    outlets = [tuple(f) for f in meta["outlets"]]
    ext = None if meta["exterior_hex"] is None else {o: float.fromhex(v) for o, v in zip(outlets, meta["exterior_hex"], strict=True)}
    try:
        fresh = build_pond_topology(np.array(source, dtype=np.float64, copy=True), np.array(active, dtype=np.bool_, copy=True), np.array(friction, dtype=np.float64, copy=True), float.fromhex(meta["dx_m_hex"]), outlets,
                                    nodata_value=None if meta["nodata_hex"] is None else float.fromhex(meta["nodata_hex"]), allow_closed_components=True, exterior_face_elevation_m=ext)
    except Exception as exc:
        _fail(f"the stored held source and static inputs do not rebuild a valid pond topology: {exc}")
    fresh = dataclasses.replace(fresh, generation=int(meta["generation"]))
    got = _topology_meta(fresh)
    bad = sorted(k for k in meta if got[k] != meta[k])
    if bad:
        _fail(f"the rebuilt topology differs from the stored topology record in {bad}")
    return fresh


def _check_origin(original: Any, current: Any, datum: Any, closure: list) -> list:
    """The explicit ORIGINAL relation (module docstring, ROUTING RULE). Host metadata and O(N) host comparisons only. Returns the sorted closed faces."""
    from maple_syrup.pond_event import PondDatum
    from maple_syrup.pond_network import PondTopology

    if type(original) is not PondTopology or int(original.generation) != 0:
        _fail("original_topology must be the genuine generation-0 PondTopology of the original case (a carried later-generation topology is never accepted as the original)")
    if type(current) is not PondTopology or type(datum) is not PondDatum:
        _fail("the boundary routing reference must be a native (PondTopology, held source, PondDatum)")
    same = (tuple(original.shape) == tuple(current.shape) and float(original.dx_m).hex() == float(current.dx_m).hex()
            and (original.nodata_value is None) == (current.nodata_value is None) and (original.nodata_value is None or float(original.nodata_value).hex() == float(current.nodata_value).hex())
            and _host_same(original.active, current.active) and _host_same(original.friction, current.friction))
    if not same:
        _fail("the original topology's static inputs (shape, dx, nodata, active mask, friction) are not bit for bit the current topology's")
    o_faces, c_faces = set(original.outlets), set(current.outlets)
    if not c_faces <= o_faces:
        _fail("the current outlets are not a subset of the original outlets (a face never opens)")
    o_ext, c_ext = original.exterior_face_elevation_m, current.exterior_face_elevation_m
    if (o_ext is None) != (c_ext is None):
        _fail("the fixed exterior face-elevation opt-in differs between the original and the current topology")
    if c_ext is not None:
        o_by = original.exterior_elevation_by_face()
        for face, value in current.exterior_elevation_by_face().items():
            if float(o_by[face]).hex() != float(value).hex():
                _fail(f"the fixed exterior elevation of the surviving face {face.as_tuple()} is not bit for bit the original's")
    closed: list = []
    for rec in closure:
        closed.extend(tuple(f) for f in rec["closed_faces"])
    if len(set(closed)) != len(closed):
        _fail("the closure history closes a face twice (a closed face never reopens)")
    removed = {o.as_tuple() for o in o_faces - c_faces}
    if set(closed) != removed:
        _fail("the removed outlet faces are not exactly the union of the closure history's closed faces")
    if int(current.generation) < sum(1 for rec in closure if rec["changed"]) or (closure and int(closure[-1]["generation_after"]) > int(current.generation)):
        _fail("the current topology generation is older than the closure history")
    full = datum.initial_full_m
    if type(full) is not np.ndarray or full.dtype != np.float64 or not _host_same(full, original.source_z_full):
        _fail("the datum's initial full elevation is not bit for bit the original topology's source")
    return sorted(list(f) for f in removed)


def _host_same(a: Any, b: Any) -> bool:
    """Bit-for-bit equality of two HOST arrays (dtype, shape, bytes; NaN payloads and signed zeros included) through byte views: no whole-array copy for C-contiguous inputs."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape or a.dtype.hasobject:
        return False
    return bool(np.array_equal(np.ascontiguousarray(a).reshape(-1).view(np.uint8), np.ascontiguousarray(b).reshape(-1).view(np.uint8)))


def _original_meta(original: Any) -> dict:
    ext = original.exterior_face_elevation_m
    return {"generation": 0, "identity_sha256": original.identity_sha256, "source_sha256": original.source_sha256, "topology_sha256": original.topology_sha256,
            "outlets": [list(o.as_tuple()) for o in original.outlets], "exterior_hex": None if ext is None else [float(v).hex() for v in ext]}


def _scalar_enc(value: Any, what: str) -> dict:
    if value is None:
        return {"none": True}
    if isinstance(value, (bool, np.bool_)):
        return {"bool": bool(value)}
    if isinstance(value, (int, np.integer)):
        return {"int": int(value)}
    if isinstance(value, (float, np.floating)):
        return {"float_hex": _hexf(value)}
    if type(value) is str and len(value) <= 4096:
        return {"str": value}
    _fail(f"{what}: unsupported holder scalar of type {type(value).__qualname__} (only None / bool / int / finite float / short str are carried; nothing is dropped silently)")
    return {}


def _scalar_dec(enc: Any, what: str) -> Any:
    if type(enc) is not dict or len(enc) != 1:
        _fail(f"{what}: malformed holder scalar")
    (kind, value), = enc.items()
    if kind == "none" and value is True:
        return None
    if kind == "bool" and type(value) is bool:
        return value
    if kind == "int" and type(value) is int:
        return value
    if kind == "float_hex":
        return _unhex(value, what)
    if kind == "str" and type(value) is str and len(value) <= 4096:
        return value
    _fail(f"{what}: malformed holder scalar")
    return None


def _holder_class(module: str, name: str) -> type:
    import importlib

    try:
        cls = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as exc:
        _fail(f"the native MAPLE holder {module}.{name} is unavailable: {exc}")
    if not isinstance(cls, type) or not dataclasses.is_dataclass(cls):
        _fail(f"{module}.{name} is not a native dataclass")
    return cls


def _holder_fields(cls: type) -> list:
    out = []
    for f in dataclasses.fields(cls):
        if not f.init or not _NAME.match(f.name):
            _fail(f"the native holder {cls.__name__} has a field ({f.name}) this profile cannot carry (non-init or non-canonical name)")
        out.append(f.name)
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------
# metadata validation and analytic array tables (pure host)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _check_image_meta(meta: Any) -> dict:
    """Closed vocabulary of the image sections (strings / ints / lists only; no array is read)."""
    from maple_syrup import native_floating_soil as nfs

    _keys(meta, IMAGE_KEYS, "image metadata")
    d = _keys(meta["dims"], ("ny", "nx", "n_cells", "n_layers", "n_classes", "n_voxels"), "dims")
    for k in d:
        _nat(d[k], f"dims.{k}", 1)
    if d["n_cells"] != d["ny"] * d["nx"]:
        _fail("dims: n_cells is not ny * nx")
    c = _keys(meta["config"], ("sha256", "property_mode", "matrix_conductivity_mode", "bottom_drainage", "backend", "scalars", "overrides"), "config")
    _sha(c["sha256"], "config.sha256")
    if c["property_mode"] not in nfs.PROPERTY_MODES or c["matrix_conductivity_mode"] not in ("explicit", "texture_ks") or c["bottom_drainage"] not in nfs.fsl.FLOATING_BOTTOM_DRAINAGE_MODES or c["backend"] != "cuda":
        _fail("config: unknown property mode / conductivity mode / bottom drainage / backend")
    _keys(c["scalars"], _CFG_SCALARS, "config.scalars")
    for k, v in c["scalars"].items():
        if v is None:
            if k not in _CFG_OPTIONAL:
                _fail(f"config.scalars.{k} is required")
        else:
            _unhex(v, f"config.scalars.{k}")
    ov = c["overrides"]
    if ov is not None and (type(ov) is not list or len(ov) > 16 or any(type(k) is not str or not _NAME.match(k) for k in ov) or sorted(set(ov)) != ov):
        _fail("config.overrides must be None or a short sorted list of override names")
    if c["property_mode"] == "supplied_final" and ov != sorted(nfs.SUPPLIED_FINAL_OVERRIDES):
        _fail("config: a supplied_final config carries exactly its three complete final maps")
    r = _keys(meta["root"], ("column_sha256", "matrix_op_sha256", "mask_sha256", "edges_sha256", "generation", "source_witness", "layouts", "op_layouts", "has_ks", "cell_area_m2_hex", "soil_t_s_hex", "diffusion_mode"), "root")
    for k in ("column_sha256", "matrix_op_sha256", "mask_sha256", "edges_sha256"):
        _sha(r[k], f"root.{k}")
    _nat(r["generation"], "root.generation")
    if type(r["source_witness"]) is not str or not 1 <= len(r["source_witness"]) <= 256 or type(r["has_ks"]) is not bool or r["has_ks"] != (c["matrix_conductivity_mode"] == "texture_ks"):
        _fail("root: malformed cold anchor or Ks flag")
    if r["layouts"] != _native_layouts(d["n_layers"]) or r["op_layouts"] != _native_op_layouts(r["has_ks"]) or r["diffusion_mode"] != "constant":
        _fail("root: the stored column / operator layouts are not the native Dense CUDA device layouts (scalar residual, cell FC/SAT, shared interface; scalar suction and vegetation law)")
    if not _unhex(r["cell_area_m2_hex"], "root.cell_area_m2_hex") > 0.0 or _unhex(r["soil_t_s_hex"], "root.soil_t_s_hex") < 0.0:
        _fail("root: cell area must be > 0 and the soil clock >= 0")
    b = _keys(meta["bed"], ("holders", "native", "commit", "voxel_shape"), "bed")
    _keys(b["holders"], [h[0] for h in _HOLDERS], "bed.holders")
    for attr, prefix, _module, name in _HOLDERS:
        h = _keys(b["holders"][attr], ("type", "arrays", "scalars"), f"bed.holders.{attr}")
        if h["type"] != name or type(h["arrays"]) is not dict or type(h["scalars"]) is not dict or len(h["arrays"]) + len(h["scalars"]) > 64 or set(h["arrays"]) & set(h["scalars"]):
            _fail(f"bed.holders.{attr} is malformed")
        for fname, key in h["arrays"].items():
            if type(fname) is not str or not _NAME.match(fname) or key != f"{prefix}__{fname}":
                _fail(f"bed.holders.{attr}: array field {fname!r} is not bound to its canonical array name")
        for fname in h["scalars"]:
            if type(fname) is not str or not _NAME.match(fname):
                _fail(f"bed.holders.{attr}: malformed scalar field name")
    _keys(b["native"], ("ledger", "committed_topography"), "bed.native")
    cm = _keys(b["commit"], ("last_commit_time_s_hex", "commit_count"), "bed.commit")
    _unhex(cm["last_commit_time_s_hex"], "bed.commit.last_commit_time_s_hex")
    _nat(cm["commit_count"], "bed.commit.commit_count")
    if type(b["voxel_shape"]) is not list or b["voxel_shape"] != [d["ny"], d["nx"], d["n_voxels"], d["n_classes"]]:
        _fail("bed.voxel_shape differs from the dimensions")
    rt = _keys(meta["routing"], ("current", "original", "closure_history", "closed_faces"), "routing")
    cur = _keys(rt["current"], _TOPOLOGY_KEYS, "routing.current")
    org = _keys(rt["original"], _ORIGINAL_KEYS, "routing.original")
    if cur["shape"] != [d["ny"], d["nx"]]:
        _fail("routing.current.shape differs from the dimensions")
    _unhex(cur["dx_m_hex"], "routing.current.dx_m_hex")
    if cur["nodata_hex"] is not None:
        _unhex(cur["nodata_hex"], "routing.current.nodata_hex")
    _nat(cur["generation"], "routing.current.generation")
    _nat(cur["n_closed_components"], "routing.current.n_closed_components")
    if org["generation"] != 0:
        _fail("routing.original.generation must be 0")
    for rec, what in ((cur, "routing.current"), (org, "routing.original")):
        for k in ("identity_sha256", "source_sha256", "topology_sha256"):
            _sha(rec[k], f"{what}.{k}")
        faces = _faces(rec["outlets"], f"{what}.outlets")
        if faces != sorted(faces):
            _fail(f"{what}.outlets are not in the native sorted order")
        ext = rec["exterior_hex"]
        if ext is not None:
            if type(ext) is not list or len(ext) != len(faces):
                _fail(f"{what}.exterior_hex is not aligned to the outlets")
            for v in ext:
                _unhex(v, f"{what}.exterior_hex")
    closure = _closure_records(rt["closure_history"])
    closed = _faces(rt["closed_faces"], "routing.closed_faces")
    cur_faces, org_faces = {tuple(f) for f in cur["outlets"]}, {tuple(f) for f in org["outlets"]}
    union = [tuple(f) for rec in closure for f in rec["closed_faces"]]
    if (not cur_faces <= org_faces or (cur["exterior_hex"] is None) != (org["exterior_hex"] is None) or closed != sorted(closed) or {tuple(f) for f in closed} != org_faces - cur_faces
            or len(set(union)) != len(union) or set(union) != org_faces - cur_faces):
        _fail("routing: the stored outlet relation is not original >= current with removed == closed faces == the closure-history union")
    if cur["exterior_hex"] is not None:
        o_by = dict(zip((tuple(f) for f in org["outlets"]), org["exterior_hex"], strict=True))
        for face, v in zip((tuple(f) for f in cur["outlets"]), cur["exterior_hex"], strict=True):
            if o_by[face] != v:
                _fail("routing: a surviving face's fixed exterior elevation differs from the original's")
    h = _keys(meta["head"], ("record", "role", "t_s_hex"), "head")
    rec = _keys(h["record"], ("seq", "t_s", "ledger", "provenance", "cursor"), "head.record")
    if h["role"] != "boundary" or rec["cursor"] is not None:
        _fail("head: only a complete boundary without a daily cursor is carried by this profile")
    _nat(rec["seq"], "head.record.seq")
    if type(rec["t_s"]) is not float or rec["t_s"].hex() != h["t_s_hex"] or _unhex(h["t_s_hex"], "head.t_s_hex") != _unhex(r["soil_t_s_hex"], "root.soil_t_s_hex"):
        _fail("head: the boundary clock is malformed or differs from the soil clock")
    if type(rec["ledger"]) is not dict or type(rec["provenance"]) is not dict:
        _fail("head: ledger / provenance must be objects")
    w = _keys(meta["wind_context"], ("record",), "wind_context")
    wr = w["record"]
    if (type(wr) is not dict or wr.get("backend") != "cuda" or wr.get("representation") != "dense" or wr.get("shape") != [d["ny"], d["nx"]] or wr.get("n_classes") != d["n_classes"]
            or wr.get("config_sha256") != c["sha256"] or wr.get("source_witness") != r["source_witness"] or type(wr.get("device_id")) is not int):
        _fail("wind_context: the record is not the Dense CUDA context of this boundary (shape, classes, config identity, cold anchor)")
    _sha(wr.get("descriptor_sha256"), "wind_context.record.descriptor_sha256")
    from maple_syrup import floating_wind_handoff_cuda as whc
    with _typed("wind context policy and lifecycle loss ledger differ"):
        whc.record_soil_water_policy(wr, rec["ledger"])
    if rec["provenance"].get("cold_anchor_witness") != r["source_witness"]:
        _fail("head: the provenance names another cold anchor than the root")
    return meta


def _native_layouts(n_layers: int) -> dict:
    return {"theta_residual": "scalar", "theta_field_capacity": "cell", "theta_saturation": "cell", "interface": "shared" if n_layers > 1 else "scalar"}


def _native_op_layouts(has_ks: bool) -> dict:
    return {"conductivity_m_s": "cell" if has_ks else "scalar", "suction_m": "scalar", "vegetation_factor": "scalar"}


def _state_specs(meta: dict) -> dict:
    """Analytic closed table of `boundary_state.npz`: name -> (shape with None wildcards, dtype string)."""
    d, c = meta["dims"], meta["config"]
    ny, nx, N, L, K = d["ny"], d["nx"], d["n_cells"], d["n_layers"], d["n_classes"]
    f8, b1 = "<f8", "|b1"
    s = {"fl_water": ((L, N), f8), "hist_wetting": ((N,), f8), "hist_cum_intake": ((N,), f8), "col_theta_field_capacity": ((L, N), f8), "col_theta_saturation": ((L, N), f8), "host_active": ((N,), b1),
         "edges_host": ((L + 1,), f8), "host_depth": ((N,), f8), "surf_qx": ((ny, nx + 1), f8), "surf_qy": ((ny + 1, nx), f8), "rt_held_source": ((ny, nx), f8), "rt_source_z_full": ((ny + 2, nx + 2), f8),
         "rt_active": ((ny, nx), b1), "rt_friction": ((ny, nx), f8), "rt_datum_full": ((ny + 2, nx + 2), f8), "rt_datum_committed": ((ny, nx), f8), "cfg_thickness_m": ((L,), f8), "cfg_grain_texture": ((K, 3), f8),
         "cfg_organic_matter_percent": ((L,), f8), "cfg_latent_theta_field_capacity": ((L,), f8), "cfg_latent_theta_saturation": ((L,), f8), "cfg_diffusivity_m2_s": ((max(L - 1, 0),), f8)}
    if meta["root"]["has_ks"]:
        s["root_ks"] = ((N,), f8)
    supplied = c["property_mode"] == "supplied_final"
    for k in c["overrides"] or ():
        rows = (1 if k == "saturated_conductivity_override_m_s" else L) if supplied else L
        s[_OVERRIDE_PREFIX + k] = ((rows, N if supplied else None), f8)
    return s


def _native_refs(node: Any, out: list, depth: int = 0) -> None:
    """Array references of one `pond_checkpoint._native_encode` tree, following ITS grammar exactly (scalar | {array} | {type, fields} | {dict} | {tuple} | {list}); anything else is refused."""
    if depth > 32 or len(out) > MAX_ARRAYS:
        _fail("the native ledger / committed-topography encoding is too deep or too large")
    if node is None or isinstance(node, (str, bool, int, float)):
        return
    if type(node) is not dict:
        _fail("malformed native node")
    keys = set(node)
    if keys == {"array"}:
        if type(node["array"]) is not str or not re.match(r"^native_[0-9]{4}$", node["array"]):
            _fail("malformed native array reference")
        out.append(node["array"])
    elif keys == {"type", "fields"} and type(node["fields"]) is dict:
        for v in node["fields"].values():
            _native_refs(v, out, depth + 1)
    elif keys == {"dict"} and type(node["dict"]) is dict:
        for v in node["dict"].values():
            _native_refs(v, out, depth + 1)
    elif keys in ({"tuple"}, {"list"}) and type(next(iter(node.values()))) is list:
        for v in next(iter(node.values())):
            _native_refs(v, out, depth + 1)
    else:
        _fail("unknown native value encoding")


def _bed_specs(meta: dict) -> dict:
    """Closed table of `native_bed.npz`: the holder arrays the census declares (the four physical leaves with their exact shapes) and every array the native ledger / committed encodings reference (exactly once)."""
    d, b = meta["dims"], meta["bed"]
    ny, nx, V, K = d["ny"], d["nx"], d["n_voxels"], d["n_classes"]
    exact = {"vox__mass_kg": ((ny, nx, V, K), "<f8"), "act__mass_kg": ((ny, nx, K), "<f8"), "wat__depth_m": ((ny, nx), "<f8"), "wat__mobile_mass_by_cell_class_kg": ((ny, nx, K), "<f8")}
    specs: dict = {}
    for attr, _prefix, _module, _name in _HOLDERS:
        for key in b["holders"][attr]["arrays"].values():
            specs[key] = exact.get(key, (None, None))
    if not set(exact) <= set(specs):
        _fail("bed: the holder census lacks a physical leaf (voxel mass, active mass, water depth, water-borne mass)")
    refs: list = []
    _native_refs(b["native"]["ledger"], refs)
    _native_refs(b["native"]["committed_topography"], refs)
    if len(set(refs)) != len(refs) or set(refs) & set(specs):
        _fail("bed: a native array is referenced twice")
    for name in refs:
        specs[name] = (None, None)
    return specs


def _audit_table(table: Any, specs: dict, what: str, limit: int) -> int:
    """Declared `{name: {dtype, shape}}` against the analytic closed spec: same names, allowed dtypes (numeric / bool, <= 8 bytes, little-endian), bounded rank and count, exact shapes where declared. Returns the summed bytes."""
    if type(table) is not dict or set(table) != set(specs) or len(table) > MAX_ARRAYS:
        missing = sorted(set(specs) - set(table)) if type(table) is dict else "?"
        unknown = sorted(set(table) - set(specs)) if type(table) is dict else "?"
        _fail(f"{what}: the array table is not the closed analytic layout (missing {missing}, unknown {unknown})")
    total = 0
    for name, rec in table.items():
        if type(rec) is not dict or set(rec) != {"dtype", "shape"} or not pc._dtype_ok(rec["dtype"]) or type(rec["shape"]) is not list or len(rec["shape"]) > pc._MAX_NDIM \
                or any(type(n) is not int or n < 0 for n in rec["shape"]):
            _fail(f"{what}: array {name} has a malformed or disallowed dtype / shape record")
        shape, dtype = specs[name]
        if dtype is not None and rec["dtype"] != dtype:
            _fail(f"{what}: array {name} has dtype {rec['dtype']}, the layout needs {dtype}")
        if shape is not None and (len(shape) != len(rec["shape"]) or any(w is not None and w != g for w, g in zip(shape, rec["shape"], strict=True))):
            _fail(f"{what}: array {name} has shape {rec['shape']}, the layout needs {list(shape)}")
        total += math.prod(rec["shape"]) * np.dtype(rec["dtype"]).itemsize
        if total > limit:
            _fail(f"{what}: the declared arrays exceed max_bytes = {limit}")
    return total


def _table_of(arrays: dict) -> dict:
    return {k: {"dtype": a.dtype.str, "shape": [int(n) for n in a.shape]} for k, a in arrays.items()}


def _need_bytes(meta: dict, bed_bytes: int, state_bytes: int, manifest_bytes: int, batch_cells: int, cold: int, *, load: bool) -> tuple[int, int]:
    """Pure `(device, host)` payload arithmetic of one save / load from metadata (reserves and the 64 KiB allowance are added once by `fcu.admit`; the vertical / column / operator factories keep their own nested
    admissions). HOST: three copies of every table array (chunk staging, the owned copy, the archive side), the manifest read/seal, hash buffers, the first-use source hash, the topology rebuild working set (the closure
    module's `2048 N + 256 outlets` priority-queue model). DEVICE: the native bed-validator scratch (two voxel+active copies, per-cell/class temporaries), the canonical-depth check, the storage packet, one transfer chunk;
    a load adds every placed array, the column factory's transient `(L, N)` map copies and its retained/prepare terms."""
    from maple_syrup import floating_checkpoint_cuda as fcc
    from maple_syrup import floating_event_lifecycle_cuda as flc
    from maple_syrup import floating_soil_layers_cuda as fcu

    d = meta["dims"]
    N, L, K, V = d["n_cells"], d["n_layers"], d["n_classes"], d["n_voxels"]
    vox, act = 8 * N * V * K, 8 * N * K
    n_out = len(meta["routing"]["original"]["outlets"])
    host = 3 * (int(bed_bytes) + int(state_bytes)) + 3 * int(manifest_bytes) + 2 * BUFFER_BYTES + int(cold) + 2048 * N + 256 * n_out + fcu.HASH_CHUNK_BYTES + 16 * N
    s_dev, s_host = flc.storage_model_cuda(L, N)
    device = 2 * (vox + act) + 12 * act + 64 * N + fcc.canonical_depth_bytes(N, V, K, int(batch_cells), N) + s_dev + fcu.HASH_CHUNK_BYTES
    if load:
        device += int(bed_bytes) + int(state_bytes) + 2 * L * N * 8 + int(fcu.retained_terms(L, N, _native_layouts(L))["total"]) + int(fcu.operation_terms("prepare", L, N)["scratch"])
    return int(device), int(host + s_host)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# device helpers
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _gate(device_id: Any) -> tuple[Any, int]:
    """The CURRENT device must be `device_id` BEFORE any reader, path check, hash, array or callback. A process without CuPy / a device is a typed refusal."""
    from maple_syrup import floating_soil_layers_cuda as fcu

    try:
        cp = fcu._rc().require_cuda()
        return cp, fcu.gate_device(cp, device_id)
    except AcceptedBoundaryCheckpointError:
        raise
    except Exception as exc:
        _fail(f"the CUDA device gate refused: {exc}")
    raise AssertionError("unreachable")


def _runtime(cp: Any, dev: int) -> dict:
    """The device CLASS and CuPy build the bitwise soil sums depend on (compared exactly at load)."""
    try:
        props = cp.cuda.runtime.getDeviceProperties(int(dev))
        name = props["name"]
        return {"cupy": str(cp.__version__), "cuda_runtime": int(cp.cuda.runtime.runtimeGetVersion()), "device_name": name.decode() if isinstance(name, bytes) else str(name),
                "compute_capability": str(cp.cuda.Device(int(dev)).compute_capability)}
    except Exception as exc:
        _fail(f"the CUDA runtime / device class cannot be described: {type(exc).__name__}: {exc}")
    return {}


def _resident(cp: Any, dev: int, a: Any, what: str, dtype: Any = None, shape: Any = None) -> Any:
    if type(a) is not cp.ndarray or int(a.device.id) != dev or a.dtype.hasobject or not a.flags.c_contiguous or (dtype is not None and a.dtype != dtype) or (shape is not None and tuple(a.shape) != tuple(shape)):
        _fail(f"{what} must be a resident C-contiguous array on the current device" + ("" if shape is None else f" of shape {tuple(shape)}"))
    return a


def _same_bits(cp: Any, a: Any, b: Any) -> bool:
    from maple_syrup import floating_event_lifecycle_cuda as flc

    return a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape) and bool(flc._scalar(cp.array_equal(a.view(cp.uint8), b.view(cp.uint8))))


def _device_leaves(cp: Any, parts: Any) -> list:
    out: list = []

    def walk(v: Any, name: str, depth: int = 0) -> None:
        if depth > 12:
            _fail("the bed nests deeper than the native layouts")
        if type(v) is cp.ndarray:
            out.append((name, v))
        elif dataclasses.is_dataclass(v) and not isinstance(v, type):
            for f in dataclasses.fields(v):
                walk(getattr(v, f.name), f"{name}.{f.name}", depth + 1)
        elif isinstance(v, (tuple, list)):
            for i, x in enumerate(v):
                walk(x, f"{name}.{i}", depth + 1)
        elif isinstance(v, dict):
            for k in sorted(v, key=str):
                walk(v[k], f"{name}.{k}", depth + 1)

    walk(parts.bed, "bed")
    maps = parts.column._maps
    for k in sorted(maps):
        if type(maps[k]) is cp.ndarray:
            out.append((f"column.{k}", maps[k]))
    for i, a in enumerate(parts.matrix_op._law):
        out.append((f"op.{i}", a))
    out += [("W", parts.water_state.water_m), ("J", parts.history.wetting_m), ("I", parts.history.cumulative_intake_m), ("surface", parts.surface_depth_m), ("qx", parts.qx_m2_s), ("qy", parts.qy_m2_s),
            ("held", parts.routing[1])]
    if parts.ks_m_s is not None:
        out.append(("ks", parts.ks_m_s))
    seen, uniq = set(), []
    for name, a in out:
        if id(a) not in seen:
            seen.add(id(a))
            uniq.append((name, a))
    return uniq


def _device_digest(cp: Any, parts: Any) -> str:
    """COLD bounded streamed digest of every resident array and scalar of the staged parts (the post-factory integrity proof of a restore). Never a per-step path."""
    from maple_syrup import floating_soil_layers_cuda as fcu

    top = parts.routing[0]
    header = pc._json_dumps({"t_s": float(parts.t_s).hex(), "seq": int(parts.seq), "generation": int(parts.generation), "witness": parts.source_witness, "ledger": parts.ledger, "provenance": parts.provenance,
                             "column": parts.column.sha256, "op": parts.matrix_op.sha256, "config": parts.config.sha256, "topology": [top.topology_sha256, int(top.generation)],
                             "committed": [float(parts.bed.committed_topography.last_commit_time_s).hex(), int(parts.bed.committed_topography.commit_count)]})
    return fcu.stream_hash(cp, _device_leaves(cp, parts), header.encode())


def _native_bed_checks(parts: Any, bed_context: Any) -> None:
    """The ACTUAL native validators on the bed at the boundary clock (`pond_checkpoint._native_checks` through the wind handoff's own wrapper: support, partition, availability, ledger / committed / water validators,
    reconciliation context and the ledger reconciliation), the native already-committed predicate at the bed's own commit stamp (empty ledger, committed inventories bit for bit) and dry NoData water. Nothing is committed,
    repaired or reset."""
    from maple_syrup import floating_wind_handoff as wh
    from maple_syrup import sediment_bed as sb

    bed = parts.bed
    wh._native_valid(bed, bed_context, float(parts.t_s), "accepted-boundary")
    commit_time = float(bed.committed_topography.last_commit_time_s)
    if not math.isfinite(commit_time) or commit_time > float(parts.t_s) or not sb.bed_already_committed(bed, bed_context, commit_time):
        _fail("the boundary bed is not authoritatively committed (a pending ledger or uncommitted geometry); no commit or repair is performed here")
    if sb.water_outside_domain_nonzero(bed, bed_context):
        _fail("water is nonzero on a NoData cell of the domain footprint")


def _carrier_checks(event: Any, vert: Any, parts: Any, descriptor_sha256: str) -> None:
    """Checks that need the cold native carrier: the stored canonical depth D of EVERY active column equals the native canonical depth of the bed, and the factory's static event describes the wind context's native case."""
    from maple_syrup import floating_checkpoint_cuda as fcc
    from maple_syrup import floating_wind_handoff as wh
    from maple_syrup import native_floating_soil as nfs

    fcc.check_canonical_depth(event, vert, parts.bed, parts.column._maps["soil_depth"])
    ny, nx = (int(n) for n in event.shape)
    nb = wh._native_bed(event.context, parts.bed, np.ascontiguousarray(parts.host_active).reshape(ny, nx))
    if nfs._descriptor(nb) != descriptor_sha256:
        _fail("the factory's static event describes another native case than the wind context (grid, geometry, ordered grain classes, mass resolution or active-mask pattern)")


# ---------------------------------------------------------------------------------------------------------------------------------------------
# capture (device -> host image)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _config_capture(cfg: Any, put: Any) -> dict:
    def exact(a: Any, what: str) -> np.ndarray:
        h = np.asarray(a)
        if h.dtype != np.float64:
            _fail(f"the config's {what} is not a float64 array (nothing is cast)")
        return h

    put("cfg_thickness_m", exact(cfg.layers.thickness_m, "layer thickness"))
    for key, attr in _CFG_ARRAYS:
        put(key, exact(getattr(cfg, attr), attr))
    names = None if cfg.overrides is None else sorted(cfg.overrides)
    for k in names or ():
        if type(k) is not str or not _NAME.match(k):
            _fail("the config carries an override with a non-canonical name")
        put(_OVERRIDE_PREFIX + k, exact(cfg.overrides[k], f"override {k}"))
    return {"sha256": cfg.sha256, "property_mode": cfg.property_mode, "matrix_conductivity_mode": cfg.matrix_conductivity_mode, "bottom_drainage": cfg.bottom_drainage, "backend": cfg.backend,
            "scalars": {k: (None if getattr(cfg, k) is None else _hexf(getattr(cfg, k))) for k in _CFG_SCALARS}, "overrides": names}


def _bed_capture(cp: Any, dev: int, bed: Any, put_device: Any, put_host: Any) -> dict:
    holders: dict = {}
    for attr, prefix, module, name in _HOLDERS:
        cls = _holder_class(module, name)
        obj = getattr(bed, attr)
        if type(obj) is not cls:
            _fail(f"bed.{attr} is not the actual MAPLE {name} (found {type(obj).__qualname__})")
        arrays, scalars = {}, {}
        for fname in _holder_fields(cls):
            v = getattr(obj, fname)
            if type(v) is cp.ndarray:
                key = f"{prefix}__{fname}"
                put_device(key, _resident(cp, dev, v, f"bed.{attr}.{fname}"))
                arrays[fname] = key
            elif isinstance(v, np.ndarray) or hasattr(v, "__cuda_array_interface__") or hasattr(v, "__array_interface__"):
                _fail(f"bed.{attr}.{fname} is a host or foreign array in a device bed (mixed namespaces are refused)")
            else:
                scalars[fname] = _scalar_enc(v, f"bed.{attr}.{fname}")
        holders[attr] = {"type": name, "arrays": arrays, "scalars": scalars}
    counter = [0]

    def add_native(host: np.ndarray) -> str:
        key = f"native_{counter[0]:04d}"
        counter[0] += 1
        put_host(key, host)
        return key

    try:
        native = {"ledger": pc._native_encode(bed.ledger, add_native), "committed_topography": pc._native_encode(bed.committed_topography, add_native)}
    except pc.PondCheckpointError as exc:
        _fail(f"the native ledger / committed topography cannot be encoded: {exc}")
    ct = bed.committed_topography
    return {"holders": holders, "native": native, "commit": {"last_commit_time_s_hex": _hexf(ct.last_commit_time_s), "commit_count": int(ct.commit_count)},
            "voxel_shape": [int(n) for n in bed.voxel_column.mass_kg.shape]}


def _preflight_parts(cp: Any, dev: int, head: Any, parts: Any) -> dict:
    """METADATA of the live parts (no value is read): exact prepared types, native device layouts, resident leaf metadata. Returns the dimensions."""
    from maple_syrup import floating_matrix_infiltration as fm
    from maple_syrup import floating_soil_layers as fsl
    from maple_syrup import native_floating_soil as nfs
    from maple_syrup.sediment_bed import BedState, is_windowed_bed

    col, op, cfg, bed = parts.column, parts.matrix_op, parts.config, parts.bed
    if type(col) is not fsl.FloatingSoilColumn or col.backend != "cuda" or col.identity_kind != "content_sha256" or col.parent_sha256 is not None or col.diffusion_mode != "constant":
        _fail("the boundary root column is not a prepared content-identity Dense CUDA column of the native constant-diffusion law (a geometry view cannot be reproduced and is refused)")
    if type(cfg) is not nfs.NativeFloatingConfig or cfg.backend != "cuda" or cfg.property_mode not in nfs.PROPERTY_MODES:
        _fail("the boundary root config is not a genuine CUDA NativeFloatingConfig")
    L, N = int(col.n_layers), int(col.n_cells)
    has_ks = cfg.matrix_conductivity_mode == "texture_ks"
    with _typed("the boundary root's prepared objects are refused by their owning checks"):
        if fm._check_operator(op) is not col:
            _fail("the boundary matrix operator is not prepared on the boundary column")
        fm._check_history(op, parts.history, "boundary ")
        fsl._check_state(col, parts.water_state)
    if {k: str(v) for k, v in dict(col.layouts).items()} != _native_layouts(L) or {k: str(v) for k, v in dict(op.layouts).items()} != _native_op_layouts(has_ks):
        _fail("the boundary root does not use the native Dense CUDA device layouts (scalar residual, cell FC/SAT, shared interface; scalar suction and vegetation law): this profile reproduces only what "
              "native_floating_soil_cuda._device_column / _device_op build, and never expands or scalarizes a map")
    if (parts.ks_m_s is not None) != has_ks:
        _fail("the boundary root's layer-0 conductivity record does not match the config's matrix conductivity mode")
    if type(bed) is not BedState or is_windowed_bed(bed):
        _fail("only a complete native Dense BedState is carried by this profile (a Windowed bed is refused)")
    topology = parts.routing[0]
    ny, nx = int(topology.shape[0]), int(topology.shape[1])
    if ny * nx != N:
        _fail("the routing topology does not match the column's cell count")
    vox = _resident(cp, dev, bed.voxel_column.mass_kg, "bed voxel mass", np.float64)
    if vox.ndim != 4 or tuple(vox.shape[:2]) != (ny, nx):
        _fail("the bed voxel mass is not a (ny, nx, V, K) array of the case")
    V, K = int(vox.shape[2]), int(vox.shape[3])
    _resident(cp, dev, bed.active_layer.mass_kg, "bed active-layer mass", np.float64, (ny, nx, K))
    _resident(cp, dev, bed.water.depth_m, "bed water depth", np.float64, (ny, nx))
    _resident(cp, dev, bed.water.mobile_mass_by_cell_class_kg, "bed water-borne mass", np.float64, (ny, nx, K))
    _resident(cp, dev, parts.surface_depth_m, "surface depth", np.float64, (ny, nx))
    _resident(cp, dev, parts.qx_m2_s, "qx", np.float64, (ny, nx + 1))
    _resident(cp, dev, parts.qy_m2_s, "qy", np.float64, (ny + 1, nx))
    _resident(cp, dev, parts.routing[1], "held routing source", np.float64, (ny, nx))
    _resident(cp, dev, parts.water_state.water_m, "soil water W", np.float64, (L, N))
    _resident(cp, dev, parts.history.wetting_m, "wetting J", np.float64, (N,))
    _resident(cp, dev, parts.history.cumulative_intake_m, "cumulative intake I", np.float64, (N,))
    for key in ("theta_field_capacity", "theta_saturation"):
        _resident(cp, dev, col._maps[key], f"column {key}", np.float64, (L, N))
    _resident(cp, dev, col._maps["soil_depth"], "column soil depth", np.float64, (N,))
    _resident(cp, dev, col._maps["active"], "column active mask", np.bool_, (N,))
    for name, a in (("root depth", head.root.depth_m), ("root prepared depth", head.root.depth0_m)):
        _resident(cp, dev, a, name, np.float64, (N,))
    if has_ks:
        _resident(cp, dev, parts.ks_m_s, "layer-0 conductivity record", np.float64, (N,))
    ha, eh, hd = parts.host_active, parts.edges_host, parts.host_depth
    if type(ha) is not np.ndarray or ha.dtype != np.bool_ or ha.size != N or type(hd) is not np.ndarray or hd.dtype != np.float64 or hd.shape != (N,) or type(eh) is not np.ndarray or eh.dtype != np.float64 \
            or eh.shape != (L + 1,):
        _fail("the root's sealed host mask / edges / canonical-depth records are malformed")
    if cfg.grain_texture.shape[0] != K or cfg.layers.n_layers != L:
        _fail("the config's layers / grain classes differ from the column / bed")
    return {"ny": ny, "nx": nx, "n_cells": N, "n_layers": L, "n_classes": K, "n_voxels": V}


def _payload_nbytes(parts: Any) -> tuple[int, int]:
    """`(bed, state)` bytes that a capture downloads / copies, from `.nbytes` metadata only."""
    bed = parts.bed
    b = sum(pc._tree_nbytes(getattr(bed, name)) for name in ("voxel_column", "active_layer", "sediment_availability", "water", "ledger", "committed_topography"))
    top, cfg, col = parts.routing[0], parts.config, parts.column
    s = (int(parts.water_state.water_m.nbytes) + int(parts.history.wetting_m.nbytes) + int(parts.history.cumulative_intake_m.nbytes) + int(col._maps["theta_field_capacity"].nbytes)
         + int(col._maps["theta_saturation"].nbytes) + int(parts.host_active.nbytes) + int(parts.edges_host.nbytes) + int(parts.host_depth.nbytes) + int(parts.qx_m2_s.nbytes) + int(parts.qy_m2_s.nbytes)
         + int(parts.routing[1].nbytes) + int(top.source_z_full.nbytes) + int(np.asarray(top.active).nbytes) + int(np.asarray(top.friction).nbytes) + int(parts.routing[2].initial_full_m.nbytes)
         + int(parts.routing[2].initial_committed_m.nbytes) + (0 if parts.ks_m_s is None else int(parts.ks_m_s.nbytes))
         + sum(int(np.asarray(getattr(cfg, a)).nbytes) for _k, a in _CFG_ARRAYS) + int(np.asarray(cfg.layers.thickness_m).nbytes) + sum(int(np.asarray(v).nbytes) for v in (cfg.overrides or {}).values()))
    return int(b), int(s)


def _encode(cp: Any, dev: int, head: Any, parts: Any, dims: dict, original: Any, closure: list, closed_faces: list, wind_record: dict) -> AcceptedBoundaryImage:
    """The ONE cold download: every array of the accepted boundary into owned host arrays (chunked counted `d2h`), after the bitwise host-record / device-map checks, the rebuilt-topology digests and the lifecycle
    water identity. Nothing on the device is changed."""
    from maple_syrup import floating_checkpoint_cuda as fcc
    from maple_syrup.pond_bed import physical_full_source

    col, op, cfg, bed = parts.column, parts.matrix_op, parts.config, parts.bed
    topology, held, datum = parts.routing
    maps = col._maps
    L, N = dims["n_layers"], dims["n_cells"]
    for name, a in (("root depth", head.root.depth_m), ("root prepared depth", head.root.depth0_m)):
        if a is not maps["soil_depth"] and not _same_bits(cp, a, maps["soil_depth"]):
            _fail(f"the {name} is not bit for bit the root column's canonical depth map")
    if parts.surface_depth_m is not bed.water.depth_m and not _same_bits(cp, parts.surface_depth_m, bed.water.depth_m):
        _fail("the boundary surface depth is not bit for bit the bed's water depth")
    if float(parts.t_s).hex() != float(parts.water_state.t_s).hex():
        _fail("the boundary clock differs from the soil clock")
    if np.ascontiguousarray(parts.edges_host).tobytes() != np.ascontiguousarray(cfg.nominal_edges_m).tobytes():
        _fail("the root's sealed host edges are not the config's nominal edges")
    bed_arrays: dict = {}
    state_arrays: dict = {}

    def owned(name: str, a: Any, table: dict) -> None:
        h = fcc.d2h(a) if type(a) is cp.ndarray else np.array(a, copy=True, order="C")  # device: cold counted chunked download; host: one owned copy
        if not pc._dtype_ok(h.dtype.str) or h.ndim > pc._MAX_NDIM or name in table:
            _fail(f"array {name}: dtype {h.dtype.str} / rank {h.ndim} is not allowed, or the name repeats")
        if h.dtype.kind == "f" and name != "rt_friction" and not np.isfinite(h).all():
            _fail(f"array {name} holds non-finite values (a file of this profile never stores them)")
        table[name] = h

    def put_state(name: str, a: Any) -> None:
        owned(name, a, state_arrays)

    def put_bed(name: str, a: Any) -> None:
        owned(name, a, bed_arrays)

    with _typed("the accepted boundary cannot be downloaded"):
        put_state("host_active", np.ascontiguousarray(parts.host_active).reshape(-1))
        put_state("edges_host", parts.edges_host)
        put_state("host_depth", parts.host_depth)
        if not fcc.stream_equal(maps["soil_depth"], state_arrays["host_depth"]) or not fcc.stream_equal(maps["active"], state_arrays["host_active"]):
            _fail("the root's sealed host canonical-depth / mask records are not bit for bit the column's device maps")
        put_state("fl_water", parts.water_state.water_m)
        put_state("hist_wetting", parts.history.wetting_m)
        put_state("hist_cum_intake", parts.history.cumulative_intake_m)
        put_state("col_theta_field_capacity", maps["theta_field_capacity"])
        put_state("col_theta_saturation", maps["theta_saturation"])
        if parts.ks_m_s is not None:
            put_state("root_ks", parts.ks_m_s)
        put_state("surf_qx", parts.qx_m2_s)
        put_state("surf_qy", parts.qy_m2_s)
        put_state("rt_held_source", held)
        put_state("rt_source_z_full", np.asarray(topology.source_z_full))
        put_state("rt_active", np.asarray(topology.active))
        put_state("rt_friction", np.asarray(topology.friction))
        put_state("rt_datum_full", datum.initial_full_m)
        put_state("rt_datum_committed", datum.initial_committed_m)
        config_meta = _config_capture(cfg, put_state)
        bed_meta = _bed_capture(cp, dev, bed, put_bed, put_bed)
    current = _topology_meta(topology)
    _rebuild_topology(current, state_arrays["rt_source_z_full"], state_arrays["rt_active"], state_arrays["rt_friction"])  # an unsaveable topology is refused at SAVE, never first at load
    with _typed("the retained routing source / datum do not reproduce their topology"):
        full = physical_full_source(state_arrays["rt_datum_full"], state_arrays["rt_datum_committed"], state_arrays["rt_held_source"], state_arrays["rt_active"])
    if not _host_same(full, topology.source_z_full):
        _fail("the retained routing source / datum do not reproduce their topology source bit for bit")
    if state_arrays["rt_active"].reshape(-1).tobytes() != state_arrays["host_active"].tobytes():
        _fail("the routing topology's active mask is not the column's active-mask pattern")
    with _typed("the lifecycle head record is refused"):
        record = lc.head_record(head)
        record = json.loads(pc._json_dumps(record))
        lc._check_provenance_cuda(dict(record["provenance"]), parts.source_witness)
    meta = {"dims": dict(dims), "config": config_meta,
            "root": {"column_sha256": col.sha256, "matrix_op_sha256": op.sha256, "mask_sha256": col.mask_sha256, "edges_sha256": col.edges_sha256, "generation": int(parts.generation),
                     "source_witness": parts.source_witness, "layouts": {k: str(v) for k, v in dict(col.layouts).items()}, "op_layouts": {k: str(v) for k, v in dict(op.layouts).items()},
                     "has_ks": parts.ks_m_s is not None, "cell_area_m2_hex": _hexf(col.cell_area_m2), "soil_t_s_hex": _hexf(parts.water_state.t_s), "diffusion_mode": col.diffusion_mode},
            "bed": bed_meta,
            "routing": {"current": current, "original": _original_meta(original), "closure_history": closure, "closed_faces": closed_faces},
            "head": {"record": record, "role": head.role, "t_s_hex": _hexf(head.t_s)},
            "wind_context": {"record": json.loads(pc._json_dumps(wind_record))}}
    try:
        meta = json.loads(pc._json_dumps(meta))  # strict JSON canonical form: exactly what a file stores
    except (TypeError, ValueError) as exc:
        _fail(f"the boundary metadata is not strict JSON: {exc}")
    _check_image_meta(meta)
    _audit_table(_table_of(state_arrays), _state_specs(meta), STATE_NAME, 1 << 62)
    _audit_table(_table_of(bed_arrays), _bed_specs(meta), BED_NAME, 1 << 62)
    return AcceptedBoundaryImage(meta, bed_arrays, state_arrays)


def _stage_save(lineage: Any, factory: Any, original_topology: Any, wind_context: Any, closure_history: Any, terrain_source: Any, q: dict, B: int, before_admission: Any = None, limit: Any = None) -> tuple:
    """Shared body of `save` and the in-memory capture (module docstring, SAVE order). Returns `(cp, dev, head, image, device_need, host_need, transfers)`."""
    from maple.core.backend import read_transfer_counters

    from maple_syrup import floating_event_lifecycle_cuda as flc
    from maple_syrup import floating_pond as fp
    from maple_syrup import floating_soil_layers_cuda as fcu
    from maple_syrup import floating_wind_handoff_cuda as whc

    closure = _closure_records(closure_history)
    try:
        head, parts = lc.capture_accepted_boundary_parts(lineage)  # every eligibility refusal, before any device or array work
    except AcceptedBoundaryCheckpointError:
        raise
    except lc.LifecycleError as exc:
        _fail(str(exc))
    cp, dev = _gate(parts.column.device_id)  # the CURRENT device FIRST
    dims = _preflight_parts(cp, dev, head, parts)
    with _typed("the wind context is not the live context of this boundary"):
        wind_record = whc.check_wind_context_cuda(wind_context, head, terrain_source=terrain_source)
    bed_context = wind_context.bed_context
    topology = parts.routing[0]
    closed_faces = _check_origin(original_topology, topology, parts.routing[2], closure)
    if before_admission is not None:
        before_admission()  # the file writer's path checks (metadata), still before any heavy IO or transfer
    bed_bytes, state_bytes = _payload_nbytes(parts)
    if limit is not None and bed_bytes + state_bytes > limit:
        _fail(f"the checkpoint needs about {bed_bytes + state_bytes} uncompressed bytes, above max_bytes = {limit}; nothing was read or written")
    plan_meta ={"dims": dims, "routing": {"original": {"outlets": [0] * len(original_topology.outlets)}}}
    d_need, h_need = _need_bytes(plan_meta, bed_bytes, state_bytes, MAX_CLOSURE_BYTES // 16 + len(pc._json_dumps(closure)), B, _cold_bytes(), load=False)
    fcu.admit(cp, dev, d_need, h_need, q, "the accepted-boundary checkpoint save (host copies, native validation scratch, canonical-depth check, storage packet)")
    counter = read_transfer_counters()
    source_digest = _parts_digest(cp, parts, bed_context, original_topology)
    # ---- the cold native carrier FIRST: the caller's factory is the ONLY callback and precedes every validation and the download
    with _typed("the boundary cannot open a native carrier"):
        vert = fp.FloatingPondVertical.from_boundary(head.root, batch_cells=B, **q)
    event = factory(vert, topology)  # the caller's static recipe on the CARRIED routing topology, outside every mint window
    with _typed("the boundary is not a valid native continued state"):
        lc._admit_native(event, vert)
        if event.control.backend != "cuda" or event.control.bed_storage != "dense" or tuple(event.shape) != (dims["ny"], dims["nx"]):
            _fail("the factory's event must be the same Dense CUDA case as the boundary")
        state = event.continued_state(parts.bed, vert.initial_soil_water(), routing=parts.routing, depth_m=parts.surface_depth_m, qx_m2_s=parts.qx_m2_s, qy_m2_s=parts.qy_m2_s, t_s=float(parts.t_s))
        lc._admit_state(event, vert, state, parts.bed, float(parts.t_s))
        _carrier_checks(event, vert, parts, wind_record["descriptor_sha256"])
    del state, event, vert
    if lineage.head is not head:
        _fail("the lineage head changed during the caller's factory; nothing was written")
    if _parts_digest(cp, parts, bed_context, original_topology) != source_digest:
        _fail("post-factory integrity failed: the source boundary or static context changed; nothing was written")
    with _typed("the boundary bed is refused by the native validators"):
        _native_bed_checks(parts, bed_context)
        led = lc._scalar_ledger(dict(head.ledger))
        lc._balance_check(led, flc.stored_m3_cuda(parts.column, parts.water_state, parts.surface_depth_m, float(parts.column.cell_area_m2), q))
    image = _encode(cp, dev, head, parts, dims, original_topology, closure, closed_faces, wind_record)
    if lineage.head is not head:
        _fail("the lineage head changed during the save; nothing was written")
    _CAPTURED_IMAGES[image] = _image_digest(image)
    delta = read_transfer_counters().delta(counter)
    transfers = {f.name: int(getattr(delta, f.name)) for f in dataclasses.fields(delta)}
    return cp, dev, head, image, d_need, h_need, transfers


def capture_accepted_boundary_image_cuda(lineage: Any, factory: Any, *, original_topology: Any, wind_context: Any, closure_history: Any, terrain_source: Any, available_bytes_fn: Any, host_available_bytes_fn: Any,
                                         reserve_bytes: Any = 0, host_reserve_bytes: Any = 0, memory_budget_bytes: Any, host_memory_budget_bytes: Any, batch_cells: int = 64) -> AcceptedBoundaryImage:
    """TRANSPARENT in-memory capture: exactly the validated host image a save would write (same order, same refusals, same single cold download), without any file. The head and every device array are untouched."""
    if not callable(factory):
        _fail("factory must be callable: factory(vertical, carried_topology) -> PondEvent")
    q = _quota(available_bytes_fn, reserve_bytes, host_available_bytes_fn, host_reserve_bytes, memory_budget_bytes, host_memory_budget_bytes)
    return _stage_save(lineage, factory, original_topology, wind_context, closure_history, terrain_source, q, _batch(batch_cells))[3]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish_noreplace(staging: Path, target: Path) -> None:
    from maple_syrup.dependency_bundle import BundleError, _rename_noreplace

    try:
        _rename_noreplace(staging, target)  # atomic renameat2(RENAME_NOREPLACE): never replaces anything
    except BundleError as exc:
        _fail(f"cannot publish without replacing anything (nothing was overwritten): {exc}")


def _file_table(root: Path, limit: int) -> dict:
    out = {}
    for name in ARRAY_FILES:
        try:
            digest, size = pc._hash_file(root / name, limit)
        except pc.PondCheckpointError as exc:
            _fail(str(exc))
        out[name] = {"size": int(size), "sha256": digest}
    return out


def save_accepted_boundary_checkpoint_cuda(path: Any, lineage: Any, factory: Any, identity: dict, *, original_topology: Any, wind_context: Any, closure_history: Any, terrain_source: Any, available_bytes_fn: Any,
                                           host_available_bytes_fn: Any, reserve_bytes: Any = 0, host_reserve_bytes: Any = 0, memory_budget_bytes: Any, host_memory_budget_bytes: Any,
                                           max_bytes: int = DEFAULT_MAX_CHECKPOINT_BYTES, batch_cells: int = 64) -> dict:
    """Write a NEW accepted-boundary checkpoint directory of the lineage's accepted head (module docstring). Returns exactly `{"path": Path, "manifest_sha256": str}`; the digest is REQUIRED by the loader. Never overwrites."""
    if not callable(factory):
        _fail("factory must be callable: factory(vertical, carried_topology) -> PondEvent")
    q = _quota(available_bytes_fn, reserve_bytes, host_available_bytes_fn, host_reserve_bytes, memory_budget_bytes, host_memory_budget_bytes)
    limit, B, ident = _limit(max_bytes), _batch(batch_cells), _identity(identity)
    cell: dict = {}

    def path_checks() -> None:
        target = Path(path)
        if os.path.lexists(target):
            _fail(f"checkpoint path already exists (no overwrite): {target}")
        parent = target.resolve().parent
        if not parent.is_dir():
            _fail(f"the parent directory of the checkpoint does not exist: {parent}")
        cell["parent"], cell["target"] = parent, parent / target.name

    cp, dev, _head, image, d_need, h_need, transfers = _stage_save(lineage, factory, original_topology, wind_context, closure_history, terrain_source, q, B, path_checks, limit)
    parent, target = cell["parent"], cell["target"]
    tables = {BED_NAME: _table_of(image.bed_arrays), STATE_NAME: _table_of(image.state_arrays)}
    payload = sum(a.nbytes for a in image.bed_arrays.values()) + sum(a.nbytes for a in image.state_arrays.values())
    n_arrays = len(image.bed_arrays) + len(image.state_arrays)
    if payload > limit or n_arrays > MAX_ARRAYS:
        _fail(f"the checkpoint needs {payload} uncompressed bytes in {n_arrays} arrays, above max_bytes = {limit} or the array-count bound {MAX_ARRAYS}; nothing was written")
    manifest = {"profile": PROFILE, "schema": SCHEMA, "identity": ident, "source": _source_pair(), "kernel": _kernel(), "runtime": _runtime(cp, dev), "array_backend": "cupy", "hydraulic_backend": "cuda",
                "bed_storage": "dense", **image.meta, "arrays": tables,
                "receipt": {"schema": RECEIPT_SCHEMA, "profile": PROFILE, "kind": "accepted_boundary", "n_arrays": int(n_arrays), "payload_bytes": int(payload), "admitted_device_bytes": int(d_need),
                            "admitted_host_bytes": int(h_need), "batch_cells": int(B), "transfers": transfers, "scope": SCOPE}}
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.partial-", dir=parent))
    try:
        np.savez(staging / BED_NAME, **image.bed_arrays)
        np.savez(staging / STATE_NAME, **image.state_arrays)
        total = 0
        for name in ARRAY_FILES:  # the SAME audits the loader runs, on what was actually written
            try:
                sizes = pc._zip_audit(staging / name, limit, budget_used=total)
                pc._npy_preflight(staging / name, sizes, tables[name])
            except pc.PondCheckpointError as exc:
                _fail(f"the written archive {name} fails its own audit: {exc}")
            if set(sizes) != {n + ".npy" for n in tables[name]}:
                _fail(f"the written archive {name} does not hold exactly the declared arrays")
            total += sum(sizes.values())
        manifest["files"] = _file_table(staging, limit)
        sealed = pc._seal_manifest(manifest)
        try:
            text = pc._json_dumps(sealed)
        except (TypeError, ValueError) as exc:
            _fail(f"the manifest is not strict JSON: {exc}")
        if len(text.encode()) > MAX_MANIFEST_BYTES:
            _fail("the manifest exceeds its bounded size")
        for name in ARRAY_FILES:  # durability: payload files first, the manifest sealed LAST, then the directory
            _fsync_file(staging / name)
        with (staging / MANIFEST_NAME).open("x", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_dir(staging)
        _publish_noreplace(staging, target)
    except BaseException:
        if staging.exists():  # only OUR temporary directory; a published target never exists under this name
            shutil.rmtree(staging, ignore_errors=True)
        raise
    try:
        _fsync_dir(parent)
    except OSError as exc:
        _fail(f"INDETERMINATE durability: the checkpoint was published at {target} but the parent directory fsync failed ({exc}); the published directory is preserved")
    return {"path": target, "manifest_sha256": sealed["manifest_sha256"]}


def _read_json(path: Path) -> dict:
    def no_constants(token: str) -> Any:
        raise ValueError(f"non-finite JSON constant {token}")

    def no_duplicates(pairs: list) -> dict:
        out: dict = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate manifest key {k!r}")
            out[k] = v
        return out

    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_MANIFEST_BYTES + 1)
        if len(raw) > MAX_MANIFEST_BYTES:
            _fail("the manifest exceeds its bounded size")
        data = json.loads(raw.decode("utf-8"), parse_constant=no_constants, object_pairs_hook=no_duplicates)
    except (ValueError, UnicodeDecodeError, RecursionError, OSError) as exc:
        _fail(f"the manifest is not strict JSON: {exc}")
    if type(data) is not dict:
        _fail("the manifest must be a JSON object")
    return data


def _plain_dir(path: Any) -> tuple[Path, int]:
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        _fail(f"checkpoint path is not a plain directory: {root}")
    root = root.resolve()
    if {p.name for p in root.iterdir()} != {MANIFEST_NAME, *ARRAY_FILES}:
        _fail("an accepted-boundary checkpoint directory holds exactly the manifest and the two array archives")
    for name in (MANIFEST_NAME, *ARRAY_FILES):
        info = os.lstat(root / name)
        if not stat.S_ISREG(info.st_mode):
            _fail(f"{name} is not a regular file")
    msize = int(os.lstat(root / MANIFEST_NAME).st_size)
    if msize > MAX_MANIFEST_BYTES:
        _fail("the manifest exceeds its bounded size")
    return root, msize


def _file_stamps(root: Path) -> tuple:
    out = []
    for name in (MANIFEST_NAME, *ARRAY_FILES):
        info = os.lstat(root / name)
        if not stat.S_ISREG(info.st_mode):
            _fail(f"{name} is not a regular file")
        out.append((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return tuple(out)


def _check_manifest(root: Path, expected: dict, seal: Any, limit: int, runtime: Any) -> tuple[dict, int, int]:
    """Everything verifiable WITHOUT a payload array: strict bounded JSON, closed keys, own seal == the caller's EXPECTED digest, profile / schema, identity, SOURCE PAIR, kernel/ABI descriptor, backends, runtime / device
    class (when a live `runtime` is given), the closed image vocabulary, the closed receipt, the file table against the directory, the analytic array tables. Returns `(manifest, bed_bytes, state_bytes)`."""
    seal = _sha(seal, "expected_manifest_sha256") if type(seal) is str else _fail("expected_manifest_sha256 is REQUIRED (the sealed digest the writer returned)")
    data = _read_json(root / MANIFEST_NAME)
    if set(data) != MANIFEST_KEYS:
        _fail(f"manifest keys mismatch: missing {sorted(MANIFEST_KEYS - set(data))}, unknown {sorted(set(data) - MANIFEST_KEYS)}")
    try:
        own = pc._seal_manifest(data)["manifest_sha256"]
    except (TypeError, ValueError) as exc:
        _fail(f"the manifest cannot be canonicalised: {exc}")
    if _sha(data["manifest_sha256"], "manifest_sha256") != own:
        _fail("manifest hash mismatch (the manifest was modified)")
    if data["manifest_sha256"] != seal:
        _fail("the sealed manifest digest differs from the caller's EXPECTED digest (a different or re-sealed file)")
    if data["profile"] != PROFILE or data["schema"] != SCHEMA:
        _fail(f"unknown profile / schema {data['profile']!r} / {data['schema']!r} (this loader reads only {PROFILE}; the H0, /7 /8, continued and lifecycle profiles have their own loaders; nothing is migrated)")
    if data["identity"] != expected:
        _fail("the checkpoint identity differs from the expected identity")
    if data["source"] != _source_pair():
        _fail("source pair mismatch: the imported maple_syrup / maple packages differ from the ones that wrote the checkpoint (refused before any payload is read)")
    if data["kernel"] != _kernel():
        _fail("kernel/ABI descriptor mismatch: the CUDA kernels differ from the ones that wrote the checkpoint (refused before any payload is read)")
    if data["array_backend"] != "cupy" or data["hydraulic_backend"] != "cuda" or data["bed_storage"] != "dense":
        _fail("unsupported backend or bed storage (this profile is cupy / cuda / dense only)")
    rt = _keys(data["runtime"], RUNTIME_KEYS, "runtime")
    if type(rt["cupy"]) is not str or type(rt["cuda_runtime"]) is not int or type(rt["device_name"]) is not str or type(rt["compute_capability"]) is not str:
        _fail("runtime: malformed CuPy / CUDA runtime / device class record")
    if runtime is not None and rt != runtime:
        _fail(f"runtime mismatch: the file was written under {rt}, this process runs {runtime} (same device class, CUDA runtime and CuPy build are required: the derived soil sums are compared bitwise)")
    receipt = _keys(data["receipt"], RECEIPT_KEYS, "receipt")
    if (receipt["schema"] != RECEIPT_SCHEMA or receipt["profile"] != PROFILE or receipt["kind"] != "accepted_boundary" or receipt["scope"] != SCOPE or type(receipt["transfers"]) is not dict
            or any(type(k) is not str or type(v) is not int for k, v in receipt["transfers"].items())):
        _fail("receipt: not the closed native accepted-boundary receipt")
    for k in ("n_arrays", "payload_bytes", "admitted_device_bytes", "admitted_host_bytes", "batch_cells"):
        _nat(receipt[k], f"receipt.{k}")
    meta = _check_image_meta({k: data[k] for k in IMAGE_KEYS})
    files = _keys(data["files"], ARRAY_FILES, "files")
    for name in ARRAY_FILES:
        rec = _keys(files[name], ("size", "sha256"), f"files.{name}")
        _nat(rec["size"], f"files.{name}.size")
        _sha(rec["sha256"], f"files.{name}.sha256")
        if int(os.lstat(root / name).st_size) != rec["size"]:
            _fail(f"file size mismatch: {name}")
    if files[BED_NAME]["size"] + files[STATE_NAME]["size"] > limit:
        _fail(f"the checkpoint holds more than max_bytes = {limit}")
    tables = _keys(data["arrays"], ARRAY_FILES, "arrays")
    bed_bytes = _audit_table(tables[BED_NAME], _bed_specs(meta), BED_NAME, limit)
    state_bytes = _audit_table(tables[STATE_NAME], _state_specs(meta), STATE_NAME, limit)
    if bed_bytes + state_bytes > limit or len(tables[BED_NAME]) + len(tables[STATE_NAME]) > MAX_ARRAYS:
        _fail("the declared arrays exceed max_bytes or the array-count bound")
    if receipt["n_arrays"] != len(tables[BED_NAME]) + len(tables[STATE_NAME]) or receipt["payload_bytes"] != bed_bytes + state_bytes:
        _fail("receipt: the array count / payload bytes differ from the array tables")
    return data, bed_bytes, state_bytes


def read_accepted_boundary_manifest(path: Any, expected_identity: dict, expected_manifest_sha256: str, *, max_bytes: int = DEFAULT_MAX_CHECKPOINT_BYTES) -> dict:
    """HOST-ONLY verified metadata read (no CuPy, no device, no payload array): the strict closed manifest after the seal / profile / identity / source-pair / kernel / vocabulary / table checks. The runtime / device class
    is NOT compared here (no device is queried); `load` compares it. Returns the manifest dict."""
    limit, expected = _limit(max_bytes), _identity(expected_identity)
    root, _msize = _plain_dir(path)
    return _check_manifest(root, expected, expected_manifest_sha256, limit, None)[0]


def _read_arrays(path: Path, table: dict, limit: int, used_budget: int, float_any: Any) -> dict:
    """Hash-verified archive -> owned host arrays: central-directory audit (stored `.npy` members only, bounded bytes), bounded `.npy` header preflight against the table, exact member set, then the bounded read."""
    try:
        sizes = pc._zip_audit(path, limit, budget_used=used_budget)
        pc._npy_preflight(path, sizes, table)
    except pc.PondCheckpointError as exc:
        _fail(str(exc))
    if set(sizes) != {n + ".npy" for n in table} or len(sizes) > MAX_ARRAYS:
        _fail(f"{path.name}: archive members differ from the array table")
    out: dict = {}
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != set(table):
                _fail(f"{path.name}: archive members differ from the array table")
            for name, rec in table.items():
                a = np.array(archive[name], copy=True, order="C")
                if a.dtype.str != rec["dtype"] or list(a.shape) != rec["shape"]:
                    _fail(f"{path.name}: array {name} differs from its declared dtype / shape")
                if a.dtype.kind == "f" and name not in float_any and not np.isfinite(a).all():
                    _fail(f"{path.name}: array {name} holds non-finite values")
                out[name] = a
    except AcceptedBoundaryCheckpointError:
        raise
    except Exception as exc:
        _fail(f"{path.name} cannot be read: {exc}")
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------
# restore (host image -> device parts -> the owning lifecycle factory)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _config_restore(meta: dict, st: dict) -> Any:
    from maple_syrup import native_floating_soil as nfs

    sc = {k: (None if v is None else _unhex(v, k)) for k, v in meta["scalars"].items()}
    overrides = None if meta["overrides"] is None else {k: st[_OVERRIDE_PREFIX + k] for k in meta["overrides"]}
    with _typed("the stored native config is refused by native_floating_config"):
        cfg = nfs.native_floating_config(layer_thickness_m=st["cfg_thickness_m"], grain_texture=st["cfg_grain_texture"], organic_matter_percent=st["cfg_organic_matter_percent"],
                                         bulk_density_kg_m3=sc["bulk_density_kg_m3"], latent_theta_field_capacity=st["cfg_latent_theta_field_capacity"],
                                         latent_theta_saturation=st["cfg_latent_theta_saturation"], theta_residual=sc["theta_residual"], theta_evaporation_stress=sc["theta_evaporation_stress"],
                                         evaporation_factor=sc["evaporation_factor"], diffusivity_m2_s=st["cfg_diffusivity_m2_s"], bottom_drainage=meta["bottom_drainage"],
                                         matrix_conductivity_m_s=sc["matrix_conductivity_m_s"], matrix_suction_m=sc["matrix_suction_m"], matrix_vegetation_factor=sc["matrix_vegetation_factor"],
                                         initial_wetting_m=sc["initial_wetting_m"], initial_cumulative_intake_m=sc["initial_cumulative_intake_m"], overrides=overrides, backend="cuda",
                                         matrix_conductivity_mode=meta["matrix_conductivity_mode"], latent_saturated_conductivity_m_s=sc["latent_saturated_conductivity_m_s"],
                                         property_mode=meta["property_mode"])
    if cfg.sha256 != meta["sha256"] or cfg.property_mode != meta["property_mode"]:
        _fail("the reconstructed native config does not reproduce the recorded config sha256 (every scalar, layer input and override map is bound into it)")
    return cfg


def _bed_restore(meta: dict, bed_arrays: dict) -> Any:
    """A HOST `BedState` of the actual MAPLE holders (explicit constructors of the bound dataclasses; ledger / committed topography through the accepted native decoder). Every table array is used exactly once."""
    from maple.core.types.topographic_commit import CommittedTopographyState

    from maple_syrup.sediment_bed import BedState

    used: set = set()

    def get(name: Any) -> np.ndarray:
        if type(name) is not str or name not in bed_arrays:
            _fail(f"unknown bed array reference {name!r}")
        if name in used:
            _fail(f"aliased bed array {name}")
        used.add(name)
        return bed_arrays[name]

    built: dict = {}
    for attr, _prefix, module, name in _HOLDERS:
        cls = _holder_class(module, name)
        rec = meta["holders"][attr]
        if set(rec["arrays"]) | set(rec["scalars"]) != set(_holder_fields(cls)):
            _fail(f"bed.holders.{attr}: the stored field census is not the bound MAPLE {name}'s (the dependency's dataclass changed)")
        kw = {fname: get(key) for fname, key in rec["arrays"].items()}
        kw.update({fname: _scalar_dec(enc, f"bed.holders.{attr}.{fname}") for fname, enc in rec["scalars"].items()})
        try:
            built[attr] = cls(**kw)
        except Exception as exc:
            _fail(f"the native MAPLE {name} constructor refused the stored fields: {exc}")
    try:
        ledger = pc._native_decode(meta["native"]["ledger"], get)
        committed = pc._native_decode(meta["native"]["committed_topography"], get)
    except pc.PondCheckpointError as exc:
        _fail(f"the native ledger / committed topography cannot be decoded: {exc}")
    if type(committed) is not CommittedTopographyState or type(ledger) not in tuple(t for t in pc._native_registry().values() if t is not CommittedTopographyState):
        _fail("the decoded native ledger / committed topography are not the registered MAPLE types")
    if used != set(bed_arrays):
        _fail("unused or missing bed arrays")
    if float(committed.last_commit_time_s).hex() != meta["commit"]["last_commit_time_s_hex"] or int(committed.commit_count) != meta["commit"]["commit_count"]:
        _fail("the decoded committed topography's commit stamp / count differ from the manifest record")
    return BedState(voxel_column=built["voxel_column"], active_layer=built["active_layer"], water=built["water"], ledger=ledger, committed_topography=committed, sediment_availability=built["sediment_availability"])


def _seal_host(a: np.ndarray) -> np.ndarray:
    a = np.array(a, copy=True, order="C")
    a.flags.writeable = False
    return a


def _decode(cp: Any, dev: int, meta: dict, bed_arrays: dict, st: dict, original: Any, q: dict) -> Any:
    """Host image -> `AcceptedBoundaryParts` on the device through the PUBLIC / native factories only, every content identity reproduced exactly. Nothing is derived from the bed, no texture / provider is evaluated, no
    lifecycle object is minted here."""
    from maple.core.backend import freeze, to_device, to_device_tree

    from maple_syrup import floating_matrix_infiltration as fm
    from maple_syrup import floating_soil_layers as fsl
    from maple_syrup import native_floating_soil_cuda as ncuda
    from maple_syrup.pond_event import PondDatum

    d, r, h = meta["dims"], meta["root"], meta["head"]
    L, N = d["n_layers"], d["n_cells"]
    comp = {**q, "reserve_bytes": 0, "host_reserve_bytes": 0}  # the composed admission already counted each pool's reserve once
    cfg = _config_restore(meta["config"], st)
    if cfg.layers.n_layers != L or cfg.grain_texture.shape[0] != d["n_classes"] or np.ascontiguousarray(cfg.nominal_edges_m).tobytes() != st["edges_host"].tobytes():
        _fail("the reconstructed config's layers / classes / nominal edges differ from the stored root")
    if st["rt_active"].reshape(-1).tobytes() != st["host_active"].tobytes():
        _fail("the stored routing mask is not the stored column mask pattern")
    area = _unhex(r["cell_area_m2_hex"], "root.cell_area_m2_hex")
    t_s = _unhex(h["t_s_hex"], "head.t_s_hex")

    def up(a: np.ndarray) -> Any:
        return to_device(np.ascontiguousarray(a), cp)  # MAPLE's counted host->device helper

    with _typed("the stored root cannot be rebuilt by the native device factories"):
        column = ncuda._device_column(cp, cfg, up(st["col_theta_field_capacity"]), up(st["col_theta_saturation"]), up(st["host_depth"]), up(st["host_active"]), area, comp)
        if (column.sha256 != r["column_sha256"] or column.mask_sha256 != r["mask_sha256"] or column.edges_sha256 != r["edges_sha256"] or {k: str(v) for k, v in dict(column.layouts).items()} != r["layouts"]
                or column.diffusion_mode != r["diffusion_mode"]):
            _fail("the rebuilt root column does not reproduce the recorded content identity (maps, depth, mask, edges, law scalars)")
        ks = up(st["root_ks"]) if r["has_ks"] else None
        op = ncuda._device_op(cfg, column, ks, comp)
        if op.sha256 != r["matrix_op_sha256"] or {k: str(v) for k, v in dict(op.layouts).items()} != r["op_layouts"]:
            _fail("the rebuilt matrix operator does not reproduce the recorded content identity")
        state = fsl.floating_continued_state(column, up(st["fl_water"]), t_s, **comp)  # exact W and clock; the native state check (0 <= W <= capacity, rock slots 0)
        history = fm.floating_matrix_history(op, wetting_m=up(st["hist_wetting"]), cumulative_intake_m=up(st["hist_cum_intake"]), **comp)  # exact J / I
    with _typed("the stored bed cannot be rebuilt by the native constructors"):
        bed = to_device_tree(_bed_restore(meta["bed"], bed_arrays), cp)  # counted MAPLE transfer of the whole bed tree
    vox = bed.voxel_column.mass_kg
    if type(vox) is not cp.ndarray or int(vox.device.id) != dev or [int(n) for n in vox.shape] != meta["bed"]["voxel_shape"]:
        _fail("the placed bed is not resident on the current device with the recorded voxel shape")
    topology = _rebuild_topology(meta["routing"]["current"], st["rt_source_z_full"], st["rt_active"], st["rt_friction"])
    datum = PondDatum(initial_full_m=np.array(st["rt_datum_full"], copy=True, order="C"), initial_committed_m=np.array(st["rt_datum_committed"], copy=True, order="C"))
    closed = _check_origin(original, topology, datum, meta["routing"]["closure_history"])
    if _original_meta(original) != meta["routing"]["original"] or closed != meta["routing"]["closed_faces"]:
        _fail("the caller's original topology is not the one this checkpoint was saved against (identity / source / topology digests, outlets, fixed exterior elevations or closed faces differ)")
    held = freeze(up(st["rt_held_source"]))
    record = h["record"]
    return lc.AcceptedBoundaryParts(column, op, ks, history, state, cfg, int(r["generation"]), r["source_witness"], bed, _seal_host(st["host_active"]), _seal_host(st["edges_host"]), _seal_host(st["host_depth"]),
                                    bed.water.depth_m, up(st["surf_qx"]), up(st["surf_qy"]), (topology, held, datum), t_s, dict(record["ledger"]), dict(record["provenance"]), int(record["seq"]), "boundary")


def _precheck_wind_record(cp: Any, dev: int, record: dict, parts: Any, bed_context: Any, terrain_source: Any) -> None:
    """Everything `restore_wind_context_cuda` will require, proven BEFORE the head is minted (it needs a genuine Boundary and therefore runs after the install): this device, the static grid / classes, the terrain
    identity (canonical JSON) and the explicit native terrain pairing. The descriptor is proven by `_carrier_checks`."""
    from maple_syrup import floating_wind_handoff as wh
    from maple_syrup import floating_wind_handoff_cuda as whc
    from maple_syrup import sediment_bed as sb

    if not isinstance(bed_context, sb.BedContext):
        _fail("bed_context must be the static native BedContext of the case")
    ny, nx, K = int(bed_context.geometry.ny), int(bed_context.geometry.nx), len(bed_context.grain_classes.classes)
    whc.record_soil_water_policy(record,parts.ledger)
    if record.get("schema") not in (whc.CONTEXT_SCHEMA,whc.CONTEXT_SCHEMA_LOSS) or record["device_id"] != dev or record["shape"] != [ny, nx] or record["n_classes"] != K:
        _fail("the stored wind context record names another schema, device, grid or class count than the current case (the same device id is required)")
    live = sb.terrain_identity(bed_context)
    if wh._json(live) != wh._json(record.get("terrain")):
        _fail("the bed context terrain (fixed base / domain) differs from the stored wind context identity")
    whc._terrain_pairing(cp, dev, bed_context, live, terrain_source, ny, nx)
    if record["source_witness"] != parts.source_witness or record["config_sha256"] != parts.config.sha256:
        _fail("the stored wind context names another cold anchor / config than the restored root")


def _restore_image(cp: Any, dev: int, meta: dict, bed_arrays: dict, state_arrays: dict, factory: Any, original: Any, bed_context: Any, terrain_source: Any, q: dict, B: int) -> tuple:
    from maple_syrup import floating_wind_handoff_cuda as whc

    parts = _decode(cp, dev, meta, bed_arrays, state_arrays, original, q)
    record = meta["wind_context"]["record"]
    with _typed("the restored boundary is refused before any head exists"):
        _precheck_wind_record(cp, dev, record, parts, bed_context, terrain_source)
        _native_bed_checks(parts, bed_context)
        digest = _parts_digest(cp, parts, bed_context, original)  # BEFORE the caller's factory
    proof = {"cp": cp, "context": bed_context, "original": original, "digest": digest, "claimed": False}
    _RESTORE_PARTS[parts] = proof

    def validate_carrier(event: Any, vert: Any, state: Any) -> None:  # AFTER the caller's factory and the native continued_state, outside every mint window
        with _typed("the restored boundary is refused by the native carrier checks"):
            _carrier_checks(event, vert, parts, record["descriptor_sha256"])
            if _parts_digest(cp, parts, bed_context, original) != digest:
                _fail("post-factory integrity failed: a restored array or scalar changed during the caller's factory; nothing was installed")

    try:
        with _typed("the lifecycle head cannot be restored"):
            lineage, boundary = lc.restore_accepted_boundary_lineage(parts, factory, batch_cells=B, validate_carrier=validate_carrier, **q)
    finally:
        _RESTORE_PARTS.pop(parts, None)
    with _typed("the wind context cannot be rebuilt from the restored boundary"):
        context = whc.restore_wind_context_cuda(boundary, bed_context, record, terrain_source=terrain_source, **q)
    return lineage, boundary, context


def restore_accepted_boundary_image_cuda(image: Any, factory: Any, *, original_topology: Any, bed_context: Any, terrain_source: Any, expected_device_id: int, available_bytes_fn: Any, host_available_bytes_fn: Any,
                                         reserve_bytes: Any = 0, host_reserve_bytes: Any = 0, memory_budget_bytes: Any, host_memory_budget_bytes: Any, batch_cells: int = 64) -> AcceptedBoundaryRestore:
    """Restore an unchanged, genuinely captured in-process image. A freely
    constructed or edited transparent image has no completion authority.
    The image arrays are copied into private staging before decoding."""
    if type(image) is not AcceptedBoundaryImage or type(image.bed_arrays) is not dict or type(image.state_arrays) is not dict:
        _fail("image must be an AcceptedBoundaryImage")
    if not callable(factory):
        _fail("factory must be callable: factory(vertical, carried_topology) -> PondEvent")
    q = _quota(available_bytes_fn, reserve_bytes, host_available_bytes_fn, host_reserve_bytes, memory_budget_bytes, host_memory_budget_bytes)
    B = _batch(batch_cells)
    cp, dev = _gate(_nat(expected_device_id, "expected_device_id"))  # the CURRENT device FIRST
    from maple_syrup import floating_soil_layers_cuda as fcu

    try:
        meta = _check_image_meta(json.loads(pc._json_dumps(image.meta)))
    except (TypeError, ValueError) as exc:
        _fail(f"the image metadata is not strict JSON: {exc}")
    for arrays in (image.bed_arrays, image.state_arrays):
        if any(type(a) is not np.ndarray for a in arrays.values()):
            _fail("the image arrays must be host NumPy arrays")
    bed_bytes = _audit_table(_table_of(image.bed_arrays), _bed_specs(meta), BED_NAME, 1 << 62)
    state_bytes = _audit_table(_table_of(image.state_arrays), _state_specs(meta), STATE_NAME, 1 << 62)
    d_need, h_need = _need_bytes(meta, bed_bytes, state_bytes, len(pc._json_dumps(meta)), B, 0, load=True)
    fcu.admit(cp, dev, d_need, h_need, q, "the accepted-boundary image restore (placed arrays, native factories, validation scratch)")
    expected_image_digest = _CAPTURED_IMAGES.get(image)
    if expected_image_digest is None or _image_digest(image) != expected_image_digest:
        _fail("the image is not an unchanged genuine accepted-boundary capture")
    bed_arrays = {name: np.array(a, copy=True, order="C") for name, a in image.bed_arrays.items()}
    state_arrays = {name: np.array(a, copy=True, order="C") for name, a in image.state_arrays.items()}
    owned_image = AcceptedBoundaryImage(meta, bed_arrays, state_arrays)
    if _image_digest(owned_image) != expected_image_digest:
        _fail("the captured image changed during its private staging copy")
    lineage, head, context = _restore_image(cp, dev, meta, bed_arrays, state_arrays, factory, original_topology, bed_context, terrain_source, q, B)
    return AcceptedBoundaryRestore(lineage, head, context, None)


def accepted_boundary_load_need_bytes_cuda(path: Any, expected_identity: dict, expected_manifest_sha256: str, *, expected_device_id: int, available_bytes_fn: Any, host_available_bytes_fn: Any, reserve_bytes: Any = 0,
                                           host_reserve_bytes: Any = 0, memory_budget_bytes: Any, host_memory_budget_bytes: Any, max_bytes: int = DEFAULT_MAX_CHECKPOINT_BYTES, batch_cells: int = 64) -> dict:
    """Verified scalar preflight (gate first, then the strict manifest checks, before any payload hash or array): the declared composed need of `load_accepted_boundary_checkpoint_cuda` as
    `{"device_bytes", "host_bytes", "device_bytes_inclusive", "host_bytes_inclusive"}` (inclusive = + reserve, and + the 64 KiB allowance on the host)."""
    from maple_syrup import floating_soil_layers_cuda as fcu

    q = _quota(available_bytes_fn, reserve_bytes, host_available_bytes_fn, host_reserve_bytes, memory_budget_bytes, host_memory_budget_bytes)
    limit, B, expected = _limit(max_bytes), _batch(batch_cells), _identity(expected_identity)
    cp, dev = _gate(_nat(expected_device_id, "expected_device_id"))
    root, msize = _plain_dir(path)
    cold = _cold_bytes()
    fcu.admit(cp, dev, 0, 3 * msize + BUFFER_BYTES + cold, q, "the accepted-boundary manifest read and first-use source hash")
    data, bed_bytes, state_bytes = _check_manifest(root, expected, expected_manifest_sha256, limit, _runtime(cp, dev))
    d_need, h_need = _need_bytes(data, bed_bytes, state_bytes, msize, B, cold, load=True)
    return {"device_bytes": d_need, "host_bytes": h_need, "device_bytes_inclusive": d_need + q["reserve_bytes"], "host_bytes_inclusive": h_need + fcu.PY_ALLOWANCE_BYTES + q["host_reserve_bytes"]}


def load_accepted_boundary_checkpoint_cuda(path: Any, factory: Any, expected_identity: dict, expected_manifest_sha256: str, *, original_topology: Any, bed_context: Any, terrain_source: Any, expected_device_id: int,
                                           available_bytes_fn: Any, host_available_bytes_fn: Any, reserve_bytes: Any = 0, host_reserve_bytes: Any = 0, memory_budget_bytes: Any, host_memory_budget_bytes: Any,
                                           max_bytes: int = DEFAULT_MAX_CHECKPOINT_BYTES, batch_cells: int = 64) -> AcceptedBoundaryRestore:
    """Restore an accepted-boundary checkpoint (module docstring, LOAD order) onto a FRESH lineage. `factory(vertical, carried_topology) -> PondEvent` is the caller's static recipe; `original_topology` the genuine
    generation-0 topology of the original case (independently supplied, never read from the file); `bed_context` the original static `BedContext` with its terrain owners resident on `expected_device_id`."""
    from maple_syrup import floating_soil_layers_cuda as fcu

    if not callable(factory):
        _fail("factory must be callable: factory(vertical, carried_topology) -> PondEvent")
    if original_topology is None or bed_context is None:
        _fail("original_topology (the genuine generation-0 PondTopology) and bed_context (the original static BedContext) are required")
    q = _quota(available_bytes_fn, reserve_bytes, host_available_bytes_fn, host_reserve_bytes, memory_budget_bytes, host_memory_budget_bytes)
    limit, B, expected = _limit(max_bytes), _batch(batch_cells), _identity(expected_identity)
    dev_id = _nat(expected_device_id, "expected_device_id")
    if type(expected_manifest_sha256) is not str:
        _fail("expected_manifest_sha256 is REQUIRED (the sealed digest the writer returned)")
    cp, dev = _gate(dev_id)  # FIRST: before any reader, path check, hash, array or callback
    root, msize = _plain_dir(path)
    stamps = _file_stamps(root)
    cold = _cold_bytes()
    fcu.admit(cp, dev, 0, 3 * msize + BUFFER_BYTES + cold, q, "the accepted-boundary manifest read and first-use source hash")
    data, bed_bytes, state_bytes = _check_manifest(root, expected, expected_manifest_sha256, limit, _runtime(cp, dev))
    if data["wind_context"]["record"]["device_id"] != dev:
        _fail("the checkpoint was written on another device id than the current device (the same device id is required; refused before any payload is read)")
    d_need, h_need = _need_bytes(data, bed_bytes, state_bytes, msize, B, cold, load=True)
    fcu.admit(cp, dev, d_need, h_need, q, "the accepted-boundary checkpoint load (host archives, placed arrays, native factories, validation scratch)")  # BEFORE any payload byte
    for name in ARRAY_FILES:
        try:
            digest, size = pc._hash_file(root / name, limit)
        except pc.PondCheckpointError as exc:
            _fail(str(exc))
        if size != data["files"][name]["size"] or digest != data["files"][name]["sha256"]:
            _fail(f"file hash/size mismatch: {name}")
    bed_arrays = _read_arrays(root / BED_NAME, data["arrays"][BED_NAME], limit, 0, ())
    state_arrays = _read_arrays(root / STATE_NAME, data["arrays"][STATE_NAME], limit, bed_bytes, ("rt_friction",))
    if _file_stamps(root) != stamps:
        _fail("checkpoint files changed during the authenticated read; no head was installed")
    # Re-authenticate after obtaining owned host arrays, before native state is
    # constructed. The original checkpoint remains the last accepted boundary.
    for name in ARRAY_FILES:
        digest, size = pc._hash_file(root / name, limit)
        if size != data["files"][name]["size"] or digest != data["files"][name]["sha256"]:
            _fail(f"file changed during the authenticated read: {name}")
    if _file_stamps(root) != stamps:
        _fail("checkpoint files changed during final authentication")
    meta = {k: data[k] for k in IMAGE_KEYS}
    lineage, head, context = _restore_image(cp, dev, meta, bed_arrays, state_arrays, factory, original_topology, bed_context, terrain_source, q, B)
    return AcceptedBoundaryRestore(lineage, head, context, data["manifest_sha256"])
