"""Shared inputs of the N1 recovery tests. NOTHING here mocks a backend or a physical law: every bed is an ACTUAL native MAPLE bed and every object is built by the owning SYRUP / MAPLE API.

The tests need real native inputs that this source-only authoring workspace cannot create. They are supplied by the executing environment (Root):

CPU   `MASY_RECOVERY_CASE_DIR` = a compiled native MAPLE Dense case directory (loaded with `maple.case_tools.compilers.case_compiler.load_compiled_case`, placed with `sediment_bed.bed_from_case(case, xp=numpy)`).
      Its bulk density must lie in the provider domain [1000, 1800] kg/m3.

CUDA  `MASY_RECOVERY_CUDA_HARNESS` = "package.module:callable". The callable takes no argument and returns a dict of REAL objects of ONE Dense CUDA case on the current device:
        bed            complete native `sediment_bed.BedState` (resident CuPy leaves), valid by the native validators at clock 0.0 and at the clock `ACCEPTED_T_S`; may carry ponded surface water
        bed_context    the genuine static `sediment_bed.BedContext` (with its fixed base / domain when the case has terrain)
        active_mask    host bool `(ny, nx)` hydraulically active mask
        config         `native_floating_soil.NativeFloatingConfig` with backend "cuda" for this bed (e.g. `recovery_harness.uniform_config(native_bed, "cuda")`)
        event_factory  callable `(vertical, topology=None) -> pond_event.PondEvent` (the static Dense CUDA event; with a topology it builds the event ON that topology, as `begin_occurrence` requires)
        limits         `floating_wind_handoff.WindHandoffLimits`
        terrain_source the sealed `dense_cuda_source.DenseCudaSource` of the terrain profile, or None for a terrain-free context
        quota          dict with exactly: available_bytes_fn, host_available_bytes_fn, reserve_bytes, host_reserve_bytes, memory_budget_bytes, host_memory_budget_bytes (real readers, positive int caps)
        batch_cells    int
      optional:
        live           `(lineage, boundary, wind_context)`: a LIVE accepted Dense CUDA boundary produced by Root's real pipeline on `bed_context` (after real events: ponding, non-zero face fluxes, a closure
                       generation). When present it is the counterpart the recovery is compared with; otherwise the counterpart is the native `start_wind_boundary` of a fresh owner on `bed`.

Without the variable a test is SKIPPED with this explanation (never replaced by a stand-in).
"""
from __future__ import annotations

import gc
import importlib
import os

import numpy as np
import pytest

ENV_CASE = "MASY_RECOVERY_CASE_DIR"
ENV_CUDA = "MASY_RECOVERY_CUDA_HARNESS"
ACCEPTED_T_S = float.fromhex("0x1.0b8e666666664p+14")  # the accepted wind2 end clock of the legacy case
BIG = 1 << 46
THETA_RESIDUAL, THETA_FC, THETA_SAT, KSAT = 0.05, 0.25, 0.5, 1.0e-6


def big_reader() -> int:
    return BIG


def native_cpu_bed():
    """`(NativeBed, BedState, BedContext)` of the real compiled case named by `MASY_RECOVERY_CASE_DIR` (host NumPy)."""
    case_dir = os.environ.get(ENV_CASE)
    if not case_dir:
        pytest.skip(f"{ENV_CASE} is not set: the CPU recovery tests need a real compiled native MAPLE Dense case (see tests/recovery_harness.py)")
    from maple.case_tools.compilers.case_compiler import load_compiled_case
    from maple.core.backend import to_host
    from maple_syrup import native_floating_soil as nfs
    from maple_syrup import sediment_bed as sb

    bed, ctx = sb.bed_from_case(load_compiled_case(case_dir), xp=np)
    ny, nx = int(ctx.geometry.ny), int(ctx.geometry.nx)
    domain = getattr(ctx, "domain", None)
    mask = np.ones((ny, nx), dtype=np.bool_) if domain is None else np.ascontiguousarray(np.asarray(to_host(domain.valid_mask), dtype=np.bool_).reshape(ny, nx))
    return nfs.NativeBed(bed.voxel_column, bed.active_layer, ctx.geometry, ctx.grain_classes, ctx.mass_resolution_kg, mask), bed, ctx


def uniform_config(native_bed, backend: str):
    """The legacy case's SHAPE of configuration through the public `native_floating_config`: three 0.1 m layers, `supplied_final` uniform FC / SAT / Ks equal to the latent values, open bottom, texture-Ks matrix law."""
    from maple_syrup import native_floating_soil as nfs

    rho = float(native_bed.geometry.bulk_density_kg_m3)
    if not 1000.0 <= rho <= 1800.0:
        pytest.skip(f"the case bulk density {rho!r} kg/m3 is outside the provider domain [1000, 1800]")
    n = int(native_bed.geometry.ny) * int(native_bed.geometry.nx)
    k = int(native_bed.active_layer.mass_kg.shape[2])
    L = 3
    texture = np.tile(np.array([[0.5, 0.25, 0.25]]), (k, 1))
    overrides = {"theta_33_override": np.full((L, n), THETA_FC), "theta_saturation_override": np.full((L, n), THETA_SAT), "saturated_conductivity_override_m_s": np.full((1, n), KSAT)}
    return nfs.native_floating_config(
        layer_thickness_m=np.full(L, 0.1), grain_texture=texture, organic_matter_percent=np.zeros(L), bulk_density_kg_m3=rho, latent_theta_field_capacity=np.full(L, THETA_FC),
        latent_theta_saturation=np.full(L, THETA_SAT), theta_residual=THETA_RESIDUAL, theta_evaporation_stress=0.1, evaporation_factor=1.0, diffusivity_m2_s=np.full(L - 1, 1.0e-7), bottom_drainage="open",
        matrix_suction_m=0.05, matrix_vegetation_factor=1.0, initial_wetting_m=1.0e-3, initial_cumulative_intake_m=0.0, overrides=overrides, backend=backend, matrix_conductivity_mode="texture_ks",
        latent_saturated_conductivity_m_s=KSAT, property_mode="supplied_final")


def spatial_factors(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Authored spatially VARIABLE positive finite seeds `(water factor in [0.5, 1], J, I)` of `n` cells (deterministic; no two neighbouring cells equal)."""
    i = np.arange(n, dtype=np.float64)
    factor = 0.5 + 0.5 * ((i * 7.0) % 13.0) / 12.0
    wetting = 1.0e-3 + 1.0e-4 * ((i * 5.0) % 11.0) + 1.0e-9 * i
    intake = 2.0e-3 + 3.0e-4 * ((i * 3.0) % 17.0) + 1.0e-9 * i
    return factor, np.ascontiguousarray(wetting), np.ascontiguousarray(intake)


def current_owner_count() -> int:
    """Number of genuinely minted CURRENT native owners alive in this process (a refused recovery must not change it)."""
    from maple_syrup import native_floating_soil as nfs

    gc.collect()
    return sum(1 for o in list(nfs._MINTED_INSTANCES) if type(o) is nfs.NativeFloatingSoil and o.is_current)


def bits(a: np.ndarray) -> bytes:
    return np.ascontiguousarray(a).tobytes()


def cuda_harness() -> dict:
    spec = os.environ.get(ENV_CUDA)
    if not spec:
        pytest.skip(f"{ENV_CUDA} is not set: the CUDA recovery tests need Root's real Dense CUDA case harness (see tests/recovery_harness.py)")
    pytest.importorskip("cupy")
    module, _, name = spec.partition(":")
    out = getattr(importlib.import_module(module), name)()
    required = {"bed", "bed_context", "active_mask", "config", "event_factory", "limits", "terrain_source", "quota", "batch_cells"}
    missing = required - set(out)
    if missing:
        raise AssertionError(f"the CUDA harness misses {sorted(missing)}")
    if set(out["quota"]) != {"available_bytes_fn", "host_available_bytes_fn", "reserve_bytes", "host_reserve_bytes", "memory_budget_bytes", "host_memory_budget_bytes"}:
        raise AssertionError("the CUDA harness quota must hold exactly the six two-pool keys")
    return out
