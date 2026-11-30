"""Conservative actual-MAPLE-bed event window on FROZEN topography and routing, CPU (NumPy/Numba) or GPU (CuPy/CUDA).

Bounded benchmark utility for the additional MAHLERAN cases (first case: input_p1 modern-XML companion). It composes
ONLY existing SYRUP/MAPLE entry points, unchanged:

* `case_import.verify_plot1_case` (read-only, exact runtime pins; no source-change override exists here);
* `sediment_experiment.prepare_verified_sediment_case` (actual MAPLE bed, column, laws, graph, initial state);
* `benchmark_experiment.frozen_control` (commit=False AND force_final_commit=False) and `load_applied_rainfall`
  (the reference program's logged per-step applied rainfall, hash-bound);
* `sediment_event.evolve_sediment_event` (actual MAPLE pickup / refill / availability / deposition / export on
  every physical step; `CudaHydraulics` for the CUDA backend) and `SedimentEventResult.closure()`;
* `benchmark_experiment.frozen_geometry_report` and `validate_frozen_end_state` (the latter on an explicit
  `to_host_tree` copy taken once after the loop, so the same MAPLE validators run for both backends);
* MAPLE / SYRUP bounds: `conservation.volume_roundoff_bound_m3` (water), MAPLE `summation_error_bound_kg`
  (deposition / export refusal), the result's own transport-budget bound and per-class reservoir closure.

What evolves: MAPLE active layer, voxel refill, availability, mobile pool, export, the PENDING ledger, soil and
surface water. What is frozen: committed topography, routing graph, transport network, physics grid (no commit,
no reroute). The end state is a WET fixed-window diagnostic: final surface water, soil water and mobile sediment
are RETAINED and reported (nothing clipped, zeroed or discarded); it is NOT a complete event, a committed evolving
terrain, a restart point or a wind handoff. Unlike the legacy replay (unlimited supply, fixed composition), pickup
here is bounded by actual finite MAPLE holdings; supply shortfalls are reported per class.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import resource
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

from maple_syrup.case_import import CLASS_IDS, _refuse_output, _sha256_file, _write_new_json, verify_plot1_case
from maple_syrup.benchmark_experiment import (
    frozen_control,
    frozen_geometry_report,
    load_applied_rainfall,
    validate_frozen_end_state,
)
from maple_syrup.characteristic_transport import DEFAULT_COURANT_MAX, DEFAULT_N_BINS
from maple_syrup.column_experiment import _Clock, _source_digests, _syrup_provenance
from maple_syrup.conservation import volume_roundoff_bound_m3
from maple_syrup.provenance import environment_record
from maple_syrup.sediment_event import (
    CUDA_MODES,
    CudaHydraulics,
    SedimentEventError,
    evolve_sediment_event,
    morphology_summary,
)
from maple_syrup.sediment_experiment import (
    BACKEND_PAIRINGS,
    _ensure_absent,
    _jsonable,
    cuda_memory_preflight,
    phase_summary,
    prepare_verified_sediment_case,
)
from maple_syrup.storm import HYDROGRAPH_COLUMNS, StormControl

SCHEMA = "syrup.additional_cases.frozen_bed_window.v1"
SUMMARY_NAME = "frozen_bed_summary.json"
FINAL_NAME = "final_state.npz"
HYDROGRAPH_NAME = "hydrograph.npz"
SNAPSHOT_NAME = "snapshots.npz"
FORCING_NAME = "forcing.npz"
SNAPSHOT_FIELDS = ("depth_m", "soil_water_m", "mobile_mass_kg", "pending_bed_mass_change_kg", "active_mass_kg")
MAX_SNAPSHOTS = 64


class FrozenBedError(SedimentEventError):
    pass


def _positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (np.isfinite(value) and value > 0.0):
        raise FrozenBedError(f"{name} must be finite and > 0, got {value!r}")
    return float(value)


def _snapshot_times(times: Any, end: float, cadence: float) -> np.ndarray:
    t = np.asarray(sorted({float(v) for v in times}), dtype=np.float64)
    if t.size > MAX_SNAPSHOTS:
        raise FrozenBedError(f"at most {MAX_SNAPSHOTS} snapshot times (bounded host memory)")
    if t.size and (t[0] <= 0.0 or t[-1] > end or np.any(np.abs(t / cadence - np.round(t / cadence)) > 0.0)):
        raise FrozenBedError("snapshot times must lie in (0, end] on the report cadence (exact report boundaries)")
    return t


def _input_hashes(paths: dict[str, Path]) -> dict[str, str]:
    return {name: _sha256_file(p) for name, p in paths.items()}


def run_frozen_bed(case_dir: str | Path, output_dir: str | Path, *, applied_rainfall_csv: str | Path,
                   backend: str = "numpy", implementation: str = "numba", end_s: float | None = None,
                   max_dt_s: float = 1.0, min_dt_s: float = 1.0 / 1024.0, max_retries: int = 10,
                   max_steps: int = 10_000_000, report_every_s: float = 1.0, max_report_rows: int = 100_000,
                   transport_scheme: str = "characteristic", phase_bins: int = DEFAULT_N_BINS,
                   transport_implementation: str = "auto", phase_storage: str = "dense",
                   sediment_courant_max: float = DEFAULT_COURANT_MAX, max_transport_substeps: int = 64,
                   root_solver: str = "bisection", cuda_mode: str = "auto", snapshot_times: tuple = (),
                   mahleran_root: str | Path | None = None, expected_maple_root: str | Path | None = None,
                   require_exchange: bool = True, allow_pit_storage: bool = False,
                   allow_flat_storage: bool = False, allow_masked_nodata: bool = False) -> dict[str, Any]:
    from maple.core.backend import (
        BackendUnavailableError,
        read_transfer_counters,
        resolve_backend,
        synchronize,
        to_host,
        to_host_tree,
    )
    from maple.core.types.topographic_commit import committed_elevation_m
    from maple.surface.voxels._numerics import summation_error_bound_kg
    from maple.water import validate_water_state

    from maple_syrup import routing_numba

    # --- options: every refusal before any verification, allocation or output -------------------------------
    cadence = _positive(report_every_s, "report_every_s")
    _positive(max_dt_s, "max_dt_s")
    if end_s is not None:
        _positive(end_s, "end_s")
    if backend not in BACKEND_PAIRINGS:
        raise FrozenBedError(f"backend must be one of {tuple(BACKEND_PAIRINGS)}, got {backend!r}")
    if implementation not in BACKEND_PAIRINGS[backend]:
        raise FrozenBedError(f"backend {backend!r} pairs only with implementation {BACKEND_PAIRINGS[backend]}; "
                             f"got {implementation!r}; there is no fallback")
    if cuda_mode not in CUDA_MODES:
        raise FrozenBedError(f"cuda_mode must be one of {CUDA_MODES}")
    for name, value in (("allow_pit_storage", allow_pit_storage), ("allow_flat_storage", allow_flat_storage),
                        ("allow_masked_nodata", allow_masked_nodata)):
        if not isinstance(value, bool):
            raise FrozenBedError(f"{name} must be bool")
    if allow_flat_storage and not allow_pit_storage:
        raise FrozenBedError("allow_flat_storage extends allow_pit_storage and needs it (refused before any work)")
    storm = StormControl(max_dt_s=max_dt_s, min_dt_s=min_dt_s, max_retries=max_retries, max_steps=max_steps,
                         implementation=implementation, root_solver=root_solver).validated()
    control = frozen_control(storm, sediment_courant_max=sediment_courant_max,
                             max_transport_substeps=max_transport_substeps, transport_scheme=transport_scheme,
                             phase_bins=phase_bins, transport_implementation=transport_implementation,
                             phase_storage=phase_storage)
    if control.commit or control.force_final_commit:  # frozen_control guarantees this; checked, never assumed
        raise FrozenBedError("frozen window requires commit=False and force_final_commit=False")
    needs_numba = implementation == "numba" or (control.characteristic
                                                and control.resolved_transport_implementation() == "numba")
    if needs_numba and not routing_numba.numba_available():
        raise FrozenBedError("Numba requested but not importable; no fallback")
    applied_path = Path(applied_rainfall_csv).resolve()
    if not applied_path.is_file():
        raise FrozenBedError(f"applied rainfall CSV {applied_path} does not exist")
    output_dir = Path(output_dir).resolve()
    _ensure_absent(output_dir)

    clock = _Clock()
    rss_start_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    syrup_provenance = _syrup_provenance()
    case_dir = Path(case_dir).resolve()
    verified = verify_plot1_case(case_dir, mahleran_root=mahleran_root, expected_maple_root=expected_maple_root)
    dependency = verified.maple_dependency
    recipe_record = verified.report["recipe"]
    mahleran = Path(mahleran_root or recipe_record["mahleran_root"]).resolve()
    forbidden = {"MAPLE source": dependency.source_root, "MAPLE package": dependency.package_dir,
                 "MAHLERAN": mahleran, "recorded MAHLERAN": Path(recipe_record["mahleran_root"]).resolve(),
                 "recipe": Path(recipe_record["recipe_path"]).resolve().parent, "case": case_dir,
                 "SYRUP package": Path(syrup_provenance["package_dir"]).resolve(),
                 "applied rainfall": applied_path.parent, "this utility": Path(__file__).resolve().parent}
    _refuse_output(output_dir, forbidden)
    for label, root in forbidden.items():  # the reverse overlap: an output that would CONTAIN a bound tree
        if root is not None and Path(root).resolve().is_relative_to(output_dir):
            raise FrozenBedError(f"output {output_dir} would contain the {label} tree {root}")
    digests_before = {"maple_syrup": syrup_provenance["package_source_digest"]["digest_sha256"],
                      "maple": verified.maple_provenance["package_source_digest"]["digest_sha256"]}
    bound_files = {"applied_rainfall_csv": applied_path, "case_yaml": case_dir / "case.yaml",
                   "provenance_yaml": case_dir / "provenance.yaml", "runner": Path(__file__).resolve()}
    hashes_before = _input_hashes(bound_files)
    applied_schedule, applied_record = load_applied_rainfall(applied_path)
    if applied_record["sha256"] != hashes_before["applied_rainfall_csv"]:
        raise FrozenBedError("applied rainfall CSV changed while it was being bound")

    try:
        resolved_backend = resolve_backend(backend)
    except BackendUnavailableError as exc:
        raise FrozenBedError(f"backend {backend!r} is refused: {exc}") from exc
    memory_preflight, hydraulics = None, None
    if backend == "cupy":
        memory_preflight = cuda_memory_preflight(verified.case, phase_bins=phase_bins,
                                                 device_id=resolved_backend.device_id,
                                                 transport_scheme=transport_scheme, phase_storage=phase_storage)
        hydraulics = CudaHydraulics(mode=cuda_mode)
    # explicit masked_input opt-in only (the preparation requires it to equal the import's declared policy exactly);
    # strict and pit/flat calls keep their historical keyword shape
    masked_kw = {"allow_masked_nodata": True} if allow_masked_nodata else {}
    prepared = prepare_verified_sediment_case(verified, backend=backend, mahleran_root=mahleran_root, end_s=end_s,
                                              control=control, allow_pit_storage=allow_pit_storage,
                                              allow_flat_storage=allow_flat_storage, **masked_kw)
    area, column, context, end = prepared["area"], prepared["column"], prepared["context"], prepared["end"]
    field, g, graph, host = prepared["field"], prepared["g"], prepared["graph"], prepared["host"]
    n_classes, nx, ny, xp = prepared["n_classes"], prepared["nx"], prepared["ny"], prepared["xp"]
    sediment, sediment_record, soil0 = prepared["sediment"], prepared["sediment_record"], prepared["soil0"]
    state0, vegetation = prepared["state0"], prepared["vegetation"]
    xml_path, xml_sha_before = prepared["xml_path"], prepared["xml_sha_before"]
    if applied_schedule.end_s < end:
        raise FrozenBedError(f"applied rainfall ends at {applied_schedule.end_s} s before the window end {end} s")
    snaps_t = _snapshot_times(snapshot_times, end, cadence)
    ksat_values = sorted({float(v) for v in np.unique(np.asarray(host["ksat_m_per_s"]))})
    initial_bed_cells = to_host(state0.bed.voxel_column.mass_kg.sum(axis=2) + state0.bed.active_layer.mass_kg).copy()
    initial_available = to_host(state0.bed.sediment_availability.available_mass_kg).copy()
    initial_elevation = to_host(committed_elevation_m(state0.bed.committed_topography)).copy()
    dtypes = {"depth_m": str(state0.storm.depth_m.dtype), "voxel_mass_kg": str(state0.bed.voxel_column.mass_kg.dtype),
              "mobile_mass_kg": str(state0.bed.water.mobile_mass_by_cell_class_kg.dtype)}
    if set(dtypes.values()) != {"float64"}:
        raise FrozenBedError(f"event state is not float64: {dtypes}")
    synchronize(xp)
    setup = clock.lap()

    snapshots: dict[str, list] = {name: [] for name in ("t_s",) + SNAPSHOT_FIELDS}

    def on_boundary(partial):  # host copies ONLY at the requested report boundaries; never stops the event
        t = float(partial.state.t_s)
        if snaps_t.size and np.any(snaps_t == t):
            st = partial.state
            snapshots["t_s"].append(t)
            for name, value in (("depth_m", st.storm.depth_m), ("soil_water_m", st.storm.soil_water_m),
                                ("mobile_mass_kg", st.bed.water.mobile_mass_by_cell_class_kg),
                                ("pending_bed_mass_change_kg", st.bed.ledger.pending_bed_mass_change_kg),
                                ("active_mass_kg", st.bed.active_layer.mass_kg)):
                snapshots[name].append(np.array(to_host(value), dtype=np.float64, copy=True))
        return False

    counters_before = read_transfer_counters()
    result = evolve_sediment_event(state0, context, column, field, applied_schedule, vegetation, sediment, end,
                                   control, report_every_s=cadence, max_report_rows=max_report_rows,
                                   on_boundary=on_boundary if snaps_t.size else None, hydraulics=hydraulics)
    synchronize(xp)
    loop = clock.lap()
    transfers = dataclasses.asdict(read_transfer_counters().delta(counters_before))
    device_memory = None
    if backend == "cupy":
        pool = xp.get_default_memory_pool()
        free_b, total_b = (int(v) for v in xp.cuda.Device(resolved_backend.device_id).mem_info)
        device_memory = {"pool_used_bytes_after_loop": int(pool.used_bytes()),
                         "pool_total_bytes_after_loop": int(pool.total_bytes()), "device_free_bytes": free_b,
                         "device_total_bytes": total_b, "note": "CuPy default pool after the synchronized loop"}
    rss_end_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if len(snapshots["t_s"]) != snaps_t.size:
        raise FrozenBedError(f"captured {len(snapshots['t_s'])} of {snaps_t.size} requested snapshots")

    # --- host reduction outside the loop (explicit to_host) ----------------------------------------------------
    final = result.state
    frozen = frozen_geometry_report(state0, final, result)
    host_bed = to_host_tree(final.bed)
    end_state = validate_frozen_end_state(types.SimpleNamespace(bed=host_bed, t_s=final.t_s), context)
    names = ["surface_initial", "soil_initial", "rain", "intake", "saturation_return", "drainage", "surface_final",
             "soil_final"]
    grids = [state0.storm.depth_m, soil0, result.cumulative_rain_m, result.cumulative_intake_m,
             result.cumulative_saturation_return_m, result.cumulative_drainage_m, final.storm.depth_m,
             final.storm.soil_water_m]
    scalars = to_host(xp.stack([xp.asarray(a.sum(), dtype=np.float64) for a in grids] + [
        xp.asarray(v, dtype=np.float64) for v in (
            result.cumulative_export_m3, result.peak_outlet_discharge_m3_s, result.time_of_peak_outlet_s,
            result.peak_mobile_kg, result.time_of_peak_mobile_s, result.max_routing_cell_balance_residual_m,
            result.max_constitutive_residual_m, result.max_transport_cell_residual_kg,
            result.numerical_residual_scalar_abs_kg, result.max_sediment_courant)]))
    sums = dict(zip(names, scalars[:len(names)].tolist()))
    (export_m3, peak_q, peak_q_t, peak_mobile, peak_mobile_t, max_balance, max_constitutive, max_cell_residual,
     residual_scalar, max_sed_courant) = scalars[len(names):].tolist()
    by_class = {k: np.asarray(to_host(v), dtype=np.float64).copy() for k, v in result.by_class.items()}
    hydrograph = np.asarray(to_host(result.hydrograph), dtype=np.float64).copy()
    sediment_hydrograph = np.asarray(to_host(result.sediment_hydrograph), dtype=np.float64).copy()
    closure = result.closure()
    grids_out = {
        "voxel_mass_kg": np.asarray(host_bed.voxel_column.mass_kg),
        "active_mass_kg": np.asarray(host_bed.active_layer.mass_kg),
        "available_mass_kg": np.asarray(host_bed.sediment_availability.available_mass_kg),
        "pending_bed_mass_change_kg": np.asarray(host_bed.ledger.pending_bed_mass_change_kg),
        "depth_m": np.asarray(host_bed.water.depth_m),
        "mobile_mass_kg": np.asarray(host_bed.water.mobile_mass_by_cell_class_kg),
        "soil_water_m": np.asarray(to_host(final.storm.soil_water_m)).copy(),
        "discharge_m2_s": np.asarray(to_host(final.storm.discharge_m2_s)).copy(),
        "cumulative_pickup_kg": np.asarray(to_host(result.cumulative_pickup_kg)).copy(),
        "cumulative_deposition_kg": np.asarray(to_host(result.cumulative_deposition_kg)).copy(),
        "cumulative_rain_m": np.asarray(to_host(result.cumulative_rain_m)).copy(),
        "cumulative_intake_m": np.asarray(to_host(result.cumulative_intake_m)).copy(),
        "cumulative_drainage_m": np.asarray(to_host(result.cumulative_drainage_m)).copy(),
        "peak_depth_m": np.asarray(to_host(result.peak_depth_m)).copy(),
        "initial_bed_by_cell_class_kg": initial_bed_cells, "initial_available_mass_kg": initial_available,
        "committed_elevation_m": np.asarray(to_host(committed_elevation_m(host_bed.committed_topography))).copy(),
        "initial_committed_elevation_m": initial_elevation,
        "aspect": np.asarray(graph.aspect), "outlet": np.asarray(graph.outlet), "active": np.asarray(graph.active),
    }
    grids_out["bed_change_kg"] = np.asarray(to_host(result.bed_change_by_cell_class_kg())).copy()
    grids_out["water_exchange_net_kg"] = grids_out["cumulative_deposition_kg"] - grids_out["cumulative_pickup_kg"]
    for name, value in grids_out.items():
        if value.dtype.kind == "f" and not np.all(np.isfinite(value)):
            raise FrozenBedError(f"non-finite final grid {name}; no output written")
    if not (np.all(np.isfinite(hydrograph)) and np.all(np.isfinite(sediment_hydrograph))):
        raise FrozenBedError("non-finite hydrograph; no output written")
    for name in ("depth_m", "mobile_mass_kg", "soil_water_m", "active_mass_kg", "voxel_mass_kg"):
        if np.any(grids_out[name] < 0.0):  # refused and reported, never clipped
            raise FrozenBedError(f"negative final inventory in {name}; no output written")
    validate_water_state(host_bed.water, ny, nx, n_classes)

    # --- water budget: the frozen benchmark's MAPLE summation-coefficient bound (m3) -------------------------
    n_steps, n_cells = result.n_accepted_steps, ny * nx
    volumes = {k: v * area for k, v in sums.items()}
    water_residual = (volumes["surface_final"] + volumes["soil_final"] + volumes["drainage"] + export_m3
                      - volumes["surface_initial"] - volumes["soil_initial"] - volumes["rain"])
    water_scale = max(export_m3, *volumes.values())
    water_tolerance = volume_roundoff_bound_m3(4 * n_cells * max(n_steps, 1) + 7, water_scale)
    rain_expected = applied_schedule.depth_m(0.0, end) * float(np.asarray(host["rainfall_scale"]).sum()) * area
    rain_tolerance = volume_roundoff_bound_m3(n_cells * max(n_steps, 1) + 1, max(rain_expected, volumes["rain"]))
    if not abs(water_residual) <= water_tolerance:
        raise FrozenBedError(f"water budget residual {water_residual} m3 exceeds {water_tolerance} m3")
    if not abs(volumes["rain"] - rain_expected) <= rain_tolerance:
        raise FrozenBedError("applied rainfall did not integrate to the bound schedule; no output written")

    # --- sediment: per-class closure, request reconciliation, MAPLE refusal identity, transport bound -------
    if not closure["closed"] or not closure["request_reconciled"]:
        raise FrozenBedError(f"per-class sediment closure failed: residual {closure['residual_kg']} kg, tolerance "
                             f"{closure['tolerance_kg']} kg; no output written")
    transfer_scale = max(float(np.max(np.abs(by_class[k]))) for k in
                         ("deposition_requested", "deposition_actual", "export_requested", "export_actual"))
    unmet_tolerance = summation_error_bound_kg(4 * n_cells * max(result.n_maple_water_calls, 1),
                                               max(transfer_scale, 1.0))
    if np.any(np.abs(by_class["deposition_unmet"]) > unmet_tolerance) or np.any(
            np.abs(by_class["export_unmet"]) > unmet_tolerance):
        raise FrozenBedError("MAPLE refused deposition or export beyond the accumulated identity bound")
    if np.any(np.abs(by_class["transport_budget_residual"]) > by_class["transport_budget_tolerance"]):
        raise FrozenBedError("accumulated transport budget residual exceeds its declared bound")
    exchange = {"actual_pickup_kg": float(by_class["actual_pickup"].sum()),
                "actual_deposition_kg": float(by_class["deposition_actual"].sum()),
                "export_kg": float(by_class["export_actual"].sum())}
    exchange["nonzero"] = exchange["actual_pickup_kg"] > 0.0 and exchange["actual_deposition_kg"] > 0.0
    if require_exchange and not exchange["nonzero"]:
        raise FrozenBedError(f"no actual MAPLE pickup and deposition in the window ({exchange}); not a sediment "
                             "benchmark (pass require_exchange=False only for declared plumbing checks)")

    # --- source / input stability --------------------------------------------------------------------------------
    if _sha256_file(xml_path) != xml_sha_before:
        raise FrozenBedError("MAHLERAN XML changed during the run; no output written")
    hashes_after = _input_hashes(bound_files)
    if hashes_after != hashes_before:
        raise FrozenBedError(f"bound inputs changed during the run: "
                             f"{sorted(k for k in hashes_before if hashes_before[k] != hashes_after[k])}")
    digests_after = _source_digests(Path(syrup_provenance["package_dir"]), dependency.package_dir)
    changed = [k for k in digests_before if digests_after[k] != digests_before[k]]
    if changed:
        raise FrozenBedError(f"source changed during the run ({', '.join(changed)}); no output written")

    morphology = morphology_summary(grids_out["bed_change_kg"], grids_out["water_exchange_net_kg"],
                                    bulk_density_kg_m3=g.bulk_density_kg_m3, cell_area_m2=area)
    summary = {
        "schema": SCHEMA,
        "status": (f"fixed_window_wet_diagnostic: t = 0 .. {end} s, FROZEN topography and routing (no commit, no "
                   "reroute); actual finite MAPLE bed exchange in the pending ledger; final water and mobile "
                   "sediment RETAINED; not a complete event, committed evolving terrain, restart or wind handoff"),
        "case": {"case_dir": str(case_dir), "maple_case_identity_sha256": verified.binding["maple_case_identity_sha256"],
                 "maple_artifact_sha256": verified.binding["maple_artifact_sha256"],
                 "xml": {"path": str(xml_path), "sha256": xml_sha_before}, "verification": verified.checks},
        "mode": {"frozen_geometry": frozen, "maple_end_state": end_state,
                 "routing_policy": {"allow_pit_storage": allow_pit_storage, "allow_flat_storage": allow_flat_storage,
                                    "graph_policy": graph.policy,
                                    "n_terminal_storage_cells": int(np.asarray(graph.pit_storage).sum())
                                    if graph.pit_storage is not None else 0,
                                    "rule": "existing build_routing_graph policy; no filling, carving or overflow",
                                    **({"allow_masked_nodata": True, "n_active_cells": int(np.asarray(graph.active).sum()),
                                        "masked_input": verified.report["masked_input"]["declared"],
                                        "masked_scope": "inactive cells excluded from hydraulics (graph/column/rain "
                                                        "masks, zero initial soil water); their bed placeholders hold "
                                                        "finite MAPLE mass that is never picked up"}
                                       if allow_masked_nodata else {})},
                 "supply": "finite actual MAPLE holdings (contrast: legacy replay has unlimited supply and fixed "
                           "composition and is NOT this qualification)",
                 "pending_ledger": "accumulated for the whole window and intentionally NOT committed"},
        "backend": {"backend": backend, "implementation": implementation, "device_id": resolved_backend.device_id,
                    "control": control.backend_record(), "transport": control.transport_record(),
                    "dtypes": dtypes, "cuda_mode": cuda_mode if backend == "cupy" else None,
                    "memory_preflight": memory_preflight, "device_memory": device_memory,
                    "loop_transfer_counters": transfers},
        "forcing": {**applied_record, "rain_m3": volumes["rain"], "rain_expected_m3": rain_expected,
                    "rain_tolerance_m3": rain_tolerance},
        "conductivity_m_s_unique": ksat_values,
        "time": {"end_s": end, "report_every_s": cadence, "max_dt_s": max_dt_s, "n_accepted_steps": n_steps,
                 "n_rejected_attempts": result.n_rejected_attempts, "n_maple_water_calls": result.n_maple_water_calls,
                 "snapshot_times_s": snaps_t.tolist()},
        "water": {"units": "m3", **{f"{k}_m3": v for k, v in volumes.items()}, "export_m3": export_m3,
                  "residual_m3": water_residual, "tolerance_m3": water_tolerance,
                  "export_definition": "conservative face-volume ledger (not summed endpoint outlet discharge)",
                  "peak_outlet_discharge_m3_s": peak_q, "time_of_peak_outlet_s": peak_q_t,
                  "max_routing_cell_balance_residual_m": max_balance,
                  "max_constitutive_residual_m": max_constitutive},
        "sediment": {"units": "kg", "class_ids": list(CLASS_IDS),
                     "by_class": {k: v.tolist() for k, v in by_class.items()}, "exchange": exchange,
                     "supply_shortfall_by_class_kg": {"availability": by_class["availability_shortfall"].tolist(),
                                                      "holdings": by_class["holdings_shortfall"].tolist()},
                     "closure": closure, "unmet_tolerance_kg": unmet_tolerance,
                     "final_mobile_by_class_kg": closure["final_mobile_kg"],
                     "peak_mobile_kg": peak_mobile, "time_of_peak_mobile_s": peak_mobile_t,
                     "max_transport_cell_residual_kg": max_cell_residual,
                     "numerical_residual_scalar_abs_kg": residual_scalar, "max_sediment_courant": max_sed_courant,
                     "transport": phase_summary(result),
                     "net_bed_mass_change_by_class_kg": closure["net_bed_change_kg"],
                     "net_surface_volume_from_inventory": morphology,
                     "elevation_note": "bed mass changed while hydraulic elevation stayed frozen; the volume is a "
                                       "diagnostic of the actual inventory, not a terrain update"},
        "sources": {"before": digests_before, "after": digests_after, "stable": True,
                    "bound_input_sha256": hashes_before, "maple_syrup": syrup_provenance,
                    "maple": verified.maple_provenance, "sediment_parameters": sediment_record,
                    "environment": environment_record()},
        "performance": {"setup_and_verification": setup, "event_loop": loop,
                        "first_accepted_step": {"wall_s": result.first_step_wall_s, "cpu_s": result.first_step_cpu_s,
                                                "note": "includes lazy imports, JIT/NVRTC compilation"},
                        "remaining_steps": {"wall_s": result.remaining_wall_s, "cpu_s": result.remaining_cpu_s,
                                            "n_steps": max(n_steps - 1, 0)},
                        "peak_rss_kib": {"process_start": int(rss_start_kib), "process_end": int(rss_end_kib)},
                        "snapshot_note": "requested snapshots are host copies inside the loop timing"},
        "limitations": ["wet fixed-window diagnostic; pending ledger uncommitted by design",
                        "matched to the reference program's logged applied rainfall; Fortran comparison is "
                        "observational (see compare_first_case.py)",
                        "no splash, ET, vegetation dynamics or ecology; frozen topography/routing only"],
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.parent / f".{output_dir.name}.partial-{os.getpid()}"
    _ensure_absent(staging)
    staging.mkdir()
    try:
        with (staging / FINAL_NAME).open("xb") as h:
            np.savez(h, **grids_out)
        rows = {name: hydrograph[:, i] for i, name in enumerate(HYDROGRAPH_COLUMNS)}
        sed_rows = {f"sed_{name}": sediment_hydrograph[:, i] for i, name in enumerate(result.sediment_columns)}
        with (staging / HYDROGRAPH_NAME).open("xb") as h:
            np.savez(h, **rows, **sed_rows)
        with (staging / FORCING_NAME).open("xb") as h:
            np.savez(h, edges_s=applied_schedule.edges_s, intensity_mm_per_h=applied_schedule.intensity_mm_per_h)
        files = [FINAL_NAME, HYDROGRAPH_NAME, FORCING_NAME]
        if snaps_t.size:
            with (staging / SNAPSHOT_NAME).open("xb") as h:
                np.savez(h, **{k: np.stack(v) if k != "t_s" else np.asarray(v) for k, v in snapshots.items()})
            files.append(SNAPSHOT_NAME)
        summary["outputs"] = {n: hashlib.sha256((staging / n).read_bytes()).hexdigest() for n in files}
        summary["performance"]["reporting"] = clock.lap()
        _write_new_json(staging / SUMMARY_NAME, _jsonable(summary))
        _ensure_absent(output_dir)
        staging.rename(output_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--applied-rainfall", required=True)
    ap.add_argument("--backend", choices=tuple(BACKEND_PAIRINGS), default="numpy")
    ap.add_argument("--implementation", choices=("numba", "array", "cuda"), default="numba")
    ap.add_argument("--end-s", type=float, default=None, help="fixed window end (default: XML stormlength)")
    ap.add_argument("--max-dt-s", type=float, default=1.0)
    ap.add_argument("--phase-bins", type=int, default=DEFAULT_N_BINS)
    ap.add_argument("--transport-scheme", choices=("characteristic", "upwind"), default="characteristic")
    ap.add_argument("--phase-storage", choices=("dense", "csr"), default="dense")
    ap.add_argument("--root-solver", choices=("bisection", "newton"), default="bisection")
    ap.add_argument("--cuda-mode", choices=CUDA_MODES, default="auto")
    ap.add_argument("--snapshot-times", default="", help="comma-separated report-boundary times (s)")
    ap.add_argument("--mahleran-root")
    ap.add_argument("--expected-maple-root")
    ap.add_argument("--allow-pit-storage", action="store_true", help="existing opt-in terminal storage for D4 pits")
    ap.add_argument("--allow-flat-storage", action="store_true", help="also flat D4 sinks; needs --allow-pit-storage")
    ap.add_argument("--allow-masked-nodata", action="store_true",
                    help="explicit opt-in for a masked_input import; with the pit/flat flags it must equal the "
                         "import's declared routing policy (refused otherwise)")
    args = ap.parse_args(argv)
    times = tuple(float(v) for v in args.snapshot_times.split(",") if v.strip())
    try:
        summary = run_frozen_bed(args.case_dir, args.output_dir, applied_rainfall_csv=args.applied_rainfall,
                                 backend=args.backend, implementation=args.implementation, end_s=args.end_s,
                                 max_dt_s=args.max_dt_s, phase_bins=args.phase_bins,
                                 transport_scheme=args.transport_scheme, phase_storage=args.phase_storage,
                                 root_solver=args.root_solver, cuda_mode=args.cuda_mode, snapshot_times=times,
                                 mahleran_root=args.mahleran_root, expected_maple_root=args.expected_maple_root,
                                 allow_pit_storage=args.allow_pit_storage, allow_flat_storage=args.allow_flat_storage,
                                 allow_masked_nodata=args.allow_masked_nodata)
    except SedimentEventError as exc:
        print(f"run_frozen_bed refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: summary[k] for k in ("status", "backend", "outputs")}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
