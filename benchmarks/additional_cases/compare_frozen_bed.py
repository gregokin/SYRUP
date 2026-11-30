"""Read-only CPU vs GPU comparison of two `run_frozen_bed.py` outputs (conservative actual-MAPLE-bed window).

Executes no model. Composes existing pieces only:
* `benchmarks/legacy_gpu/compare_cpu_gpu.field_report` / `exact_report` with its UNCHANGED declared bounds
  (sediment rtol 2e-11, water rtol 2e-12, atol 1e-14; integers, masks, times and counts exact);
* `run_frozen_bed`'s schema / file-name constants; `case_import.verify_plot1_case` (read-only, exact runtime) for
  the source-bound geometry; MAPLE `summation_error_bound_kg` for the ONE derived field below.

Checks, every one a refusal or a recorded failure (nothing skipped, no tolerance fitted):
1. each summary's flat `outputs` dict pins every NPZ (SHA-256 recomputed; no unlisted NPZ);
2. both sides: same schema, case identity / artifact / XML, forcing hash, source package digests (stable before ==
   after), bound input hashes, times, snapshot times, class ids, transport scheme/bins/storage; backend pairings
   numpy+(numba|array) vs cupy+cuda; float64 dtypes;
3. both sides' native budgets: water residual <= its recorded native bound, per-class sediment closure closed and
   request-reconciled with |residual| <= tolerance, frozen geometry with zero commits, actual nonzero exchange;
4. every NPZ: identical key sets / shapes; floats float64 and finite; every key classified (water / sediment /
   exact); an unclassified key is refused;
5. `final_state.bed_change_kg` is DERIVED (final minus initial of `voxel.sum(axis=2) + active` per backend). Its raw
   strict-bound result is recorded unchanged; separately it is checked against the additive summation-error bound
   of the four independent column sums and two subtractions that form the CPU-GPU difference:
       4 * S(nz + 1, c_max) + 2 * S(2, (nz + 1) * c_max),   S = MAPLE summation_error_bound_kg,
   with c_max the larger actual physical capacity (voxel: rho_b dx dy dz; active: rho_b dx dy h_active) from the
   verified case geometry. Every stored voxel / active class mass must be within its capacity, otherwise the bound
   is not applicable and the field fails. No value is rewritten or dropped.
   This `pass` is the established MAPLE-POLICY comparison of a cancelled derived diagnostic (MAPLE's own additive
   summation tolerance), NOT a proof that the whole CPU-GPU difference is rounding: the two backends' stored input
   masses (final voxel / active, initial bed) are themselves compared field by field with the strict bounds above and
   may differ slightly, and such input deltas propagate into the derived difference.
   The informational `rigorous_recursive_cross_check` is a ROUNDING-ONLY inequality: it bounds the rounding of the
   four column sums and two subtractions, which bounds the full CPU-GPU difference only when the stored inputs are
   IDENTICAL on both backends. The report records that assumption (`applicability`: exact array identity, differing
   counts and max deltas of the three input fields); when the inputs differ the cross-check is labelled an
   INFORMATIONAL ROUNDING-ONLY INEQUALITY, not a bound on the backend difference. Its values and `within` are
   unchanged and it never affects the verdict.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "legacy_gpu"))
from compare_cpu_gpu import SEDIMENT, WATER, exact_report, field_report  # noqa: E402
from run_frozen_bed import (  # noqa: E402
    FINAL_NAME,
    FORCING_NAME,
    HYDROGRAPH_NAME,
    SCHEMA,
    SNAPSHOT_NAME,
    SUMMARY_NAME,
)

REPORT_SCHEMA = "syrup.additional_cases.frozen_bed_cpu_gpu.v1"
DERIVED = {(FINAL_NAME, "bed_change_kg")}
EXACT = {
    FINAL_NAME: {"aspect", "outlet", "active", "committed_elevation_m", "initial_committed_elevation_m"},
    HYDROGRAPH_NAME: {"t_s", "sed_t_s", "accepted_steps", "rejected_attempts", "min_accepted_dt_s", "sed_commit_count",
                      "sed_graph_changes", "sed_max_transport_substeps"},
    SNAPSHOT_NAME: {"t_s"},
    FORCING_NAME: {"edges_s", "intensity_mm_per_h"},
}
WATER_KEYS = {
    FINAL_NAME: {"depth_m", "soil_water_m", "discharge_m2_s", "cumulative_rain_m", "cumulative_intake_m",
                 "cumulative_drainage_m", "peak_depth_m"},
    HYDROGRAPH_NAME: {"cumulative_rain_m3", "cumulative_intake_m3", "cumulative_saturation_return_m3",
                      "cumulative_drainage_m3", "cumulative_export_m3", "surface_storage_m3", "soil_storage_m3",
                      "outlet_discharge_m3_s", "max_depth_m", "max_velocity_m_s",
                      "max_routing_cell_balance_residual_m", "max_constitutive_residual_m"},
    SNAPSHOT_NAME: {"depth_m", "soil_water_m"},
    FORCING_NAME: set(),
}
SEDIMENT_KEYS = {
    FINAL_NAME: {"voxel_mass_kg", "active_mass_kg", "available_mass_kg", "pending_bed_mass_change_kg", "mobile_mass_kg",
                 "cumulative_pickup_kg", "cumulative_deposition_kg", "initial_bed_by_cell_class_kg",
                 "initial_available_mass_kg", "water_exchange_net_kg"},
    HYDROGRAPH_NAME: None,  # every remaining `sed_` column
    SNAPSHOT_NAME: {"mobile_mass_kg", "pending_bed_mass_change_kg", "active_mass_kg"},
    FORCING_NAME: set(),
}


class FrozenCompareError(ValueError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _classify(name: str, key: str) -> str:
    if (name, key) in DERIVED:
        return "derived"
    if key in EXACT[name]:
        return "exact"
    if key in WATER_KEYS[name]:
        return "water"
    sed = SEDIMENT_KEYS[name]
    if (sed is None and key.startswith("sed_")) or (sed is not None and key in sed):
        return "sediment"
    raise FrozenCompareError(f"{name}: unclassified key {key!r}; refusing to guess its bound")


def load_side(directory: Path) -> dict[str, Any]:
    summary = json.loads((directory / SUMMARY_NAME).read_text())
    if summary.get("schema") != SCHEMA:
        raise FrozenCompareError(f"{directory}: summary schema {summary.get('schema')!r} != {SCHEMA!r}")
    outputs = summary.get("outputs")
    if not isinstance(outputs, dict) or not outputs or not all(
            isinstance(v, str) and len(v) == 64 for v in outputs.values()):
        raise FrozenCompareError(f"{directory}: outputs is not a flat name -> SHA-256 dict")
    present = {p.name for p in directory.glob("*.npz")}
    if present != set(outputs):
        raise FrozenCompareError(f"{directory}: NPZ files {sorted(present)} differ from pinned {sorted(outputs)}")
    for name, digest in outputs.items():
        if _sha(directory / name) != digest:
            raise FrozenCompareError(f"{directory / name} does not match its pinned SHA-256")
    arrays = {}
    for name in outputs:
        with np.load(directory / name, allow_pickle=False) as z:
            arrays[name] = {k: np.asarray(z[k]) for k in z.files}
    return {"dir": directory, "summary": summary, "arrays": arrays}


def _native_checks(s: dict, label: str) -> dict[str, Any]:
    w, sed, mode = s["water"], s["sediment"], s["mode"]
    c = sed["closure"]
    checks = {
        "water_residual_within_native_bound": abs(w["residual_m3"]) <= w["tolerance_m3"],
        "closure_closed": bool(c["closed"]), "request_reconciled": bool(c["request_reconciled"]),
        "closure_residual_within_tolerance": all(abs(r) <= t for r, t in zip(c["residual_kg"], c["tolerance_kg"])),
        "frozen_geometry": bool(mode["frozen_geometry"]["frozen"])
        and bool(mode["frozen_geometry"]["checks"].get("n_commits_zero")),
        "actual_exchange_nonzero": bool(sed["exchange"]["nonzero"]),
        "sources_stable": bool(s["sources"]["stable"]) and s["sources"]["before"] == s["sources"]["after"],
        "float64_state": set(s["backend"]["dtypes"].values()) == {"float64"},
    }
    failed = sorted(k for k, ok in checks.items() if not ok)
    if failed:
        raise FrozenCompareError(f"{label}: native receipt checks failed {failed}")
    return checks


def _identity(cpu: dict, gpu: dict) -> dict[str, Any]:
    def pick(s):
        t, b = s["time"], s["backend"]
        return {"case_identity": s["case"]["maple_case_identity_sha256"],
                "artifacts": s["case"]["maple_artifact_sha256"], "xml": s["case"]["xml"]["sha256"],
                "case_dir": s["case"]["case_dir"], "forcing": s["forcing"]["sha256"],
                "sources": s["sources"]["before"], "bound_inputs": s["sources"]["bound_input_sha256"],
                "time": {k: t[k] for k in ("end_s", "report_every_s", "max_dt_s", "snapshot_times_s")},
                "class_ids": s["sediment"]["class_ids"],
                "transport": {k: b["transport"].get(k) for k in ("scheme", "phase_bins", "sediment_courant_max",
                                                                  "phase_storage")}}
    a, b = pick(cpu), pick(gpu)
    differing = sorted(k for k in a if a[k] != b[k])
    if differing:
        raise FrozenCompareError(f"CPU and GPU receipts differ in {differing}")
    pairs = ((cpu["backend"]["backend"], cpu["backend"]["implementation"]),
             (gpu["backend"]["backend"], gpu["backend"]["implementation"]))
    if not (pairs[0][0] == "numpy" and pairs[0][1] in ("numba", "array") and pairs[1] == ("cupy", "cuda")):
        raise FrozenCompareError(f"backend pairings {pairs} are not numpy+(numba|array) vs cupy+cuda")
    return {"matched": a, "pairings": {"cpu": list(pairs[0]), "gpu": list(pairs[1])}}


def bed_change_bound(geometry: Any, nz: int, cpu: dict, gpu: dict) -> dict[str, Any]:
    from maple.surface.voxels._numerics import summation_error_bound_kg

    area = geometry.dx_m * geometry.dy_m
    voxel_cap = geometry.bulk_density_kg_m3 * area * geometry.voxel_dz_m
    active_cap = geometry.bulk_density_kg_m3 * area * geometry.active_layer_thickness_m
    c_max = max(voxel_cap, active_cap)
    within = all(float(side[FINAL_NAME]["voxel_mass_kg"].max()) <= voxel_cap
                 and float(side[FINAL_NAME]["active_mass_kg"].max()) <= active_cap
                 and float(side[FINAL_NAME]["initial_bed_by_cell_class_kg"].max()) <= (nz + 1) * c_max
                 for side in (cpu, gpu))
    sums = 4 * summation_error_bound_kg(nz + 1, c_max)
    subtractions = 2 * summation_error_bound_kg(2, (nz + 1) * c_max)
    diff = np.abs(cpu[FINAL_NAME]["bed_change_kg"] - gpu[FINAL_NAME]["bed_change_kg"])
    k = int(np.argmax(diff))
    # INFORMATIONAL (does not change the verdict): textbook worst-case recursive-summation bound per cell and class,
    # gamma_nz * sum|x| for each of the four column sums (all stored masses are >= 0, so sum|x| = the column sum)
    # plus unit roundoff of each final-minus-initial subtraction.
    u = float(np.finfo(np.float64).eps) / 2.0
    gamma = nz * u / (1.0 - nz * u)
    columns = sum(side[FINAL_NAME]["voxel_mass_kg"].sum(axis=2) + side[FINAL_NAME]["active_mass_kg"]
                  + side[FINAL_NAME]["initial_bed_by_cell_class_kg"] for side in (cpu, gpu))
    rigorous = gamma * columns + u * (np.abs(cpu[FINAL_NAME]["bed_change_kg"]) + np.abs(gpu[FINAL_NAME]["bed_change_kg"]))
    positive = rigorous > 0.0  # empty class columns (e.g. fully paved fines) have a 0 bound and must have 0 difference
    ratio = np.divide(diff, rigorous, out=np.zeros_like(diff), where=positive)
    # The rounding-only inequality bounds the full CPU-GPU difference ONLY if both backends summed identical stored
    # inputs: record that assumption by exact array identity (no new numeric bound, nothing fitted).
    inputs = {}
    for name in ("voxel_mass_kg", "active_mass_kg", "initial_bed_by_cell_class_kg"):
        a, b = cpu[FINAL_NAME][name], gpu[FINAL_NAME][name]
        delta = np.abs(a - b)
        inputs[name] = {"identical": bool(np.array_equal(a, b)), "n_differing": int(np.count_nonzero(a != b)),
                        "n_elements": int(a.size), "max_abs_delta_kg": float(delta.max()) if delta.size else 0.0}
    applicable = all(rec["identical"] for rec in inputs.values())
    cross = {"rule": "gamma_nz * (sum of the four actual column sums) + u * (|bc_cpu| + |bc_gpu|), per cell/class",
             "max_bound_kg": float(rigorous.max()),
             "max_ratio_difference_to_bound": float(ratio.max()) if positive.any() else None,
             "n_zero_bound_cells": int((~positive).sum()),
             "max_abs_difference_at_zero_bound_kg": float(diff[~positive].max()) if (~positive).any() else 0.0,
             "within": bool(np.all(diff <= rigorous)),
             "applicability": {
                 "assumption": "the rounding-only inequality bounds the full CPU-GPU bed_change difference only if the "
                               "stored input masses (final voxel_mass_kg, final active_mass_kg, "
                               "initial_bed_by_cell_class_kg) are IDENTICAL on both backends",
                 "check": "exact array identity of the stored final-state input fields (each is also compared with "
                          "the strict declared bounds as a non-derived field)",
                 "inputs": inputs,
                 "applicable_to_full_backend_difference": applicable,
                 "interpretation": (
                     "inputs identical: the textbook recursive-summation inequality applies to this difference, "
                     "subject to the usual floating-point analysis limits (worst-case first-order model, actual "
                     "summation order assumed sequential); not a universal rigorous test"
                     if applicable else
                     "INFORMATIONAL ROUNDING-ONLY INEQUALITY: the stored inputs differ between backends, so this "
                     "inequality covers only the rounding of the sums and subtractions, NOT the input deltas; it is "
                     "not a bound on the full backend difference and `within` is not a verdict")},
             "note": "rounding-only cross-check of MAPLE's policy helper (4 n eps scale = 8 n u scale); for sequential "
                     "sums of n terms near capacity the textbook worst case (n-1) u * sum|x| can exceed it. Valid as "
                     "a bound on the backend difference only under `applicability` (identical stored inputs); never "
                     "part of the verdict"}
    return {
        "rule": "4 * S(nz+1, c_max) + 2 * S(2, (nz+1) * c_max), S = MAPLE summation_error_bound_kg "
                "(4 n eps |term_scale|): four independent per-backend column sums (nz voxels + active layer: "
                "final and initial on each backend) and the two final-minus-initial subtractions",
        "nz": nz, "voxel_capacity_kg": voxel_cap, "active_capacity_kg": active_cap, "c_max_kg": c_max,
        "stored_masses_within_capacity": within,
        "sum_terms_kg": sums, "subtraction_terms_kg": subtractions, "bound_kg": sums + subtractions,
        "max_abs_difference_kg": float(diff.max()),
        "max_abs_location": [int(v) for v in np.unravel_index(k, diff.shape)],
        "pass": bool(within and float(diff.max()) <= sums + subtractions),
        "rigorous_recursive_cross_check": cross,
        "policy_interpretation": "`pass` is the established MAPLE-policy comparison (MAPLE's additive summation "
                                 "tolerance) of this cancelled derived diagnostic; it is not a proof that the whole "
                                 "difference comes from rounding (stored input deltas, if any, are included in the "
                                 "difference; see rigorous_recursive_cross_check.applicability)",
        "note": "derived diagnostic only; the genuine per-class closure of each backend is checked natively above",
    }


def compare(cpu_dir: Path, gpu_dir: Path, output: Path, *, expected_maple_root: str | Path | None = None) -> dict:
    from maple_syrup.case_import import verify_plot1_case

    output = output.resolve()
    if output.exists():
        raise FrozenCompareError(f"{output} exists; a NEW report path is required")
    cpu, gpu = load_side(cpu_dir.resolve()), load_side(gpu_dir.resolve())
    case_dir = Path(cpu["summary"]["case"]["case_dir"]).resolve()
    import maple_syrup
    for root in (cpu["dir"], gpu["dir"], case_dir, Path(maple_syrup.__file__).resolve().parent, HERE):
        if output.is_relative_to(root):
            raise FrozenCompareError(f"report would be written inside {root}")
    identity = _identity(cpu["summary"], gpu["summary"])
    native = {"cpu": _native_checks(cpu["summary"], "cpu"), "gpu": _native_checks(gpu["summary"], "gpu")}
    verified = verify_plot1_case(case_dir, expected_maple_root=expected_maple_root)
    if verified.binding["maple_case_identity_sha256"] != identity["matched"]["case_identity"]:
        raise FrozenCompareError("re-verified case identity differs from the runs' recorded identity")
    geometry = verified.case.config.geometry
    if set(cpu["arrays"]) != set(gpu["arrays"]):
        raise FrozenCompareError(f"NPZ sets differ: {sorted(cpu['arrays'])} vs {sorted(gpu['arrays'])}")
    fields, strict_failures = {}, []
    for name in sorted(cpu["arrays"]):
        a, b = cpu["arrays"][name], gpu["arrays"][name]
        if set(a) != set(b):
            raise FrozenCompareError(f"{name}: key sets differ")
        for key in sorted(a):
            kind = _classify(name, key)
            x, y = a[key], b[key]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise FrozenCompareError(f"{name}:{key} shape/dtype differ {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}")
            if x.dtype.kind == "f" and (x.dtype != np.float64 or not (np.isfinite(x).all() and np.isfinite(y).all())):
                raise FrozenCompareError(f"{name}:{key} is not finite float64")
            if kind == "exact" or x.dtype.kind != "f":
                rec = {"class": "exact", **exact_report(y, x)}
            else:
                rtol, atol = WATER if kind == "water" else SEDIMENT
                rec = {"class": kind, "rtol": rtol, "atol": atol, **field_report(y, x, rtol, atol)}
            fields[f"{name}:{key}"] = rec
            if not rec["pass"]:
                strict_failures.append(f"{name}:{key}")
    nz = int(cpu["arrays"][FINAL_NAME]["voxel_mass_kg"].shape[2])
    derived = bed_change_bound(geometry, nz, cpu["arrays"], gpu["arrays"])
    non_derived_failures = [f for f in strict_failures if tuple(f.split(":", 1)) not in DERIVED]
    report = {
        "schema": REPORT_SCHEMA, "cpu": str(cpu["dir"]), "gpu": str(gpu["dir"]),
        "pins": {side: d["summary"]["outputs"] for side, d in (("cpu", cpu), ("gpu", gpu))},
        "identity": identity, "native_receipt_checks": native,
        "geometry": {"source": "verify_plot1_case (read-only, exact runtime)", "dx_m": geometry.dx_m,
                     "dy_m": geometry.dy_m, "voxel_dz_m": geometry.voxel_dz_m,
                     "active_layer_thickness_m": geometry.active_layer_thickness_m,
                     "bulk_density_kg_m3": geometry.bulk_density_kg_m3},
        "bounds": {"sediment": list(SEDIMENT), "water": list(WATER), "source": "compare_cpu_gpu (unchanged)"},
        "fields": fields,
        "strict_failures_raw": strict_failures,
        "non_derived_strict_failures": non_derived_failures,
        "derived_bed_change": derived,
        "all_non_derived_within_declared_bounds": not non_derived_failures,
        "verdict": ("pass: every non-derived field within the declared bounds; derived bed_change within the MAPLE "
                    "additive summation bound" if not non_derived_failures and derived["pass"] else "FAIL"),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="ascii") as handle:
        handle.write(json.dumps(report, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpu", type=Path, required=True)
    ap.add_argument("--gpu", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True, help="NEW JSON report path")
    ap.add_argument("--expected-maple-root")
    args = ap.parse_args(argv)
    try:
        r = compare(args.cpu, args.gpu, args.output, expected_maple_root=args.expected_maple_root)
    except FrozenCompareError as exc:
        print(f"compare_frozen_bed refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: r[k] for k in ("verdict", "strict_failures_raw", "derived_bed_change")}, indent=2))
    return 0 if r["verdict"].startswith("pass") else 2


if __name__ == "__main__":
    sys.exit(main())
