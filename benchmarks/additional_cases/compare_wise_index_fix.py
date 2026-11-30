"""OFFLINE comparison of the ORIGINAL and the local-rain-index-CORRECTED Wise Fortran references with the existing
SYRUP legacy CPU replay. Reads completed runs only; executes no model, build or GPU work; writes ONLY into a NEW
output directory.

References (each identified by its build manifest's `src/Subroutines_Water/infilt.for` SHA-256 and executable hash):
* ORIGINAL native: v1.2.3 parent tree, `infilt.for` 71 reads `r2 (i, 2)` (the Dec-2023 zero-rain guard tests column 2
  of every row instead of the local cell).
* CORRECTED native: identical tree except that ONE byte (`2` -> `j`) on that line; no formula, calibration or branch
  body changed (outputs/additional_mahleran_cases/wise_local_rain_index_fix/prepared_* manifests).
* SYRUP legacy CPU replay (`legacy_experiment`, Numba kernels): fixed terrain/routing, unlimited legacy supply with the
  explicit clipping source, no evolving MAPLE bed. Its output archive is UNBOUND (no output_pins): fresh hashes only.

Reused, never bypassed: `compare_first_case.compare` (closed-run manifests, effective-XML identity, 14 XML-selected stock
outputs identical between ledger and capture builds, applied-rainfall CSV bitwise equal to the capture, CPU input pins,
1 % investigation flags) runs once per native variant and its raw report is kept. `map_stats` is the existing policy.
No new tolerance or acceptance is introduced: everything here is an observation of the ONE-line correction's measured
effect and of each variant's distance from the CPU replay.

Water series: the capture's per-step CN face-export volume `cn_export_step_m3` / dt (m3/s), summed over all native
boundary faces (8 exit cells for the selected Wise mask), NOT a single downstream gauge. The modified old-q endpoint
trap (saved end-of-step outlet discharge, hydro001 / q_outlet_double) cannot reconstruct the CN step flux, so the CN
ledger is used throughout. Sediment series: ledger `cn_export_kg` summed over the six classes / dt (kg/s).
"""
from __future__ import annotations

import argparse
import os
import datetime as _dt
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_first_case as CF  # noqa: E402  (adds legacy_sediment / phase7i / legacy_gpu to sys.path)
from compare_first_case import CompareError  # noqa: E402

CD = CF.CD
ROOT = Path(os.environ.get("SYRUP_FIXTURE_ROOT") or Path(__file__).resolve().parents[2]).resolve()  # external data root
CASE = ROOT / "outputs/additional_mahleran_cases/Test3_Wise_110801"
FIX = ROOT / "outputs/additional_mahleran_cases/wise_local_rain_index_fix"
INFILT_REL = "src/Subroutines_Water/infilt.for"
INFILT_ORIGINAL_SHA = "f67ae7a741be20d80ce041a4510cf65abe66993409e2b6974b857f713f279b8e"
INFILT_CORRECTED_SHA = "3fa8dcba59479944215bd71258c07ea5848a6d6cb01218e45b4d2386935f182b"
N_STEPS, NR, NC, N_ACTIVE, N_OUTLETS = 5400, 58, 23, 1185, 8  # one-second series; 59x24 full = 57x22 interior
VARIANTS = ("original", "corrected")
STOCK_ASC = ("aspct001.asc", "depth001.asc", "detac001.asc", "dschg001.asc", "ksat_001.asc", "neter001.asc", "pave.asc",
             "sedtr001.asc", "theta001.asc", "veloc001.asc")
STOCK_DAT = ("hydro001.dat", "seddisch001.dat", "sedtr001.dat", "SedChange.dat")
CAPTURE_FINAL = ("d_final_mm", "q_final_mm2_s", "v_final_mm_s", "cum_inf_final_mm", "cum_drain_final_mm",
                 "d_peak_double_mm", "v_peak_double_mm_s")
SIGN_NOTE = ("signed_percent = 100 x (second - first) / |first|; difference = second - first; None when first == 0. "
             "'cpu_vs_<variant>' puts the native variant first; 'corrected_vs_original' puts original first.")
CAPTION = ("Fixed terrain and routing; zero vegetation; no ET; direct dry-cell splash OFF; wet rain-assisted pickup ON; "
           "SYRUP legacy CPU replay with unlimited sediment supply (explicit clipping source).")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _without(record: dict[str, Any], *keys: str) -> dict[str, Any]:
    return {k: v for k, v in record.items() if k not in keys}


def _signed(first: float, second: float) -> dict[str, Any]:
    first, second = float(first), float(second)
    return {"first": first, "second": second, "difference": second - first,
            "signed_percent": None if first == 0.0 else 100.0 * (second - first) / abs(first)}


def _rename_map_stats(stats: dict[str, Any], first: str, second: str) -> dict[str, Any]:
    """map_stats labels its operands fortran/syrup; relabel for a native-vs-native use without changing values."""
    out = {}
    for key, value in stats.items():
        out[key.replace("fortran", first).replace("syrup", second)] = value
    out["operands"] = f"{first} (first) vs {second} (second); statistics from compare_legacy_sediment.map_stats"
    return out


BUILD_INVARIANTS = ("compiler_version", "flags", "ldflags", "checked", "makefile_sha256")


def identify_source_variant(run: Path, expected: str) -> dict[str, Any]:
    """Tie a closed run to its source variant and PROVE the build's source identity:
    execution.json -> build manifest (status built, checked, sources_unchanged) -> the recorded executable hash equals
    the run's AND the live executable beside the manifest -> EVERY recorded source file is rehashed live under the
    manifest's source_root -> `infilt.for` hash selects the variant. Anything missing or contradictory is refused."""
    ex = json.loads((run / "execution.json").read_text())
    manifest = Path(ex.get("build_manifest", ""))
    if not manifest.is_file():
        raise CompareError(f"{run}: build manifest {manifest} is missing; the source variant cannot be identified")
    build = json.loads(manifest.read_text())
    if not (build.get("status") == "built" and build.get("checked") is True and build.get("sources_unchanged") is True):
        raise CompareError(f"{run}: build manifest {manifest} is not a checked build with unchanged sources")
    if build.get("executable_sha256") != ex.get("executable_sha256"):
        raise CompareError(f"{run}: build manifest {manifest} does not record the executable the run used")
    executable = manifest.parent / "mahleran"
    if not executable.is_file() or _sha(executable) != build["executable_sha256"]:
        raise CompareError(f"{run}: live executable {executable} is missing or differs from the recorded hash")
    sources = build.get("source_sha256")
    if not isinstance(sources, dict) or INFILT_REL not in sources or not sources:
        raise CompareError(f"{run}: build manifest records no {INFILT_REL} source hash")
    source_root = Path(build.get("source_root", ""))
    if not source_root.is_dir():
        raise CompareError(f"{run}: build source root {source_root} does not exist; live sources cannot be rehashed")
    bad = sorted(rel for rel, digest in sources.items()
                 if not (source_root / rel).is_file() or _sha(source_root / rel) != digest)
    if bad:
        raise CompareError(f"{run}: {len(bad)} live build sources are missing or changed (first {bad[:3]})")
    for key in BUILD_INVARIANTS:
        if key not in build:
            raise CompareError(f"{run}: build manifest lacks {key}")
    infilt = sources[INFILT_REL]
    variant = {INFILT_ORIGINAL_SHA: "original", INFILT_CORRECTED_SHA: "corrected"}.get(infilt)
    if variant != expected:
        raise CompareError(f"{run}: {INFILT_REL} hash {infilt} identifies variant {variant!r}, expected {expected!r}")
    return {"run": str(run), "variant": variant, "infilt_for_sha256": infilt, "build_manifest": str(manifest),
            "build_manifest_sha256": _sha(manifest), "executable_sha256": ex["executable_sha256"],
            "live_executable": str(executable), "live_executable_matches": True,
            "source_root": str(source_root), "n_sources": len(sources), "live_sources_rehashed_unchanged": True,
            "source_sha256": dict(sources), "compiler": build.get("compiler"),
            **{key: build[key] for key in BUILD_INVARIANTS}, "sources_unchanged": True,
            "command": ex.get("command"), "wall_s": ex.get("wall_s")}


def compare_builds(original: dict[str, Any], corrected: dict[str, Any], label: str) -> dict[str, Any]:
    """Same-instrumentation pair: identical source key set, differing hashes EXACTLY [INFILT_REL], unchanged
    compiler version / flags / ldflags / checked / Makefile. Source root PATHS may differ (not required equal)."""
    a, b = original["source_sha256"], corrected["source_sha256"]
    if set(a) != set(b):
        raise CompareError(f"{label}: original and corrected builds record different source file sets "
                           f"({sorted(set(a) ^ set(b))[:5]})")
    differing = sorted(rel for rel in a if a[rel] != b[rel])
    if differing != [INFILT_REL]:
        raise CompareError(f"{label}: source hashes differ in {differing}, expected exactly [{INFILT_REL}]")
    if (a[INFILT_REL], b[INFILT_REL]) != (INFILT_ORIGINAL_SHA, INFILT_CORRECTED_SHA):
        raise CompareError(f"{label}: {INFILT_REL} hashes are not the original/corrected pair")
    changed = [key for key in BUILD_INVARIANTS if original[key] != corrected[key]]
    if changed:
        raise CompareError(f"{label}: build invariants differ between original and corrected builds: {changed}")
    return {"pair": label, "n_sources": len(a), "identical_source_key_set": True,
            "differing_source_files": differing, "unchanged_build_invariants": list(BUILD_INVARIANTS),
            "compiler_version": original["compiler_version"], "flags": original["flags"],
            "ldflags": original["ldflags"], "makefile_sha256": original["makefile_sha256"],
            "source_roots": {"original": original["source_root"], "corrected": corrected["source_root"]},
            "executables": {"original": original["executable_sha256"], "corrected": corrected["executable_sha256"]}}


def check_prepared_manifests(prepared: dict[str, Path], builds: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """The accepted source-only corrected derivatives: the one recorded changed file, EVERY prepared_sha256 entry and
    every case input rehashed live and unchanged, and (when given) each corrected build's recorded sources contained
    in the matching prepared manifest with equal hashes (ties the build to the accepted derivative without requiring
    equal paths)."""
    out: dict[str, Any] = {}
    for label, tree in prepared.items():
        m = json.loads((tree / "benchmark_manifest.json").read_text())
        changed = m.get("parent_prepared_sha256_changed")
        if changed != {INFILT_REL: {"parent": INFILT_ORIGINAL_SHA, "derivative": INFILT_CORRECTED_SHA}}:
            raise CompareError(f"{tree}: manifest does not record exactly the one-byte {INFILT_REL} correction")
        if m["prepared_sha256"].get(INFILT_REL) != INFILT_CORRECTED_SHA or _sha(tree / INFILT_REL) != INFILT_CORRECTED_SHA:
            raise CompareError(f"{tree}: recorded or live {INFILT_REL} hash is not the corrected source")
        for group in ("prepared_sha256", "case_input_sha256"):
            bad = sorted(rel for rel, digest in m[group].items()
                         if not (tree / rel).is_file() or _sha(tree / rel) != digest)
            if bad:
                raise CompareError(f"{tree}: {len(bad)} {group} files missing or changed (first {bad[:3]})")
        if len(m["case_input_sha256"]) != 15:
            raise CompareError(f"{tree}: manifest records {len(m['case_input_sha256'])} case inputs, expected 15")
        record = {"tree": str(tree), "manifest_sha256": _sha(tree / "benchmark_manifest.json"),
                  "source_change": m["derivative"]["source_change"], "case_input_sha256": m["case_input_sha256"],
                  "effective_xml_sha256": m["effective_xml_sha256"], "status": m["status"],
                  "n_prepared_files_rehashed_unchanged": len(m["prepared_sha256"]),
                  "n_case_inputs_rehashed_unchanged": len(m["case_input_sha256"])}
        if builds is not None:
            build = builds[label]
            missing = sorted(rel for rel, digest in build["source_sha256"].items()
                             if m["prepared_sha256"].get(rel) != digest)
            if missing:
                raise CompareError(f"{tree}: corrected build sources not contained in the prepared manifest: {missing[:3]}")
            record["corrected_build_sources_contained_in_manifest"] = {"build_manifest": build["build_manifest"],
                                                                         "n_sources": len(build["source_sha256"])}
        out[label] = record
    return out


def _find_hash_paths(obj: Any, wanted: set[str], prefix: str = "") -> dict[str, str]:
    found: dict[str, str] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.update(_find_hash_paths(v, wanted, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.update(_find_hash_paths(v, wanted, f"{prefix}[{i}]"))
    elif isinstance(obj, str) and obj in wanted and obj not in found:
        found[obj] = prefix
    return found


def check_inputs_identity(runs: dict[str, Path], prepared: dict[str, Any], cpu_report_record: dict[str, Any],
                          xml_sha: str) -> dict[str, Any]:
    """Effective XML and the 15 case input files: identical hashes in all four closed runs, equal to both corrected
    prepared manifests, and every one present in the CPU replay's pinned (rehashed) plot1 import report."""
    per_run = {k: json.loads((v / "execution.json").read_text())["input_sha256"] for k, v in runs.items()}
    names = sorted(per_run["original_ledger"])
    if len(names) != 16 or "mahleran_input.xml" not in names:
        raise CompareError(f"original ledger run records {len(names)} inputs, expected 15 case files + XML")
    for k, rec in per_run.items():
        if rec != per_run["original_ledger"]:
            raise CompareError(f"{k}: recorded input hashes differ from the original ledger run")
    if per_run["original_ledger"]["mahleran_input.xml"] != xml_sha:
        raise CompareError("run XML hash differs from the comparison's effective XML")
    case_files = {n: d for n, d in per_run["original_ledger"].items() if n != "mahleran_input.xml"}
    for label, rec in prepared.items():
        if rec["case_input_sha256"] != case_files or rec["effective_xml_sha256"] != xml_sha:
            raise CompareError(f"corrected prepared tree {label} pins differ from the runs' inputs/XML")
    pins = cpu_report_record["input_pins"]["sha256"]
    report_path = next((p for p in pins if p.endswith("plot1_import_report.json")), None)
    if report_path is None or xml_sha not in pins.values():
        raise CompareError("CPU replay pins do not include the plot1 import report and the effective XML")
    report = json.loads(Path(report_path).read_text())
    found = _find_hash_paths(report, set(case_files.values()))
    missing = sorted(n for n, d in case_files.items() if d not in found)
    if missing:
        raise CompareError(f"CPU-pinned import report does not record input hashes for {missing}")
    return {"n_case_inputs": len(case_files), "xml_sha256": xml_sha, "case_input_sha256": case_files,
            "identical_in_runs": sorted(runs), "equal_to_corrected_prepared_manifests": sorted(prepared),
            "cpu_pin_chain": {"import_report": report_path, "import_report_sha256": pins[report_path],
                              "xml_pin": next(p for p, d in pins.items() if d == xml_sha),
                              "hash_location_in_report": {n: found[d] for n, d in case_files.items()}},
            "note": "the CPU replay pins the import report (rehashed unchanged by compare_first_case); the report "
                    "records each staged source file's SHA-256; those equal the Fortran runs' recorded inputs"}


def series_block(t: np.ndarray, rate: np.ndarray, unit_scale: float, unit: str) -> dict[str, Any]:
    cum = float(np.sum(rate))  # dt = 1 s
    k = int(np.argmax(rate))
    nz = np.flatnonzero(rate > 0.0)
    return {"integrated_total": cum, "integrated_unit": unit.replace("/s", ""),
            "peak": float(rate[k]), "peak_time_s": float(t[k]), "unit": unit,
            f"peak_x{unit_scale:g}": float(rate[k] * unit_scale),
            "first_positive_time_s": None if nz.size == 0 else float(t[nz[0]]),
            "last_positive_time_s": None if nz.size == 0 else float(t[nz[-1]]),
            "cumulative_at_1800_3600_5400_s": [float(rate[:n].sum()) for n in (1800, 3600, 5400)]}


def native_budget(static: CD.Capture, steps: dict, final: CD.Capture, active_full: np.ndarray) -> dict[str, Any]:
    """Reconstructed native water budget (same arithmetic as phase7i compare_hydrology.legacy_budget), m3, plus the
    final capture arrays summed over active cells as a cross-check of the per-step sums."""
    s = static.scalars
    c = s["dx_mm"] * s["dy_mm"] * CD.MM3_TO_M3
    soil0 = float(static.arrays["cum_inf"][active_full].sum()) * c
    rain = float(np.sum(steps["sum_r2_active_mm_s"] * s["dt_s"])) * c
    surface, soil, drain = (float(steps[k][-1]) * c for k in ("surface_sum_mm", "soil_sum_mm", "drain_sum_mm"))
    cn = float(np.sum(steps["cn_export_step_m3"]))
    endpoint = float(np.sum(steps["q_outlet_double_mm2_s"] * s["dx_mm"] * CD.MM3_TO_M3 * s["dt_s"]))
    arrays = {"surface_final_m3": float(final.arrays["d_final_mm"][active_full].sum()) * c,
              "soil_final_m3": float(final.arrays["cum_inf_final_mm"][active_full].sum()) * c,
              "drainage_m3": float(final.arrays["cum_drain_final_mm"][active_full].sum()) * c}
    return {"units": "m3", "rain_m3": rain, "soil_initial_m3": soil0, "surface_final_m3": surface,
            "soil_final_m3": soil, "drainage_m3": drain, "export_cn_face_m3": cn, "export_endpoint_sum_q_dt_m3": endpoint,
            "residual_with_cn_export_m3": surface + soil + drain - soil0 + cn - rain,
            "residual_with_endpoint_export_m3": surface + soil + drain - soil0 + endpoint - rain,
            "final_arrays_over_active_m3": arrays,
            "final_arrays_minus_step_sums_m3": {"surface": arrays["surface_final_m3"] - surface,
                                                "soil": arrays["soil_final_m3"] - soil,
                                                "drainage": arrays["drainage_m3"] - drain},
            "note": "the original program keeps no water ledger; reconstructed from the capture hook's per-step sums"}


def cpu_budget(z: dict, summary: dict, dx_m: float) -> dict[str, Any]:
    active = z["active"].astype(bool)
    area = dx_m * dx_m
    arrays = {"surface_final_m3": float(z["final_depth_m"][active].sum() * area),
              "soil_final_m3": float(z["final_soil_water_m"][active].sum() * area),
              "drainage_m3": float(z["cumulative_drainage_m"][active].sum() * area),
              "rain_m3": float(z["cumulative_rain_m"][active].sum() * area),
              "intake_m3": float(z["cumulative_intake_m"][active].sum() * area),
              "export_cn_face_m3": float(z["water_export_m3"].sum()),
              "export_endpoint_sum_q_dt_m3": float(z["water_outlet_m3_s"].sum())}
    receipt = (summary.get("water") or {}).get("whole_storm_budget") or {}
    return {"units": "m3", "from_output_arrays": arrays,
            "from_replay_receipt_whole_storm_budget": {k: receipt.get(k) for k in (
                "soil_initial_m3", "rain_m3", "intake_m3", "drainage_m3", "export_m3", "surface_final_m3",
                "soil_final_m3", "water_residual_m3", "closed")},
            "arrays_minus_receipt_m3": {k: arrays[k] - receipt[k] for k in ("surface_final_m3", "soil_final_m3",
                                                                            "drainage_m3", "rain_m3")
                                        if receipt.get(k) is not None}}


def column2_groups(static: CD.Capture, convert) -> dict[str, Any]:
    """Interior active cells split by whether legacy column j = 2 of the SAME row is inactive (rmask < 0). In the
    original source those rows evaluated `r2 (i, 2) = rval x rmask (i, 2) < 0`, so during rain the zero-rain guard
    sent them to `final_infilt = ksat (i, j)` instead of the Hawkins pavement-rainfall branch; the corrected source
    tests the local cell. The GROUPING is derived from the captured rmask; the effect is measured below."""
    rm = static.arrays["rmask"]
    col2_inactive_full = np.broadcast_to((rm[:, 1] < 0.0)[:, None], rm.shape)
    group = convert(col2_inactive_full.astype(np.float64)) > 0.0
    active = convert(rm) >= 0.0
    rows_1based = [int(i) + 1 for i in np.flatnonzero(rm[:, 1] < 0.0)]
    per_row = {str(i): int((rm[i - 1, :] >= 0.0).sum()) for i in rows_1based}
    return {"mask_interior_south_first": group & active, "other_mask": active & ~group,
            "record": {"n_cells_row_col2_inactive": int((group & active).sum()),
                       "n_cells_other_active": int((active & ~group).sum()),
                       "legacy_rows_1based_with_col2_inactive": rows_1based,
                       "active_cells_per_such_row_full_grid": per_row,
                       "derivation": "captured static rmask: cells with rmask (i, j) >= 0 whose row has rmask (i, 2) < 0"}}


def group_stats(fields: dict[str, np.ndarray], masks: dict[str, np.ndarray], area_m2: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for gname, mask in masks.items():
        g: dict[str, Any] = {"n_cells": int(mask.sum())}
        for label, mm in fields.items():
            v = mm[mask]
            g[label] = {"sum_m3": float(v.sum() * 1e-3 * area_m2), "mean_mm": float(v.mean()),
                        "min_mm": float(v.min()), "max_mm": float(v.max())}
        for a, b in (("original", "corrected"), ("corrected", "cpu"), ("original", "cpu")):
            d = fields[b][mask] - fields[a][mask]
            g[f"{b}_minus_{a}"] = {"sum_m3": float(d.sum() * 1e-3 * area_m2), "mean_mm": float(d.mean()),
                                   "max_abs_mm": float(np.abs(d).max()),
                                   "n_cells_changed": int(np.count_nonzero(d))}
        out[gname] = g
    return out


def plot_outflow(output: Path, t: np.ndarray, water: dict[str, np.ndarray], sediment: dict[str, np.ndarray],
                 titles: dict[str, str]) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(11, 8.2), sharex=True, layout="constrained")
    style = {"original": dict(color="#202020", ls="-", lw=1.9),
             "corrected": dict(color="#c8321e", ls="-", lw=1.4),
             "cpu": dict(color="#1673b1", ls="--", lw=1.4)}
    for ax, rates, title, ylabel in zip(axes, (water, sediment), ("Hydrograph", "Sedigraph (all six grain classes)"),
                                        ("Water export (L/s)", "Sediment export (g/s)"), strict=True):
        for key in ("original", "corrected", "cpu"):
            ax.plot(t / 60.0, rates[key] * 1000.0, label=titles[key], **style[key])
        ax.set(title=title, ylabel=ylabel, xlim=(0, 90))
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=10)
    axes[1].set_xlabel("Time since storm start (minutes)")
    fig.suptitle("Wise 110801: water and sediment leaving the modelled boundary\n"
                 "original vs rainfall-index-corrected MAHLERAN reference vs SYRUP legacy CPU replay", fontsize=14)
    fig.text(0.01, -0.07,
             "Rates are 1-second interval means of the Crank-Nicolson face export, summed over all 8 native boundary exit "
             "cells (not a single bottom gauge);\nthe lowest south cell (row 0, column 8) has zero slope and exports no "
             f"water. Curves that coincide overlap; no offsets are drawn.\n{CAPTION}\n"
             "Corrected reference differs from the original ONLY by `r2 (i, 2)` -> `r2 (i, j)` at infilt.for line 71.",
             fontsize=9)
    paths = []
    for suffix in ("png", "pdf"):
        path = output / f"wise_index_fix_hydrograph_sedigraph.{suffix}"
        if path.exists():
            raise CompareError(f"{path} exists")
        fig.savefig(path, dpi=180, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def plot_soil_water(output: Path, fields_mm: dict[str, np.ndarray], active: np.ndarray, dx_m: float,
                    titles: dict[str, str]) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    extent = (0, active.shape[1] * dx_m, 0, active.shape[0] * dx_m)
    vmin = min(float(f[active].min()) for f in fields_mm.values())
    vmax = max(float(f[active].max()) for f in fields_mm.values())
    diff = fields_mm["cpu"] - fields_mm["corrected"]
    lim = float(np.abs(diff[active]).max()) or 1.0
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 7.2), layout="constrained")
    cm_abs, cm_div = plt.get_cmap("viridis").copy(), plt.get_cmap("RdBu_r").copy()
    cm_abs.set_bad("#bdbdbd")
    cm_div.set_bad("#bdbdbd")
    images = []
    for ax, key in zip(axes[:3], ("original", "corrected", "cpu"), strict=True):
        masked = np.ma.masked_where(~active, fields_mm[key])
        images.append(ax.imshow(masked, origin="lower", extent=extent, cmap=cm_abs, vmin=vmin, vmax=vmax,
                                interpolation="nearest"))
        ax.set_title(titles[key], fontsize=10)
    im_d = axes[3].imshow(np.ma.masked_where(~active, diff), origin="lower", extent=extent, cmap=cm_div, vmin=-lim,
                          vmax=lim, interpolation="nearest")
    axes[3].set_title("CPU minus corrected reference", fontsize=10)
    for ax in axes:
        ax.set_xlabel("Across interior (m)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("Along interior (m); north at top, south (outlets) at bottom")
    fig.colorbar(images[0], ax=axes[:3], shrink=0.75, label="Final retained soil water (mm)")
    fig.colorbar(im_d, ax=axes[3], shrink=0.75, label="Difference (mm)")
    fig.suptitle("Wise 110801: final retained soil water after the 5400 s storm (common absolute scale; grey = inactive)",
                 fontsize=13)
    fig.text(0.01, -0.06, f"{CAPTION}\nSoil water is the legacy cum_inf store per cell (capture full precision) and the "
             "SYRUP final_soil_water_m field; 1185 active interior cells of the 57 x 22 grid.\nThe corrected reference "
             "differs from the original ONLY by the one-byte local-rain-index correction at infilt.for line 71.",
             fontsize=9)
    paths = []
    for suffix in ("png", "pdf"):
        path = output / f"wise_index_fix_final_soil_water.{suffix}"
        if path.exists():
            raise CompareError(f"{path} exists")
        fig.savefig(path, dpi=180, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = args.output.resolve()
    if output.exists():
        raise CompareError(f"{output} exists; a NEW output directory is required")
    runs = {"original_ledger": args.original_ledger.resolve(), "original_capture": args.original_capture.resolve(),
            "corrected_ledger": args.corrected_ledger.resolve(), "corrected_capture": args.corrected_capture.resolve()}
    prepared_trees = {"prepared_ledger": args.corrected_prepared_ledger.resolve(),
                      "prepared_capture": args.corrected_prepared_capture.resolve()}
    cpu, csv = args.cpu.resolve(), args.applied_rainfall.resolve()
    for root in [*runs.values(), *prepared_trees.values(), cpu, csv.parent]:
        if output.is_relative_to(root):
            raise CompareError(f"output {output} would be inside input tree {root}")
    if len({str(p) for p in runs.values()}) != 4:
        raise CompareError("the four native runs must be distinct directories")
    started = _dt.datetime.now(_dt.timezone.utc).isoformat()

    # ---- identity of every reference BEFORE any comparison -------------------------------------------------------
    variants = {k: identify_source_variant(v, k.split("_")[0]) for k, v in runs.items()}
    if variants["corrected_ledger"]["executable_sha256"] == variants["original_ledger"]["executable_sha256"] or \
            variants["corrected_capture"]["executable_sha256"] == variants["original_capture"]["executable_sha256"]:
        raise CompareError("a corrected run used the same executable as its original counterpart")
    build_pairs = {"ledger": compare_builds(variants["original_ledger"], variants["corrected_ledger"], "ledger builds"),
                   "capture": compare_builds(variants["original_capture"], variants["corrected_capture"], "capture builds")}
    prepared = check_prepared_manifests(prepared_trees, {"prepared_ledger": variants["corrected_ledger"],
                                                         "prepared_capture": variants["corrected_capture"]})

    # ---- input hash receipt (before) ----------------------------------------------------------------------------
    tracked: list[Path] = [csv, cpu / "legacy_ledger.npz", cpu / "legacy_snapshots.npz", cpu / "legacy_summary.json",
                           *(t / "benchmark_manifest.json" for t in prepared_trees.values()),
                           *(Path(v["build_manifest"]) for v in variants.values())]
    for run_dir in runs.values():
        tracked += [run_dir / "execution.json", run_dir / "mahleran_input.xml"]
        tracked += sorted(p for p in (run_dir / "Output").iterdir() if p.is_file())
    tracked = [p for p in tracked if p.is_file()]
    before = {str(p): _sha(p) for p in tracked}

    output.mkdir(parents=True, exist_ok=False)
    # ---- the existing guarded comparison, once per native variant (raw reports kept) ----------------------------
    reports: dict[str, dict[str, Any]] = {}
    for variant in VARIANTS:
        path = output / f"{variant}_native_vs_cpu.json"
        reports[variant] = CF.compare(runs[f"{variant}_ledger"], {"cpu": cpu}, csv, path,
                                      capture_run=runs[f"{variant}_capture"])
        rep = reports[variant]
        if not rep["fortran"]["stock_numeric_files_identical_ledger_vs_capture"]:
            raise CompareError(f"{variant}: ledger/capture stock outputs differ: {rep['fortran']['stock_numeric_files_differing']}")
        if len(rep["fortran"]["stock_output_selection"]["ledger"]["selected"]) != 14 or rep["steps"] != N_STEPS \
                or rep["grid"] != {"nr": NR, "nc": NC, "interior_shape": [NR - 1, NC - 1],
                                   "source": "stock map headers = capture static nr/nc/nit"}:
            raise CompareError(f"{variant}: not the 14-output, {N_STEPS}-step, {NR}x{NC} Wise configuration")
    xml_sha = reports["original"]["fortran"]["ledger_run"]["xml_sha256"]
    if reports["corrected"]["fortran"]["ledger_run"]["xml_sha256"] != xml_sha:
        raise CompareError("original and corrected runs used different effective XML")
    if reports["original"]["applied_rainfall"] != reports["corrected"]["applied_rainfall"]:
        raise CompareError("applied-rainfall record differs between the two capture bindings")
    inputs = check_inputs_identity(runs, prepared, reports["original"]["syrup"]["cpu"]["record"], xml_sha)

    # ---- load the data again for the series / maps (same loaders as compare_first_case) --------------------------
    ledgers = {v: CF.load_fortran_ledger(runs[f"{v}_ledger"] / "Output/syrup_sediment_ledger.dat") for v in VARIANTS}
    statics = {v: CD.load_capture(runs[f"{v}_capture"] / "Output" / CD.STATIC_NAME, "static") for v in VARIANTS}
    steps = {v: CD.load_steps(runs[f"{v}_capture"] / "Output" / CD.STEPS_NAME) for v in VARIANTS}
    finals = {v: CD.load_capture(runs[f"{v}_capture"] / "Output" / CD.FINAL_NAME, "final") for v in VARIANTS}
    z, cpu_record = CF.load_syrup(cpu, N_STEPS)
    cpu_summary = json.loads((cpu / "legacy_summary.json").read_text())
    nr, nc = int(statics["original"].scalars["nr"]), int(statics["original"].scalars["nc"])
    convert = lambda a: CD.interior_south_first(a, nr, nc)  # noqa: E731
    static_equal = {k: bool(np.array_equal(statics["original"].arrays[k], statics["corrected"].arrays[k]))
                    for k in statics["original"].arrays}
    static_scalars_equal = statics["original"].scalars == statics["corrected"].scalars
    if not (all(static_equal.values()) and static_scalars_equal):
        raise CompareError(f"captured static setup differs between variants: {[k for k, v in static_equal.items() if not v]}")
    st = statics["original"]
    active_full = np.zeros(st.arrays["rmask"].shape, dtype=bool)  # interior cells only; the ring is never active
    active_full[1:nr, 1:nc] = st.arrays["rmask"][1:nr, 1:nc] >= 0.0
    active = convert(st.arrays["rmask"]) >= 0.0
    if int(active_full.sum()) != int(active.sum()):
        raise CompareError("interior active-cell count mismatch between full-grid and south-first masks")
    outlet = convert(CD.legacy_outlet_mask(st.arrays["aspect"], st.arrays["rmask"], nr, nc))
    slope = convert(st.arrays["slope"])
    dx_m = float(st.scalars["dx_mm"]) * 1e-3
    if not (np.array_equal(z["active"], active) and np.array_equal(z["outlet"], outlet)):
        raise CompareError("native and SYRUP active/outlet masks differ")
    if int(active.sum()) != N_ACTIVE or int(outlet.sum()) != N_OUTLETS or slope[0, 8] != 0.0 or not outlet[0, 8]:
        raise CompareError("unexpected Wise active/outlet topology")
    t = steps["original"]["t_s"]
    for v in VARIANTS:
        if not (np.array_equal(steps[v]["t_s"], np.arange(1.0, N_STEPS + 1)) and
                np.array_equal(ledgers[v][:, 0, 1], t) and np.array_equal(steps[v]["iter"], t)):
            raise CompareError(f"{v}: capture/ledger time coordinates are not the 1..{N_STEPS} one-second series")
    if not np.array_equal(z["t_s"], t):
        raise CompareError("CPU time coordinate differs")
    dt = 1.0
    cn_idx = CF.FORTRAN_LEDGER_COLUMNS.index("cn_export_kg")
    water = {v: steps[v]["cn_export_step_m3"] / dt for v in VARIANTS}
    water["cpu"] = z["water_export_m3"] / dt
    sediment = {v: ledgers[v][:, :, cn_idx].sum(axis=1) / dt for v in VARIANTS}
    sediment["cpu"] = z["ledger"][:, CF.A1_COLUMNS.index("cn_export_kg"), :].sum(axis=1) / dt
    for name, arr in {**{f"water_{k}": v for k, v in water.items()}, **{f"sed_{k}": v for k, v in sediment.items()}}.items():
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise CompareError(f"{name}: non-finite or negative export rate")

    # ---- CSV --------------------------------------------------------------------------------------------------------
    csv_path = output / "wise_index_fix_boundary_export_series.csv"
    cols = [t, np.full_like(t, dt), water["original"], water["corrected"], water["cpu"],
            sediment["original"], sediment["corrected"], sediment["cpu"],
            np.cumsum(water["original"] * dt), np.cumsum(water["corrected"] * dt), np.cumsum(water["cpu"] * dt),
            np.cumsum(sediment["original"] * dt), np.cumsum(sediment["corrected"] * dt), np.cumsum(sediment["cpu"] * dt)]
    header = ("time_end_s,interval_s,original_native_water_cn_m3_s,corrected_native_water_cn_m3_s,cpu_water_cn_m3_s,"
              "original_native_sediment_cn_kg_s,corrected_native_sediment_cn_kg_s,cpu_sediment_cn_kg_s,"
              "original_native_cum_water_m3,corrected_native_cum_water_m3,cpu_cum_water_m3,"
              "original_native_cum_sediment_kg,corrected_native_cum_sediment_kg,cpu_cum_sediment_kg")
    with csv_path.open("x", encoding="ascii") as handle:
        np.savetxt(handle, np.column_stack(cols), delimiter=",", fmt="%.17g", header=header, comments="")

    # ---- series summaries and pairwise changes ----------------------------------------------------------------------
    series: dict[str, Any] = {"water_cn_face_m3_s": {}, "sediment_cn_export_kg_s": {}}
    for key in ("original", "corrected", "cpu"):
        series["water_cn_face_m3_s"][key] = series_block(t, water[key], 1000.0, "m3/s")
        series["sediment_cn_export_kg_s"][key] = series_block(t, sediment[key], 1000.0, "kg/s")
    for label, rates in (("water_cn_face_m3_s", water), ("sediment_cn_export_kg_s", sediment)):
        pair: dict[str, Any] = {}
        for name, a, b in (("cpu_vs_original", "original", "cpu"), ("cpu_vs_corrected", "corrected", "cpu"),
                           ("corrected_vs_original", "original", "corrected")):
            d = rates[b] - rates[a]
            k = int(np.argmax(np.abs(d)))
            pair[name] = {"integrated_total": _signed(rates[a].sum(), rates[b].sum()),
                          "peak": _signed(rates[a].max(), rates[b].max()),
                          "peak_time_s": {"first": float(t[np.argmax(rates[a])]), "second": float(t[np.argmax(rates[b])])},
                          "max_abs_step_difference": float(abs(d[k])), "at_time_s": float(t[k]),
                          "n_steps_differing": int(np.count_nonzero(d)),
                          "pearson": float(np.corrcoef(rates[a], rates[b])[0, 1])
                          if rates[a].std() > 0 and rates[b].std() > 0 else None}
        series[label]["pairwise"] = pair
    series["sign_convention"] = SIGN_NOTE
    series["definitions"] = {
        "water": "capture cn_export_step_m3 / 1 s: Crank-Nicolson face export summed over all 8 native boundary exit "
                 "cells; NOT the saved end-of-step outlet discharge (the modified old-q endpoint trap cannot reconstruct "
                 "the CN step flux from the previously saved endpoint, so hydro001 / q_outlet_double is not used here)",
        "sediment": "ledger cn_export_kg summed over the six classes / 1 s",
        "cpu": "SYRUP water_export_m3 and ledger cn_export_kg of the legacy CPU replay (same definitions)"}

    # ---- water storage / drainage ---------------------------------------------------------------------------------
    budgets = {v: native_budget(statics[v], steps[v], finals[v], active_full) for v in VARIANTS}
    budgets["cpu"] = cpu_budget(z, cpu_summary, dx_m)
    storage_pairs: dict[str, Any] = {}
    cpu_arr = budgets["cpu"]["from_output_arrays"]
    for q in ("surface_final_m3", "soil_final_m3", "drainage_m3", "export_cn_face_m3", "export_endpoint_sum_q_dt_m3"):
        storage_pairs[q] = {"cpu_vs_original": _signed(budgets["original"][q], cpu_arr[q]),
                            "cpu_vs_corrected": _signed(budgets["corrected"][q], cpu_arr[q]),
                            "corrected_vs_original": _signed(budgets["original"][q], budgets["corrected"][q])}
    water_block = {"budgets": budgets, "pairwise": storage_pairs, "sign_convention": SIGN_NOTE,
                   "compare_first_case_water": {v: reports[v]["syrup"]["cpu"]["comparison"]["water"] for v in VARIANTS}}

    # ---- sediment totals from the two guarded reports (CPU side identical in both) -----------------------------------
    sed: dict[str, Any] = {"by_quantity": {}, "flags": {v: reports[v]["syrup"]["cpu"]["comparison"]["flags"] for v in VARIANTS}}
    for name in CF.PER_STEP_MAP:
        o, c = (reports[v]["syrup"]["cpu"]["comparison"]["totals_by_class"][name] for v in VARIANTS)
        if o["syrup"] != c["syrup"]:
            raise CompareError(f"CPU totals for {name} differ between the two reports")
        sed["by_quantity"][name] = {
            "original_native_total_kg": o["fortran_total"], "corrected_native_total_kg": c["fortran_total"],
            "cpu_total_kg": o["syrup_total"], "original_native_by_class_kg": o["fortran"],
            "corrected_native_by_class_kg": c["fortran"], "cpu_by_class_kg": o["syrup"],
            "cpu_vs_original": _signed(o["fortran_total"], o["syrup_total"]),
            "cpu_vs_corrected": _signed(c["fortran_total"], c["syrup_total"]),
            "corrected_vs_original": _signed(o["fortran_total"], c["fortran_total"]),
            "corrected_minus_original_by_class_kg": [b - a for a, b in zip(o["fortran"], c["fortran"], strict=True)],
            "existing_relative_flag_original": o["total_relative"] > CF.FLAG_TOTAL_REL,
            "existing_relative_flag_corrected": c["total_relative"] > CF.FLAG_TOTAL_REL,
            "syrup_columns": o["syrup_columns"]}
    mob = {v: reports[v]["syrup"]["cpu"]["comparison"]["mobile_state"] for v in VARIANTS}
    sed["mobile_state"] = {"original_native_final_kg": mob["original"]["fortran_final"],
                           "corrected_native_final_kg": mob["corrected"]["fortran_final"],
                           "cpu_final_kg": mob["original"]["syrup_final"],
                           "corrected_vs_original": _signed(mob["original"]["fortran_final"], mob["corrected"]["fortran_final"]),
                           "cpu_vs_corrected": _signed(mob["corrected"]["fortran_final"], mob["corrected"]["syrup_final"]),
                           "peak_steps": {v: mob[v]["fortran_peak_step"] for v in VARIANTS} | {"cpu": mob["original"]["syrup_peak_step"]}}
    sed["cpu_active_subset_diagnostics"] = reports["original"]["syrup"]["cpu"]["comparison"]["syrup_active_subset_diagnostics"]
    sed["native_internal_residuals_kg"] = {v: reports[v]["syrup"]["cpu"]["comparison"]["fortran_internal_residuals_kg"] for v in VARIANTS}
    sed["first_positive_pickup_step"] = {v: reports[v]["syrup"]["cpu"]["comparison"]["first_positive_pickup_step"] for v in VARIANTS}
    sed["accounting_note"] = (
        "cn_export_kg (boundary face export) and deposition_outside_active_kg (ring + interior rmask<0 cells) are "
        "reported SEPARATELY and never summed; the SYRUP deposition_pit_kg / mobile_terminal_kg subsets are inside the "
        "active totals and are not added anywhere. CN export is not claimed to capture every legacy pathway by which "
        "material reaches inactive cells. The native effective clipping source is a legacy diagnostic, never imported.")
    sed["sign_convention"] = SIGN_NOTE

    # ---- native-vs-native maps and time series (original first, corrected second) ----------------------------------
    native_maps: dict[str, Any] = {}
    for name in STOCK_ASC:
        a, b = (convert(np.loadtxt(runs[f"{v}_ledger"] / "Output" / name, skiprows=6)) for v in VARIANTS)
        native_maps[f"stock_{name}"] = {"identical_bytes": _sha(runs["original_ledger"] / "Output" / name)
                                        == _sha(runs["corrected_ledger"] / "Output" / name),
                                        **_rename_map_stats(CF.map_stats(a, b, active), "original", "corrected")}
    for key in CAPTURE_FINAL:
        a, b = (convert(finals[v].arrays[key]) for v in VARIANTS)
        native_maps[f"capture_{key}"] = _rename_map_stats(CF.map_stats(a, b, active), "original", "corrected")
    native_maps["capture_final_scalars"] = {v: finals[v].scalars for v in VARIANTS}
    native_dat: dict[str, Any] = {}
    for name in STOCK_DAT:
        a, b = (np.loadtxt(runs[f"{v}_ledger"] / "Output" / name, ndmin=2) for v in VARIANTS)
        if a.shape != b.shape:
            native_dat[name] = {"shape_original": list(a.shape), "shape_corrected": list(b.shape), "comparable": False}
            continue
        d = b - a
        native_dat[name] = {"shape": list(a.shape), "identical_bytes": _sha(runs["original_ledger"] / "Output" / name)
                            == _sha(runs["corrected_ledger"] / "Output" / name),
                            "column_sums_original": a.sum(axis=0).tolist(), "column_sums_corrected": b.sum(axis=0).tolist(),
                            "column_max_abs_difference": np.abs(d).max(axis=0).tolist(),
                            "note": "stock columns as printed (rounded legacy formats); semantics not re-derived here"}
    # CPU-vs-native maps already computed by the guarded reports
    cpu_maps = {v: reports[v]["syrup"]["cpu"]["comparison"]["maps"] for v in VARIANTS}
    cpu_peak = {v: reports[v]["syrup"]["cpu"]["comparison"].get("native_peak_depth") for v in VARIANTS}

    # ---- soil water: the 87 column-2 cells vs the others -----------------------------------------------------------
    groups = column2_groups(st, convert)
    soil_mm = {v: convert(finals[v].arrays["cum_inf_final_mm"]) for v in VARIANTS}
    soil_mm["cpu"] = z["final_soil_water_m"] * 1000.0
    drain_mm = {v: convert(finals[v].arrays["cum_drain_final_mm"]) for v in VARIANTS}
    drain_mm["cpu"] = z["cumulative_drainage_m"] * 1000.0
    depth_mm = {v: convert(finals[v].arrays["d_final_mm"]) for v in VARIANTS}
    depth_mm["cpu"] = z["final_depth_m"] * 1000.0
    masks = {"row_col2_inactive": groups["mask_interior_south_first"], "other_active": groups["other_mask"],
             "all_active": active}
    area = dx_m * dx_m
    col2 = {"grouping": groups["record"], "initial_soil_water_mm_all_cells": {
        "unique_values": np.unique(convert(st.arrays["cum_inf"])[active]).tolist()[:10]},
            "final_soil_water_mm": group_stats(soil_mm, masks, area),
            "cumulative_drainage_mm": group_stats(drain_mm, masks, area),
            "final_surface_depth_mm": group_stats(depth_mm, masks, area),
            "ksat_mm_s_in_groups": {g: {"min": float(convert(st.arrays["ksat"])[m].min()),
                                        "max": float(convert(st.arrays["ksat"])[m].max())} for g, m in masks.items()},
            "pave_in_groups": {g: {"min": float(convert(st.arrays["pave"])[m].min()),
                                   "max": float(convert(st.arrays["pave"])[m].max())} for g, m in masks.items()},
            "interpretation": (
                "Original source: for rows whose column-2 cell is inactive, r2 (i, 2) = rval x rmask (i, 2) < 0, so the "
                "Dec-2023 zero-rain guard chose final_infilt = ksat (i, j) during rain instead of the Hawkins pavement "
                "branch lambda (1 - exp (-r2 / lambda)). Corrected source tests r2 (i, j). Only the measured differences "
                "above are attributed to this; downstream routing/sediment responses are consequences, not separate "
                "changes. Nothing else in the physics is asserted identical or different beyond these measurements.")}

    # ---- figures -----------------------------------------------------------------------------------------------------
    titles = {"original": "MAHLERAN v1.2.3 original (r2 (i, 2))",
              "corrected": "MAHLERAN rainfall-index corrected (r2 (i, j))",
              "cpu": "SYRUP legacy CPU replay (Numba)"}
    figures = plot_outflow(output, t, water, sediment, titles)
    figures += plot_soil_water(output, soil_mm, active, dx_m, titles)

    # ---- receipts -----------------------------------------------------------------------------------------------------
    after = {p: _sha(Path(p)) for p in before}
    if after != before:
        raise CompareError("inputs changed during the comparison")
    import matplotlib
    summary = {
        "schema": "syrup.additional_cases.wise_index_fix_comparison.v1",
        "status": ("offline observational comparison of ONE one-byte reference correction; existing 1 % investigation "
                   "flags retained; no new tolerance, acceptance, closure, restart, evolving-bed or all-physics claim"),
        "started_utc": started, "finished_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "command": sys.argv, "python": sys.executable, "versions": {"python": platform.python_version(),
                                                                     "numpy": np.__version__,
                                                                     "matplotlib": matplotlib.__version__},
        "reference_sources": {
            "original_native": {"description": "MAHLERAN v1.2.3 Wise selected-mask companion, parent source tree; "
                                               f"{INFILT_REL} line 71 `r2 (i, 2)`", "infilt_for_sha256": INFILT_ORIGINAL_SHA,
                                "runs": {k: _without(variants[k], "source_sha256")
                                         for k in ("original_ledger", "original_capture")}},
            "corrected_native": {"description": "same tree with ONLY the one-byte `r2 (i, 2)` -> `r2 (i, j)` correction "
                                                f"at {INFILT_REL} line 71", "infilt_for_sha256": INFILT_CORRECTED_SHA,
                                 "runs": {k: _without(variants[k], "source_sha256")
                                          for k in ("corrected_ledger", "corrected_capture")},
                                 "prepared_source_manifests": prepared},
            "build_identity": {
                "checked_per_run": ("manifest status built/checked/sources_unchanged; recorded executable hash == run "
                                    "executable == live manifest-dir executable; every recorded source file rehashed "
                                    "live under the manifest's source_root"),
                "pairs": build_pairs,
                "source_sha256_by_run": {k: v["source_sha256"] for k, v in variants.items()}},
            "cpu": {"description": "SYRUP legacy_experiment CPU replay (fixed terrain/routing, unlimited legacy supply, "
                                   "explicit clipping source, no evolving MAPLE bed)", **cpu_record,
                    "maple_syrup_package_digest": ((cpu_summary.get("provenance") or {}).get("maple_syrup") or {}).get(
                        "package_source_digest"),
                    "output_binding_note": "UNBOUND: this receipt has no output_pins; fresh hashes only, no binding invented"}},
        "identity_checks": {
            "effective_xml_sha256": xml_sha, "inputs": inputs,
            "stock_outputs_ledger_equals_capture": {v: reports[v]["fortran"]["stock_numeric_files_identical_ledger_vs_capture"]
                                                    for v in VARIANTS},
            "n_selected_stock_outputs": {v: len(reports[v]["fortran"]["stock_output_selection"]["ledger"]["selected"])
                                         for v in VARIANTS},
            "applied_rainfall": reports["original"]["applied_rainfall"],
            "captured_static_setup_identical_between_variants": True,
            "grid": {"nr": nr, "nc": nc, "full": [nr + 1, nc + 1], "interior": [nr - 1, nc - 1], "n_active": int(active.sum()),
                     "n_outlets": int(outlet.sum()), "outlet_cells_south_first": np.argwhere(outlet).tolist(),
                     "lowest_south_cell_0_8_zero_slope_no_export": True, "dx_m": dx_m},
            "steps": N_STEPS, "dt_s": dt},
        "guarded_reports": {v: str(output / f"{v}_native_vs_cpu.json") for v in VARIANTS},
        "series": series, "series_csv": str(csv_path),
        "water_storage": water_block, "sediment": sed,
        "native_original_vs_corrected": {"maps_over_active": native_maps, "stock_dat_files": native_dat},
        "cpu_vs_native_maps": cpu_maps, "cpu_vs_native_peak_depth": cpu_peak,
        "soil_water_column2_groups": col2,
        "figures": [str(p) for p in figures],
        "limits": [
            "Measured differences are attributed to the single infilt.for correction because: the 15 inputs and XML "
            "are hash-identical across runs; the captured static setup is identical; each build's recorded sources "
            "were rehashed live and its live executable matches; and the original/corrected same-instrumentation "
            "builds differ in exactly one source file with unchanged compiler version, flags, ldflags and Makefile. "
            "Compiler binary identity beyond the recorded version string is not proven here.",
            "Legacy CPU replay: fixed composition, unlimited supply, explicit clipping source, no evolving MAPLE bed, "
            "no restart/wind handoff; not full-storm closure proof.",
            "Native water budget is reconstructed from the capture hook; the original program keeps no water ledger.",
            "Stock .asc/.dat outputs are rounded legacy formats; capture arrays are full precision.",
            "CN export and deposition outside the active area are separate quantities; CN export does not capture "
            "every legacy inactive-deposition pathway."]}
    summary_path = output / "summary.json"
    with summary_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, indent=2, default=_json_default) + "\n")
    receipt = {"input_sha256_before": before, "input_sha256_after_equal": True,
               "output_sha256": {p.name: _sha(p) for p in sorted(output.iterdir()) if p.is_file()},
               "output_dir": str(output), "finished_utc": _dt.datetime.now(_dt.timezone.utc).isoformat()}
    with (output / "hash_receipt.json").open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(receipt, indent=2) + "\n")
    return summary


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"not JSON serialisable: {type(obj)}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corrected-ledger", type=Path, required=True, help="closed corrected ledger-build run directory")
    ap.add_argument("--corrected-capture", type=Path, required=True, help="closed corrected capture-build run directory")
    ap.add_argument("--output", type=Path, required=True, help="NEW output directory (refused if it exists)")
    ap.add_argument("--original-ledger", type=Path, default=CASE / "fortran_ledger")
    ap.add_argument("--original-capture", type=Path, default=CASE / "fortran_capture")
    ap.add_argument("--cpu", type=Path, default=CASE / "cpu_native_forcing_v2")
    ap.add_argument("--applied-rainfall", type=Path, default=CASE / "native_forcing/applied_rainfall.csv")
    ap.add_argument("--corrected-prepared-ledger", type=Path, default=FIX / "prepared_ledger")
    ap.add_argument("--corrected-prepared-capture", type=Path, default=FIX / "prepared_capture")
    args = ap.parse_args(argv)
    try:
        summary = run(args)
    except CompareError as exc:
        print(f"compare_wise_index_fix refused: {exc}", file=sys.stderr)
        return 1
    brief = {"water_cn_face_m3": {k: v["integrated_total"] for k, v in summary["series"]["water_cn_face_m3_s"].items()
                                  if k in ("original", "corrected", "cpu")},
             "sediment_cn_export_kg": {k: v["integrated_total"] for k, v in summary["series"]["sediment_cn_export_kg_s"].items()
                                       if k in ("original", "corrected", "cpu")},
             "flags": summary["sediment"]["flags"], "output": str(args.output.resolve())}
    print(json.dumps(brief, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
