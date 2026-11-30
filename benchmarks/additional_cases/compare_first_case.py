"""Read-only comparison of the completed first-case whole-program Fortran runs with SYRUP legacy CPU/GPU replays.

Inputs (never modified; executes nothing): the instrumented whole-application runs (ledger build:
`Output/syrup_sediment_ledger.dat`; optional hydrology-capture build: `Output/syrup_hydro_{static,steps,final}.txt`),
one or more `legacy_experiment` / `legacy_gpu_driver` output directories (`legacy_ledger.npz`,
`legacy_summary.json`) and the native applied-rainfall CSV. Output: ONE new JSON report.

Forcing binding by the replays' actual `case_kind` (all replays must share one; any other kind is refused):
* `plot1`: unchanged -- the applied-rainfall CSV is required, its SHA-256 must be among every replay's input pins and,
  with a capture, it is checked pointwise bitwise against the captured applied rate x 3600.
* `rfid`: the RFID driver ignores a passed CSV and forces from the case's BOUND applied-forcing JSON
  (`syrup/forcing/applied_forcing.json`, read by `rfid_case.rfid_schedule`). A closed capture run is then required, and
  for every replay: the forcing JSON and the RFID binding are among its rehashed input pins, every file of the case
  sidecar is pinned, the binding binds that JSON, the JSON is schema `maple_syrup.rfid_applied_forcing.v1` of kind
  `native_applied_capture` with `capture_sha256` == the provided closed capture's steps file, it re-derives exactly
  from that capture, and its per-step rates, step edges and duration equal the capture pointwise (rate_mm_s ==
  rval_applied_mm_s, intensity_mm_per_h == rval x 3600, and the SAME `RainfallSchedule` mm/h -> m/s interpretation
  the replay used). An optional CSV is then only a cross-check against the capture, never reported as the forcing.

Policy (existing, not fitted): totals, per-step series and maps are OBSERVATIONS. `compare_legacy_sediment`'s
`map_stats` and its 1 % total / 1 % sign-disagreement investigation triggers (FLAG_TOTAL_REL, FLAG_SIGN_FRACTION)
are reused; a trigger is a flag for investigation, never an acceptance verdict and never a loosened bound. SYRUP
CPU/GPU backend equivalence is NOT judged here (that is `benchmarks/legacy_gpu/compare_cpu_gpu.py` with its strict
bounds); only the Fortran-vs-SYRUP observations of each replay are reported. Nothing from the Fortran clipping
source is fed into any model: it is reported as the legacy diagnostic it is.

Units and formats: ledger ES24.16 (kg per step per class; mobile columns are states; the subnormal three-digit
exponent without `E` is parsed with the existing phase7b regex); capture mm, mm/s, mm2/s, cell size mm -> SI;
stock hydro001 plot discharge mm3/s (rounded endpoint samples); stock detac001/neter001 kg per cell (rounded).
Fortran (i, j) north-first with an exterior ring -> SYRUP interior south-first (`capture_data.interior_south_first`).
"""
from __future__ import annotations

import argparse
import os
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "legacy_sediment"))
sys.path.insert(0, str(HERE.parent / "phase7i"))
sys.path.insert(0, str(HERE.parent / "legacy_gpu"))
import capture_data as CD  # noqa: E402
from compare_cpu_gpu import PIN_FILES, HarnessError, verify_output_pins  # noqa: E402
from compare_legacy_sediment import A1_COLUMNS, FLAG_SIGN_FRACTION, FLAG_TOTAL_REL, _rel, map_stats  # noqa: E402

# External data root (SYRUP_FIXTURE_ROOT, default this checkout) resolving the replay receipts' relative input pins;
# code is never imported from it. Absolute paths inside historical receipts remain immutable.
SYRUP_ROOT = Path(os.environ.get("SYRUP_FIXTURE_ROOT") or Path(__file__).resolve().parents[2]).resolve()
APPLIED_HEADER = "start_s,end_s,logged_applied_rain_mm_h"

FORTRAN_LEDGER_COLUMNS = ("iter", "t_s", "class", "pickup_kg", "deposition_active_kg", "deposition_outside_active_kg",
                          "effective_clip_source_kg", "old_mobile_kg", "new_mobile_kg", "cn_export_kg",
                          "endpoint_export_kg", "net_cell_flux_kg", "algebra_residual_kg",
                          "internal_flux_residual_kg")
N_CLASSES = 6
# Fortran ledger quantity -> SYRUP legacy columns summed. Fortran "outside active" = ring + interior rmask<0 cells
# (benchmarks/phase7b/prepare_mahleran_ledger.py hook: every cell not interior-with-rmask>=0 goes to a_ring). SYRUP
# terminal pits are ACTIVE cells already inside deposition_active_kg (legacy_native._reduce_py rows 1/6,
# legacy_native_numba ledger rows 1/2, legacy_native_cuda partials), so deposition_pit_kg is an active-SUBSET diagnostic
# only and is never added to an outside total.
PER_STEP_MAP = {"pickup_kg": ("pickup_kg",), "deposition_active_kg": ("deposition_active_kg",),
                "deposition_outside_active_kg": ("deposition_ring_kg", "deposition_inactive_kg"),
                "effective_clip_source_kg": ("effective_clip_source_kg",), "cn_export_kg": ("cn_export_kg",),
                "endpoint_export_kg": ("endpoint_export_kg",)}
STOCK_FILES = ("SedChange.dat", "aspct001.asc", "depth001.asc", "detac001.asc", "dschg001.asc", "hydro001.dat",
               "ksat_001.asc", "neter001.asc", "pave.asc", "seddisch001.dat", "sedtr001.asc", "sedtr001.dat",
               "theta001.asc", "veloc001.asc")
# Native output_file_definition_xml / output_maps_xml / find_output_file_xml.
# SedChange.dat is opened unconditionally by MAHLERAN_storm_xml, separately from these selectors.
STOCK_CONTROLS = dict(zip(STOCK_FILES[1:], (
    "aspectfileimg", "dfileimg", "detfileimg", "qfileimg", "hydrofile", "ksat_output", "neterosimg", "pave",
    "seddischfile", "sedfileimg", "sedfile", "thetafileimg", "vfileimg"), strict=True))


class CompareError(ValueError):
    pass


def selected_stock_files(run: Path) -> dict[str, Any]:
    """Require the known numeric outputs selected by this run's actual XML.

    RFID disables five Plot1 maps. Missing enabled files remain errors, as do disabled files appearing in a fresh run;
    no file is silently skipped on the basis of its absence. Callers first verify the closed run and its XML hash.
    """
    xml = Path(run) / "mahleran_input.xml"
    try:
        groups = ET.parse(xml).getroot().findall("mahleran_output_files")
    except (OSError, ET.ParseError) as exc:
        raise CompareError(f"cannot read native output selection: {exc}") from None
    if len(groups) != 1:
        raise CompareError("native XML must have one mahleran_output_files section")
    selected, disabled = ["SedChange.dat"], []
    for name, flag in STOCK_CONTROLS.items():
        nodes = groups[0].findall(flag)
        if len(nodes) != 1 or (nodes[0].text or "").strip().lower() not in ("true", "false"):
            raise CompareError(f"native output selector {flag} must occur once and be true or false")
        enabled = nodes[0].text.strip().lower() == "true"
        (selected if enabled else disabled).append(name)
    for name in selected:
        if not (Path(run) / "Output" / name).is_file():
            raise CompareError(f"XML-selected numeric output {name} is missing")
    for name in disabled:
        if (Path(run) / "Output" / name).exists():
            raise CompareError(f"XML-disabled numeric output {name} unexpectedly exists")
    return {"xml_sha256": _sha(xml), "selected": selected, "disabled": disabled}


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def es24(value: str) -> float:
    # Same rule as benchmarks/phase7b/audit_mahleran_ledger.py: ES24.16 omits E for a three-digit exponent.
    return float(re.sub(r"(?<=\d)([+-]\d{3})$", r"e\1", value))


def verify_fortran_run(run: Path) -> dict[str, Any]:
    """Completion record plus a fresh hash of EVERY recorded input (incl. the XML) and output of the run directory.
    The status flags alone are never trusted; a missing, extra-unrecorded or changed input is refused."""
    ex = json.loads((run / "execution.json").read_text())
    if not (ex.get("status") == "program_completed_pending_output_audit" and ex.get("returncode") == 0
            and ex.get("completion_marker") and ex.get("input_unchanged") and ex.get("prepared_unchanged")
            and ex.get("reference_unchanged")):
        raise CompareError(f"{run}: whole-program run did not complete with unchanged inputs")
    inputs = ex.get("input_sha256")
    if not isinstance(inputs, dict) or "mahleran_input.xml" not in inputs:
        raise CompareError(f"{run}: execution manifest records no input hashes / no mahleran_input.xml")
    for name, digest in inputs.items():
        path = run / name
        if not path.is_file() or _sha(path) != digest:
            raise CompareError(f"{run}: recorded input {name} is missing or no longer matches its execution manifest")
    present = {str(p.relative_to(run)) for p in (run / "Input").rglob("*") if p.is_file()}
    unrecorded = sorted(present - set(inputs))
    if unrecorded:
        raise CompareError(f"{run}: unrecorded input files {unrecorded[:5]}")
    for name, entry in ex["outputs"].items():
        if _sha(run / name) != entry["sha256"]:
            raise CompareError(f"{run}: {name} no longer matches its execution manifest")
    return {"run": str(run), "executable_sha256": ex["executable_sha256"], "wall_s": ex.get("wall_s"),
            "xml_sha256": inputs["mahleran_input.xml"], "n_inputs_rehashed": len(inputs),
            "n_outputs_rehashed": len(ex["outputs"]), "execution_sha256": _sha(run / "execution.json")}


def load_fortran_ledger(path: Path) -> np.ndarray:
    """Strict (steps, class, 14) array of the read-only ledger hook; refuses any shape or bookkeeping anomaly."""
    rows = np.loadtxt(path, converters=es24, comments="#", dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != len(FORTRAN_LEDGER_COLUMNS) or rows.shape[0] % N_CLASSES:
        raise CompareError(f"{path}: ledger shape {rows.shape} is not (steps*6, 14)")
    n = rows.shape[0] // N_CLASSES
    data = rows.reshape(n, N_CLASSES, len(FORTRAN_LEDGER_COLUMNS))
    steps = np.arange(1, n + 1, dtype=np.float64)
    if not (np.array_equal(data[:, :, 0], np.broadcast_to(steps[:, None], (n, N_CLASSES)))
            and np.array_equal(data[:, :, 1], data[:, :, 0])
            and np.array_equal(data[:, :, 2], np.broadcast_to(np.arange(1, N_CLASSES + 1), (n, N_CLASSES)))
            and np.array_equal(data[1:, :, 7], data[:-1, :, 8])):
        raise CompareError(f"{path}: step/time/class columns or mobile continuity are not the strict layout")
    if not np.all(np.isfinite(data)):
        raise CompareError(f"{path}: non-finite ledger value")
    return data


def verify_replay_outputs(directory: Path, summary: dict) -> dict[str, Any]:
    """Output binding of a replay directory. Pinned receipts (GPU driver): the existing strict
    `compare_cpu_gpu.verify_output_pins` (nested `files` -> size + SHA-256, unlisted archives refused), plus the
    pinned zip member names. Receipts without output_pins (CPU legacy_experiment): reported UNBOUND with fresh hashes
    only -- `artifact_pins` are INPUT pins and never bind the outputs."""
    try:
        status = verify_output_pins(directory, summary)
    except HarnessError as exc:
        raise CompareError(str(exc)) from None
    fresh = {name: _sha(directory / name) for name in (*PIN_FILES, "legacy_summary.json")
             if (directory / name).is_file()}
    if status["verified"]:
        for name, pin in summary["output_pins"]["files"].items():
            if "members" in pin:
                with zipfile.ZipFile(directory / name) as archive:
                    if sorted(archive.namelist()) != sorted(pin["members"]):
                        raise CompareError(f"{directory / name}: zip members differ from the pinned member list")
        status = {**status, "members_checked": True}
    return {**status, "outputs_bound_to_receipt": bool(status["verified"]), "fresh_sha256": fresh}


def verify_replay_inputs(summary: dict, syrup_root: Path) -> dict[str, Any]:
    """Recheck the replay's recorded source INPUT pins (`artifact_pins.sha256`, path -> SHA-256) against the current
    files; relative paths resolve against `syrup_root`. A changed or missing input is refused."""
    pins = summary.get("artifact_pins")
    if not isinstance(pins, dict) or not isinstance(pins.get("sha256"), dict) or not pins["sha256"]:
        raise CompareError("replay receipt has no artifact_pins.sha256 input pins")
    checked = {}
    for raw, digest in pins["sha256"].items():
        path = Path(raw) if Path(raw).is_absolute() else syrup_root / raw
        if not path.is_file() or _sha(path) != digest:
            raise CompareError(f"replay input pin {raw} is missing or changed")
        checked[raw] = digest
    return {"status": "all recorded input pins rehashed and unchanged", "n": len(checked), "sha256": checked,
            "checked_unchanged_before_publish": pins.get("checked_unchanged_before_publish")}


def load_syrup(directory: Path, n_steps: int, syrup_root: Path = SYRUP_ROOT) -> tuple[dict, dict]:
    summary = json.loads((directory / "legacy_summary.json").read_text())
    outputs = verify_replay_outputs(directory, summary)  # BEFORE any archive is decompressed
    inputs = verify_replay_inputs(summary, syrup_root)
    binding = "output_pins verified" if outputs["outputs_bound_to_receipt"] else (
        "unbound outputs (no output_pins in this receipt; fresh hashes recorded here, not a binding)")
    z = np.load(directory / "legacy_ledger.npz")
    if tuple(str(c) for c in z["columns"]) != A1_COLUMNS:
        raise CompareError(f"{directory}: ledger columns are not the legacy A1 columns")
    if z["ledger"].shape != (n_steps, len(A1_COLUMNS), N_CLASSES) or not np.array_equal(
            z["t_s"], np.arange(1, n_steps + 1, dtype=np.float64)):
        raise CompareError(f"{directory}: ledger {z['ledger'].shape} / t_s does not match {n_steps} one-second steps")
    arrays: dict[str, Any] = {k: np.asarray(z[k]) for k in z.files}
    for k, v in arrays.items():
        if v.dtype.kind == "f" and not np.all(np.isfinite(v)):
            raise CompareError(f"{directory}: non-finite {k}")
    snapshots = None
    if (directory / "legacy_snapshots.npz").is_file():
        with np.load(directory / "legacy_snapshots.npz", allow_pickle=False) as s:
            snapshots = {k: np.asarray(s[k]) for k in s.files}
    backend = summary.get("backend")
    record = {"dir": str(directory), "binding": binding, "output_binding": outputs, "input_pins": inputs,
              "depth_time_level": summary.get("depth_time_level"),
              "backend": backend if backend is not None else "numpy (no backend field: host legacy_experiment)",
              "snapshot_times_s": None if snapshots is None else snapshots["t_s"].tolist(),
              "status": summary.get("status")}
    arrays["_snapshots"] = snapshots
    return arrays, record


def _syrup_per_step(z: dict, name: str) -> np.ndarray:  # (steps, class)
    return sum(z["ledger"][:, A1_COLUMNS.index(c), :] for c in PER_STEP_MAP[name])


def _series(f: np.ndarray, s: np.ndarray) -> dict[str, Any]:
    d = f - s
    k = int(np.argmax(np.abs(d)))
    return {"fortran_sum": float(f.sum()), "syrup_sum": float(s.sum()), "max_abs_step_difference": float(abs(d[k])),
            "at_step": k + 1, "pearson": float(np.corrcoef(f, s)[0, 1]) if f.std() > 0 and s.std() > 0 else None}


def stock_grid(stock: Path) -> tuple[int, int]:
    """(nr, nc) of the legacy interior loops (n_rows - 1, n_cols - 1) from the stock map header; every stock map
    used here must share it."""
    dims = set()
    for name in ("detac001.asc", "neter001.asc"):
        head = (stock / name).read_text(encoding="ascii").splitlines()[:2]
        dims.add((int(head[1].split()[1]), int(head[0].split()[1])))
    if len(dims) != 1:
        raise CompareError(f"stock map headers disagree: {dims}")
    nrows, ncols = dims.pop()
    return nrows - 1, ncols - 1


def validate_forcing(csv: Path, n_steps: int, capture_steps: dict | None) -> dict[str, Any]:
    """The applied-rainfall CSV must be exactly `n_steps` contiguous 1 s intervals [i-1, i], finite and >= 0. With a
    capture, EVERY interval is checked pointwise and bitwise against the captured applied rate x 3600 (the CSV is the
    17-significant-digit print of that product), so cancelling mismatches cannot hide behind a matching total."""
    text = csv.read_text(encoding="ascii").splitlines()
    if not text or text[0].strip() != APPLIED_HEADER:
        raise CompareError(f"{csv}: header is not {APPLIED_HEADER}")
    rows = np.loadtxt(csv, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    steps = np.arange(n_steps, dtype=np.float64)
    if rows.shape != (n_steps, 3) or not np.all(np.isfinite(rows)):
        raise CompareError(f"{csv}: {rows.shape} rows, expected {n_steps} finite 3-column rows")
    if not (np.array_equal(rows[:, 0], steps) and np.array_equal(rows[:, 1], steps + 1.0)):
        raise CompareError(f"{csv}: intervals are not the contiguous 1 s intervals [i-1, i], i = 1..{n_steps}")
    if np.any(rows[:, 2] < 0.0):
        raise CompareError(f"{csv}: negative applied intensity")
    record: dict[str, Any] = {"sha256": _sha(csv), "rows": n_steps, "depth_mm": float(rows[:, 2].sum() / 3600.0)}
    if capture_steps is None:
        record["capture_binding"] = ("UNBOUND: no native capture supplied; the forcing is an observation input, not "
                                     "coupled to the reference run's applied rates")
        return record
    st = capture_steps
    if not (np.array_equal(st["iter"], steps + 1.0) and np.array_equal(st["t_s"], steps + 1.0)):
        raise CompareError("capture step/time columns are not 1..n at 1 s")
    native = st["rval_applied_mm_s"] * 3600.0
    mismatch = np.flatnonzero(rows[:, 2] != native)
    if mismatch.size:
        k = int(mismatch[0])
        raise CompareError(f"applied CSV differs from the captured native rate at {mismatch.size} steps (first step "
                           f"{k + 1}: CSV {rows[k, 2]!r} vs capture x 3600 {native[k]!r})")
    record.update(capture_binding="pointwise bitwise equal to captured rval_applied_mm_s x 3600 at every step",
                  capture_depth_mm=float(st["rval_applied_mm_s"].sum()))
    return record


SUPPORTED_KINDS = ("plot1", "rfid")
RFID_FORCING = "syrup/forcing/applied_forcing.json"  # rfid_case.SIDECAR_DIR / FORCING_NAME
RFID_BINDING = "syrup/rfid_binding.json"  # rfid_case.SIDECAR_DIR / BINDING_NAME


def replay_case_kind(directories: dict[str, Path]) -> str:
    """The ONE actual `case_kind` recorded by every replay receipt; missing, unknown or mixed kinds are refused."""
    kinds = {}
    for label, directory in directories.items():
        kinds[label] = json.loads((Path(directory) / "legacy_summary.json").read_text()).get("case_kind")
    if len(set(kinds.values())) != 1 or next(iter(kinds.values())) not in SUPPORTED_KINDS:
        raise CompareError(f"replay case_kind must be one of {SUPPORTED_KINDS} and shared by all replays, got {kinds}")
    return next(iter(kinds.values()))


def _resolve(raw: str, syrup_root: Path) -> Path:
    return (Path(raw) if Path(raw).is_absolute() else syrup_root / raw).resolve()


def validate_rfid_forcing(summary: dict, input_pins: dict, capture_run: Path, capture_steps: dict, n_steps: int,
                          xml_sha: str, syrup_root: Path = SYRUP_ROOT) -> dict[str, Any]:
    """The RFID replay's ACTUAL forcing: the bound applied-forcing JSON of its case, tied to the provided closed capture
    run (already passed `verify_fortran_run`) pointwise. `input_pins` is the replay's `verify_replay_inputs` record."""
    from maple_syrup.rainfall import MM_PER_H_TO_M_PER_S
    from maple_syrup.rfid_case import BINDING_SCHEMA, FORCING_SCHEMA, _schedule_from_record, derive_applied_forcing

    if summary.get("case_kind") != "rfid":
        raise CompareError(f"replay case_kind {summary.get('case_kind')!r} is not rfid")
    raw_case = (summary.get("config") or {}).get("case")
    if not raw_case:
        raise CompareError("RFID replay receipt records no case directory")
    case_dir = _resolve(raw_case, syrup_root)
    pinned = {_resolve(k, syrup_root): v for k, v in input_pins["sha256"].items()}
    forcing_path, binding_path = case_dir / RFID_FORCING, case_dir / RFID_BINDING
    for path in (forcing_path, binding_path):
        if path not in pinned:
            raise CompareError(f"RFID replay input pins do not include {path}")
    sidecar_files = {p.resolve() for p in (case_dir / "syrup").rglob("*") if p.is_file()}
    unpinned = sorted(str(p) for p in sidecar_files - set(pinned))
    if unpinned:
        raise CompareError(f"RFID case sidecar holds files the replay did not pin: {unpinned[:5]}")
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    forcing_sha = pinned[forcing_path]  # rehashed unchanged by verify_replay_inputs
    if not (binding.get("schema") == BINDING_SCHEMA and binding.get("status") == "ok"
            and binding.get("applied_forcing_sha256") == forcing_sha):
        raise CompareError("the RFID binding is not a completed import binding this applied-forcing JSON")
    if binding.get("mahleran_xml_sha256") != xml_sha:
        raise CompareError(f"the RFID case was imported from XML {binding.get('mahleran_xml_sha256')}, not the Fortran "
                           f"runs' effective XML {xml_sha}")
    record = json.loads(forcing_path.read_text(encoding="utf-8"))
    if record.get("schema") != FORCING_SCHEMA or record.get("kind") != "native_applied_capture":
        raise CompareError(f"bound forcing is {record.get('schema')!r}/{record.get('kind')!r}, not a "
                           f"{FORCING_SCHEMA} native_applied_capture record")
    steps_file = capture_run / "Output" / CD.STEPS_NAME
    capture_sha = _sha(steps_file)
    if record.get("capture_sha256") != capture_sha:
        raise CompareError(f"bound forcing was derived from capture {record.get('capture_sha256')}, not the provided "
                           f"closed capture {capture_sha}")
    again = derive_applied_forcing(steps_file.read_text(encoding="ascii"), capture_sha256=capture_sha)
    differing = sorted(k for k in again if record.get(k) != again[k])
    if differing:
        raise CompareError(f"bound forcing does not re-derive exactly from the capture: {differing}")
    st = capture_steps
    t = np.arange(1, n_steps + 1, dtype=np.float64)
    if not (np.array_equal(st["iter"], t) and np.array_equal(st["t_s"], t)):
        raise CompareError("capture step/time columns are not 1..n at 1 s")
    edges = np.asarray(record["edges_s"], dtype=np.float64)
    if not (record["dt_s"] == 1.0 and record["n_steps"] == n_steps and edges[0] == 0.0 and edges[-1] == float(n_steps)
            and np.array_equal(edges, np.round(edges)) and np.all(np.diff(edges) > 0.0)):
        raise CompareError(f"bound forcing duration/edges ({record['n_steps']} steps, end {edges[-1]!r} s) are not "
                           f"whole 1 s steps covering the {n_steps}-step run")
    piece = np.searchsorted(edges, t - 1.0, side="right") - 1  # step k covers (k-1, k]
    rate = np.asarray(record["rate_mm_s"], dtype=np.float64)[piece]
    intensity = np.asarray(record["intensity_mm_per_h"], dtype=np.float64)[piece]
    native = st["rval_applied_mm_s"]
    schedule = _schedule_from_record(record, forcing_sha)  # the replay's own interpretation (rfid_schedule)
    used = np.array([schedule.rate_after_m_per_s(float(k)) for k in range(n_steps)])
    for label, got, want in (("rate_mm_s", rate, native), ("intensity_mm_per_h", intensity, native * 3600.0),
                             ("schedule m/s", used, native * 3600.0 * MM_PER_H_TO_M_PER_S)):
        bad = np.flatnonzero(got != want)
        if bad.size:
            k = int(bad[0])
            raise CompareError(f"bound forcing {label} differs from the captured native rate at {bad.size} steps "
                               f"(first step {k + 1}: {got[k]!r} vs {want[k]!r})")
    return {"binding_checked": "RFID bound applied-forcing JSON (the replay's actual forcing; no CSV forced it)",
            "case_dir": str(case_dir), "forcing_json": str(forcing_path), "forcing_sha256": forcing_sha,
            "binding_sha256": pinned[binding_path], "capture_sha256": capture_sha, "pieces": len(edges) - 1,
            "steps": n_steps, "depth_mm": float(record["total_depth_mm"]),
            "pointwise": "rate_mm_s == capture rval_applied_mm_s, intensity == rval x 3600 and schedule m/s == rval x 3600 "
                         "x MM_PER_H_TO_M_PER_S, bitwise at every step",
            "replay_config_applied_rainfall": (summary.get("config") or {}).get("applied_rainfall"),
            "replay_config_applied_rainfall_note": "the rfid driver does not read --applied-rainfall; recorded only"}


def peak_depth_map(capture: dict, z: dict, nr: int, nc: int, active: np.ndarray) -> dict[str, Any] | None:
    """Optional: the replay's depth snapshot at the NATIVE full-precision peak iteration (capture peak_iter_single /
    _double) against the captured depth at that peak. Only exact snapshot times count; a maximum of the ROUNDED stock
    hydrograph is never labelled the native peak."""
    snaps = z.get("_snapshots")
    sc = capture["final"].scalars
    peaks = {int(sc["peak_iter_single"]), int(sc["peak_iter_double"])}
    record: dict[str, Any] = {"native_peak_iter_single": int(sc["peak_iter_single"]),
                              "native_peak_iter_double": int(sc["peak_iter_double"]),
                              "note": "full-precision captured native peak; a rounded stock hydrograph maximum may occur "
                                      "at a different step and is not the native peak"}
    if snaps is None or len(peaks) != 1:
        record["status"] = "not compared: no replay snapshots" if snaps is None else "single/double peaks differ"
        return record
    peak = peaks.pop()
    hit = np.flatnonzero(snaps["t_s"] == float(peak))
    if hit.size != 1:
        record["status"] = f"not compared: replay snapshots {snaps['t_s'].tolist()} do not include t = {peak} s"
        return record
    fortran = CD.interior_south_first(capture["final"].arrays["d_peak_single_mm"], nr, nc) * CD.MM_TO_M
    record.update(status="compared", time_s=peak,
                  map=map_stats(fortran, snaps["depth_m"][int(hit[0])], active),
                  semantics="replay end-of-step depth snapshot at t = peak vs captured depth at the peak iteration")
    return record


def compare_one(fl: np.ndarray, z: dict, capture: dict | None, stock: Path, applied: dict,
                nr: int, nc: int) -> dict[str, Any]:
    n = fl.shape[0]
    out: dict[str, Any] = {"totals_by_class": {}, "series": {}, "flags": []}
    for name in PER_STEP_MAP:
        f = fl[:, :, FORTRAN_LEDGER_COLUMNS.index(name)]
        s = _syrup_per_step(z, name)
        rec = {"fortran": f.sum(axis=0).tolist(), "syrup": s.sum(axis=0).tolist(),
               "relative_by_class": [_rel(float(a), float(b)) for a, b in zip(f.sum(0), s.sum(0))],
               "fortran_total": float(f.sum()), "syrup_total": float(s.sum()),
               "total_relative": _rel(float(f.sum()), float(s.sum())), "syrup_columns": list(PER_STEP_MAP[name])}
        out["totals_by_class"][name] = rec
        out["series"][name] = _series(f.sum(axis=1), s.sum(axis=1))
        if rec["total_relative"] > FLAG_TOTAL_REL and max(abs(rec["fortran_total"]), abs(rec["syrup_total"])) > 0:
            out["flags"].append(f"{name}: total differs by more than 1 % (investigate; not an acceptance verdict)")
    fm = fl[:, :, FORTRAN_LEDGER_COLUMNS.index("new_mobile_kg")].sum(axis=1)
    sm = z["ledger"][:, A1_COLUMNS.index("new_mobile_kg"), :].sum(axis=1)
    out["mobile_state"] = {**_series(fm, sm), "fortran_final": float(fm[-1]), "syrup_final": float(sm[-1]),
                           "fortran_peak_step": int(np.argmax(fm)) + 1, "syrup_peak_step": int(np.argmax(sm)) + 1}
    pit = z["ledger"][:, A1_COLUMNS.index("deposition_pit_kg"), :]
    term = z["ledger"][:, A1_COLUMNS.index("mobile_terminal_kg"), :]
    out["syrup_active_subset_diagnostics"] = {
        "deposition_pit_kg": {"by_class": pit.sum(axis=0).tolist(), "total": float(pit.sum()),
                              "subset_of": "deposition_active_kg (terminal-storage active cells)",
                              "fortran_counterpart": None},
        "final_mobile_terminal_kg": {"by_class": term[-1].tolist(), "total": float(term[-1].sum()),
                                     "subset_of": "new_mobile_kg (terminal-storage active cells, final step)",
                                     "fortran_counterpart": None},
        "note": "subsets of already-compared active totals; reported only, never added to an outside total"}
    pick_f = fl[:, :, FORTRAN_LEDGER_COLUMNS.index("pickup_kg")].sum(axis=1)
    pick_s = _syrup_per_step(z, "pickup_kg").sum(axis=1)
    out["first_positive_pickup_step"] = {"fortran": int(np.argmax(pick_f > 0)) + 1 if np.any(pick_f > 0) else None,
                                         "syrup": int(np.argmax(pick_s > 0)) + 1 if np.any(pick_s > 0) else None}
    out["fortran_internal_residuals_kg"] = {
        "max_abs_algebra": float(np.abs(fl[:, :, FORTRAN_LEDGER_COLUMNS.index("algebra_residual_kg")]).max()),
        "max_abs_internal_flux": float(np.abs(fl[:, :, FORTRAN_LEDGER_COLUMNS.index("internal_flux_residual_kg")]).max()),
        "note": "legacy CN identity includes the effective clipping source; reported, never imported into SYRUP"}
    # water (m3): each definition separately
    water = {"syrup_cn_face_export_m3": float(z["water_export_m3"].sum()),
             "syrup_endpoint_outlet_q_dt_m3": float(z["water_outlet_m3_s"].sum()),
             "fortran_stock_hydro001_rounded_endpoint_m3": float(np.loadtxt(stock / "hydro001.dat")[:, 2].sum() * 1e-9)}
    if capture is not None:
        st, dx_mm = capture["steps"], capture["dx_mm"]
        if st["iter"].shape[0] != n:
            raise CompareError("capture step count differs from the ledger")
        water["fortran_capture_cn_export_m3"] = float(st["cn_export_step_m3"].sum())
        water["fortran_capture_endpoint_q_dt_m3"] = float((st["q_outlet_double_mm2_s"] * dx_mm * 1e-9).sum())
        water["cn_relative"] = _rel(water["fortran_capture_cn_export_m3"], water["syrup_cn_face_export_m3"])
        water["endpoint_relative"] = _rel(water["fortran_capture_endpoint_q_dt_m3"],
                                          water["syrup_endpoint_outlet_q_dt_m3"])
        water["outlet_series_m3_s"] = _series(st["q_outlet_double_mm2_s"] * dx_mm * 1e-9, z["water_outlet_m3_s"])
        water["fortran_applied_rain_mm"] = float(st["rval_applied_mm_s"].sum())
        for key in ("cn_relative", "endpoint_relative"):
            if water[key] > FLAG_TOTAL_REL:
                out["flags"].append(f"water {key} > 1 % (investigate)")
    water[applied.get("water_key", "applied_csv_rain_mm")] = applied["depth_mm"]
    water["definitions"] = ("CN = timestep-integrated face export ledger; endpoint = sum of end-of-step outlet "
                            "discharge x dt; stock hydro001 is the rounded endpoint sample (mm3/s)")
    out["water"] = water
    # maps over active interior cells (SYRUP order)
    active = z["active"].astype(bool)
    if active.shape != (nr - 1, nc - 1):
        raise CompareError(f"replay grid {active.shape} is not the legacy interior ({nr - 1}, {nc - 1})")
    maps = {}
    det_f = CD.interior_south_first(np.loadtxt(stock / "detac001.asc", skiprows=6), nr, nc)
    net_f = CD.interior_south_first(np.loadtxt(stock / "neter001.asc", skiprows=6), nr, nc)
    det_s = z["cumulative_detachment_kg"].sum(-1)
    maps["stock_detac001_vs_cumulative_detachment_kg"] = map_stats(det_f, det_s, active)
    maps["stock_neter001_vs_detachment_minus_deposition_kg"] = map_stats(
        net_f, det_s - z["cumulative_deposition_kg"].sum(-1), active)
    if capture is not None:
        fa = capture["final"].arrays
        for label, key, skey, factor in (("final_depth_m", "d_final_mm", "final_depth_m", 1e-3),
                                         ("final_discharge_m2_s", "q_final_mm2_s", "final_discharge_m2_s", 1e-6),
                                         ("final_velocity_m_s", "v_final_mm_s", "final_velocity_m_s", 1e-3),
                                         # legacy cum_inf is the soil-water STORE (phase7i compare_hydrology mapping)
                                         ("final_soil_water_m", "cum_inf_final_mm", "final_soil_water_m", 1e-3),
                                         ("cumulative_drainage_m", "cum_drain_final_mm", "cumulative_drainage_m", 1e-3)):
            maps[f"capture_{label}"] = map_stats(CD.interior_south_first(fa[key], nr, nc) * factor, z[skey], active)
        out["native_peak_depth"] = peak_depth_map(capture, z, nr, nc, active)
        if out["native_peak_depth"].get("status") == "compared":
            maps["capture_native_peak_depth_m"] = out["native_peak_depth"]["map"]
    for label, rec in maps.items():
        if rec["flag_investigate"]:
            out["flags"].append(f"map {label}: >1 % total or sign disagreement (investigate)")
    out["maps"] = maps
    out["map_note"] = "stock detac001/neter001 are rounded kg-per-cell outputs; capture maps are full precision"
    return out


def compare(ledger_run: Path, syrup_dirs: dict[str, Path], applied_csv: Path | None, output: Path,
            capture_run: Path | None = None, syrup_root: Path = SYRUP_ROOT) -> dict[str, Any]:
    output = output.resolve()
    if output.exists():
        raise CompareError(f"{output} exists; a NEW report path is required")
    for root in [ledger_run, None if applied_csv is None else applied_csv.parent, capture_run, *syrup_dirs.values()]:
        if root is not None and (output.is_relative_to(Path(root).resolve())):
            raise CompareError(f"report would be written inside input tree {root}")
    kind = replay_case_kind(syrup_dirs)
    if kind == "plot1" and applied_csv is None:
        raise CompareError("plot1 replays are forced by the applied-rainfall CSV; --applied-rainfall is required")
    if kind == "rfid" and capture_run is None:
        raise CompareError("rfid replays are forced by the case's bound capture JSON; the closed capture run is required")
    inputs_before = {str(p): _sha(p) for p in [*([] if applied_csv is None else [applied_csv]),
                                               ledger_run / "Output/syrup_sediment_ledger.dat",
                                               *(Path(d) / n for d in syrup_dirs.values()
                                                 for n in (*PIN_FILES, "legacy_summary.json")
                                                 if (Path(d) / n).is_file())]}
    record = {"ledger_run": verify_fortran_run(ledger_run)}
    fl = load_fortran_ledger(ledger_run / "Output/syrup_sediment_ledger.dat")
    capture = None
    if capture_run is not None:
        record["capture_run"] = verify_fortran_run(capture_run)
        if record["capture_run"]["xml_sha256"] != record["ledger_run"]["xml_sha256"]:
            raise CompareError("capture and ledger runs used different effective XML")
        selections = {"ledger": selected_stock_files(ledger_run), "capture": selected_stock_files(capture_run)}
        if selections["ledger"] != selections["capture"]:
            raise CompareError("ledger and capture have different native numeric-output selections")
        selected = selections["ledger"]["selected"]
        different = [n for n in selected if _sha(ledger_run / "Output" / n) != _sha(capture_run / "Output" / n)]
        record["stock_output_selection"] = selections
        record["stock_numeric_files_identical_ledger_vs_capture"] = not different
        record["stock_numeric_files_differing"] = different
        static = CD.load_capture(capture_run / "Output" / CD.STATIC_NAME, "static")
        capture = {"steps": CD.load_steps(capture_run / "Output" / CD.STEPS_NAME),
                   "final": CD.load_capture(capture_run / "Output" / CD.FINAL_NAME, "final"),
                   "dx_mm": float(static.scalars["dx_mm"])}
    nr, nc = stock_grid(ledger_run / "Output")
    if capture is not None:
        meta = (int(static.scalars["nr"]), int(static.scalars["nc"]), float(static.scalars["dt_s"]),
                int(static.scalars["nit"]))
        if meta != (nr, nc, 1.0, fl.shape[0]):
            raise CompareError(f"capture (nr, nc, dt, nit) {meta} differs from the stock grid ({nr}, {nc}), 1 s and "
                               f"the {fl.shape[0]}-step ledger")
    applied = None if applied_csv is None else validate_forcing(
        applied_csv, fl.shape[0], None if capture is None else capture["steps"])
    if kind == "rfid" and applied is not None:
        applied["role"] = "cross-check against the capture only; NOT the RFID replays' forcing (not read by the driver)"
    report: dict[str, Any] = {
        "schema": "syrup.additional_cases.first_case_comparison.v1",
        "status": "read-only observational comparison; flags trigger investigation; not an acceptance verdict",
        "policy": {"map_stats": "benchmarks/legacy_sediment/compare_legacy_sediment.map_stats",
                   "flag_total_relative": FLAG_TOTAL_REL, "flag_sign_fraction": FLAG_SIGN_FRACTION,
                   "backend_equivalence": "not judged here (compare_cpu_gpu.py, strict bounds)"},
        "fortran": record, "applied_rainfall": applied, "steps": int(fl.shape[0]), "syrup": {}}
    report["grid"] = {"nr": nr, "nc": nc, "interior_shape": [nr - 1, nc - 1],
                      "source": "stock map headers" + (" = capture static nr/nc/nit" if capture is not None else "")}
    xml_sha = record["ledger_run"]["xml_sha256"]
    report["forcing_binding"] = {"case_kind": kind, "checked": (
        "applied-rainfall CSV SHA-256 in every replay's input pins" + ("" if capture is None else
                                                                       "; CSV pointwise bitwise vs the capture")
        if kind == "plot1" else "RFID bound applied-forcing JSON per replay (see each replay's forcing record)")}
    for label, directory in syrup_dirs.items():
        z, rec = load_syrup(directory, fl.shape[0], syrup_root)
        pinned = set(rec["input_pins"]["sha256"].values())
        if xml_sha not in pinned:
            raise CompareError(f"replay {label} input pins do not include the Fortran runs' effective XML {xml_sha}")
        forcing = applied
        if kind == "plot1":
            if applied["sha256"] not in pinned:
                raise CompareError(f"replay {label} was not forced by this applied-rainfall CSV (not in its input pins)")
        else:
            summary = json.loads((directory / "legacy_summary.json").read_text())
            bound = validate_rfid_forcing(summary, rec["input_pins"], capture_run, capture["steps"], fl.shape[0],
                                          xml_sha, syrup_root)
            rec = {**rec, "forcing": bound}
            forcing = {"depth_mm": bound["depth_mm"], "water_key": "bound_forcing_json_rain_mm"}
        report["syrup"][label] = {"record": rec, "comparison": compare_one(fl, z, capture, ledger_run / "Output",
                                                                          forcing, nr, nc)}
    after = {str(p): _sha(Path(p)) for p in inputs_before}
    if after != inputs_before:
        raise CompareError("inputs changed during the comparison")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="ascii") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fortran-ledger-run", type=Path, required=True)
    ap.add_argument("--fortran-capture-run", type=Path)
    ap.add_argument("--syrup", action="append", required=True, help="LABEL=DIR of a legacy CPU/GPU output")
    ap.add_argument("--applied-rainfall", type=Path,
                    help="applied-rainfall CSV: required for plot1 replays; optional capture cross-check for rfid")
    ap.add_argument("--output", type=Path, required=True, help="NEW JSON report path")
    args = ap.parse_args(argv)
    syrup = {}
    for item in args.syrup:
        label, _, path = item.partition("=")
        if not label or not path or label in syrup:
            raise SystemExit(f"--syrup must be unique LABEL=DIR, got {item!r}")
        syrup[label] = Path(path)
    try:
        r = compare(args.fortran_ledger_run, syrup, args.applied_rainfall, args.output, args.fortran_capture_run)
    except CompareError as exc:
        print(f"compare_first_case refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: v["comparison"]["flags"] for k, v in r["syrup"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
