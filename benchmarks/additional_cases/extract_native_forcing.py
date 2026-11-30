"""Extract the native full-precision applied-rainfall forcing of a completed campaign case (reads only; runs nothing).

Promoted from the reviewed campaign orchestration helper
`agent_handoffs/tasks/additional_mahleran_cases_20261028/extract_native_forcing.py` (that archived original is evidence
and is not modified). Same positional case and the same default layout under the root campaign outputs
(`<root>/<case>/{fortran_ledger,fortran_capture}` -> `<root>/<case>/native_forcing`), with stronger guards. Refuses
unless ALL hold:
* both whole-program runs pass the existing `compare_first_case.verify_fortran_run` (closed status; every recorded input
  incl. the XML freshly re-hashed; no unrecorded Input file; recorded outputs re-hashed) and the capture run also passes
  `capture_data.verify_capture_run` (the three capture files are recorded outputs);
* both runs used the same effective XML, and all XML-selected stock numeric outputs are byte-identical
  (14 for the plot companions, 9 for RFID; the capture instrumentation did not change the model);
* the capture static nr/nc equal the stock grid, dt = 1 s, and nit = the steps written (1..nit at 1 s) = the ledger's
  step count;
* the output directory is NEW and does not overlap either run (in either direction).
Writes `applied_rainfall.csv` (`start_s,end_s,logged_applied_rain_mm_h`, `%.17g`: exactly rval_applied_mm_s x 3600,
re-read and checked pointwise bitwise) and `qualification.json`.

Rainfall depth label: `rval_applied_mm_s` is the native BASE applied rate. Its 1 s sum is the base (unscaled) applied
depth; a rainfall-scaling map (rain_type 2 cases such as RFID) is NOT applied and no spatial average is inferred.
"""
from __future__ import annotations

import argparse
import os
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "phase7i"))
import capture_data as CD  # noqa: E402
import compare_first_case as CF  # noqa: E402

DEFAULT_ROOT = (Path(os.environ.get("SYRUP_FIXTURE_ROOT") or Path(__file__).resolve().parents[2]).resolve()
                / "outputs/additional_mahleran_cases")  # external data root; --root overrides
CASES = ("input_p1", "input_p2", "input_p3", "input_p4", "RFID_2014", "Test2_Abbott_300700", "Test3_Wise_110801")
STOCK = CF.STOCK_FILES
DEPTH_LABEL = ("base (unscaled) native applied depth: sum of rval_applied_mm_s over the 1 s steps; the rainfall-scaling "
               "map is NOT applied and no spatial average is inferred")


class ExtractError(ValueError):
    pass


def _overlap(a: Path, b: Path) -> bool:
    a, b = a.resolve(), b.resolve()
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def extract(ledger_run: Path, capture_run: Path, output: Path, case: str) -> dict[str, Any]:
    output = Path(output)
    if output.exists():
        raise ExtractError(f"{output} exists; a NEW output directory is required")
    for run in (ledger_run, capture_run):
        if _overlap(output, run):
            raise ExtractError(f"output {output} overlaps input run {run}")
    if _overlap(ledger_run, capture_run):
        raise ExtractError("the ledger and capture runs must be distinct, non-nested runs")
    try:
        ledger = CF.verify_fortran_run(ledger_run)
        capture = CF.verify_fortran_run(capture_run)
        CD.verify_capture_run(capture_run)
        if ledger["xml_sha256"] != capture["xml_sha256"]:
            raise ExtractError("ledger and capture runs used different effective XML")
        selections = {"ledger": CF.selected_stock_files(ledger_run), "capture": CF.selected_stock_files(capture_run)}
        if selections["ledger"] != selections["capture"]:
            raise ExtractError("ledger and capture runs selected different native numeric outputs")
        checks = {n: CD.sha256_file(capture_run / "Output" / n) == CD.sha256_file(ledger_run / "Output" / n)
                  for n in selections["ledger"]["selected"]}
        if not all(checks.values()):
            raise ExtractError(f"capture instrumentation changed stock numeric outputs: "
                               f"{sorted(n for n, ok in checks.items() if not ok)}")
        static = CD.load_capture(capture_run / "Output" / CD.STATIC_NAME, "static")
        steps = CD.load_steps(capture_run / "Output" / CD.STEPS_NAME)
        nr, nc = CF.stock_grid(ledger_run / "Output")
        n_ledger = CF.load_fortran_ledger(ledger_run / "Output/syrup_sediment_ledger.dat").shape[0]
    except (CF.CompareError, CD.CaptureError, OSError, KeyError) as exc:
        raise ExtractError(f"{type(exc).__name__}: {exc}") from None
    nit = int(static.scalars["nit"])
    meta = (int(static.scalars["nr"]), int(static.scalars["nc"]), float(static.scalars["dt_s"]), nit)
    if meta != (nr, nc, 1.0, n_ledger):
        raise ExtractError(f"capture static (nr, nc, dt, nit) {meta} differs from the stock grid ({nr}, {nc}), 1 s and "
                           f"the {n_ledger}-step ledger")
    times = steps["t_s"]
    expected = np.arange(1, nit + 1, dtype=np.float64)
    if not (times.size == nit and np.array_equal(times, expected) and np.array_equal(steps["iter"], expected)):
        raise ExtractError(f"capture steps are not the {nit} native one-second step boundaries")
    steps_sha = CD.sha256_file(capture_run / "Output" / CD.STEPS_NAME)

    output.mkdir(parents=True, exist_ok=False)
    target = output / "applied_rainfall.csv"
    np.savetxt(target, np.column_stack((times - 1, times, steps["rval_applied_mm_s"] * 3600.0)), delimiter=",",
               header="start_s,end_s,logged_applied_rain_mm_h", comments="", fmt="%.17g")
    try:
        reread = CF.validate_forcing(target, nit, steps)  # pointwise bitwise == captured rate x 3600
    except CF.CompareError as exc:
        raise ExtractError(f"written CSV does not reproduce the capture: {exc}") from None
    if CD.sha256_file(capture_run / "Output" / CD.STEPS_NAME) != steps_sha:
        raise ExtractError("the capture changed during the extraction")
    report = {"status": "completed full-precision native applied forcing capture", "case": case,
              "ledger_run": ledger, "capture_run": capture, "effective_xml_sha256": capture["xml_sha256"],
              "stock_numeric_outputs_identical": checks, "stock_output_selection": selections,
              "grid": {"nr": nr, "nc": nc, "nit": nit, "dt_s": 1.0}, "steps": int(times.size),
              "native_base_unscaled_applied_depth_mm": float(steps["rval_applied_mm_s"].sum()),
              "depth_label": DEPTH_LABEL, "csv_binding": reread["capture_binding"],
              "capture_sha256": steps_sha, "csv_sha256": CD.sha256_file(target),
              "execution_sha256": capture["execution_sha256"],
              "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "note": "17 significant digits retain captured rates. Generic CSV loader prose about rounded logs does not "
                      "describe this source."}
    with (output / "qualification.json").open("x", encoding="ascii") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", choices=CASES)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="campaign outputs root (default: %(default)s)")
    ap.add_argument("--ledger-run", type=Path, help="default <root>/<case>/fortran_ledger")
    ap.add_argument("--capture-run", type=Path, help="default <root>/<case>/fortran_capture")
    ap.add_argument("--output", type=Path, help="NEW directory (default <root>/<case>/native_forcing)")
    args = ap.parse_args(argv)
    base = args.root / args.case
    try:
        r = extract(args.ledger_run or base / "fortran_ledger", args.capture_run or base / "fortran_capture",
                    args.output or base / "native_forcing", args.case)
    except ExtractError as exc:
        print(f"extract_native_forcing refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(r, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
