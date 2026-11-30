"""Audit saved whole-program runs of a prepared input_p3/input_p4 companion; executes neither model.

Narrow counterpart of benchmarks/phase7/audit_mahleran.py (unchanged), which hard-codes the input_p1 rainfall
path. Same checks and outputs (applied_rainfall.csv, outlet_series_si.csv, routing aspect, summary.json), plus:
the run's copied XML and case inputs must equal the prepared companion's manifest, and the companion itself is
re-verified (prepare_companion.check_prepared).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_companion import check_prepared  # noqa: E402
from prepare_p1 import sha  # noqa: E402

from maple_syrup.case_import import verify_plot1_case  # noqa: E402
from maple_syrup.rainfall import parse_legacy_rainfall_file  # noqa: E402
from maple_syrup.routing import plot1_routing_graph  # noqa: E402

FILES = ["SedChange.dat", "aspct001.asc", "depth001.asc", "detac001.asc", "dschg001.asc", "hydro001.dat",
         "ksat_001.asc", "neter001.asc", "pave.asc", "seddisch001.dat", "sedtr001.asc", "sedtr001.dat",
         "theta001.asc", "veloc001.asc"]
STEPS = 5400


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepared", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--repeat", type=Path, required=True)
    ap.add_argument("--case", type=Path, required=True, help="SYRUP case imported from --prepared")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--allow-pit-storage", action="store_true",
                    help="existing opt-in terminal storage for D4 pits in the SYRUP routing graph (default: strict)")
    ap.add_argument("--allow-flat-storage", action="store_true",
                    help="also flat D4 sinks (e.g. input_p2); needs --allow-pit-storage")
    args = ap.parse_args(argv)
    if args.allow_flat_storage and not args.allow_pit_storage:  # before any read or output
        raise SystemExit("--allow-flat-storage extends --allow-pit-storage and needs it")
    opt_in = ({"allow_pit_storage": True, "allow_flat_storage": args.allow_flat_storage}
              if args.allow_pit_storage else {})  # strict default: the historical call, unchanged
    prepared = check_prepared(args.prepared.resolve())
    manifest = json.loads((args.prepared / "benchmark_manifest.json").read_text())
    rain = next(r["file"] for r in manifest["inputs"] if r["xml_key"] == "rainfall_data")
    records = [json.loads((p / "execution.json").read_text()) for p in (args.run, args.repeat)]
    for root, record in zip((args.run, args.repeat), records):
        if not (record["returncode"] == 0 and record["completion_marker"]
                and all(record[k] for k in ("input_unchanged", "reference_unchanged", "prepared_unchanged"))):
            raise SystemExit(f"{root}: run not completed with unchanged inputs")
        if record["input_sha256"].get("mahleran_input.xml") != manifest["effective_xml_sha256"]:
            raise SystemExit(f"{root}: run XML is not the prepared companion's")
        if any(record["input_sha256"].get(n) != h for n, h in manifest["case_input_sha256"].items()):
            raise SystemExit(f"{root}: run case inputs differ from the prepared companion")
        for name, data in record["outputs"].items():
            if sha(root / name) != data["sha256"]:
                raise SystemExit(f"{root}: output {name} changed after the run")
    for name in FILES:
        if sha(args.run / "Output" / name) != sha(args.repeat / "Output" / name):
            raise SystemExit(f"run and repeat differ in {name}")
    hydro, sediment, classes = [np.loadtxt(args.run / "Output" / n) for n in ("hydro001.dat", "sedtr001.dat", "seddisch001.dat")]
    for values, columns in ((hydro, 12), (sediment, 16), (classes, 7)):
        if not (values.shape == (STEPS, columns) and np.isfinite(values).all()
                and np.array_equal(values[:, 0], np.arange(1, STEPS + 1))):
            raise SystemExit("stock output series are not the expected 5400 x 1 s records")
    log = (args.run / "stdout.log").read_text(errors="replace")
    applied = np.array(re.findall(r"Starting iteration\s+(\d+) rain intensity:\s+([\d.]+) time step:\s+([\d.]+)", log),
                       dtype=float)
    if not (applied.shape == (STEPS, 3) and np.array_equal(applied[:, 0], hydro[:, 0]) and np.all(applied[:, 2] == 1)):
        raise SystemExit("logged applied rainfall is not 5400 one-second records")
    case = verify_plot1_case(args.case)
    if case.report["mahleran"]["xml_sha256"] != manifest["effective_xml_sha256"]:
        raise SystemExit("SYRUP case was not imported from this companion's XML")
    graph = plot1_routing_graph(case.fields, case.report, **opt_in)
    aspect = np.loadtxt(args.run / "Output/aspct001.asc", skiprows=6)[1:-1, 1:-1][::-1]
    if not np.array_equal(aspect, graph.aspect):  # mandatory under every policy
        raise SystemExit("Fortran routing aspect differs from the imported SYRUP routing graph")
    routing_policy = None
    if opt_in:
        terminal = np.asarray(graph.pit_storage, dtype=bool)
        routing_policy = {
            "allow_pit_storage": True, "allow_flat_storage": args.allow_flat_storage, "graph_policy": graph.policy,
            "n_terminal_storage_cells": int(terminal.sum()),
            "n_flat_sink_cells": None if graph.flat_storage is None else int(np.asarray(graph.flat_storage).sum()),
            "terminal_cells_maple_rc": np.argwhere(terminal).tolist(),
            "fortran_aspect_at_terminal_cells": [int(v) for v in aspect[terminal]],
            "rule": "existing build_routing_graph terminal storage; no filling, carving or overflow"}
    case_folder = manifest["upstream"]["case"]
    raw_depth_mm = parse_legacy_rainfall_file(args.run / "Input" / case_folder / rain).depth_m(0, STEPS) * 1000
    args.output.mkdir(parents=True, exist_ok=False)
    np.savetxt(args.output / "applied_rainfall.csv", np.column_stack((applied[:, 0] - 1, applied[:, 0], applied[:, 1])),
               delimiter=",", header="start_s,end_s,logged_applied_rain_mm_h", comments="")
    np.savetxt(args.output / "outlet_series_si.csv",
               np.column_stack((hydro[:, 0], hydro[:, 2] * 1e-9, sediment[:, 1], classes[:, 1:])), delimiter=",",
               header="time_s,water_m3_s,sediment_kg_s," + ",".join(f"class_{i}_kg_s" for i in range(1, 7)), comments="")
    np.save(args.output / "routing_aspect_maple_order.npy", aspect.astype(np.int8))
    report = {
        "status": "completed_repeatable_reference; independent_review_pending",
        "case": case_folder, "qualification_scope": manifest["qualification_scope"], "prepared": prepared,
        "run": str(args.run.resolve()), "repeat": str(args.repeat.resolve()),
        "executable_sha256": records[0]["executable_sha256"], "duration_s": STEPS, "steps": STEPS, "dt_s": 1,
        "wall_s": [r["wall_s"] for r in records], "peak_child_rss_kib": [r["peak_child_rss_kib"] for r in records],
        "identical_numeric_files": FILES, "routing_matches_imported_syrup_cells": int(aspect.size),
        **({"routing_policy": routing_policy} if routing_policy is not None else {}),
        "input_schedule_depth_mm": raw_depth_mm,
        "logged_applied_depth_mm": float(np.sum(applied[:, 1] * applied[:, 2]) / 3600),
        "water_export_m3_from_rounded_output": float(hydro[:, 2].sum() * 1e-9),
        "peak_outlet_m3_s": float(hydro[:, 2].max() * 1e-9),
        "peak_outlet_time_s": float(hydro[np.argmax(hydro[:, 2]), 0]),
        "sediment_export_kg_from_rounded_output": float(sediment[:, 1].sum()),
        "class_export_kg_from_rounded_output": classes[:, 1:].sum(axis=0).tolist(),
        "limitations": ["Stock outputs are rounded, not a full-precision conservation ledger.",
                        "Logged rainfall is printed to two decimals mm/h; the normalized forcing file is bound too.",
                        "Plot DAT calibration is not represented (standardized Plot1 parameters)."],
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
