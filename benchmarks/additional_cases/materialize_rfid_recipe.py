"""Write the runnable matched RFID_2014 companion recipe from the unrunnable template, ONLY after a real native capture.

Reads (never writes) the prepared companion (`prepare_rfid.py`) and a completed whole-program run of it with the pinned
hydrology-capture build. Refuses unless ALL hold:
* `prepare_companion.check_prepared` passes and the prepared effective XML equals a fresh `prepare_rfid.plan` of the pinned
  upstream inputs (so the tree still represents the pinned sources);
* the run passes the existing `compare_first_case.verify_fortran_run` (closed status; every recorded input, the XML
  included, FRESHLY re-hashed in the run directory; no unrecorded Input file; every recorded output re-hashed) and
  `capture_data.verify_capture_run` (the three capture files are recorded outputs); the prepared manifest names the
  CURRENT corrected capture build (`prepare_p1.DEFAULT_CAPTURE_BUILD`, infilt.for:71 `r2(i, j)`), that build passes
  `prepare_p1.verify_current_build`, and the run's executable is that pinned binary (no historical capture_7i, no
  fallback); its recorded inputs equal EVERY prepared case input and the effective XML, and it records no other input;
* the capture (static/steps/final) parses, the static configuration is iroute 5, inf_type 1, inf_model 1, rain_type 2,
  ff_type 1, D4, dt 1 s, the grid is the RFID 106 x 60 loop (nr 105, nc 59), nit = the steps written = 1..nit seconds;
* the captured native K is uniform over the active cells (rainfall-scaling interior >= 0).
Then substitutes the placeholders (prepared root, capture path and SHA-256, captured K), validates the result with
`rfid_case.load_rfid_recipe`, and writes it to a NEW path. No model is run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "phase7i"))
import capture_data as CD  # noqa: E402
import compare_first_case as CF  # noqa: E402  (accepted: verify_fortran_run)
import prepare_companion as PC  # noqa: E402
import prepare_p1 as P1  # noqa: E402
import prepare_rfid as PR  # noqa: E402
from prepare_p1 import PrepareError, _require, sha  # noqa: E402

PLACEHOLDERS = ("<PREPARED_COMPANION_ROOT>", "<CAPTURED_NATIVE_KSAT_MM_PER_S>", "<CAPTURE_STEPS_PATH>",
                "<CAPTURE_STEPS_SHA256>")
EXPECTED_STATIC = {"iroute": 5, "inf_type": 1, "inf_model": 1, "rain_type": 2, "ff_type": 1, "ndirn": 4,
                   "nr": 105, "nc": 59}


def verify_capture_run(prepared: Path, run: Path) -> dict:
    manifest = json.loads((prepared / "benchmark_manifest.json").read_text())
    PC.check_prepared(prepared)
    _require(manifest["upstream"]["case"] == PR.CASE, "prepared tree is not an RFID_2014 companion")
    fresh = PR.plan(P1.DEFAULT_UPSTREAM, P1.DEFAULT_MANIFEST, P1.DEFAULT_REFERENCE)
    _require(sha(fresh["xml"]) == manifest["effective_xml_sha256"], "prepared XML is not the pinned companion's")
    # Existing run verifiers, reused unchanged: compare_first_case.verify_fortran_run (closed status, FRESH hash of every
    # recorded input incl. the XML, refusal of unrecorded Input files, fresh output hashes) and
    # capture_data.verify_capture_run (fresh input/output hashes; the three capture files must be recorded outputs).
    try:
        CF.verify_fortran_run(run)
        CD.verify_capture_run(run)
    except (CF.CompareError, CD.CaptureError, OSError, ValueError, KeyError) as exc:
        raise PrepareError(f"native capture run refused: {type(exc).__name__}: {exc}") from None
    ex = json.loads((run / "execution.json").read_text())
    # Corrected pinned capture build ONLY: the prepared manifest must name the current capture default, that name must
    # pass the current-build admission (pinned receipt/executable/95 sources + corrected infilt.for), and the run's
    # executable must be that pinned binary. No historical capture (e.g. capture_7i) is accepted or fallen back to.
    build_name = manifest.get("build", {}).get("name")
    _require(build_name == P1.DEFAULT_CAPTURE_BUILD,
             f"prepared companion was built against {build_name!r}, not the corrected pinned capture build "
             f"{P1.DEFAULT_CAPTURE_BUILD!r}; re-prepare with prepare_rfid.py before materializing")
    pin, info, _source_root = P1.verify_current_build(build_name)
    _require(manifest["build"]["executable_sha256"] == pin["executable_sha256"],
             "prepared manifest executable differs from the corrected capture pin")
    _require(manifest["build"].get("infilt_for_sha256") == P1.CORRECTED_INFILT_SHA256,
             "prepared manifest does not record the corrected infilt.for")
    _require(ex.get("executable_sha256") == pin["executable_sha256"],
             f"native run executable {ex.get('executable_sha256')} is not the corrected pinned capture build "
             f"{pin['executable_sha256']} ({build_name})")
    inputs = ex.get("input_sha256", {})
    _require(inputs.get("mahleran_input.xml") == manifest["effective_xml_sha256"], "run XML is not the companion's")
    missing = sorted(n for n, h in manifest["case_input_sha256"].items() if inputs.get(n) != h)
    _require(not missing, f"run inputs differ from the prepared companion: {missing[:5]}")
    extra = sorted(set(inputs) - set(manifest["case_input_sha256"]) - {"mahleran_input.xml"})
    _require(not extra, f"run records inputs that are not the prepared companion's: {extra[:5]}")
    out = run / "Output"
    static = CD.load_capture(out / CD.STATIC_NAME, "static")
    steps = CD.load_steps(out / CD.STEPS_NAME)
    CD.load_capture(out / CD.FINAL_NAME, "final")
    for key, want in EXPECTED_STATIC.items():
        _require(int(static.scalars[key]) == want, f"capture static {key} = {static.scalars[key]!r}, expected {want}")
    _require(float(static.scalars["dt_s"]) == 1.0, "capture dt is not 1 s")
    nit = int(static.scalars["nit"])
    expected_steps = np.arange(1, nit + 1, dtype=np.float64)
    _require(steps["iter"].size == nit and np.array_equal(steps["iter"], expected_steps)
             and np.array_equal(steps["t_s"], expected_steps), "capture steps are not 1..nit one-second records")
    from maple_syrup.rfid_case import read_legacy_grid
    _h, scaling = read_legacy_grid(run / "Input" / PR.CASE / PR.SCALING_MAP)
    active = scaling >= 0.0
    active[0, :] = active[-1, :] = active[:, 0] = active[:, -1] = False
    ksat = static.arrays["ksat"][active]
    _require(ksat.size == 5697 and (ksat == ksat[0]).all(), "captured native K is not uniform over the 5697 active cells")
    return {"capture_steps": str((out / CD.STEPS_NAME).resolve()), "capture_sha256": sha(out / CD.STEPS_NAME),
            "ksat_mm_per_s": float(ksat[0]), "nit": nit, "execution_sha256": sha(run / "execution.json"),
            "started_utc": ex.get("started_utc"), "prepared": str(prepared.resolve())}


def materialize(template: Path, prepared: Path, run: Path, output: Path) -> dict:
    output = output.resolve()
    _require(not output.exists(), f"{output} exists; a NEW recipe path is required")
    for root in (prepared, run):  # a NEW file under cases/ is the intended authored location; existing files refused
        _require(not output.is_relative_to(Path(root).resolve()), f"recipe would be written inside {root}")
    text = template.read_text(encoding="utf-8")
    _require(all(text.count(p) == 1 for p in PLACEHOLDERS) and "schema: TEMPLATE-NOT-RUNNABLE" in text,
             "template is not the reviewed unrunnable RFID companion template")
    facts = verify_capture_run(prepared, run)
    text = (text.replace("schema: TEMPLATE-NOT-RUNNABLE", "schema: maple_syrup.rfid_recipe.v1")
            .replace("<PREPARED_COMPANION_ROOT>", facts["prepared"])
            .replace("<CAPTURED_NATIVE_KSAT_MM_PER_S>", repr(facts["ksat_mm_per_s"]))
            .replace("<CAPTURE_STEPS_PATH>", facts["capture_steps"])
            .replace("<CAPTURE_STEPS_SHA256>", facts["capture_sha256"])
            .replace("# TEMPLATE -- NOT RUNNABLE.", f"# MATERIALIZED from the template after native run "
                                                   f"{facts['execution_sha256']} (execution.json SHA-256)."))
    _require(all(p not in text for p in PLACEHOLDERS), "a template placeholder was left unfilled")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(text)
    from maple_syrup.rfid_case import load_rfid_recipe
    try:
        load_rfid_recipe(output)
    except Exception:
        output.unlink()
        raise
    return {**facts, "recipe": str(output), "recipe_sha256": sha(output)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--prepared", type=Path, required=True)
    ap.add_argument("--capture-run", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True, help="NEW recipe path")
    args = ap.parse_args(argv)
    try:
        r = materialize(args.template, args.prepared, args.capture_run, args.output)
    except PrepareError as exc:
        print(f"materialize_rfid_recipe refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(r, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
