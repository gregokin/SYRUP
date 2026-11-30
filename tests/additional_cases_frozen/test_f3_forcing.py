"""Task F3 (benchmark tools only): explicit RFID bound-forcing support in compare_first_case and the promoted
extract_native_forcing. Root artifacts are only READ; every tamper works on a copy under tmp_path.

The RFID forcing checks below use a UNIT FIXTURE: a temporary sidecar whose applied-forcing JSON is derived (with the
real `rfid_case.derive_applied_forcing`) from the genuine closed plot-3 capture (14 constant pieces). It exercises the
binding logic only. It is NOT an RFID case, NOT an RFID replay and NOT any RFID acceptance."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import compare_first_case as C
import extract_native_forcing as X
import os
FIXTURE_ROOT = Path(os.environ.get("SYRUP_FIXTURE_ROOT", str(Path(__file__).resolve().parents[2])))  # external data/artifact root; see docs/additional_mahleran_cases/portable_fixtures.md

ROOT = (FIXTURE_ROOT / "outputs/additional_mahleran_cases")
P1, P3 = ROOT / "input_p1", ROOT / "input_p3"
ARCHIVE = (FIXTURE_ROOT / "agent_handoffs/tasks/additional_mahleran_cases_20261028/extract_native_forcing.py")


def _have(case):
    return all((ROOT / case / d).is_dir() for d in ("fortran_ledger", "fortran_capture", "native_forcing"))


needs_p1 = pytest.mark.skipif(not _have("input_p1"), reason="completed root input_p1 artifacts not present")
needs_p3 = pytest.mark.skipif(not _have("input_p3"), reason="completed root input_p3 artifacts not present")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------- extract_native_forcing
@pytest.mark.parametrize("case", ["input_p1", "input_p2", "input_p3", "input_p4"])
def test_extract_reproduces_the_completed_plot_forcing_bytes(tmp_path, case):
    if not _have(case):
        pytest.skip(f"completed root {case} artifacts not present")
    base = ROOT / case
    archive_before = _sha(ARCHIVE) if ARCHIVE.is_file() else None
    r = X.extract(base / "fortran_ledger", base / "fortran_capture", tmp_path / "nf", case)
    root_csv = base / "native_forcing/applied_rainfall.csv"
    assert (tmp_path / "nf/applied_rainfall.csv").read_bytes() == root_csv.read_bytes()
    assert r["csv_sha256"] == _sha(root_csv)
    recorded = json.loads((base / "native_forcing/qualification.json").read_text())
    if "csv_sha256" in recorded:  # the plot-1 record predates the archived helper's schema
        assert recorded["csv_sha256"] == r["csv_sha256"] and recorded["capture_sha256"] == r["capture_sha256"]
    assert r["steps"] == r["grid"]["nit"] == 5400 and r["grid"]["dt_s"] == 1.0
    assert all(r["stock_numeric_outputs_identical"].values()) and len(r["stock_numeric_outputs_identical"]) == 14
    assert r["csv_binding"].startswith("pointwise bitwise")
    assert "native_applied_depth_mm" not in r and "unscaled" in r["depth_label"] and "NOT applied" in r["depth_label"]
    assert r["effective_xml_sha256"] == r["ledger_run"]["xml_sha256"]
    if archive_before is not None:
        assert _sha(ARCHIVE) == archive_before  # the archived original is evidence and stays unchanged


def _copy_runs(tmp_path):
    ledger, capture = tmp_path / "ledger", tmp_path / "capture"
    shutil.copytree(P1 / "fortran_ledger", ledger)
    shutil.copytree(P1 / "fortran_capture", capture)
    return ledger, capture


def _rerecord(run: Path, name: str, section: str):
    ex = json.loads((run / "execution.json").read_text())
    digest = _sha(run / name)
    if section == "input_sha256":
        ex[section][name] = digest
    else:
        ex[section][name]["sha256"] = digest
    (run / "execution.json").write_text(json.dumps(ex))


@needs_p1
@pytest.mark.parametrize("tamper,msg", [
    ("capture_input", "recorded input .* no longer matches"),
    ("ledger_unrecorded_input", "unrecorded input files"),
    ("capture_missing_xml", "mahleran_input.xml is missing"),
    ("capture_stock_output", "no longer matches its execution manifest"),
    ("rerecorded_stock_output", "changed stock numeric outputs: \\['hydro001.dat'\\]"),
    ("rerecorded_xml", "different effective XML"),
    ("capture_file_unrecorded", "is not among the recorded outputs"),
])
def test_extract_refuses_tampered_missing_or_unrecorded_runs(tmp_path, tamper, msg):
    ledger, capture = _copy_runs(tmp_path)
    if tamper == "capture_input":
        p = next(p for p in sorted((capture / "Input").rglob("*.asc")))
        p.write_bytes(p.read_bytes() + b"\n")
    elif tamper == "ledger_unrecorded_input":
        next((ledger / "Input").iterdir()).joinpath("extra.asc").write_text("x")
    elif tamper == "capture_missing_xml":
        (capture / "mahleran_input.xml").unlink()
    elif tamper == "capture_stock_output":
        (capture / "Output/hydro001.dat").write_bytes((capture / "Output/hydro001.dat").read_bytes() + b"\n")
    elif tamper == "rerecorded_stock_output":  # consistently re-recorded, so only the 14-file agreement catches it
        (capture / "Output/hydro001.dat").write_bytes((capture / "Output/hydro001.dat").read_bytes() + b"\n")
        _rerecord(capture, "Output/hydro001.dat", "outputs")
    elif tamper == "rerecorded_xml":
        (capture / "mahleran_input.xml").write_bytes((capture / "mahleran_input.xml").read_bytes() + b" ")
        _rerecord(capture, "mahleran_input.xml", "input_sha256")
    else:
        ex = json.loads((capture / "execution.json").read_text())
        del ex["outputs"]["Output/syrup_hydro_steps.txt"]
        (capture / "execution.json").write_text(json.dumps(ex))
    with pytest.raises(X.ExtractError, match=msg):
        X.extract(ledger, capture, tmp_path / "nf", "input_p1")
    assert not (tmp_path / "nf").exists()


@needs_p1
def test_extract_output_and_run_overlap_refusals(tmp_path):
    existing = tmp_path / "exists"
    existing.mkdir()
    with pytest.raises(X.ExtractError, match="exists"):
        X.extract(P1 / "fortran_ledger", P1 / "fortran_capture", existing, "input_p1")
    with pytest.raises(X.ExtractError, match="overlaps input run"):
        X.extract(P1 / "fortran_ledger", P1 / "fortran_capture", P1 / "fortran_capture/never_created", "input_p1")
    assert not (P1 / "fortran_capture/never_created").exists()
    ledger, capture = _copy_runs(tmp_path / "runs")
    with pytest.raises(X.ExtractError, match="exists"):  # an output that CONTAINS the runs already exists
        X.extract(ledger, capture, tmp_path / "runs", "input_p1")
    with pytest.raises(X.ExtractError, match="distinct"):
        X.extract(capture, capture, tmp_path / "nf", "input_p1")


def test_extract_cli_defaults_and_case_choices(tmp_path, capsys):
    with pytest.raises(SystemExit):
        X.main(["Unknown_case"])
    assert X.main(["input_p1", "--root", str(tmp_path)]) == 1  # missing default runs under a different root: refused
    assert "refused" in capsys.readouterr().err
    assert not (tmp_path / "input_p1/native_forcing").exists()


# ----------------------------------------------------------------------------------- compare_first_case kinds
def _summary_dir(tmp_path, name, **summary):
    d = tmp_path / name
    d.mkdir()
    (d / "legacy_summary.json").write_text(json.dumps(summary))
    return d


def test_replay_case_kind_refuses_unknown_missing_and_mixed(tmp_path):
    a = _summary_dir(tmp_path, "a", case_kind="plot1")
    b = _summary_dir(tmp_path, "b", case_kind="rfid")
    assert C.replay_case_kind({"a": a}) == "plot1" and C.replay_case_kind({"b": b}) == "rfid"
    for dirs in ({"c": _summary_dir(tmp_path, "c", case_kind="chastre")}, {"d": _summary_dir(tmp_path, "d")},
                 {"a": a, "b": b}):
        with pytest.raises(C.CompareError, match="case_kind must be one of"):
            C.replay_case_kind(dirs)


@needs_p1
def test_plot1_still_requires_the_csv_and_rfid_requires_the_capture(tmp_path):
    with pytest.raises(C.CompareError, match="--applied-rainfall is required"):
        C.compare(P1 / "fortran_ledger", {"cpu": P1 / "cpu_native_forcing"}, None, tmp_path / "r.json",
                  P1 / "fortran_capture")
    rfid = _summary_dir(tmp_path, "rfid", case_kind="rfid")
    with pytest.raises(C.CompareError, match="closed capture run is required"):
        C.compare(P1 / "fortran_ledger", {"r": rfid}, None, tmp_path / "r.json")
    assert not (tmp_path / "r.json").exists()


@needs_p1
def test_plot1_report_numbers_unchanged_and_generic_peak_note(tmp_path):
    r = C.compare(P1 / "fortran_ledger", {"cpu": P1 / "cpu_native_forcing", "probe": P1 / "cpu_peak_probe"},
                  P1 / "native_forcing/applied_rainfall.csv", tmp_path / "p1.json", P1 / "fortran_capture")
    old = json.loads((P1 / "first_case_comparison.json").read_text())
    for label in ("cpu",):
        new_c, old_c = r["syrup"][label]["comparison"], old["syrup"][label]["comparison"]
        for key in ("pickup_kg", "deposition_active_kg", "effective_clip_source_kg", "cn_export_kg", "endpoint_export_kg"):
            assert new_c["totals_by_class"][key] == old_c["totals_by_class"][key]
        assert new_c["water"] == old_c["water"] and new_c["maps"] == old_c["maps"]
    assert r["applied_rainfall"] == old["applied_rainfall"]
    assert r["forcing_binding"]["case_kind"] == "plot1" and "CSV" in r["forcing_binding"]["checked"]
    peak = r["syrup"]["probe"]["comparison"]["native_peak_depth"]
    assert peak["status"] == "compared" and peak["time_s"] == 1335 == peak["native_peak_iter_double"]
    assert "1328" not in peak["note"] and peak["note"].startswith("full-precision captured native peak")


# ----------------------------------------------------------------------------------- RFID bound forcing (unit fixture)
def _rfid_fixture(tmp_path, xml_sha="x" * 64):
    from maple_syrup.rfid_case import BINDING_SCHEMA, derive_applied_forcing

    steps_file = P3 / "fortran_capture/Output" / C.CD.STEPS_NAME
    case = tmp_path / "case"
    (case / "syrup/forcing").mkdir(parents=True)
    record = derive_applied_forcing(steps_file.read_text(encoding="ascii"), capture_sha256=_sha(steps_file))
    forcing = case / C.RFID_FORCING
    forcing.write_text(json.dumps(record))
    binding = case / C.RFID_BINDING
    binding.write_text(json.dumps({"schema": BINDING_SCHEMA, "status": "ok", "applied_forcing_sha256": _sha(forcing),
                                   "mahleran_xml_sha256": xml_sha}))
    return case, record


def _pins(case):
    return {"sha256": {str(p): _sha(p) for p in sorted((case / "syrup").rglob("*")) if p.is_file()}}


def _check(case, pins, *, capture=P3, kind="rfid", xml_sha="x" * 64):
    steps = C.CD.load_steps(capture / "fortran_capture/Output" / C.CD.STEPS_NAME)
    return C.validate_rfid_forcing({"case_kind": kind, "config": {"case": str(case), "applied_rainfall": None}}, pins,
                                   capture / "fortran_capture", steps, 5400, xml_sha)


@needs_p3
def test_rfid_bound_forcing_unit_fixture_is_checked_pointwise(qualified, tmp_path):
    case, record = _rfid_fixture(tmp_path)
    assert len(record["edges_s"]) - 1 == 14
    rec = _check(case, _pins(case))
    assert rec["binding_checked"].startswith("RFID bound applied-forcing JSON") and "no CSV" in rec["binding_checked"]
    assert rec["pieces"] == 14 and rec["steps"] == 5400
    csv = np.loadtxt(P3 / "native_forcing/applied_rainfall.csv", delimiter=",", skiprows=1)
    assert rec["depth_mm"] == pytest.approx(csv[:, 2].sum() / 3600.0, rel=1e-12)


def _rewrite(case, record):
    (case / C.RFID_FORCING).write_text(json.dumps(record))
    b = json.loads((case / C.RFID_BINDING).read_text())
    b["applied_forcing_sha256"] = _sha(case / C.RFID_FORCING)
    (case / C.RFID_BINDING).write_text(json.dumps(b))


@needs_p1
@needs_p3
@pytest.mark.parametrize("tamper,msg", [
    ("kind", "is not rfid"),
    ("forcing_unpinned", "input pins do not include .*applied_forcing.json"),
    ("binding_unpinned", "input pins do not include .*rfid_binding.json"),
    ("extra_sidecar_file", "did not pin"),
    ("binding_other_forcing", "not a completed import binding this applied-forcing JSON"),
    ("binding_failed", "not a completed import"),
    ("xml", "not the Fortran runs' effective XML"),
    ("schema", "not a maple_syrup.rfid_applied_forcing.v1"),
    ("other_capture", "not the provided closed capture"),
    ("rate", "does not re-derive exactly"),
    ("edges", "does not re-derive exactly"),
])
def test_rfid_bound_forcing_refusals(qualified, tmp_path, tamper, msg):
    case, record = _rfid_fixture(tmp_path)
    kw = {}
    if tamper == "kind":
        kw["kind"] = "plot1"
    elif tamper == "extra_sidecar_file":
        pins = _pins(case)
        (case / "syrup/FAILED.json").write_text("{}")
    elif tamper == "binding_other_forcing":
        b = json.loads((case / C.RFID_BINDING).read_text())
        b["applied_forcing_sha256"] = "0" * 64
        (case / C.RFID_BINDING).write_text(json.dumps(b))
    elif tamper == "binding_failed":
        b = json.loads((case / C.RFID_BINDING).read_text())
        b["status"] = "failed"
        (case / C.RFID_BINDING).write_text(json.dumps(b))
    elif tamper == "xml":
        kw["xml_sha"] = "y" * 64
    elif tamper == "schema":
        _rewrite(case, {**record, "kind": "legacy_file"})
    elif tamper == "other_capture":
        kw["capture"] = P1
    elif tamper == "rate":
        rates = list(record["rate_mm_s"])
        rates[1], rates[2] = rates[2], rates[1]  # same multiset, shifted in time
        _rewrite(case, {**record, "rate_mm_s": rates})
    elif tamper == "edges":
        edges = list(record["edges_s"])
        edges[1] += 1.0
        _rewrite(case, {**record, "edges_s": edges})
    if tamper != "extra_sidecar_file":
        pins = _pins(case)
    if tamper == "forcing_unpinned":
        del pins["sha256"][str(case / C.RFID_FORCING)]
    elif tamper == "binding_unpinned":
        del pins["sha256"][str(case / C.RFID_BINDING)]
    with pytest.raises(C.CompareError, match=msg):
        _check(case, pins, **kw)
