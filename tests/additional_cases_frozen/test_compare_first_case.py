"""Read-only first-case Fortran vs SYRUP legacy comparison: native ES24 parsing, strict ledger layout, strict nested
output pins (GPU) vs explicitly unbound CPU outputs, separate input-pin rechecks, recorded Fortran input rehashing,
pointwise forcing binding, path refusals and the completed root artifacts. Root files are only READ; every tamper
regression works on a copy under tmp_path."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import compare_first_case as C
import os
FIXTURE_ROOT = Path(os.environ.get("SYRUP_FIXTURE_ROOT", str(Path(__file__).resolve().parents[2])))  # external data/artifact root; see docs/additional_mahleran_cases/portable_fixtures.md

P1 = (FIXTURE_ROOT / "outputs/additional_mahleran_cases/input_p1")
CSV = P1 / "native_forcing/applied_rainfall.csv"
HAVE = all((P1 / d).is_dir() for d in ("fortran_ledger", "fortran_capture", "cpu_native_forcing",
                                        "gpu_native_forcing", "native_forcing", "cpu_peak_probe"))
needs_root = pytest.mark.skipif(not HAVE, reason="completed root input_p1 artifacts not present")


def _row(step, cls, values):
    return f"{step:8d} {float(step):24.16E} {cls:2d} " + " ".join(values) + "\n"


def test_es24_three_digit_exponent_and_strict_layout(tmp_path):
    assert C.es24("1.0000000000000000-310") == 1.0e-310 and C.es24("2.5000000000000000E+00") == 2.5
    vals = ["0.0000000000000000E+00"] * 11
    good = "".join(_row(s, c, vals) for s in (1, 2) for c in range(1, 7))
    (tmp_path / "ok.dat").write_text("# header\n" + good)
    assert C.load_fortran_ledger(tmp_path / "ok.dat").shape == (2, 6, 14)
    (tmp_path / "bad.dat").write_text("".join(_row(s, c, vals) for s in (1, 2) for c in (1, 2, 3, 4, 6, 5)))
    with pytest.raises(C.CompareError, match="strict layout"):
        C.load_fortran_ledger(tmp_path / "bad.dat")
    (tmp_path / "short.dat").write_text(good.splitlines(True)[0])
    with pytest.raises(C.CompareError, match="shape"):
        C.load_fortran_ledger(tmp_path / "short.dat")


def _write_csv(path: Path, rows) -> Path:
    path.write_text(C.APPLIED_HEADER + "\n" + "".join(f"{a!r},{b!r},{c!r}\n" for a, b, c in rows))
    return path


def test_forcing_layout_without_capture_is_labelled_unbound(tmp_path):
    rec = C.validate_forcing(_write_csv(tmp_path / "a.csv", [(0.0, 1.0, 2.0), (1.0, 2.0, 0.0)]), 2, None)
    assert rec["capture_binding"].startswith("UNBOUND") and rec["depth_mm"] == pytest.approx(2.0 / 3600.0)
    for rows, msg in (([(0.0, 1.0, 2.0), (2.0, 3.0, 0.0)], "contiguous"), ([(0.0, 1.0, -1.0), (1.0, 2.0, 0.0)],
                      "negative"), ([(0.0, 1.0, 2.0)], "rows"), ([(0.0, 1.0, float("nan")), (1.0, 2.0, 0.0)], "finite")):
        with pytest.raises(C.CompareError, match=msg):
            C.validate_forcing(_write_csv(tmp_path / "b.csv", rows), 2, None)


@needs_root
def test_forcing_is_bound_pointwise_to_the_capture(tmp_path):
    steps = C.CD.load_steps(P1 / "fortran_capture/Output" / C.CD.STEPS_NAME)
    rec = C.validate_forcing(CSV, 5400, steps)
    assert rec["capture_binding"].startswith("pointwise bitwise")
    assert rec["depth_mm"] == pytest.approx(9.656233216635883, rel=1e-15)
    rows = np.loadtxt(CSV, delimiter=",", skiprows=1)
    i, j = int(np.flatnonzero(rows[:, 2] != rows[0, 2])[0]), 0  # swap two different rates: total unchanged
    rows[[i, j], 2] = rows[[j, i], 2]
    swapped = _write_csv(tmp_path / "swapped.csv", rows.tolist())
    with pytest.raises(C.CompareError, match="differs from the captured native rate at 2 steps"):
        C.validate_forcing(swapped, 5400, steps)


@needs_root
def test_gpu_nested_output_pins_verified_and_cpu_outputs_unbound():
    _, gpu = C.load_syrup(P1 / "gpu_native_forcing", 5400)
    assert gpu["binding"] == "output_pins verified" and gpu["output_binding"]["members_checked"]
    assert gpu["output_binding"]["files"] == ["legacy_ledger.npz", "legacy_snapshots.npz"]
    assert gpu["backend"] == "cuda" and gpu["input_pins"]["n"] >= 6
    _, cpu = C.load_syrup(P1 / "cpu_native_forcing", 5400)
    assert cpu["binding"].startswith("unbound outputs") and not cpu["output_binding"]["outputs_bound_to_receipt"]
    assert set(cpu["output_binding"]["fresh_sha256"]) >= {"legacy_ledger.npz", "legacy_summary.json"}
    assert cpu["backend"].startswith("numpy") and cpu["input_pins"]["status"].startswith("all recorded input pins")


@needs_root
@pytest.mark.parametrize("tamper", ["append_byte", "flip_byte", "unpin_snapshots", "edit_members"])
def test_tampered_gpu_artifact_copy_is_refused(tmp_path, tamper):
    copy = tmp_path / "gpu"
    shutil.copytree(P1 / "gpu_native_forcing", copy)
    ledger = copy / "legacy_ledger.npz"
    summary_path = copy / "legacy_summary.json"
    summary = json.loads(summary_path.read_text())
    if tamper == "append_byte":
        ledger.write_bytes(ledger.read_bytes() + b"\0")
        msg = "bytes"
    elif tamper == "flip_byte":
        data = bytearray(ledger.read_bytes())
        data[len(data) // 2] ^= 0xFF
        ledger.write_bytes(bytes(data))
        msg = "SHA-256"
    elif tamper == "unpin_snapshots":
        del summary["output_pins"]["files"]["legacy_snapshots.npz"]
        summary_path.write_text(json.dumps(summary))
        msg = "not listed in output_pins"
    else:
        summary["output_pins"]["files"]["legacy_ledger.npz"]["members"].pop()
        summary_path.write_text(json.dumps(summary))
        msg = "members differ"
    with pytest.raises(C.CompareError, match=msg):
        C.load_syrup(copy, 5400)


@needs_root
def test_changed_replay_input_pin_is_refused(tmp_path):
    copy = tmp_path / "cpu"
    shutil.copytree(P1 / "cpu_native_forcing", copy)
    summary = json.loads((copy / "legacy_summary.json").read_text())
    first = next(iter(summary["artifact_pins"]["sha256"]))
    summary["artifact_pins"]["sha256"][first] = "0" * 64
    (copy / "legacy_summary.json").write_text(json.dumps(summary))
    with pytest.raises(C.CompareError, match="input pin .* missing or changed"):
        C.load_syrup(copy, 5400)
    with pytest.raises(C.CompareError, match="input pin"):  # relative pins resolved against a wrong root
        C.load_syrup(P1 / "cpu_native_forcing", 5400, syrup_root=tmp_path)


@needs_root
@pytest.mark.parametrize("tamper", ["changed_input", "unrecorded_input", "changed_xml"])
def test_fortran_run_recorded_inputs_are_rehashed(tmp_path, tamper):
    copy = tmp_path / "fortran"
    shutil.copytree(P1 / "fortran_ledger", copy)
    assert C.verify_fortran_run(copy)["n_inputs_rehashed"] == 16
    if tamper == "changed_input":
        target = copy / "Input/input_p1/rm_new.asc"
        target.write_bytes(target.read_bytes() + b"\n")
    elif tamper == "unrecorded_input":
        (copy / "Input/input_p1/extra.asc").write_text("x")
    else:
        (copy / "mahleran_input.xml").write_bytes((copy / "mahleran_input.xml").read_bytes() + b" ")
    with pytest.raises(C.CompareError, match="input"):
        C.verify_fortran_run(copy)


@needs_root
def test_completed_first_case_observations(tmp_path):
    report_path = tmp_path / "report.json"
    r = C.compare(P1 / "fortran_ledger", {"cpu": P1 / "cpu_native_forcing", "gpu": P1 / "gpu_native_forcing",
                                          "cpu_peak_probe": P1 / "cpu_peak_probe"},
                  CSV, report_path, P1 / "fortran_capture")
    assert report_path.is_file() and r["steps"] == 5400 and r["grid"]["interior_shape"] == [60, 20]
    assert r["fortran"]["stock_numeric_files_identical_ledger_vs_capture"]
    assert r["applied_rainfall"]["capture_binding"].startswith("pointwise bitwise")
    cpu = r["syrup"]["cpu"]["comparison"]
    assert cpu["totals_by_class"]["pickup_kg"]["fortran_total"] == pytest.approx(422.0982414135751, rel=1e-13)
    assert cpu["totals_by_class"]["pickup_kg"]["syrup_total"] == pytest.approx(422.081651379558, rel=1e-12)
    assert cpu["totals_by_class"]["cn_export_kg"]["fortran_total"] == pytest.approx(0.009011305081110633, rel=1e-12)
    assert cpu["water"]["syrup_cn_face_export_m3"] == pytest.approx(0.1644499316881573, rel=1e-12)
    assert cpu["water"]["fortran_stock_hydro001_rounded_endpoint_m3"] == pytest.approx(0.16508977, rel=1e-7)
    peak = r["syrup"]["cpu_peak_probe"]["comparison"]["native_peak_depth"]
    assert peak["status"] == "compared" and peak["time_s"] == 1335 == peak["native_peak_iter_double"]
    assert "1328" not in peak["note"] and "rounded stock hydrograph maximum may occur" in peak["note"]
    assert r["syrup"]["cpu"]["comparison"]["native_peak_depth"]["status"].startswith("not compared")
    assert r["syrup"]["gpu"]["record"]["binding"] == "output_pins verified"
    with pytest.raises(C.CompareError, match="exists"):
        C.compare(P1 / "fortran_ledger", {"cpu": P1 / "cpu_native_forcing"}, CSV, report_path)
    with pytest.raises(C.CompareError, match="inside input tree"):
        C.compare(P1 / "fortran_ledger", {"cpu": P1 / "cpu_native_forcing"}, CSV,
                  P1 / "cpu_native_forcing/never_created.json")
    assert not (P1 / "cpu_native_forcing/never_created.json").exists()


@needs_root
def test_replay_step_count_must_match():
    with pytest.raises(C.CompareError, match="one-second steps"):
        C.load_syrup(P1 / "cpu_native_forcing", 5399)
    z, rec = C.load_syrup(P1 / "cpu_native_forcing", 5400)
    assert z["ledger"].shape == (5400, 13, 6) and rec["depth_time_level"] == "previous"
    assert np.array_equal(z["t_s"], np.arange(1, 5401, dtype=np.float64))


# ----------------------------------------------------------------------------- task D5: outside-active mapping
P2 = (FIXTURE_ROOT / "outputs/additional_mahleran_cases/input_p2")
HAVE_P2 = all((P2 / d).is_dir() for d in ("fortran_ledger", "fortran_capture", "cpu_native_forcing", "native_forcing"))


def test_outside_active_maps_ring_and_inactive_only():
    assert C.PER_STEP_MAP["deposition_outside_active_kg"] == ("deposition_ring_kg", "deposition_inactive_kg")
    assert C.PER_STEP_MAP["deposition_active_kg"] == ("deposition_active_kg",)
    assert all("deposition_pit_kg" not in cols and "mobile_terminal_kg" not in cols for cols in C.PER_STEP_MAP.values())


def test_pit_bearing_accounting_matches_independent_cell_tally():
    """Controlled independent accounting: ONE per-cell deposition field with a terminal pit, tallied the Fortran way
    (prepare_mahleran_ledger hook: active = interior with rmask >= 0; everything else -> outside) and the SYRUP way
    (legacy_native._reduce_py: active over every active cell incl. terminal, pit = terminal subset; ring/inactive
    tallied separately). The mapped SYRUP columns must reproduce the Fortran totals exactly; the old pit+ring+inactive
    mapping would double-count the pit."""
    rng = np.random.default_rng(5)
    kinds = np.array(["active"] * 8 + ["pit"] * 2 + ["ring"] * 3 + ["inactive"] * 2)  # pit cells ARE active cells
    dep = rng.uniform(0.0, 1.0, size=(4, kinds.size, C.N_CLASSES))  # (steps, cells, classes)
    is_active = np.isin(kinds, ("active", "pit"))
    fortran_active = dep[:, is_active].sum(axis=1)
    fortran_outside = dep[:, ~is_active].sum(axis=1)
    ledger = np.zeros((4, len(C.A1_COLUMNS), C.N_CLASSES))
    col = C.A1_COLUMNS.index
    ledger[:, col("deposition_active_kg")] = dep[:, is_active].sum(axis=1)
    ledger[:, col("deposition_pit_kg")] = dep[:, kinds == "pit"].sum(axis=1)
    ledger[:, col("deposition_ring_kg")] = dep[:, kinds == "ring"].sum(axis=1)
    ledger[:, col("deposition_inactive_kg")] = dep[:, kinds == "inactive"].sum(axis=1)
    z = {"ledger": ledger}
    np.testing.assert_allclose(C._syrup_per_step(z, "deposition_active_kg"), fortran_active, rtol=1e-15)
    np.testing.assert_allclose(C._syrup_per_step(z, "deposition_outside_active_kg"), fortran_outside, rtol=1e-15)
    old = ledger[:, col("deposition_pit_kg")] + C._syrup_per_step(z, "deposition_outside_active_kg")
    assert np.all(old - fortran_outside > 0.0)  # the former mapping overstates outside by exactly the pit subset
    np.testing.assert_allclose(old - fortran_outside, dep[:, kinds == "pit"].sum(axis=1), rtol=1e-12)


@pytest.mark.skipif(not HAVE_P2, reason="completed root input_p2 artifacts not present")
def test_real_p2_pit_bearing_outside_and_subset_diagnostics(tmp_path):
    """Actual P2 artifacts (one terminal flat): root-recorded native outside 0.8390331587429574 kg vs SYRUP ring
    0.8390273528941679 + inactive 0; the pit 0.08509765271650596 kg stays an active-subset diagnostic."""
    r = C.compare(P2 / "fortran_ledger", {"cpu": P2 / "cpu_native_forcing"}, P2 / "native_forcing/applied_rainfall.csv",
                  tmp_path / "p2.json", P2 / "fortran_capture")
    cmp = r["syrup"]["cpu"]["comparison"]
    out = cmp["totals_by_class"]["deposition_outside_active_kg"]
    assert out["syrup_columns"] == ["deposition_ring_kg", "deposition_inactive_kg"]
    assert out["syrup_total"] == pytest.approx(0.8390273528941679, rel=1e-13)
    assert out["fortran_total"] == pytest.approx(0.8390331587429574, rel=1e-13)
    assert out["total_relative"] < 1e-5
    assert not any("deposition_outside_active_kg" in f for f in cmp["flags"])
    diag = cmp["syrup_active_subset_diagnostics"]
    assert diag["deposition_pit_kg"]["total"] == pytest.approx(0.08509765271650596, rel=1e-13)
    assert diag["deposition_pit_kg"]["fortran_counterpart"] is None
    z, _ = C.load_syrup(P2 / "cpu_native_forcing", 5400)
    active = cmp["totals_by_class"]["deposition_active_kg"]["syrup_total"]
    assert active == pytest.approx(float(z["ledger"][:, C.A1_COLUMNS.index("deposition_active_kg")].sum()), rel=1e-15)
    assert active > diag["deposition_pit_kg"]["total"]  # the pit subset lies inside the active total


@needs_root
def test_p1_has_no_pit_subset_and_unchanged_outside(tmp_path):
    r = C.compare(P1 / "fortran_ledger", {"cpu": P1 / "cpu_native_forcing"}, CSV, tmp_path / "p1.json",
                  P1 / "fortran_capture")
    cmp = r["syrup"]["cpu"]["comparison"]
    assert cmp["syrup_active_subset_diagnostics"]["deposition_pit_kg"]["total"] == 0.0
    assert cmp["totals_by_class"]["deposition_outside_active_kg"]["syrup_total"] == pytest.approx(0.018898044, rel=1e-6)
