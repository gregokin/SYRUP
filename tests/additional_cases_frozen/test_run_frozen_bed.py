"""Frozen-topography actual-MAPLE-bed window: option/path refusals and one tiny CPU (Numba) window on root's verified
input_p1 case with the native applied rainfall. Reads root artifacts read-only; writes only under tmp_path. No GPU
and no full storm (root executes those)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import os
FIXTURE_ROOT = Path(os.environ.get("SYRUP_FIXTURE_ROOT", str(Path(__file__).resolve().parents[2])))  # external data/artifact root; see docs/additional_mahleran_cases/portable_fixtures.md

P1 = (FIXTURE_ROOT / "outputs/additional_mahleran_cases/input_p1")
CSV = P1 / "native_forcing/applied_rainfall.csv"
CASE = P1 / "maple_case"
pytestmark = pytest.mark.skipif(not (CSV.is_file() and (CASE / "case.yaml").is_file()),
                                reason="root input_p1 case / native forcing not present")


@pytest.fixture(scope="module")
def R(qualified):
    import run_frozen_bed
    return run_frozen_bed


def _sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_option_refusals_happen_before_any_output(R, tmp_path):
    out = tmp_path / "out"
    for kwargs, msg in ((dict(backend="cupy", implementation="numba"), "pairs only"),
                        (dict(backend="numpy", implementation="cuda"), "pairs only"),
                        (dict(backend="tpu"), "backend must be"),
                        (dict(cuda_mode="nope"), "cuda_mode"),
                        (dict(report_every_s=0.0), "report_every_s")):
        with pytest.raises(R.FrozenBedError, match=msg):
            R.run_frozen_bed(CASE, out, applied_rainfall_csv=CSV, **kwargs)
    with pytest.raises(R.FrozenBedError, match="does not exist"):
        R.run_frozen_bed(CASE, out, applied_rainfall_csv=tmp_path / "missing.csv")
    out.mkdir()
    with pytest.raises(Exception, match="existing path"):
        R.run_frozen_bed(CASE, out, applied_rainfall_csv=CSV)
    assert not any(out.iterdir())


def test_snapshot_times_must_be_report_boundaries(R):
    assert R._snapshot_times((60.0, 30.0, 60.0), 60.0, 1.0).tolist() == [30.0, 60.0]
    for bad in ((0.0,), (61.0,), (1.5,), tuple(float(i) for i in range(1, R.MAX_SNAPSHOTS + 2))):
        with pytest.raises(R.FrozenBedError):
            R._snapshot_times(bad, 60.0, 1.0)


def test_output_inside_bound_trees_is_refused(R, qualified):
    root = qualified["expected_maple_root"]
    for target in (CASE / "never_created", Path(R.__file__).resolve().parent / "never_created",
                   CSV.parent / "never_created"):
        with pytest.raises(Exception, match="refusing to write inside"):
            R.run_frozen_bed(CASE, target, applied_rainfall_csv=CSV, end_s=2.0, expected_maple_root=root)
        assert not target.exists()


def test_window_without_exchange_is_refused_and_writes_nothing(R, qualified, tmp_path):
    """A declared zero-rain forcing moves no water and so no sediment: refused, no partial output. (The native p1
    forcing ponds and picks up within the first seconds, so it cannot serve here.)"""
    dry = tmp_path / "forcing" / "dry.csv"
    dry.parent.mkdir()
    dry.write_text("start_s,end_s,logged_applied_rain_mm_h\n0,1,0.0\n1,2,0.0\n")
    out = tmp_path / "no_exchange"
    with pytest.raises(R.FrozenBedError, match="no actual MAPLE pickup"):
        R.run_frozen_bed(CASE, out, applied_rainfall_csv=dry, end_s=2.0,
                         expected_maple_root=qualified["expected_maple_root"])
    assert not out.exists() and not list(tmp_path.glob(".no_exchange.partial-*"))


def test_tiny_cpu_window_actual_finite_bed_conservation(R, qualified, tmp_path):
    out = tmp_path / "w"
    case_hash = _sha(CASE / "case.yaml")
    s = R.run_frozen_bed(CASE, out, applied_rainfall_csv=CSV, end_s=90.0, snapshot_times=(45.0, 90.0),
                         expected_maple_root=qualified["expected_maple_root"])
    assert _sha(CASE / "case.yaml") == case_hash and s["sources"]["stable"]
    assert sorted(p.name for p in out.iterdir()) == sorted([R.SUMMARY_NAME, *s["outputs"]])
    assert all(_sha(out / n) == h for n, h in s["outputs"].items())
    assert json.loads((out / R.SUMMARY_NAME).read_text())["schema"] == R.SCHEMA
    # frozen geometry: no commit or reroute; pending ledger retained and reconciled by MAPLE validators
    assert s["mode"]["frozen_geometry"]["frozen"] and s["mode"]["frozen_geometry"]["checks"]["n_commits_zero"]
    assert not s["mode"]["maple_end_state"]["ledger_empty"]
    # actual finite-bed exchange and per-class closure with retained mobile mass
    sed, closure = s["sediment"], s["sediment"]["closure"]
    assert sed["exchange"]["nonzero"] and closure["closed"] and closure["request_reconciled"]
    fb, fm, ex = (np.array(closure[k]) for k in ("final_bed_kg", "final_mobile_kg", "export_actual_kg"))
    ib, im = np.array(closure["initial_bed_kg"]), np.array(closure["initial_mobile_kg"])
    assert np.all(np.abs(fb + fm + ex - ib - im) <= np.array(closure["tolerance_kg"]))
    assert fm.sum() > 0.0 and sed["final_mobile_by_class_kg"] == closure["final_mobile_kg"]
    pending = np.array(s["mode"]["maple_end_state"]["pending_bed_mass_change_by_class_kg"])
    np.testing.assert_allclose(pending, np.array(closure["net_bed_change_kg"]), rtol=0, atol=1e-9)
    assert len(sed["supply_shortfall_by_class_kg"]["availability"]) == 6
    # water budget within the native bound; backend/dtype recorded
    w = s["water"]
    assert abs(w["residual_m3"]) <= w["tolerance_m3"] and w["surface_final_m3"] > 0.0
    assert s["backend"]["backend"] == "numpy" and set(s["backend"]["dtypes"].values()) == {"float64"}
    # snapshots at exact boundaries; the final snapshot is the final state
    snap = np.load(out / R.SNAPSHOT_NAME)
    final = np.load(out / R.FINAL_NAME)
    assert snap["t_s"].tolist() == [45.0, 90.0] and snap["mobile_mass_kg"].shape[0] == 2
    np.testing.assert_array_equal(snap["mobile_mass_kg"][-1], final["mobile_mass_kg"])
    np.testing.assert_array_equal(snap["pending_bed_mass_change_kg"][-1], final["pending_bed_mass_change_kg"])
    assert np.array_equal(final["committed_elevation_m"], final["initial_committed_elevation_m"])
    hyd = np.load(out / R.HYDROGRAPH_NAME)
    assert hyd["t_s"][-1] == 90.0 and hyd["t_s"].size == 90
