"""CPU vs GPU frozen-bed comparator on root's actual 90 s conservative pair (read-only), plus refusals on tmp copies.
No model is run."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import os
FIXTURE_ROOT = Path(os.environ.get("SYRUP_FIXTURE_ROOT", str(Path(__file__).resolve().parents[2])))  # external data/artifact root; see docs/additional_mahleran_cases/portable_fixtures.md

P1 = (FIXTURE_ROOT / "outputs/additional_mahleran_cases/input_p1")
CPU, GPU = P1 / "conservative_smoke_cpu", P1 / "conservative_smoke_gpu"
pytestmark = pytest.mark.skipif(not (CPU / "frozen_bed_summary.json").is_file()
                                or not (GPU / "frozen_bed_summary.json").is_file(),
                                reason="root conservative smoke pair not present")


@pytest.fixture(scope="module")
def F(qualified):
    import compare_frozen_bed
    return compare_frozen_bed


@pytest.fixture(scope="module")
def report(F, qualified, tmp_path_factory):
    return F.compare(CPU, GPU, tmp_path_factory.mktemp("r") / "report.json",
                     expected_maple_root=qualified["expected_maple_root"])


def test_actual_pair_raw_strict_failure_recorded_and_derived_bound(report):
    assert report["strict_failures_raw"] == ["final_state.npz:bed_change_kg"]
    assert report["non_derived_strict_failures"] == [] and report["all_non_derived_within_declared_bounds"]
    raw = report["fields"]["final_state.npz:bed_change_kg"]
    assert raw["pass"] is False and raw["max_abs"] == pytest.approx(1.7053025658242404e-13, rel=0, abs=0)
    d = report["derived_bed_change"]
    assert d["nz"] == 20 and d["voxel_capacity_kg"] == 31.25 and d["active_capacity_kg"] == 0.625
    eps = float(np.finfo(np.float64).eps)
    assert d["bound_kg"] == 4 * 4 * 21 * eps * 31.25 + 2 * 4 * 2 * eps * 21 * 31.25
    assert d["stored_masses_within_capacity"] and d["pass"] and report["verdict"].startswith("pass")
    assert d["rigorous_recursive_cross_check"]["within"]  # informational, not part of the verdict
    assert report["bounds"]["sediment"] == [2e-11, 1e-14] and report["bounds"]["water"] == [2e-12, 1e-14]


def test_classification_and_native_checks(report):
    f = report["fields"]
    assert f["hydrograph.npz:t_s"]["class"] == "exact" and f["final_state.npz:aspect"]["class"] == "exact"
    assert f["final_state.npz:depth_m"]["class"] == "water" and f["final_state.npz:mobile_mass_kg"]["class"] == "sediment"
    assert f["hydrograph.npz:sed_mobile_c1_kg"]["class"] == "sediment"
    assert all(all(v.values()) for v in report["native_receipt_checks"].values())
    assert report["identity"]["pairings"] == {"cpu": ["numpy", "numba"], "gpu": ["cupy", "cuda"]}


def _copy(tmp_path):
    cpu, gpu = tmp_path / "cpu", tmp_path / "gpu"
    shutil.copytree(CPU, cpu)
    shutil.copytree(GPU, gpu)
    return cpu, gpu


def test_tampered_npz_and_extra_npz_refused(F, qualified, tmp_path):
    cpu, gpu = _copy(tmp_path)
    data = bytearray((gpu / "hydrograph.npz").read_bytes())
    data[-10] ^= 0xFF
    (gpu / "hydrograph.npz").write_bytes(bytes(data))
    with pytest.raises(F.FrozenCompareError, match="pinned SHA-256"):
        F.load_side(gpu)
    shutil.copy(CPU / "forcing.npz", cpu / "extra.npz")
    with pytest.raises(F.FrozenCompareError, match="differ from pinned"):
        F.load_side(cpu)


def test_identity_and_native_receipt_differences_refused(F, qualified, tmp_path):
    cpu, gpu = _copy(tmp_path)
    s = json.loads((gpu / "frozen_bed_summary.json").read_text())
    s["forcing"]["sha256"] = "0" * 64
    (gpu / "frozen_bed_summary.json").write_text(json.dumps(s))
    with pytest.raises(F.FrozenCompareError, match="forcing"):
        F.compare(cpu, gpu, tmp_path / "a.json", expected_maple_root=qualified["expected_maple_root"])
    s = json.loads((CPU / "frozen_bed_summary.json").read_text())
    s["water"]["residual_m3"] = 2 * s["water"]["tolerance_m3"]
    (cpu / "frozen_bed_summary.json").write_text(json.dumps(s))
    shutil.copy(GPU / "frozen_bed_summary.json", gpu / "frozen_bed_summary.json")
    with pytest.raises(F.FrozenCompareError, match="water_residual"):
        F.compare(cpu, gpu, tmp_path / "b.json", expected_maple_root=qualified["expected_maple_root"])
    assert not (tmp_path / "a.json").exists() and not (tmp_path / "b.json").exists()


def test_field_difference_beyond_bound_is_a_failure(F, qualified, tmp_path):
    """A real sediment-field difference is reported as a strict failure (pins rewritten on the tmp copy only)."""
    cpu, gpu = _copy(tmp_path)
    with np.load(gpu / "final_state.npz") as z:
        arrays = {k: np.array(z[k]) for k in z.files}
    arrays["mobile_mass_kg"][5, 5, 0] += 1e-9
    arrays["bed_change_kg"][5, 5, 0] += 1e-9
    np.savez(gpu / "final_state.npz", **arrays)
    s = json.loads((gpu / "frozen_bed_summary.json").read_text())
    s["outputs"]["final_state.npz"] = __import__("hashlib").sha256((gpu / "final_state.npz").read_bytes()).hexdigest()
    (gpu / "frozen_bed_summary.json").write_text(json.dumps(s))
    r = F.compare(cpu, gpu, tmp_path / "c.json", expected_maple_root=qualified["expected_maple_root"])
    assert "final_state.npz:mobile_mass_kg" in r["non_derived_strict_failures"]
    assert not r["derived_bed_change"]["pass"] and r["verdict"] == "FAIL"


def test_output_paths_refused(F, qualified):
    with pytest.raises(F.FrozenCompareError, match="inside"):
        F.compare(CPU, GPU, CPU / "never.json", expected_maple_root=qualified["expected_maple_root"])
    with pytest.raises(F.FrozenCompareError, match="inside"):
        F.compare(CPU, GPU, P1 / "maple_case/never.json", expected_maple_root=qualified["expected_maple_root"])
    assert not (CPU / "never.json").exists()
