"""Fresh-process behaviour of the shared-storage qualification lane (pytest run as a subprocess).

Each check launches ``python -m pytest`` with ``PYTHONDONTWRITEBYTECODE=1`` and no cache plugin, so the root
``conftest.py`` is exercised exactly as Root runs it. Temporary directories supply invalid or mismatching
roots; no MASY/MAPLE fixture is copied, no fake native module or runtime certificate is installed and no
native operation is run. The only "sentinel" is a one-line test-infrastructure file at a gated path that
raises if imported: it emulates no Native provider.

The last checks bind the GENUINE current roots and are opt-in through the environment variables
``SYRUP_SHARED_STORAGE_MAPLE_ROOT`` / ``SYRUP_SHARED_STORAGE_MASY_ROOT`` (skipped with that reason when unset).
They verify collection and the explicit refusal of absent Root-issued fixtures only; collecting a qualification
module is not a physical qualification.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ROOT_CONFTEST = ROOT / "conftest.py"
AVALANCHE = "tests/conservative_water/test_windowed_shared_avalanche.py"
PHYSICAL = "tests/conservative_water/test_windowed_shared_device_physical.py"
QUALIFICATION = "tests/conservative_water/test_windowed_shared_device_qualification.py"
GATED = (AVALANCHE, PHYSICAL, QUALIFICATION)
ORDINARY = "tests/conservative_water/test_windowed_shared_device_admission.py"
CHEAP_TARGET = "tests/collection_compat/test_shared_storage_lane_units.py"
# Raw failure signatures of the three un-harnessed imports; none may appear when the harness gates them.
RAW_IMPORT_FAILURES = ("KeyError: 'maple.surface.topographic_commit.windowed_commit'",
                       "No module named 'fixture_dense_alternation'", "No module named 'tests'",
                       "ModuleNotFoundError")
SENTINEL = "UNSELECTED_MODULE_IMPORTED"
OK, TESTS_FAILED, INTERRUPTED, USAGE_ERROR, NO_TESTS_COLLECTED = 0, 1, 2, 4, 5
# Collection-only / setup-refusal runs take 1-2 s each (Root measurement); a hang is a failure, not a wait.
TIMEOUT_S = 60


def _pytest(*args, cwd=ROOT):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *args],
                               cwd=str(cwd), env=env, capture_output=True, text=True, timeout=TIMEOUT_S, check=False)
    return completed.returncode, completed.stdout + "\n" + completed.stderr


def _layout(root, files):
    for rel in files:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    return root


def _collected_modules(output):
    return {line.strip() for line in output.splitlines() if line.strip().startswith("<Module ")}


def _assert_actionable_gate_error(out, rel):
    assert f"{rel} is a cross-project shared-storage qualification module" in out
    assert "so it was NOT imported, not run and not skipped" in out
    assert "--shared-storage-maple-root" in out and "docs/testing_shared_storage_qualification.md" in out
    for signature in RAW_IMPORT_FAILURES:
        assert signature not in out, out
    assert SENTINEL not in out


def test_default_collection_excludes_gated_modules_before_import_and_reports():
    code, out = _pytest("--collect-only", "tests/conservative_water")
    assert code == OK, out
    modules = _collected_modules(out)
    for rel in GATED:
        assert f"<Module {Path(rel).name}>" not in modules, out
    assert f"<Module {Path(ORDINARY).name}>" in modules, out  # ordinary device-admission test stays selected
    assert "<Module test_windowed_device_qualification_metadata.py>" in modules, out
    for signature in RAW_IMPORT_FAILURES:
        assert signature not in out, out
    assert "shared-storage qualification lane: none; NOT selected (not run, not passed, not skipped)" in out
    assert "kept out of collection before import: " in out
    for rel in GATED:
        assert rel in out


def test_default_header_names_options_and_doc():
    code, out = _pytest("--collect-only", CHEAP_TARGET)
    assert code == OK, out
    assert "--shared-storage-qualification=cpu|device|all" in out
    assert "docs/testing_shared_storage_qualification.md" in out
    # The gated files are not under this target, so nothing was kept out here either.
    assert "kept out of collection before import" not in out


@pytest.mark.parametrize("target, expected_codes", [
    # explicit file: pytest reports the custom collection error and interrupts (exit 2)
    (AVALANCHE, {INTERRUPTED}),
    # explicit file::node: pytest 9.1.1 reports the SAME custom collection error, then "found no collectors"
    # for the node id as a usage error (exit 4). Both forms never import the module.
    (PHYSICAL + "::test_small_complete_device_water_matches_dense", {USAGE_ERROR, INTERRUPTED}),
])
def test_explicitly_named_gated_module_errors_without_importing(target, expected_codes):
    code, out = _pytest("--collect-only", target)
    assert code in expected_codes, out
    rel = target.split("::", 1)[0]
    _assert_actionable_gate_error(out, rel)
    assert f"--shared-storage-qualification={'cpu' if rel == AVALANCHE else 'device'}" in out
    assert "explicitly requested gated modules: " + rel in out
    assert f"ERROR collecting {rel}" in out or f"ERROR collecting {Path(rel).name}" in out


def test_changed_rootdir_does_not_bypass_the_gate_for_directory_collection(tmp_path):
    """`--rootdir` is user-configurable; the gate must identify files against the true SYRUP harness directory."""
    other_root = tmp_path / "other_root"
    other_root.mkdir()
    code, out = _pytest("--collect-only", f"--rootdir={other_root}", "tests/conservative_water")
    assert code == OK, out
    modules = _collected_modules(out)
    for rel in GATED:
        assert f"<Module {Path(rel).name}>" not in modules, out
    assert f"<Module {Path(ORDINARY).name}>" in modules, out
    for signature in RAW_IMPORT_FAILURES:
        assert signature not in out, out
    assert "kept out of collection before import: " in out
    for rel in GATED:
        assert rel in out.split("kept out of collection before import: ", 1)[1].splitlines()[0]


def test_changed_rootdir_does_not_bypass_the_gate_for_explicit_file(tmp_path):
    other_root = tmp_path / "other_root"
    other_root.mkdir()
    code, out = _pytest("--collect-only", f"--rootdir={other_root}", PHYSICAL)
    assert code in {INTERRUPTED, USAGE_ERROR}, out
    _assert_actionable_gate_error(out, PHYSICAL)
    assert "explicitly requested gated modules: " + PHYSICAL in out


def _sentinel_project(tmp_path):
    """A copy of THIS harness conftest with its own config and a one-line sentinel at a gated path.

    Test infrastructure only: the sentinel raises if the harness ever imports an unselected module. It is not a
    Native provider, fixture, certificate or physics stand-in."""
    project = tmp_path / "harness_copy"
    project.mkdir()
    (project / "conftest.py").write_text(ROOT_CONFTEST.read_text())
    (project / "pytest.ini").write_text("[pytest]\n")
    sentinel = project / PHYSICAL
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text(f'raise RuntimeError("{SENTINEL}")\n')
    (project / "tests/conservative_water/test_plain_marker.py").write_text("def test_plain():\n    assert True\n")
    other_root = tmp_path / "other_root"
    other_root.mkdir()
    return project, other_root


def test_alternate_config_and_rootdir_never_import_unselected_sentinel_directory(tmp_path):
    project, other_root = _sentinel_project(tmp_path)
    code, out = _pytest("--collect-only", "-c", str(project / "pytest.ini"), f"--rootdir={other_root}",
                        str(project / "tests/conservative_water"), cwd=tmp_path)
    assert code == OK, out
    assert SENTINEL not in out
    assert "<Module test_plain_marker.py>" in _collected_modules(out), out
    assert f"<Module {Path(PHYSICAL).name}>" not in _collected_modules(out), out
    assert "kept out of collection before import: " + PHYSICAL in out


def test_alternate_config_and_rootdir_never_import_unselected_sentinel_explicit_file(tmp_path):
    project, other_root = _sentinel_project(tmp_path)
    code, out = _pytest("--collect-only", "-c", str(project / "pytest.ini"), f"--rootdir={other_root}",
                        str(project / PHYSICAL), cwd=tmp_path)
    assert code in {INTERRUPTED, USAGE_ERROR}, out
    _assert_actionable_gate_error(out, PHYSICAL)
    # The sentinel proves the file body never ran; the copied harness identified it through its own directory.
    assert "explicitly requested gated modules: " + PHYSICAL in out


def test_lane_without_maple_root_refuses():
    code, out = _pytest("--collect-only", "--shared-storage-qualification=cpu", CHEAP_TARGET)
    assert code == USAGE_ERROR, out
    assert "requires --shared-storage-maple-root" in out


def test_roots_without_lane_refuse(tmp_path):
    code, out = _pytest("--collect-only", f"--shared-storage-maple-root={tmp_path}", CHEAP_TARGET)
    assert code == USAGE_ERROR, out
    assert "without enabling a lane" in out


def test_unknown_lane_value_refuses():
    code, out = _pytest("--collect-only", "--shared-storage-qualification=gpu", CHEAP_TARGET)
    assert code == USAGE_ERROR, out
    assert "invalid choice" in out


def test_missing_and_invalid_maple_roots_refuse(tmp_path):
    code, out = _pytest("--collect-only", "--shared-storage-qualification=cpu",
                        f"--shared-storage-maple-root={tmp_path / 'absent'}", CHEAP_TARGET)
    assert code == USAGE_ERROR and "does not exist" in out, out
    empty = tmp_path / "empty"
    empty.mkdir()
    code, out = _pytest("--collect-only", "--shared-storage-qualification=cpu",
                        f"--shared-storage-maple-root={empty}", CHEAP_TARGET)
    assert code == USAGE_ERROR and "missing: src/maple/__init__.py" in out, out


def test_layout_only_root_mismatching_imported_maple_refuses(tmp_path):
    """A directory with the expected files but not the tree this interpreter imports is refused, never rebound."""
    files = ("src/maple/__init__.py", "tests/unit/test_avalanche_transfer.py",
             "tests/windowed_wind/test_w2_exchange_seam.py", "tests/windowed_wind/test_w3_native_partition_maintenance.py",
             "tests/windowed_wind/test_w4_avalanche_publication.py", "tests/windowed_wind/test_w4_closed_native_commit.py")
    fake = _layout(tmp_path / "fake_maple", files)
    code, out = _pytest("--collect-only", "--shared-storage-qualification=cpu",
                        f"--shared-storage-maple-root={fake}", CHEAP_TARGET)
    assert code == USAGE_ERROR, out
    assert "does not match the `maple` package this interpreter imports" in out
    assert "fake_maple" in out


def _genuine_roots(need_masy):
    maple_root = os.environ.get("SYRUP_SHARED_STORAGE_MAPLE_ROOT")
    masy_root = os.environ.get("SYRUP_SHARED_STORAGE_MASY_ROOT")
    if not maple_root or (need_masy and not masy_root):
        pytest.skip("Root opt-in: set SYRUP_SHARED_STORAGE_MAPLE_ROOT"
                    + (" and SYRUP_SHARED_STORAGE_MASY_ROOT" if need_masy else "")
                    + " to the genuine repository roots (collection/refusal check only; no physical qualification)")
    return maple_root, masy_root


def test_cpu_lane_rejects_masy_root(tmp_path):
    maple_root, _ = _genuine_roots(need_masy=False)
    code, out = _pytest("--collect-only", "--shared-storage-qualification=cpu",
                        f"--shared-storage-maple-root={maple_root}", f"--shared-storage-masy-root={tmp_path}", CHEAP_TARGET)
    assert code == USAGE_ERROR, out
    assert "only used by the device lane" in out


def test_genuine_cpu_lane_collects_avalanche_module():
    """Needs the closed-commit import correction in the bound MAPLE tree; against an uncorrected tree this
    reports that tree's import failure honestly."""
    maple_root, _ = _genuine_roots(need_masy=False)
    code, out = _pytest("--collect-only", "--shared-storage-qualification=cpu",
                        f"--shared-storage-maple-root={maple_root}", AVALANCHE)
    assert code == OK, out
    assert f"<Module {Path(AVALANCHE).name}>" in _collected_modules(out), out
    assert "shared-storage qualification lane: cpu; MAPLE root" in out
    assert "selected for collection (collection is not qualification)" in out


def test_genuine_device_lane_collects_and_refuses_absent_root_fixtures():
    maple_root, masy_root = _genuine_roots(need_masy=True)
    lane = ("--shared-storage-qualification=device", f"--shared-storage-maple-root={maple_root}",
            f"--shared-storage-masy-root={masy_root}")
    code, out = _pytest("--collect-only", *lane, PHYSICAL, QUALIFICATION)
    assert code == OK, out
    modules = _collected_modules(out)
    assert f"<Module {Path(PHYSICAL).name}>" in modules and f"<Module {Path(QUALIFICATION).name}>" in modules, out
    assert "MASY root" in out and "NOT selected: " + AVALANCHE in out
    # Running without the Root plugin: explicit setup errors naming the absent fixtures, no skip, no fake value.
    code, out = _pytest(*lane, PHYSICAL, QUALIFICATION)
    assert code == TESTS_FAILED, out
    assert "device_water_runtime_bounds" in out and "device_water_qualification_budget" in out
    assert "which no explicitly registered pytest plugin provides" in out
    assert "fixture 'device_water_runtime_bounds' not found" not in out  # our actionable error comes first
    final = out.strip().splitlines()[-1]
    assert "error" in final and " passed" not in final and "skipped" not in final, final
