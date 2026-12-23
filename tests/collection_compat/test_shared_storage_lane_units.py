"""Unit checks of the root-conftest shared-storage qualification harness (pure helpers only).

The root ``conftest.py`` is loaded here under its own module name, so these tests never depend on the
``sys.modules['conftest']`` entry (which pytest reassigns to each suite's non-package conftest). Temporary
directories stand in for repository roots to check layout/mismatch refusals; nothing native is imported,
no fixture is copied and no physical operation is authorized or claimed.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
ROOT_CONFTEST = ROOT / "conftest.py"


@pytest.fixture(scope="module")
def harness():
    spec = importlib.util.spec_from_file_location("syrup_root_conftest_under_test", ROOT_CONFTEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _layout(root, files):
    for rel in files:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    return root


def test_gated_set_is_exactly_the_four_cross_project_modules(harness):
    # Reconciliation 20261222 added the C64 device qualification module (frontier 61dcf61), which has the same
    # real MASY/MAPLE-test imports as the Small device module and its own Root-issued fixture.
    assert set(harness.GATED_MODULES) == {
        "tests/conservative_water/test_windowed_shared_avalanche.py",
        "tests/conservative_water/test_windowed_shared_device_physical.py",
        "tests/conservative_water/test_windowed_shared_device_qualification.py",
        "tests/conservative_water/test_windowed_shared_device_c64_qualification.py",
    }
    assert harness.GATED_MODULES["tests/conservative_water/test_windowed_shared_avalanche.py"] == "cpu"
    for rel in harness.ROOT_ISSUED_FIXTURES:
        assert harness.GATED_MODULES[rel] == "device"
    # The gated files really exist and the bodies are untouched by this harness (they stay where they are).
    for rel in harness.GATED_MODULES:
        assert (ROOT / rel).is_file()
    assert harness.ROOT_ISSUED_FIXTURES == {
        "tests/conservative_water/test_windowed_shared_device_physical.py": ("device_water_runtime_bounds",),
        "tests/conservative_water/test_windowed_shared_device_qualification.py": ("device_water_qualification_budget",),
        "tests/conservative_water/test_windowed_shared_device_c64_qualification.py": ("device_water_c64_qualification_budget",),
    }




def test_lane_truth_table(harness):
    assert harness.lanes_required("none") == ()
    assert harness.lanes_required("cpu") == ("cpu",)
    assert harness.lanes_required("device") == ("device",)
    assert harness.lanes_required("all") == ("cpu", "device")
    assert harness.lane_enables("cpu", "cpu") and not harness.lane_enables("cpu", "device")
    assert harness.lane_enables("device", "device") and not harness.lane_enables("device", "cpu")
    assert harness.lane_enables("all", "cpu") and harness.lane_enables("all", "device")
    assert not harness.lane_enables("none", "cpu") and not harness.lane_enables("none", "device")
    assert set(harness.not_selected_for("none")) == set(harness.GATED_MODULES)
    assert harness.not_selected_for("cpu") == tuple(r for r, l in harness.GATED_MODULES.items() if l == "device")
    assert harness.not_selected_for("device") == ("tests/conservative_water/test_windowed_shared_avalanche.py",)
    assert harness.not_selected_for("all") == ()


def test_gated_relpath_matches_only_exact_files(harness, tmp_path):
    gated = ROOT / "tests/conservative_water/test_windowed_shared_avalanche.py"
    assert harness.gated_relpath(gated, ROOT) == "tests/conservative_water/test_windowed_shared_avalanche.py"
    assert harness.gated_relpath(ROOT / "tests/conservative_water", ROOT) is None
    assert harness.gated_relpath(ROOT / "tests/conservative_water/test_windowed_shared_device_admission.py", ROOT) is None
    assert harness.gated_relpath(tmp_path / "tests/conservative_water/test_windowed_shared_avalanche.py", ROOT) is None
    # A different rootdir does not match SYRUP's files.
    assert harness.gated_relpath(gated, tmp_path) is None


def test_explicit_requests_only_from_command_line_paths_and_node_ids(harness):
    rel = "tests/conservative_water/test_windowed_shared_device_physical.py"
    assert harness.explicit_requests([rel], True, ROOT, ROOT) == {rel}
    assert harness.explicit_requests([rel + "::test_small_complete_device_water_matches_dense"], True, ROOT, ROOT) == {rel}
    assert harness.explicit_requests([str(ROOT / rel)], True, ROOT, ROOT) == {rel}
    assert harness.explicit_requests(["tests/conservative_water"], True, ROOT, ROOT) == frozenset()
    # testpaths-sourced arguments are never "explicit" requests.
    assert harness.explicit_requests([rel], False, ROOT, ROOT) == frozenset()
    # relative to the invocation directory, not the rootdir
    assert harness.explicit_requests(["test_windowed_shared_device_physical.py"], True,
                                     ROOT / "tests/conservative_water", ROOT) == {rel}


def test_maple_root_refusals(harness, tmp_path):
    Error = harness.SharedStorageQualificationSetupError
    with pytest.raises(Error, match="requires --shared-storage-maple-root"):
        harness.validate_maple_root(None, "cpu", tmp_path / "x")
    with pytest.raises(Error, match="does not exist"):
        harness.validate_maple_root(tmp_path / "absent", "cpu", tmp_path / "x")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(Error, match="missing: src/maple/__init__.py"):
        harness.validate_maple_root(empty, "cpu", tmp_path / "x")
    cpu_only = _layout(tmp_path / "cpu_only", harness.MAPLE_REQUIRED_FILES["cpu"])
    with pytest.raises(Error, match="tests/gpu_cpu_equivalence/conftest.py"):
        harness.validate_maple_root(cpu_only, "device", cpu_only / "src/maple/__init__.py")
    with pytest.raises(Error, match="tests/gpu_cpu_equivalence/conftest.py"):
        harness.validate_maple_root(cpu_only, "all", cpu_only / "src/maple/__init__.py")
    # layout fine, but the interpreter imports another maple -> refuse the mismatch, never rebind
    other = _layout(tmp_path / "other", ("src/maple/__init__.py",))
    with pytest.raises(Error, match="does not match the `maple` package this interpreter imports"):
        harness.validate_maple_root(cpu_only, "cpu", other / "src/maple/__init__.py")
    with pytest.raises(Error, match="no `maple` package resolves"):
        harness.validate_maple_root(cpu_only, "cpu", None)


def test_maple_root_accepts_matching_layout_without_importing(harness, tmp_path):
    files = tuple(dict.fromkeys(harness.MAPLE_REQUIRED_FILES["cpu"] + harness.MAPLE_REQUIRED_FILES["device"]))
    root = _layout(tmp_path / "maple", files)
    assert harness.validate_maple_root(root, "all", root / "src/maple/__init__.py") == root.resolve()
    assert harness.validate_maple_root(str(root), "cpu", root / "src/maple/__init__.py") == root.resolve()


def test_masy_root_refusals_and_acceptance(harness, tmp_path):
    Error = harness.SharedStorageQualificationSetupError
    with pytest.raises(Error, match="device lane requires --shared-storage-masy-root"):
        harness.validate_masy_root(None)
    with pytest.raises(Error, match="does not exist"):
        harness.validate_masy_root(tmp_path / "absent")
    partial = _layout(tmp_path / "partial", ("src/masy/__init__.py",))
    with pytest.raises(Error, match="missing: tests/native/fixture_dense_alternation.py"):
        harness.validate_masy_root(partial)
    root = _layout(tmp_path / "masy", harness.MASY_REQUIRED_FILES)
    assert harness.validate_masy_root(root) == root.resolve()


def _spec(origin=None, locations=()):
    return SimpleNamespace(origin=origin, submodule_search_locations=list(locations))


def test_package_origin_checks_refuse_unknown_or_conflicting_roots(harness, tmp_path):
    Error = harness.SharedStorageQualificationSetupError
    expected_dir = tmp_path / "maple/tests/unit"
    expected_dir.mkdir(parents=True)
    foreign = tmp_path / "elsewhere/tests/unit"
    foreign.mkdir(parents=True)
    good = {"tests.unit": _spec(locations=[str(expected_dir)]),
            "tests.phase22b": _spec(origin=str(tmp_path / "maple/tests/phase22b/__init__.py")),
            "fixture_dense_alternation": _spec(origin=str(tmp_path / "masy/tests/native/fixture_dense_alternation.py"))}
    (tmp_path / "maple/tests/phase22b").mkdir(parents=True)
    (tmp_path / "masy/tests/native").mkdir(parents=True)
    expectations = {"tests.unit": expected_dir,
                    "tests.phase22b": tmp_path / "maple/tests/phase22b",
                    "fixture_dense_alternation": tmp_path / "masy/tests/native/fixture_dense_alternation.py"}
    harness.check_package_origins(expectations, find_spec=lambda name: good[name])
    # a merged namespace with a foreign portion is a conflict
    merged = dict(good, **{"tests.unit": _spec(locations=[str(expected_dir), str(foreign)])})
    with pytest.raises(Error, match="conflicting or unknown root"):
        harness.check_package_origins(expectations, find_spec=lambda name: merged[name])
    # a same-named module from another place is refused
    swapped = dict(good, fixture_dense_alternation=_spec(origin=str(foreign / "fixture_dense_alternation.py")))
    with pytest.raises(Error, match="instead of"):
        harness.check_package_origins(expectations, find_spec=lambda name: swapped[name])
    with pytest.raises(Error, match="does not resolve"):
        harness.check_package_origins(expectations, find_spec=lambda name: None)
    with pytest.raises(Error, match="cannot be resolved"):
        harness.check_package_origins(expectations, find_spec=lambda name: (_ for _ in ()).throw(ImportError("x")))


def test_foreign_top_level_bindings_are_refused_before_insertion(harness, tmp_path):
    Error = harness.SharedStorageQualificationSetupError
    allowed = tmp_path / "masy"
    (allowed / "src/masy").mkdir(parents=True)
    foreign_file = tmp_path / "site/masy/__init__.py"
    foreign_file.parent.mkdir(parents=True)
    foreign_file.write_text("")
    # nothing importable / imported -> fine
    harness.refuse_foreign_top_level(("masy", "fixture_dense_production"), allowed, find_spec=lambda n: None, modules={})
    # importable from outside the declared root -> refused
    with pytest.raises(Error, match="refusing the conflict"):
        harness.refuse_foreign_top_level(("masy",), allowed, find_spec=lambda n: _spec(origin=str(foreign_file)), modules={})
    # already imported from outside -> refused
    fake = SimpleNamespace(__file__=str(foreign_file))
    with pytest.raises(Error, match="already imported"):
        harness.refuse_foreign_top_level(("masy",), allowed, find_spec=lambda n: None, modules={"masy": fake})
    # importable from inside the declared root -> accepted
    inside = allowed / "src/masy/__init__.py"
    inside.write_text("")
    harness.refuse_foreign_top_level(("masy",), allowed, find_spec=lambda n: _spec(origin=str(inside)), modules={})


def test_messages_are_actionable(harness):
    cpu = harness.not_enabled_message("tests/conservative_water/test_windowed_shared_avalanche.py", "none")
    assert "NOT imported" in cpu and "--shared-storage-qualification=cpu" in cpu
    assert "--shared-storage-maple-root" in cpu and "--shared-storage-masy-root" not in cpu
    assert harness.DOC in cpu
    dev = harness.not_enabled_message("tests/conservative_water/test_windowed_shared_device_physical.py", "cpu")
    assert "--shared-storage-qualification=device" in dev and "--shared-storage-masy-root" in dev
    assert "device_water_runtime_bounds" in dev and "fixture_dense_alternation" in dev
    missing = harness.missing_fixture_message("tests/conservative_water/test_windowed_shared_device_qualification.py",
                                              ("device_water_qualification_budget",))
    assert "device_water_qualification_budget" in missing and "-p <module>" in missing
    assert "does not skip" in missing and "no default" in missing.lower()


def test_root_conftest_defines_no_fixtures_and_has_no_side_effects(harness):
    """A root-level fixture would shadow a `-p` plugin fixture of the same name; none may exist here."""
    try:
        from _pytest.fixtures import getfixturemarker
    except ImportError:  # pragma: no cover - older pytest layout
        def getfixturemarker(obj):
            return getattr(obj, "_pytestfixturefunction", None)
    for name, value in vars(harness).items():
        assert getfixturemarker(value) is None, name
    for name in ("device_water_runtime_bounds", "device_water_qualification_budget"):
        assert name not in vars(harness)
    # The gated files are the only thing the harness names; it never lists /home paths.
    text = ROOT_CONFTEST.read_text()
    assert "/home/" not in text
