"""SYRUP root pytest harness: the explicit cross-project shared-storage qualification lane.

Three modules under ``tests/conservative_water`` are specialized cross-project qualification tests, not
self-contained SYRUP tests:

* ``test_windowed_shared_avalanche.py`` (CPU) imports the actual MAPLE test tree (``tests.unit``,
  ``tests.windowed_wind``);
* ``test_windowed_shared_device_physical.py`` and ``test_windowed_shared_device_qualification.py`` (GPU)
  additionally import the real MASY native fixtures (``fixture_dense_alternation``,
  ``fixture_dense_production``), MAPLE's ``tests.windowed_wind_gpu`` / ``tests.gpu_cpu_equivalence`` /
  ``tests.phase22b`` helpers, and the Root-issued metadata fixtures ``device_water_runtime_bounds`` /
  ``device_water_qualification_budget``.

By default (lane ``none``) this conftest keeps exactly those three files OUT of collection *before* they are
imported and reports that they were not selected. That is not a pass, a skip or an acceptance of their physics.
Gated files are identified against this file's own directory (``HARNESS_ROOT``), so ``--rootdir``, an
alternate ``-c`` config or a mixed-root collection cannot bypass the gate.
Enabling a lane requires the explicit repository roots, which are validated against the actually imported
``maple`` package and the actual helper/fixture origins; conflicts, mismatches and unknown roots refuse with a
usage error. The Root-issued fixtures are never defined here (a root-level fixture would shadow a ``-p`` plugin
fixture of the same name); a gated device test whose Root fixture is absent errors at setup with an actionable
message. See ``docs/testing_shared_storage_qualification.md``.

Non-package conftest notes: pytest imports this file under the module name ``conftest`` and later replaces that
``sys.modules`` entry with each suite's own non-package ``conftest.py`` (``tests/phase2`` relies on that for
``from conftest import ...``). This module therefore has no import-time side effects, defines no fixtures, and
is only reached through the hooks pytest registered. Loading it under another module name (as the
``tests/collection_compat`` unit tests do) is safe.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

OPTION_LANE = "--shared-storage-qualification"
OPTION_MAPLE = "--shared-storage-maple-root"
OPTION_MASY = "--shared-storage-masy-root"
LANES = ("none", "cpu", "device", "all")
DOC = "docs/testing_shared_storage_qualification.md"

# Exact gated modules (rootdir-relative POSIX paths) and the lane that selects each.
GATED_MODULES = {
    "tests/conservative_water/test_windowed_shared_avalanche.py": "cpu",
    "tests/conservative_water/test_windowed_shared_device_physical.py": "device",
    "tests/conservative_water/test_windowed_shared_device_qualification.py": "device",
    # Reconciliation 20261222 (C64 frontier 61dcf61): same real MASY/MAPLE-test dependencies as the Small module above;
    # it additionally imports MAPLE `tests.windowed_wind_gpu.test_device_k1_dimension` (an absent helper is an honest
    # collection error inside the device lane, never a skip). Default lane keeps it out of collection before import.
    "tests/conservative_water/test_windowed_shared_device_c64_qualification.py": "device",
}
# Root-issued metadata fixtures the device modules genuinely require. Never defined here.
ROOT_ISSUED_FIXTURES = {
    "tests/conservative_water/test_windowed_shared_device_physical.py": ("device_water_runtime_bounds",),
    "tests/conservative_water/test_windowed_shared_device_qualification.py": ("device_water_qualification_budget",),
    "tests/conservative_water/test_windowed_shared_device_c64_qualification.py": ("device_water_c64_qualification_budget",),
}
# Files that must exist under the declared MAPLE repository root, per lane.
MAPLE_REQUIRED_FILES = {
    "cpu": (
        "src/maple/__init__.py",
        "tests/unit/test_avalanche_transfer.py",
        "tests/windowed_wind/test_w2_exchange_seam.py",
        "tests/windowed_wind/test_w3_native_partition_maintenance.py",
        "tests/windowed_wind/test_w4_avalanche_publication.py",
        "tests/windowed_wind/test_w4_closed_native_commit.py",
    ),
    "device": (
        "src/maple/__init__.py",
        "tests/gpu_cpu_equivalence/conftest.py",
        "tests/windowed_wind_gpu/test_device_reduced_step.py",
        "tests/windowed_wind_gpu/test_device_avalanche.py",
        "tests/windowed_wind_gpu/test_device_commit.py",
        "tests/phase22b/__init__.py",
        "tests/phase22b/test_reduced_detachment_config.py",
        "tests/phase22b/test_reduced_integration.py",
    ),
}
# MAPLE helper packages whose resolved import location must be the declared root (namespace portions or the
# regular `tests.phase22b` package). Only package specs are resolved: no helper test module is imported here.
MAPLE_HELPER_PACKAGES = {
    "cpu": ("tests.unit", "tests.windowed_wind"),
    "device": ("tests.gpu_cpu_equivalence", "tests.windowed_wind_gpu", "tests.phase22b"),
}
MASY_REQUIRED_FILES = (
    "src/masy/__init__.py",
    "tests/native/fixture_dense_alternation.py",
    "tests/native/fixture_dense_production.py",
)
MASY_FIXTURE_MODULES = ("fixture_dense_alternation", "fixture_dense_production")
# Top-level names the device lane binds; another importable module of the same name is a refused conflict.
MASY_TOP_LEVEL_NAMES = ("masy",) + MASY_FIXTURE_MODULES
_STATE_KEY = "_shared_storage_qualification_state"
# The TRUE owning SYRUP harness directory. Hooks identify the gated files against this, never against
# pytest's user-configurable rootdir (`--rootdir`, alternate `-c`, mixed-root collections), which would let
# a changed rootdir bypass every gate while the summary still said "NOT selected".
HARNESS_ROOT = Path(__file__).resolve().parent


class SharedStorageQualificationSetupError(pytest.UsageError):
    """Actionable refusal of the lane setup. Nothing is selected, skipped or faked."""


class _LaneState:
    def __init__(self, lane, explicit):
        self.lane = lane
        self.explicit = explicit          # gated modules named on the command line
        self.maple_root = None
        self.masy_root = None
        self.maple_package = None
        self.excluded = []                # gated modules actually kept out of collection
        self.providers = {}               # Root fixture name -> (module, file)


# ----------------------------------------------------------------------------- pure helpers (unit-tested)
def lanes_required(lane):
    if lane == "all":
        return ("cpu", "device")
    return (lane,) if lane in ("cpu", "device") else ()


def lane_enables(lane, module_lane):
    return module_lane in lanes_required(lane)


def not_selected_for(lane):
    return tuple(rel for rel, module_lane in GATED_MODULES.items() if not lane_enables(lane, module_lane))


def gated_relpath(path, rootpath):
    """The gated rootdir-relative path for `path`, or None for anything else (including directories)."""
    try:
        rel = Path(path).resolve().relative_to(Path(rootpath).resolve()).as_posix()
    except ValueError:
        return None
    return rel if rel in GATED_MODULES else None


def explicit_requests(args, from_command_line, invocation_dir, rootpath):
    """Gated modules named explicitly on the command line (``path`` or ``path::node``)."""
    if not from_command_line:
        return frozenset()
    found = set()
    for arg in args:
        candidate = Path(str(arg).split("::", 1)[0])
        if not candidate.is_absolute():
            candidate = Path(invocation_dir) / candidate
        rel = gated_relpath(candidate, rootpath)
        if rel is not None:
            found.add(rel)
    return frozenset(found)


def _missing_files(root, required):
    return tuple(rel for rel in required if not (root / rel).is_file())


def validate_maple_root(declared, lane, imported_maple_init):
    """Resolve and check a declared MAPLE repository root for `lane`.

    `imported_maple_init` is the ``__init__.py`` of the ``maple`` package the running interpreter resolves (or
    None when it resolves none). The declared root must own exactly that package: this harness never rebinds
    `maple` to another checkout."""
    if declared is None:
        raise SharedStorageQualificationSetupError(
            f"{OPTION_LANE}={lane} requires {OPTION_MAPLE}=<MAPLE repository root containing src/maple and tests/>. "
            f"See {DOC}.")
    root = Path(declared).expanduser()
    if not root.is_dir():
        raise SharedStorageQualificationSetupError(
            f"{OPTION_MAPLE}={declared!s} does not exist or is not a directory. See {DOC}.")
    root = root.resolve()
    required = tuple(dict.fromkeys(f for part in lanes_required(lane) for f in MAPLE_REQUIRED_FILES[part]))
    missing = _missing_files(root, required)
    if missing:
        raise SharedStorageQualificationSetupError(
            f"{OPTION_MAPLE}={root} is not a MAPLE repository root with the helper test tree the {lane} lane "
            f"needs; missing: {', '.join(missing)}. See {DOC}.")
    expected_package = root / "src" / "maple"
    if imported_maple_init is None:
        raise SharedStorageQualificationSetupError(
            f"no `maple` package resolves in this interpreter; use the MAPLE interpreter whose editable `maple` is "
            f"{expected_package}. See {DOC}.")
    actual_package = Path(imported_maple_init).resolve().parent
    if actual_package != expected_package.resolve():
        raise SharedStorageQualificationSetupError(
            f"{OPTION_MAPLE}={root} does not match the `maple` package this interpreter imports "
            f"({actual_package}); the lane binds only the MAPLE tree that is actually imported. Declare that "
            f"tree's repository root or run the interpreter bound to {root}. See {DOC}.")
    return root


def validate_masy_root(declared):
    if declared is None:
        raise SharedStorageQualificationSetupError(
            f"the device lane requires {OPTION_MASY}=<MASY repository root containing src/masy and tests/native>. "
            f"See {DOC}.")
    root = Path(declared).expanduser()
    if not root.is_dir():
        raise SharedStorageQualificationSetupError(
            f"{OPTION_MASY}={declared!s} does not exist or is not a directory. See {DOC}.")
    root = root.resolve()
    missing = _missing_files(root, MASY_REQUIRED_FILES)
    if missing:
        raise SharedStorageQualificationSetupError(
            f"{OPTION_MASY}={root} is not a MASY repository root with the native fixtures; missing: "
            f"{', '.join(missing)}. See {DOC}.")
    return root


def _spec_locations(spec):
    """Resolved file (regular module/package) or directory locations (namespace package) of a found spec."""
    if spec.origin not in (None, "namespace"):
        return (Path(spec.origin).resolve(),)
    return tuple(Path(p).resolve() for p in (spec.submodule_search_locations or ()))


def refuse_foreign_top_level(names, allowed_root, find_spec=importlib.util.find_spec, modules=None):
    """Refuse when a top-level `name` is already imported or importable from outside `allowed_root`."""
    modules = sys.modules if modules is None else modules
    allowed_root = Path(allowed_root).resolve()
    for name in names:
        module = modules.get(name)
        if module is not None:
            origin = getattr(module, "__file__", None)
            if origin is None or not Path(origin).resolve().is_relative_to(allowed_root):
                raise SharedStorageQualificationSetupError(
                    f"module {name!r} is already imported from {origin}, outside {allowed_root}; the device lane "
                    f"refuses to bind an arbitrary same-named module. See {DOC}.")
        spec = find_spec(name)
        if spec is None:
            continue
        for location in _spec_locations(spec):
            if not location.is_relative_to(allowed_root):
                raise SharedStorageQualificationSetupError(
                    f"another {name!r} is importable from {location}, outside {allowed_root}; refusing the conflict "
                    f"rather than binding an arbitrary same-named module. See {DOC}.")


def check_package_origins(expectations, find_spec=importlib.util.find_spec):
    """`expectations`: dotted name -> expected directory (package) or file (module). Every resolved location
    must be that path; namespace packages must have exactly that one portion. Nothing is imported except
    parent namespace packages, which execute no code."""
    for name, expected in expectations.items():
        expected = Path(expected).resolve()
        try:
            spec = find_spec(name)
        except (ImportError, ValueError) as exc:
            raise SharedStorageQualificationSetupError(
                f"{name!r} cannot be resolved ({exc!r}) although its root was declared. See {DOC}.") from exc
        if spec is None:
            raise SharedStorageQualificationSetupError(
                f"{name!r} does not resolve after binding the declared roots; expected {expected}. See {DOC}.")
        locations = _spec_locations(spec)
        accepted = {expected, expected / "__init__.py"}
        if not locations or any(location not in accepted for location in locations):
            raise SharedStorageQualificationSetupError(
                f"{name!r} resolves to {[str(p) for p in locations]} instead of {expected}; a conflicting or "
                f"unknown root is on sys.path. See {DOC}.")


def not_enabled_message(rel, lane):
    module_lane = GATED_MODULES[rel]
    needs = (f"the actual MAPLE test tree ({', '.join(MAPLE_HELPER_PACKAGES[module_lane])})"
             + (f", the MASY native fixtures ({', '.join(MASY_FIXTURE_MODULES)}) and the Root-issued fixtures "
                f"{', '.join(ROOT_ISSUED_FIXTURES.get(rel, ()))}" if module_lane == "device" else ""))
    roots = f"{OPTION_MAPLE}=<MAPLE root>" + (f" {OPTION_MASY}=<MASY root>" if module_lane == "device" else "")
    return (f"{rel} is a cross-project shared-storage qualification module (lane {module_lane!r}). It was "
            f"requested explicitly while {OPTION_LANE}={lane}, so it was NOT imported, not run and not skipped. "
            f"It needs {needs}. Enable it with {OPTION_LANE}={module_lane} {roots}. See {DOC}.")


def missing_fixture_message(rel, names):
    return (f"{rel} requires the Root-issued metadata fixture(s) {', '.join(names)}, which no explicitly "
            f"registered pytest plugin provides. Supply them from independently qualified CURRENT source/runtime "
            f"contracts through an explicit plugin (`-p <module>` on PYTHONPATH). This harness defines no "
            f"default, placeholder or positive value and does not skip the test. See {DOC}.")


# ----------------------------------------------------------------------------- pytest hooks
def pytest_addoption(parser):
    group = parser.getgroup("shared-storage qualification",
                            "explicit cross-project MAPLE/MASY qualification lane (default: not selected)")
    group.addoption(OPTION_LANE, action="store", default="none", choices=LANES, metavar="LANE",
                    help="Select the cross-project qualification modules: cpu (test_windowed_shared_avalanche), "
                         "device (the GPU shared-device modules; needs MASY and Root-issued fixtures) or all. "
                         f"Default none excludes exactly those modules before import. See {DOC}.")
    group.addoption(OPTION_MAPLE, action="store", default=None, metavar="DIR",
                    help="MAPLE repository root (src/maple + tests/) that the running interpreter's `maple` "
                         "package actually comes from. Required by every lane.")
    group.addoption(OPTION_MASY, action="store", default=None, metavar="DIR",
                    help="MASY repository root (src/masy + tests/native fixtures). Required by the device lane.")


def _state(config):
    state = getattr(config, _STATE_KEY, None)
    if state is None:  # hooks reached before pytest_configure (not expected): behave as lane none
        state = _LaneState("none", frozenset())
        setattr(config, _STATE_KEY, state)
    return state


def _from_command_line(config):
    source = getattr(config, "args_source", None)
    args_enum = getattr(type(config), "ArgsSource", None)
    return source is None or args_enum is None or source == args_enum.ARGS


def pytest_configure(config):
    lane = config.getoption(OPTION_LANE)
    explicit = explicit_requests(config.args, _from_command_line(config), config.invocation_params.dir,
                                 HARNESS_ROOT)
    state = _LaneState(lane, explicit)
    setattr(config, _STATE_KEY, state)
    maple_option = config.getoption(OPTION_MAPLE)
    masy_option = config.getoption(OPTION_MASY)
    if lane == "none":
        if maple_option is not None or masy_option is not None:
            raise SharedStorageQualificationSetupError(
                f"{OPTION_MAPLE}/{OPTION_MASY} were given without enabling a lane; add "
                f"{OPTION_LANE}=cpu|device|all or drop the roots. Nothing was selected. See {DOC}.")
        return
    maple_spec = importlib.util.find_spec("maple")
    imported_init = None if maple_spec is None or maple_spec.origin is None else maple_spec.origin
    state.maple_root = validate_maple_root(maple_option, lane, imported_init)
    state.maple_package = Path(imported_init).resolve().parent
    tests_spec = importlib.util.find_spec("tests")
    if tests_spec is not None and tests_spec.origin not in (None, "namespace"):
        origin = Path(tests_spec.origin).resolve()
        if not origin.is_relative_to(state.maple_root):
            raise SharedStorageQualificationSetupError(
                f"a regular package named `tests` is importable from {origin}; MAPLE's `tests` helpers cannot be "
                f"reached through it. Remove that package from the interpreter path. See {DOC}.")
    expectations = {}
    for part in lanes_required(lane):
        for package in MAPLE_HELPER_PACKAGES[part]:
            expectations[package] = state.maple_root / Path(*package.split("."))
    if "device" in lanes_required(lane):
        state.masy_root = validate_masy_root(masy_option)
        refuse_foreign_top_level(MASY_TOP_LEVEL_NAMES, state.masy_root)
        expectations["masy"] = state.masy_root / "src" / "masy"
        for name in MASY_FIXTURE_MODULES:
            expectations[name] = state.masy_root / "tests" / "native" / f"{name}.py"
    elif masy_option is not None:
        raise SharedStorageQualificationSetupError(
            f"{OPTION_MASY} is only used by the device lane; the cpu lane does not bind MASY. See {DOC}.")
    # Append (never prepend): the declared roots must not shadow SYRUP, MAPLE `src` or third-party modules.
    for entry in _lane_sys_path_entries(state):
        if entry not in sys.path:
            sys.path.append(entry)
    importlib.invalidate_caches()
    check_package_origins(expectations)


def _lane_sys_path_entries(state):
    entries = [str(state.maple_root)]
    if state.masy_root is not None:
        entries.extend((str(state.masy_root / "src"), str(state.masy_root / "tests" / "native")))
    return entries


def pytest_ignore_collect(collection_path, config):
    rel = gated_relpath(collection_path, HARNESS_ROOT)
    if rel is None:
        return None
    state = _state(config)
    if lane_enables(state.lane, GATED_MODULES[rel]):
        return None
    if rel not in state.excluded:
        state.excluded.append(rel)
    return True


class _GatedQualificationModule(pytest.Module):
    """Stands in for an explicitly named gated module when its lane is off: errors instead of importing."""

    def collect(self):
        rel = gated_relpath(self.path, HARNESS_ROOT)
        raise self.CollectError(not_enabled_message(rel, _state(self.config).lane))


@pytest.hookimpl(tryfirst=True)
def pytest_pycollect_makemodule(module_path, parent):
    rel = gated_relpath(module_path, HARNESS_ROOT)
    if rel is None or lane_enables(_state(parent.config).lane, GATED_MODULES[rel]):
        return None
    return _GatedQualificationModule.from_parent(parent, path=module_path)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    # tryfirst: the actionable message must precede pytest's own "fixture not found" and any device fixture setup.
    rel = gated_relpath(item.path, HARNESS_ROOT)
    if rel is None:
        return
    required = tuple(name for name in ROOT_ISSUED_FIXTURES.get(rel, ()) if name in item.fixturenames)
    if not required:
        return
    info = getattr(item, "_fixtureinfo", None)
    name2defs = getattr(info, "name2fixturedefs", {}) or {}
    missing = tuple(name for name in required if not name2defs.get(name))
    if missing:
        pytest.fail(missing_fixture_message(rel, missing), pytrace=False)
    state = _state(item.config)
    rootpath = HARNESS_ROOT  # the provider exclusion is the true SYRUP tree, not the configurable rootdir
    for name in required:
        func = getattr(name2defs[name][-1], "func", None)
        module_name = getattr(func, "__module__", None)
        file = Path(getattr(getattr(func, "__code__", None), "co_filename", "") or "")
        module = sys.modules.get(module_name) if module_name else None
        registered = module is not None and item.config.pluginmanager.is_registered(module)
        inside_tests = file.is_absolute() and file.resolve().is_relative_to(rootpath / "tests")
        is_root_conftest = file.is_absolute() and file.resolve() == (rootpath / "conftest.py").resolve()
        if not registered or inside_tests or is_root_conftest:
            pytest.fail(
                f"{rel}: the Root-issued fixture {name!r} is defined in {module_name} ({file}), which is not an "
                f"explicitly registered plugin outside the SYRUP test tree. Supply it with `-p <module>` from "
                f"independently qualified current contracts. See {DOC}.", pytrace=False)
        state.providers[name] = (module_name, str(file))


def _lane_lines(state):
    if state.lane == "none":
        lines = ["shared-storage qualification lane: none; NOT selected (not run, not passed, not skipped): "
                 + ", ".join(not_selected_for("none")),
                 (f"  enable with {OPTION_LANE}=cpu|device|all {OPTION_MAPLE}=<MAPLE root> "
                  f"[{OPTION_MASY}=<MASY root>]; see {DOC}")]
    else:
        selected = tuple(rel for rel, module_lane in GATED_MODULES.items() if lane_enables(state.lane, module_lane))
        lines = [f"shared-storage qualification lane: {state.lane}; MAPLE root {state.maple_root} "
                 f"(maple package {state.maple_package})"
                 + (f"; MASY root {state.masy_root}" if state.masy_root is not None else ""),
                 "  selected for collection (collection is not qualification): " + ", ".join(selected)]
        excluded = not_selected_for(state.lane)
        if excluded:
            lines.append("  NOT selected: " + ", ".join(excluded))
    if state.explicit:
        lines.append("  explicitly requested gated modules: " + ", ".join(sorted(state.explicit)))
    return lines


def pytest_report_header(config):
    return _lane_lines(_state(config))


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    state = _state(config)
    terminalreporter.section("shared-storage qualification lane")
    for line in _lane_lines(state):
        terminalreporter.line(line)
    if state.excluded:
        terminalreporter.line("  kept out of collection before import: " + ", ".join(state.excluded))
    for name, (module_name, file) in sorted(state.providers.items()):
        terminalreporter.line(f"  Root-issued fixture {name} provided by plugin {module_name} ({file})")
