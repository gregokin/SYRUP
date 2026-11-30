"""Corrected-build admission for NEW native case preparations (2026-10-28, author-confirmed infilt.for:71 typo).

Real objects only: the two corrected pinned builds (exact manifests, executables, all 95 sources) and the three
historical builds (read-only identities). Every preparation writes only under tmp_path; no Fortran, storm or GPU is
run. Negative cases prove that an explicit historical build is refused BEFORE any output directory exists, through
both the Python API and the CLI of all five preparation entry points (P1, P2/P3/P4 companions, Abbott, Wise, RFID)."""

from __future__ import annotations

import json
from pathlib import Path

import prepare_abbott as PA
import prepare_companion as PC
import prepare_p1 as P1
import prepare_rfid as PR
import prepare_wise as PW
import pytest

ROOT = Path(__file__).resolve().parents[2]
PINS_JSON = ROOT / "agent_handoffs/tasks/mahleran_fixed_reference_policy_20261028/corrected_build_pins.json"
EXPECTED_PINS = {  # the task's corrected_build_pins.json, fixed here so the test never compares the pins with themselves
    "ledger_local_rain": {"build_dir": "outputs/additional_mahleran_cases/wise_local_rain_index_fix/build_ledger",
                          "build_json_sha256": "f0917640a5de3afbae70c8bc2fcf898ca16a86c78073199ab44f80991b69fef7",
                          "executable_sha256": "0d6f8533af47b62c7a5accd58d975d7d1e6e98cedc95317a118183bd04a620c6"},
    "capture_local_rain": {"build_dir": "outputs/additional_mahleran_cases/wise_local_rain_index_fix/build_capture",
                           "build_json_sha256": "a9c490f34f9759b113dcc60b33a4965b0ba75e249186141565ed8916341ba2bc",
                           "executable_sha256": "be955c9122d6f06a02888a88d427aea779e0fe746a696d14ec727e0393c69d29"},
}
UNCORRECTED_INFILT_SHA256 = "f67ae7a741be20d80ce041a4510cf65abe66993409e2b6974b857f713f279b8e"  # v1.2.3 r2(i, 2)
HISTORICAL = ("ledger_v3", "capture_7i", "checked_linux")

# Pure source/policy controls (no data, never skip) are unmarked. Controls that read the archived corrected/historical
# builds, upstream inputs or the MAHLERAN reference carry `needs_data` (explicit missing-data reason).
needs_data = pytest.mark.skipif(
    not all((P1.BUILDS[n]["build"] / "build.json").is_file() for n in P1.BUILDS)
    or not (P1.DEFAULT_MANIFEST.is_file() and (P1.DEFAULT_REFERENCE / "mahleran_input.xml").is_file()),
    reason="archival data absent: set SYRUP_FIXTURE_ROOT (pinned builds, upstream manifest) and SYRUP_MAHLERAN_REFERENCE; "
           "see docs/additional_mahleran_cases/portable_fixtures.md")


# ----------------------------------------------------------------------------- pins and admission
def test_defaults_and_partition_of_build_names():
    assert P1.DEFAULT_LEDGER_BUILD == "ledger_local_rain" and P1.DEFAULT_CAPTURE_BUILD == "capture_local_rain"
    assert P1.CURRENT_BUILDS == {"ledger_local_rain", "capture_local_rain"}
    assert P1.HISTORICAL_BUILDS == set(HISTORICAL) and set(P1.BUILDS) == P1.CURRENT_BUILDS | P1.HISTORICAL_BUILDS
    assert P1.LOCAL_RAIN_INDEX_PATCH.is_file()
    patch = P1.LOCAL_RAIN_INDEX_PATCH.read_text()
    assert "-                      if (r2 (i, 2).gt.0.0) then" in patch and "+                      if (r2 (i, j).gt.0.0) then" in patch


@needs_data
@pytest.mark.parametrize("name", sorted(EXPECTED_PINS))
def test_corrected_builds_exact_manifest_executable_and_all_95_sources(name):
    pin = P1.BUILDS[name]
    want = EXPECTED_PINS[name]
    assert pin["build"] == P1.SYRUP_ROOT / want["build_dir"]
    assert pin["build_json_sha256"] == want["build_json_sha256"] and pin["executable_sha256"] == want["executable_sha256"]
    if PINS_JSON.is_file():  # cross-check with the task's authoritative pin file when present
        task = json.loads(PINS_JSON.read_text())[name.split("_")[0]]
        assert (Path(task["build_dir"]), task["build_json_sha256"], task["executable_sha256"]) == \
            (pin["build"], pin["build_json_sha256"], pin["executable_sha256"])
    pin2, info, source_root = P1.verify_current_build(name)
    assert pin2 is pin
    assert P1.sha(pin["build"] / "build.json") == want["build_json_sha256"]
    assert P1.sha(pin["build"] / "mahleran") == want["executable_sha256"] == info["executable_sha256"]
    assert info["status"] == "built" and len(info["source_sha256"]) == 95
    assert all(P1.sha(source_root / n) == h for n, h in info["source_sha256"].items())
    assert info["source_sha256"][P1.CORRECTED_INFILT_PATH] == P1.CORRECTED_INFILT_SHA256
    assert P1.sha(source_root / P1.CORRECTED_INFILT_PATH) == P1.CORRECTED_INFILT_SHA256
    text = (source_root / P1.CORRECTED_INFILT_PATH).read_text(encoding="latin-1").split("\n")
    assert "r2 (i, j)" in text[70] and "r2 (i, 2)" not in text[70]  # line 71
    rec = P1.current_build_record(name, pin, info, source_root)
    assert rec["name"] == name and rec["n_sources"] == 95 and rec["infilt_for_sha256"] == P1.CORRECTED_INFILT_SHA256
    assert "r2(i, 2) -> r2(i, j)" in rec["local_rain_index_correction"]


@needs_data
@pytest.mark.parametrize("name", HISTORICAL)
def test_historical_builds_stay_read_only_identities_but_are_refused_for_preparation(name):
    pin, info, source_root = P1.verify_build(name)  # read-only inspection of old metadata still works
    assert len(info["source_sha256"]) == 95
    assert info["source_sha256"][P1.CORRECTED_INFILT_PATH] == UNCORRECTED_INFILT_SHA256  # identity NOT rebound
    with pytest.raises(P1.PrepareError, match="HISTORICAL build compiled from the uncorrected infilt.for"):
        P1.verify_current_build(name)
    with pytest.raises(P1.PrepareError, match="did not pass verify_current_build"):
        P1.current_build_record(name, pin, info, source_root)


def test_unknown_build_is_refused_by_admission():
    with pytest.raises(P1.PrepareError, match="unknown build"):
        P1.verify_current_build("nope")


@needs_data
def test_infilt_guard_is_independent_of_the_name_allow_list(monkeypatch):
    """Even if a historical name were (wrongly) listed as current, its uncorrected infilt.for is refused."""
    monkeypatch.setattr(P1, "CURRENT_BUILDS", frozenset(P1.CURRENT_BUILDS | {"ledger_v3"}))
    with pytest.raises(P1.PrepareError, match="not the corrected .*refusing to prepare with an uncorrected build"):
        P1.verify_current_build("ledger_v3")


@needs_data
def test_changed_corrected_source_is_a_setup_failure_not_a_fallback(monkeypatch, tmp_path):
    """A corrected build whose source tree no longer carries the corrected infilt.for is refused outright."""
    import shutil
    name = P1.DEFAULT_LEDGER_BUILD
    pin, info, source_root = P1.verify_current_build(name)
    fake_build = tmp_path / "build"
    fake_build.mkdir()
    shutil.copy2(pin["build"] / "mahleran", fake_build / "mahleran")
    fake_source = tmp_path / "source"
    for rel in info["source_sha256"]:
        (fake_source / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_root / rel, fake_source / rel)
    # the "corrected" tree silently reverted to the uncorrected line 71
    target = fake_source / P1.CORRECTED_INFILT_PATH
    target.write_bytes(target.read_bytes().replace(b"r2 (i, j)", b"r2 (i, 2)", 1))
    assert P1.sha(target) == UNCORRECTED_INFILT_SHA256
    receipt = dict(info, source_root=str(fake_source))
    receipt["source_sha256"] = dict(info["source_sha256"], **{P1.CORRECTED_INFILT_PATH: UNCORRECTED_INFILT_SHA256})
    (fake_build / "build.json").write_text(json.dumps(receipt))
    fake_pin = dict(pin, build=fake_build, build_json_sha256=P1.sha(fake_build / "build.json"))
    monkeypatch.setitem(P1.BUILDS, name, fake_pin)
    with pytest.raises(P1.PrepareError, match="refusing to prepare with an uncorrected build"):
        P1.verify_current_build(name)
    for path in (tmp_path / "p1", tmp_path / "ab"):
        with pytest.raises(P1.PrepareError, match="uncorrected build"):
            P1.prepare(path)
        assert not path.exists()


# ----------------------------------------------------------------------------- the five preparation entry points
API = {
    "p1": lambda out, build: P1.prepare(out, build),
    "p3": lambda out, build: PC.prepare("input_p3", out, build),
    "p4": lambda out, build: PC.prepare("input_p4", out, build),
    "p2": lambda out, build: PC.prepare("input_p2", out, build),
    "abbott": lambda out, build: PA.prepare(out, build),
    "wise": lambda out, build: PW.prepare(out, build),
    "rfid": lambda out, build: PR.prepare(out, build),
}
CLI = {
    "p1": lambda out, build: P1.main(["--output", str(out)] + build),
    "p3": lambda out, build: PC.main(["--case", "input_p3", "--output", str(out)] + build),
    "p4": lambda out, build: PC.main(["--case", "input_p4", "--output", str(out)] + build),
    "p2": lambda out, build: PC.main(["--case", "input_p2", "--output", str(out)] + build),
    "abbott": lambda out, build: PA.main(["--output", str(out)] + build),
    "wise": lambda out, build: PW.main(["--output", str(out)] + build),
    "rfid": lambda out, build: PR.main(["--output", str(out)] + build),
}
DEFAULT_FOR = {"rfid": P1.DEFAULT_CAPTURE_BUILD}
needs_p2 = pytest.mark.skipif(not (PC.SUPPLEMENTS["input_p2"]["root"] / "source_manifest.json").is_file(),
                              reason="p2 supplement not present")


def _p2(param):
    return pytest.param(param, marks=needs_p2) if param == "p2" else param


@pytest.mark.parametrize("entry", [_p2(k) for k in API])
@pytest.mark.parametrize("old", HISTORICAL)
def test_explicit_historical_build_is_refused_before_any_output_api(entry, old, tmp_path):
    out = tmp_path / "never" / "prepared"
    with pytest.raises(P1.PrepareError, match="HISTORICAL build compiled from the uncorrected infilt.for"):
        API[entry](out, old)
    assert not out.exists() and not out.parent.exists() and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("entry", [_p2(k) for k in CLI])
def test_explicit_historical_build_is_refused_before_any_output_cli(entry, tmp_path, capsys):
    old = "capture_7i" if entry == "rfid" else "ledger_v3"  # the former defaults of these entry points
    out = tmp_path / "never" / "prepared"
    assert CLI[entry](out, ["--build", old]) == 1
    err = capsys.readouterr().err
    assert "refused" in err and "HISTORICAL build compiled from the uncorrected infilt.for" in err
    assert not out.exists() and not out.parent.exists() and list(tmp_path.iterdir()) == []


@needs_data
@pytest.mark.parametrize("entry", [_p2(k) for k in CLI])
def test_cli_default_prepares_with_the_corrected_pinned_source(entry, tmp_path, capsys):
    """Each entry point's CLI, with NO --build, stages the corrected build's 95 sources and records the pin."""
    want = DEFAULT_FOR.get(entry, P1.DEFAULT_LEDGER_BUILD)
    out = tmp_path / "prepared"
    assert CLI[entry](out, []) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["build"]["name"] == want and printed["build"]["infilt_for_sha256"] == P1.CORRECTED_INFILT_SHA256
    manifest = json.loads((out / "benchmark_manifest.json").read_text())
    build = manifest["build"]
    pin = P1.BUILDS[want]
    assert build["name"] == want and build["dir"] == str(pin["build"])
    assert build["executable_sha256"] == pin["executable_sha256"] == EXPECTED_PINS[want]["executable_sha256"]
    assert build["build_json_sha256"] == pin["build_json_sha256"] and build["n_sources"] == 95
    assert build["source_root"] == json.loads((pin["build"] / "build.json").read_text())["source_root"]
    assert "r2(i, 2) -> r2(i, j)" in build["local_rain_index_correction"]
    info = json.loads((pin["build"] / "build.json").read_text())
    assert all(P1.sha(out / n) == h for n, h in info["source_sha256"].items())
    assert P1.sha(out / P1.CORRECTED_INFILT_PATH) == P1.CORRECTED_INFILT_SHA256
    assert (out / "Output").is_dir() and not any((out / "Output").iterdir())
    if entry != "p1":
        assert PC.check_prepared(out)["status"] == "verified"
    if entry == "abbott":
        assert PA.check_prepared(out)["n_build_sources_verified"] == 95
    if entry == "wise":
        assert PW.check_prepared(out)["n_build_sources_verified"] == 95


def test_api_default_arguments_are_the_corrected_builds():
    import inspect
    for fn, want in ((P1.prepare, P1.DEFAULT_LEDGER_BUILD), (PC.prepare, P1.DEFAULT_LEDGER_BUILD),
                     (PA.prepare, P1.DEFAULT_LEDGER_BUILD), (PW.prepare, P1.DEFAULT_LEDGER_BUILD),
                     (PR.prepare, P1.DEFAULT_CAPTURE_BUILD)):
        assert inspect.signature(fn).parameters["build_name"].default == want, fn.__module__


# ----------------------------------------------------------------------------- code root / data root separation (pure)
def test_patch_is_read_from_the_code_checkout_not_the_external_fixture_root():
    assert P1.CODE_ROOT == Path(P1.__file__).resolve().parents[2] == ROOT
    assert P1.LOCAL_RAIN_INDEX_PATCH == P1.CODE_ROOT / "benchmarks/additional_cases/patches/mahleran_local_rain_index.patch"
    assert P1.LOCAL_RAIN_INDEX_PATCH.is_file()
    assert P1.SYRUP_ROOT == P1.FIXTURE_ROOT
    assert (P1.CODE_ROOT / "cases") in P1.CASE_TREES and (P1.FIXTURE_ROOT / "cases") in P1.CASE_TREES


def test_fixture_root_env_redirects_data_and_builds_but_not_code(tmp_path, monkeypatch):
    import importlib.util
    monkeypatch.setenv("SYRUP_FIXTURE_ROOT", str(tmp_path))
    spec = importlib.util.spec_from_file_location("prepare_p1_envcheck", P1.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.FIXTURE_ROOT == tmp_path.resolve() and mod.CODE_ROOT == P1.CODE_ROOT
    assert mod.DEFAULT_UPSTREAM == tmp_path.resolve() / "cases/mahleran_inputs/source"
    assert all(str(p["build"]).startswith(str(tmp_path.resolve())) for p in mod.BUILDS.values())
    assert mod.LOCAL_RAIN_INDEX_PATCH == P1.LOCAL_RAIN_INDEX_PATCH  # code stays in the actual checkout
    assert set(mod.CASE_TREES) == {P1.CODE_ROOT / "cases", tmp_path.resolve() / "cases"}


def test_unknown_build_refusal_needs_no_data_and_writes_nothing(tmp_path):
    out = tmp_path / "never"
    with pytest.raises(P1.PrepareError):
        P1.prepare(out, "nope")
    assert not out.exists()
