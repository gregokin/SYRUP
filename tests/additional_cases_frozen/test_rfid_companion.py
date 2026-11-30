"""Task F: matched RFID_2014 companion preparation, the opt-in RFID audit section, the unrunnable template and the
materializer refusals. Reads root inputs/references read-only; writes only under tmp_path; real MAPLE39 compile of the
companion case (no simulation, no GPU). Test recipes below use kind `legacy_file` forcing and the EXISTING recipe's
captured native K only to exercise the audit/compile; they are labelled test fixtures, not runnable companion recipes."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

import prepare_p1 as P1
import prepare_rfid as PR
import os
FIXTURE_ROOT = Path(os.environ.get("SYRUP_FIXTURE_ROOT", str(Path(__file__).resolve().parents[2])))  # external data/artifact root; see docs/additional_mahleran_cases/portable_fixtures.md

ISO = Path(__file__).resolve().parents[2]
ROOT_RFID_CASE = (FIXTURE_ROOT / "src/maple_syrup/rfid_case.py")
HIST_RECIPE = ISO / "cases/rfid/recipe.yaml"
TEMPLATE = ISO / "cases/rfid_companion/recipe.yaml.template"
pytestmark = pytest.mark.skipif(not (P1.DEFAULT_UPSTREAM / "RFID_2014").is_dir(), reason="upstream RFID inputs absent")


@pytest.fixture(scope="module")
def prepared(qualified, tmp_path_factory):
    out = tmp_path_factory.mktemp("rfidprep") / "prepared"
    return out, PR.prepare(out)


COMPANION = {"drainage_map": PR.DRAINAGE_MAP, "flow_routing_solution_method": 5, "sediment_routing_solution_method": 2,
             "ring_scaling": "all_nodata"}


def _test_recipe(tmp_path, prepared_root, *, companion=True, drop=None, extra=None, xml="mahleran_input.xml"):
    raw = yaml.safe_load(HIST_RECIPE.read_text())
    raw["case_name"] = "test_fixture_rfid_companion"
    raw["mahleran"].update(root=str(prepared_root), xml=xml, input_folder="Input/RFID_2014")
    raw["forcing"].update(kind="legacy_file", capture_default_path="unused-in-this-test", capture_expected_sha256=None)
    if companion:
        raw["companion"] = dict(COMPANION)
        if drop:
            raw["companion"].pop(drop)
        if extra:
            raw["companion"].update(extra)
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def test_prepared_companion_declares_every_transform(prepared):
    import prepare_companion as PC
    out, report = prepared
    assert PC.check_prepared(out)["status"] == "verified"
    edits = {e["element"] for e in report["xml_edits"]}
    assert edits == {"input_folder", "output_folder", "rainfall-scaling_map", "drainage-map_map", "use_drainage_map",
                     "flow-routing_solution_method"}
    by = {r["file"]: r for r in report["inputs"]}
    ring = by[PR.SCALING_MAP]["ring_control"]
    assert ring["n_ring_cells"] == 328 and ring["n_ring_cells_changed_to_nodata"] == 4
    assert ring["source_ring_values_changed"] == ["0.9674", "0.9681", "0.9685", "0.9688"]
    from maple_syrup.rfid_case import read_legacy_grid
    _h, src = read_legacy_grid(P1.DEFAULT_REFERENCE / "Input/RFID_2014" / PR.SCALING_SOURCE)
    _h, eff = read_legacy_grid(out / "Input/RFID_2014" / PR.SCALING_MAP)
    assert np.array_equal(src[1:-1, 1:-1], eff[1:-1, 1:-1])  # active weights untouched
    hd, drain = read_legacy_grid(out / "Input/RFID_2014" / PR.DRAINAGE_MAP)
    hdem, _dem = read_legacy_grid(out / "Input/RFID_2014/rfid_2014_dem.asc")
    assert hd == hdem and np.all(drain == 0.05)
    dem_lines = (out / "Input/RFID_2014/rfid_2014_dem.asc").read_text().split("\n")[:6]
    assert (out / "Input/RFID_2014" / PR.DRAINAGE_MAP).read_text().split("\n")[:6] == dem_lines
    assert {"calib.dat", PR.PRESERVED_XML} <= set(by) and by["rfid_2014_rainfall.dat"]["rainfall"]["n_intervals"] == 46
    assert PR.MALFORMED_XML in report["excluded"]
    assert report["build"]["name"] == P1.DEFAULT_CAPTURE_BUILD == "capture_local_rain"
    assert report["build"]["executable_sha256"] == P1.BUILDS[P1.DEFAULT_CAPTURE_BUILD]["executable_sha256"]
    assert report["build"]["executable_sha256"] != P1.BUILDS["capture_7i"]["executable_sha256"]  # not the old capture
    assert P1.sha(out / P1.CORRECTED_INFILT_PATH) == P1.CORRECTED_INFILT_SHA256 == report["build"]["infilt_for_sha256"]


def test_prepare_refusals(prepared, tmp_path):
    out, _ = prepared
    with pytest.raises(P1.PrepareError, match="exists"):
        PR.prepare(out)
    with pytest.raises(P1.PrepareError):
        PR.effective_xml((P1.DEFAULT_REFERENCE / "Input/RFID_2014" / PR.MALFORMED_XML).read_bytes())
    copy = tmp_path / "source"
    shutil.copytree(P1.DEFAULT_UPSTREAM / "RFID_2014", copy / "RFID_2014")
    target = copy / "RFID_2014/rfid_2014_dem.asc"
    target.write_bytes(target.read_bytes() + b"0")
    with pytest.raises(P1.PrepareError, match="changed"):
        PR.plan(copy, P1.DEFAULT_MANIFEST, P1.DEFAULT_REFERENCE)


def test_template_is_not_runnable_and_companion_keys_are_strict(prepared, tmp_path):
    from maple_syrup.case_import import Plot1ImportError
    from maple_syrup.rfid_case import load_rfid_recipe
    with pytest.raises(Plot1ImportError, match="schema"):
        load_rfid_recipe(TEMPLATE)
    out, _ = prepared
    for kwargs, msg in (({"drop": "ring_scaling"}, "exactly the keys"), ({"extra": {"surprise": 1}}, "exactly the keys"),
                        ({"extra": {"flow_routing_solution_method": 2}}, "must be 5"),
                        ({"extra": {"sediment_routing_solution_method": 1}}, "must be 2"),
                        ({"extra": {"sediment_routing_solution_method": 3}}, "must be 2"),
                        ({"extra": {"ring_scaling": "keep"}}, "all_nodata"),
                        ({"extra": {"drainage_map": "../x.asc"}}, "plain file name")):
        d = tmp_path / str(abs(hash(msg + str(kwargs))))
        d.mkdir()
        with pytest.raises(Plot1ImportError, match=msg):
            load_rfid_recipe(_test_recipe(d, out, **kwargs))


# IMMUTABLE baseline: src/maple_syrup/rfid_case.py at SYRUP deb60c29834a4aad0bf8cb4cfbb611fc28ebe090 (sha256 recorded in the
# task baseline.json; git blob 42609b99ea996cc534f15068da6a8d6723da05e4). The receipt digests below were produced ONCE from
# that file on cases/rfid/recipe.yaml and are fixed here, so the regression never compares the candidate with itself.
BASELINE_RFID_CASE_SHA256 = "e7c7a60f8451941c1601f69389ebfcf324320516a9a3c985aa329802b83677bd"
BASELINE_GIT_BLOB_SHA1 = "42609b99ea996cc534f15068da6a8d6723da05e4"
BASELINE_REPORT_DIGEST = "b0e64f56526424f358602900d56c50d6b99aa783c807860f9fd6552583b725cd"
BASELINE_FIELDS_DIGEST = "ded119e5f416dd31e13ec5040a7d7de0a1b97a98ef759736f5a89232f826563d"


def default_audit_digests(module, case_dir):
    """(normalized report digest, sidecar-array digest) of the DEFAULT historical RFID audit. Normalization replaces
    only the run-specific case directory and the repository prefix of the recipe path."""
    import hashlib
    audit = module.audit_rfid(module.load_rfid_recipe(HIST_RECIPE), case_dir)
    text = json.dumps(module._json_safe(audit.report), sort_keys=True)
    text = text.replace(str(case_dir), "<CASE>").replace(str(ISO), "<REPO>")
    fields = hashlib.sha256()
    for name in sorted(audit.fields):
        a = np.ascontiguousarray(audit.fields[name])
        fields.update(f"{name}|{a.dtype.str}|{a.shape}|".encode() + a.tobytes())
    return hashlib.sha256(text.encode()).hexdigest(), fields.hexdigest(), audit


def test_default_historical_audit_matches_the_fixed_deb60c2_receipt(qualified, tmp_path):
    import maple_syrup.rfid_case as candidate
    report_digest, fields_digest, audit = default_audit_digests(candidate, tmp_path / "case")
    assert "companion" not in audit.report
    assert (report_digest, fields_digest) == (BASELINE_REPORT_DIGEST, BASELINE_FIELDS_DIGEST)


@pytest.mark.skipif(not ROOT_RFID_CASE.is_file(), reason="root rfid_case absent")
def test_receipt_provenance_from_the_hash_verified_baseline_file(qualified, tmp_path):
    """Re-derives the receipt from root's file ONLY while it is still the deb60c2 blob (fixed hash); otherwise skipped
    (after adoption the fixed receipt above is the authority)."""
    import hashlib
    data = ROOT_RFID_CASE.read_bytes()
    if hashlib.sha256(data).hexdigest() != BASELINE_RFID_CASE_SHA256:
        pytest.skip("root rfid_case.py is no longer the deb60c2 baseline blob; the fixed receipt is authoritative")
    assert hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest() == BASELINE_GIT_BLOB_SHA1
    spec = importlib.util.spec_from_file_location("deb60c2_rfid_case_baseline", ROOT_RFID_CASE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        report_digest, fields_digest, _ = default_audit_digests(module, tmp_path / "case")
    finally:
        sys.modules.pop(spec.name, None)
    assert (report_digest, fields_digest) == (BASELINE_REPORT_DIGEST, BASELINE_FIELDS_DIGEST)


def test_companion_recipe_against_historical_xml_is_refused(tmp_path):
    """A companion declaration over the HISTORICAL XML (use_drainage_map false, method 2) is refused, not relabelled."""
    from maple_syrup.case_import import Plot1ImportError
    from maple_syrup.rfid_case import audit_rfid, load_rfid_recipe
    path = _test_recipe(tmp_path, P1.DEFAULT_REFERENCE, xml="Input/RFID_2014/mahleran_input.xml")
    with pytest.raises(Plot1ImportError, match="use_drainage_map"):
        audit_rfid(load_rfid_recipe(path), tmp_path / "c")


def test_drainage_map_without_companion_and_invalid_map_values_refused(prepared, tmp_path):
    from maple_syrup.case_import import Plot1ImportError
    from maple_syrup.rfid_case import audit_rfid, load_rfid_recipe
    out, _ = prepared
    with pytest.raises(Plot1ImportError, match="declare and validate"):
        audit_rfid(load_rfid_recipe(_test_recipe(tmp_path, out, companion=False)), tmp_path / "a")
    bad = tmp_path / "badprep"
    shutil.copytree(out / "Input", bad / "Input")
    shutil.copy2(out / "mahleran_input.xml", bad / "mahleran_input.xml")
    m = bad / "Input/RFID_2014" / PR.DRAINAGE_MAP
    m.write_text(m.read_text().replace("\n0.05\n", "\n0.06\n", 3000))
    d = tmp_path / "r2"
    d.mkdir()
    with pytest.raises(Plot1ImportError, match="not exactly the intended"):
        audit_rfid(load_rfid_recipe(_test_recipe(d, bad)), tmp_path / "b")


def test_companion_audit_compile_and_verify_with_real_maple(prepared, qualified, tmp_path):
    from maple_syrup.rfid_case import generate_rfid_case, load_rfid_recipe, rfid_routing_graph, verify_rfid_case
    out, _ = prepared
    recipe_dir = tmp_path / "recipe"  # the existing guard refuses a case written inside the recipe's directory
    recipe_dir.mkdir()
    recipe = load_rfid_recipe(_test_recipe(recipe_dir, out))
    result = generate_rfid_case(recipe, tmp_path / "case", expected_maple_root=qualified["expected_maple_root"])
    assert result["status"] == "ok"
    v = verify_rfid_case(tmp_path / "case", expected_maple_root=qualified["expected_maple_root"])
    r = v.report
    assert r["grid"]["n_active"] == 5697 and r["terrain"]["n_pit_storage"] == 26
    assert r["companion"]["drainage_map"]["active_value"] == 0.05 and r["companion"]["ring_scaling"]["all_nodata"]
    assert r["legacy_options"]["settings"]["native_flow_routing_solution_method"] == 5
    assert r["legacy_options"]["settings"]["sediment_routing_solution_method"] == 2
    assert PR.DRAINAGE_MAP in r["staged_sources"]
    hyd = r["hydrology"]
    assert not any("overwrote the suction" in s for s in hyd["departures_from_native_setup"])
    assert any("EFFECTIVE native values" in s for s in hyd["effective_native_inputs"])
    assert "method 2" not in " ".join(hyd["departures_from_native_setup"])
    assert r["terrain"]["native_ring_scaling_at_outlet_receiver"] == -9999.0
    assert r["not_done"][0].startswith("IMPORT ONLY: no sediment transport / splash / erosion")
    assert not any("dry splash" in s for s in r["not_done"])  # no executable claim from a recipe flag
    graph = rfid_routing_graph(v.fields, r)
    assert int(np.sum(graph.pit_storage)) == 26 and int(graph.outlet.sum()) == 1


@pytest.mark.parametrize("flag", ["use_suction_map", "use_final_infiltration_map", "use_friction_factor_map"])
def test_companion_refuses_map_modes_that_contradict_its_constant_hydrology(prepared, tmp_path, flag):
    from maple_syrup.case_import import Plot1ImportError
    from maple_syrup.rfid_case import audit_rfid, load_rfid_recipe
    out, _ = prepared
    bad = tmp_path / "prep"
    shutil.copytree(out / "Input", bad / "Input")
    xml = (out / "mahleran_input.xml").read_text()
    assert xml.count(f'<{flag} value="false" />') == 1
    (bad / "mahleran_input.xml").write_text(xml.replace(f'<{flag} value="false" />', f'<{flag} value="true" />'))
    d = tmp_path / "r"
    d.mkdir()
    with pytest.raises(Plot1ImportError, match=f"{flag} = 'true'"):
        audit_rfid(load_rfid_recipe(_test_recipe(d, bad)), tmp_path / "c")


def _synthetic_closed_run(prepared_root, run, executable_sha256=None):
    """NEGATIVE-TEST FIXTURE ONLY: a run directory with the prepared inputs and a self-consistent but SYNTHETIC
    execution.json and dummy capture files. It is never accepted (the dummy capture cannot parse); it exists so each
    tamper below is refused at the input/output verification it targets. The recorded executable defaults to the
    corrected pinned capture build (never a historical one), so the build guard is reached only when a test asks."""
    import hashlib
    if executable_sha256 is None:
        executable_sha256 = P1.BUILDS[P1.DEFAULT_CAPTURE_BUILD]["executable_sha256"]
    shutil.copytree(prepared_root / "Input", run / "Input")
    shutil.copy2(prepared_root / "mahleran_input.xml", run / "mahleran_input.xml")
    (run / "Output").mkdir()
    for name in ("syrup_hydro_static.txt", "syrup_hydro_steps.txt", "syrup_hydro_final.txt"):
        (run / "Output" / name).write_text("SYNTHETIC NEGATIVE FIXTURE\n")
    h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    inputs = {str(p.relative_to(run)): h(p) for p in sorted(run.rglob("*")) if p.is_file() and p.parts[-2] != "Output"}
    outputs = {str(p.relative_to(run)): {"sha256": h(p), "bytes": p.stat().st_size}
               for p in sorted((run / "Output").iterdir())}
    record = {"status": "program_completed_pending_output_audit", "returncode": 0, "completion_marker": True,
              "input_unchanged": True, "prepared_unchanged": True, "reference_unchanged": True,
              "executable_sha256": executable_sha256, "input_sha256": inputs,
              "outputs": outputs}
    (run / "execution.json").write_text(json.dumps(record))
    return record


@pytest.mark.parametrize("tamper,msg", [
    ("drainage_map", "rfid_2014_drainage_const.asc is missing or no longer matches"),
    ("xml", "mahleran_input.xml is missing or no longer matches"),
    ("missing_xml", "mahleran_input.xml is missing or no longer matches"),
    ("unrecorded_input", "unrecorded input files"),
    ("capture_not_recorded", "is not among the recorded outputs"),
    ("recorded_extra_input", "records inputs that are not the prepared companion's"),
])
def test_materializer_freshly_verifies_the_run_inputs(prepared, tmp_path, tamper, msg):
    import materialize_rfid_recipe as M
    out, _ = prepared
    run = tmp_path / "run"
    record = _synthetic_closed_run(out, run)
    if tamper == "drainage_map":
        p = run / "Input/RFID_2014" / PR.DRAINAGE_MAP
        p.write_text(p.read_text().replace("\n0.05\n", "\n0.06\n", 1))
    elif tamper == "xml":
        (run / "mahleran_input.xml").write_text((run / "mahleran_input.xml").read_text() + " ")
    elif tamper == "missing_xml":
        (run / "mahleran_input.xml").unlink()
    elif tamper == "unrecorded_input":
        (run / "Input/RFID_2014/extra.asc").write_text("x")
    elif tamper == "recorded_extra_input":
        import hashlib
        (run / "Input/RFID_2014/extra.asc").write_text("x")
        record["input_sha256"]["Input/RFID_2014/extra.asc"] = hashlib.sha256(b"x").hexdigest()
        (run / "execution.json").write_text(json.dumps(record))
    else:
        del record["outputs"]["Output/syrup_hydro_steps.txt"]
        (run / "execution.json").write_text(json.dumps(record))
    with pytest.raises(P1.PrepareError, match=msg):
        M.materialize(TEMPLATE, out, run, tmp_path / "recipe.yaml")
    assert not (tmp_path / "recipe.yaml").exists()


def test_materializer_refuses_a_run_of_the_historical_uncorrected_capture_build(prepared, tmp_path):
    """A run whose execution.json records the OLD capture_7i executable passes the input/output re-hashing (synthetic
    closed fixture) and is then refused by the corrected-build guard; nothing is written."""
    import materialize_rfid_recipe as M
    out, _ = prepared
    run = tmp_path / "run"
    _synthetic_closed_run(out, run, executable_sha256=P1.BUILDS["capture_7i"]["executable_sha256"])
    with pytest.raises(P1.PrepareError, match="is not the corrected pinned capture build .*capture_local_rain"):
        M.materialize(TEMPLATE, out, run, tmp_path / "recipe.yaml")
    assert not (tmp_path / "recipe.yaml").exists()


def test_materializer_refuses_a_companion_prepared_against_the_historical_capture(prepared, tmp_path):
    """A prepared manifest naming capture_7i (the former default) is refused by name, before the run executable is
    even compared, and no historical capture is substituted."""
    import materialize_rfid_recipe as M
    out, _ = prepared
    copy = tmp_path / "prep"
    shutil.copytree(out, copy)
    manifest_path = copy / "benchmark_manifest.json"
    m = json.loads(manifest_path.read_text())
    m["build"] = {**m["build"], "name": "capture_7i", "executable_sha256": P1.BUILDS["capture_7i"]["executable_sha256"]}
    manifest_path.write_text(json.dumps(m))
    run = tmp_path / "run"
    _synthetic_closed_run(copy, run, executable_sha256=P1.BUILDS["capture_7i"]["executable_sha256"])
    with pytest.raises(P1.PrepareError, match="built against 'capture_7i', not the corrected pinned capture build"):
        M.materialize(TEMPLATE, copy, run, tmp_path / "recipe.yaml")
    assert not (tmp_path / "recipe.yaml").exists()


def test_materializer_refuses_without_a_closed_real_capture(prepared, tmp_path):
    import materialize_rfid_recipe as M
    out, _ = prepared
    run = tmp_path / "run"
    run.mkdir()
    (run / "execution.json").write_text(json.dumps({"status": "failed", "returncode": 1}))
    with pytest.raises(P1.PrepareError, match="native capture run refused: CompareError: .* did not complete"):
        M.materialize(TEMPLATE, out, run, tmp_path / "recipe.yaml")
    assert not (tmp_path / "recipe.yaml").exists()
    with pytest.raises(P1.PrepareError, match="NEW recipe path"):
        existing = tmp_path / "exists.yaml"
        existing.write_text("x")
        M.materialize(TEMPLATE, out, run, existing)
