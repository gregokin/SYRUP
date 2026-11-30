"""input_p3/input_p4 standardized modern-XML companions: declared edits only, native rainfall-format
normalization with value preservation, identity guards, strict Plot1 importer/routing acceptance and SYRUP
sediment-parameter acceptance. Reads real inputs read-only; writes only under tmp_path. No storm is executed."""

from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import prepare_companion as C
import prepare_p1 as P1
import pytest
import os
FIXTURE_ROOT = Path(os.environ.get("SYRUP_FIXTURE_ROOT", str(Path(__file__).resolve().parents[2])))  # external data/artifact root; see docs/additional_mahleran_cases/portable_fixtures.md

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    not (P1.DEFAULT_MANIFEST.is_file() and (P1.DEFAULT_REFERENCE / "mahleran_input.xml").is_file()
         and (P1.BUILDS[P1.DEFAULT_LEDGER_BUILD]["build"] / "build.json").is_file()),
    reason="root SYRUP inputs, MAHLERAN reference or corrected ledger build not present")
CASES = ("input_p3", "input_p4")


@pytest.fixture(scope="module", params=CASES)
def prepared(request, tmp_path_factory):
    out = tmp_path_factory.mktemp(request.param) / "prepared"
    return request.param, out, C.prepare(request.param, out)


def _root_xml():
    return (P1.DEFAULT_REFERENCE / "mahleran_input.xml").read_bytes()


@pytest.mark.parametrize("case", CASES)
def test_effective_xml_selects_plot_files_and_keeps_standardized_settings(case):
    s = C.spec(case)
    xml, edits = C.effective_xml(_root_xml(), case)
    tree, root = ET.fromstring(xml), ET.fromstring(_root_xml())
    assert tree.find("input_folder").get("value") == f"./Input/{case}/"
    assert [tree.find("particle_size_map").find(f"phi_{k}").text for k in range(1, 7)] == s["phi"]
    for tag, key in (("dem", "dem"), ("rainfall_data", "rain"), ("pavement_map", "pave"),
                     ("vegetation-cover_map", "veg_zero")):
        assert tree.find(tag).get("value") == s[key]
    for tag in ("friction_factor_mean", "final_infiltration_rate_mean", "wetting_front_suction_mean",
                "initial_soil_moisture_mean", "soil_thickness", "Raindrop_detachment_a_parameter_size",
                "Raindrop_detachment_b_parameter_size", "Raindrop_detachment_c_parameter_size"):
        assert ET.tostring(tree.find(tag)) == ET.tostring(root.find(tag)), tag
    for tag in ("rainfall-scaling_map", "surface-type_map", "saturated_soil-moisture_map", "stormlength",
                "friction_factor_type", "active_layer_sensitivity", "use_final_infiltration_map"):
        assert tree.find(tag).get("value") == root.find(tag).get("value"), tag
    assert len(edits) == 15
    with pytest.raises(P1.PrepareError, match="unsupported case"):
        C.effective_xml(_root_xml(), "input_p5")  # (was input_p2 before task D added the p2 companion)


def test_rain_normalization_preserves_native_values_and_fixes_p3_layout():
    raw3 = (P1.DEFAULT_UPSTREAM / "input_p3/p3_29_08_06.dat").read_bytes()
    with pytest.raises(P1.PrepareError, match="misread"):
        C.native_rain_records(raw3.replace(b"\r\n", b"\n"))  # v1.2.3 would garble '03:30:00 15.24...'
    data, rec = C.normalize_rain("p3", raw3)
    assert rec["times_padded_to_hh_mm_ss_ss"] == 22 and rec["trailing_blank_records_dropped"] == 1
    start, records = C.native_rain_records(data)
    assert start == 3 * 3600 + 29 * 60 and records[0] == (3 * 3600 + 30 * 60, 15.24) and len(records) == 21
    assert rec["duration_s"] == 1260 and rec["depth_mm"] == pytest.approx(7.366)
    data4, rec4 = C.normalize_rain("p4", (P1.DEFAULT_UPSTREAM / "input_p4/p4_29_07_06.dat").read_bytes())
    assert rec4["times_padded_to_hh_mm_ss_ss"] == 0 and rec4["trailing_blank_records_dropped"] == 1
    assert rec4["n_intervals"] == 46 and rec4["depth_mm"] == pytest.approx(5.842)


def test_rain_normalizer_is_identity_on_executed_p1_file_and_refuses_bad_layouts():
    raw1 = (P1.DEFAULT_UPSTREAM / "input_p1/p1_01_08_06.dat").read_bytes()
    data, rec = C.normalize_rain("p1", raw1)
    assert data == (P1.DEFAULT_REFERENCE / "Input/input_p1/p1_01_08_06.dat").read_bytes()
    assert rec["depth_mm"] == pytest.approx(9.652) and rec["native_parse_of_original"] == "parses as supplied"
    for bad, msg in ((b"00:00:00\n00:01:00 1.0\n\n00:02:00 2.0\n", "blank record inside"),
                     (b"00:00:00\n00:01:00 12345678901\n", "a10"),
                     (b"00:00:00\n0:01:00 1.0\n", "not hh:mm:ss"),
                     (b"00:02:00\n00:01:00 1.0\n", "not increasing")):
        with pytest.raises(P1.PrepareError, match=msg):
            C.normalize_rain("bad", bad)


@pytest.mark.parametrize("case", CASES)
def test_upstream_identity_is_enforced(case, tmp_path):
    shutil.copytree(P1.DEFAULT_UPSTREAM / case, tmp_path / case)
    C.verify_upstream(tmp_path, P1.DEFAULT_MANIFEST, case)
    target = tmp_path / case / C.spec(case)["dem"]
    target.write_bytes(target.read_bytes() + b"0")
    with pytest.raises(P1.PrepareError, match="changed"):
        C.verify_upstream(tmp_path, P1.DEFAULT_MANIFEST, case)


def test_dat_audit_lists_unrepresented_plot_values():
    a4 = C.audit_dat_vs_p1(P1.DEFAULT_UPSTREAM, "input_p4")
    lines = {d["line"]: d["input_p4"] for d in a4["unrepresented_numeric_differences_from_input_p1"]}
    assert lines[28].startswith("7.62") and lines[44].startswith("3.50E-05") and 14 not in lines  # 0.040 == 0.04
    a3 = C.audit_dat_vs_p1(P1.DEFAULT_UPSTREAM, "input_p3")
    assert {d["line"] for d in a3["unrepresented_numeric_differences_from_input_p1"]} >= {22, 27, 28}
    assert "NOT represented" in a3["status"]


def test_prepared_tree_binding_and_tamper_detection(prepared):
    case, out, report = prepared
    assert C.check_prepared(out)["status"] == "verified"
    assert report["build"]["name"] == P1.DEFAULT_LEDGER_BUILD == "ledger_local_rain"
    info = json.loads((P1.BUILDS[P1.DEFAULT_LEDGER_BUILD]["build"] / "build.json").read_text())
    assert all(P1.sha(out / n) == h for n, h in info["source_sha256"].items()) and len(info["source_sha256"]) == 95
    assert P1.sha(out / P1.CORRECTED_INFILT_PATH) == P1.CORRECTED_INFILT_SHA256
    staged = sorted(p.name for p in (out / "Input" / case).iterdir())
    assert staged == sorted(set(P1.referenced_files((out / "mahleran_input.xml").read_bytes()).values()))
    assert not (out / "Input/input_p1").exists() and "DAT calibration NOT represented" in report["qualification_scope"]
    rain = out / "Input" / case / C.spec(case)["rain"]
    original = rain.read_bytes()
    rain.write_bytes(original + b"\n")
    try:
        with pytest.raises(P1.PrepareError, match="case input"):
            C.check_prepared(out)
    finally:
        rain.write_bytes(original)
    with pytest.raises(P1.PrepareError, match="exists"):
        C.prepare(case, out)


def test_strict_importer_routing_and_sediment_parameters_accept_companion(prepared, tmp_path):
    """Existing strict paths, unchanged: recipe audit, D4 routing graph and the sediment-parameter guard that
    refuses anything but the transcribed Plot1 coefficients (no MAPLE compile, no storm)."""
    from maple_syrup.case_import import audit_plot1, load_recipe
    from maple_syrup.column_experiment import plot1_parameters
    from maple_syrup.routing import plot1_routing_graph
    from maple_syrup.sediment_physics import PLOT1_RAINDROP_A
    case, out, _ = prepared
    n = C.CASES[case]["n"]
    recipe = load_recipe(ROOT / f"cases/plot{n}_companion/recipe.yaml", mahleran_root=out)
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    audit = audit_plot1(recipe, case_dir)
    assert audit.report["grain_maps"]["xml_references"] == C.spec(case)["phi"]
    assert audit.report["grain_maps"]["correction_applied"] is False
    d4 = audit.report["terrain"]["d4_audit"]
    assert d4["n_sinks"] == 0 and d4["n_cells_ending_in_ring_by_side"]["S"] == 1200
    assert float(abs(audit.fields["vegetation_cover_fraction"]).max()) == 0.0
    plot1_routing_graph(audit.fields, audit.report)
    host, record = plot1_parameters(audit.report, audit.fields)
    assert float(host["ksat_m_per_s"].max()) == pytest.approx(0.00025e-3)
    xml = ET.fromstring((out / "mahleran_input.xml").read_bytes())
    a = tuple(float(xml.find("Raindrop_detachment_a_parameter_size").find(f"phi_{k}").text) for k in range(1, 7))
    assert a == PLOT1_RAINDROP_A


def test_default_recipe_root_is_refused():
    """Without --mahleran-root the companion recipe points at the root tree, whose XML is input_p1: refused."""
    from maple_syrup.case_import import Plot1ImportError, audit_plot1, load_recipe
    recipe = load_recipe(ROOT / "cases/plot3_companion/recipe.yaml")
    with pytest.raises(Plot1ImportError, match="input_folder"):
        audit_plot1(recipe, Path("/nonexistent-never-written"))


# ----------------------------------------------------------------------------- task D: input_p2 companion
SUPP = C.SUPPLEMENTS["input_p2"]["root"]
needs_supp = pytest.mark.skipif(not (SUPP / "source_manifest.json").is_file(), reason="p2 supplement not present")
ROOT_ADOPTED = (FIXTURE_ROOT / "benchmarks/additional_cases/prepare_companion.py")


@needs_supp
def test_p2_sources_upstream_first_supplement_only_for_missing():
    p = C.plan("input_p2", P1.DEFAULT_UPSTREAM, P1.DEFAULT_MANIFEST, P1.DEFAULT_REFERENCE)
    upstream = json.loads(P1.DEFAULT_MANIFEST.read_text())["files"]
    supplement = json.loads((SUPP / "source_manifest.json").read_text())["files"]
    by_file = {r["file"]: r for r in p["records"]}
    assert by_file["p2dem.asc"]["source"]["repository"] == C.UPSTREAM_REPOSITORY
    for name, rec in by_file.items():
        src = rec["source"]
        if name in (P1.SURFACE_TYPE, "p2vegcover_zero.asc"):
            continue
        if f"input_p2/{name}" in upstream:
            assert src["repository"] == C.UPSTREAM_REPOSITORY and src["commit"] == P1.UPSTREAM_COMMIT
        else:
            assert src["repository"].endswith("Mahleran_v1.2.3") and src["commit"].startswith("305bd95d")
            assert src["git_blob_sha1"] == supplement[name]["git_blob_sha1"]
            assert src["sha256"] == supplement[name]["sha256"]
    assert by_file["p2vegcover_zero.asc"]["source"]["path"] == "Input/input_p2/p2vegcover.asc"
    assert p["supplement"]["manifest_sha256"] == C.SUPPLEMENTS["input_p2"]["manifest_sha256"]
    rain = by_file["p2_07_09_05.dat"]["rainfall"]
    assert rain["n_intervals"] == 88 and rain["duration_s"] == 5280 and rain["depth_mm"] == pytest.approx(26.2)
    assert rain["trailing_blank_records_dropped"] == 1 and rain["times_padded_to_hh_mm_ss_ss"] == 0
    lines = {d["line"] for d in p["dat_audit"]["unrepresented_numeric_differences_from_input_p1"]}
    assert lines == {27, 28, 55}


@pytest.mark.skipif(not ROOT_ADOPTED.is_file(), reason="root adopted module not present")
@pytest.mark.parametrize("case", CASES)
def test_p3_p4_unchanged_against_root_adopted_module(case):
    import importlib.util
    spec = importlib.util.spec_from_file_location("adopted_prepare_companion", ROOT_ADOPTED)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    a = C.plan(case, P1.DEFAULT_UPSTREAM, P1.DEFAULT_MANIFEST, P1.DEFAULT_REFERENCE)
    b = old.plan(case, P1.DEFAULT_UPSTREAM, P1.DEFAULT_MANIFEST, P1.DEFAULT_REFERENCE)
    assert a["xml"] == b["xml"] and a["files"] == b["files"] and a["dat_audit"] == b["dat_audit"]


@needs_supp
@pytest.mark.parametrize("tamper", ["changed_file", "extra_file", "manifest"])
def test_p2_supplement_tamper_refused(tmp_path, tamper):
    copy = tmp_path / "supp"
    shutil.copytree(SUPP, copy)
    if tamper == "changed_file":
        f = copy / "input_p2/plot2_phi3.asc"
        f.write_bytes(f.read_bytes() + b"0")
        msg = "supplement input_p2/plot2_phi3.asc changed"
    elif tamper == "extra_file":
        (copy / "input_p2/plot2_phi7.asc").write_text("x")
        msg = "extra"
    else:
        m = copy / "source_manifest.json"
        m.write_bytes(m.read_bytes() + b"\n")
        msg = "manifest .* hash differs"
    with pytest.raises(P1.PrepareError, match=msg):
        C.plan("input_p2", P1.DEFAULT_UPSTREAM, P1.DEFAULT_MANIFEST, P1.DEFAULT_REFERENCE, copy)
    with pytest.raises(P1.PrepareError):
        C.prepare("input_p2", tmp_path / "out", supplement_root=copy)
    assert not (tmp_path / "out").exists()


@needs_supp
def test_p2_prepare_check_import_routing_and_parameters(tmp_path):
    from maple_syrup.case_import import audit_plot1, load_recipe
    from maple_syrup.column_experiment import plot1_parameters
    from maple_syrup.routing import plot1_routing_graph
    from maple_syrup.sediment_physics import PLOT1_RAINDROP_A
    out = tmp_path / "p2"
    report = C.prepare("input_p2", out)
    assert C.check_prepared(out)["status"] == "verified"
    assert report["build"]["name"] == P1.DEFAULT_LEDGER_BUILD
    assert P1.sha(out / P1.CORRECTED_INFILT_PATH) == P1.CORRECTED_INFILT_SHA256
    assert all("source" in r for r in report["inputs"]) and report["supplement"]["commit"].startswith("305bd95d")
    assert "DAT calibration NOT represented" in report["qualification_scope"]
    rain = out / "Input/input_p2/p2_07_09_05.dat"
    original = rain.read_bytes()
    rain.write_bytes(original + b"\n")
    try:
        with pytest.raises(P1.PrepareError, match="case input"):
            C.check_prepared(out)
    finally:
        rain.write_bytes(original)
    recipe = load_recipe(ROOT / "cases/plot2_companion/recipe.yaml", mahleran_root=out)
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    audit = audit_plot1(recipe, case_dir)
    assert audit.report["grain_maps"]["xml_references"] == C.spec("input_p2")["phi"]
    d4 = audit.report["terrain"]["d4_audit"]
    # HAZARD (task D): the supplied p2 DEM has ONE legacy-D4 flat at legacy (39, 2) = MAPLE (22, 0), level with its
    # west ring and south neighbours; 17 cells drain into it. The importer records it; the existing strict Plot1
    # routing graph REFUSES it (no filling, carving or pit storage). The refusal is preserved, not bypassed.
    assert d4["n_sinks"] == 1 and d4["n_flat_sinks"] == 1 and d4["n_strict_pits"] == 0
    sink = d4["sinks"][0]
    assert (sink["legacy_row_1based"], sink["legacy_col_1based"], sink["cells_draining_here"]) == (39, 2, 17)
    assert d4["n_cells_ending_in_ring_by_side"]["S"] == 1183
    assert float(abs(audit.fields["vegetation_cover_fraction"]).max()) == 0.0
    from maple_syrup.routing import RoutingGraphError
    with pytest.raises(RoutingGraphError, match="unsupported sinks"):
        plot1_routing_graph(audit.fields, audit.report)
    host, _ = plot1_parameters(audit.report, audit.fields)
    assert float(host["ksat_m_per_s"].max()) == pytest.approx(0.00025e-3)
    xml = ET.fromstring((out / "mahleran_input.xml").read_bytes())
    a = tuple(float(xml.find("Raindrop_detachment_a_parameter_size").find(f"phi_{k}").text) for k in range(1, 7))
    assert a == PLOT1_RAINDROP_A
