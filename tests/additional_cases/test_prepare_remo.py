"""REMO standardized matched companion: pinned raw snapshot identity, IDRISI -> ESRI conversion with exact pixel
preservation/order/dimensions, rainfall intervals, explicit grain-composition argument, refusals BEFORE any output,
corrected-only native build admission, strict check mode, and the actual strict MAPLE importer / routing / parameter
acceptance through cases/remo_companion/recipe.yaml. Reads real inputs read-only; writes only under tmp_path. No
Fortran, storm or GPU is run."""

from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import prepare_p1 as P1
import prepare_remo as R
import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    not (R.DEFAULT_MANIFEST.is_file() and (R.DEFAULT_SOURCE / R.CASE).is_dir() and P1.DEFAULT_MANIFEST.is_file()
         and (P1.DEFAULT_REFERENCE / "mahleran_input.xml").is_file()
         and all((P1.BUILDS[n]["build"] / "build.json").is_file() for n in P1.CURRENT_BUILDS)),
    reason="REMO snapshot, previous MAHLERAN_inputs archive, MAHLERAN reference or corrected builds not present")
FRACTIONS = ["0.05", "0.75", "0.20", "0", "0", "0"]
SRC = R.DEFAULT_SOURCE / R.CASE


def _img_tokens(stem):
    return (SRC / f"{stem}.img").read_bytes().decode("ascii").split()


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    out = tmp_path_factory.mktemp("remo") / "prepared"
    return out, R.prepare(out, FRACTIONS)


# ----------------------------------------------------------------------------- identity
def test_manifest_pin_is_set_and_matches_the_snapshot():
    """Fails until Root pins sha256(source_manifest.json) in prepare_remo.MANIFEST_SHA256 (writer had no hash tool)."""
    assert len(R.MANIFEST_SHA256) == 64 and R.MANIFEST_SHA256 == P1.sha(R.DEFAULT_MANIFEST)


def test_raw_input_pins_equal_manifest_records_and_git_blobs():
    m = json.loads(R.DEFAULT_MANIFEST.read_text())
    assert m["commit"] == R.UPSTREAM_COMMIT and m["file_count"] == 1728 and m["expanded_bytes"] == 205529849
    for name, (n, digest, blob) in R.RAW_INPUTS.items():
        rec = m["files"][f"REMO/{name}"]
        data = (SRC / name).read_bytes()
        assert (rec["bytes"], rec["sha256"], rec["git_blob_sha1"]) == (n, digest, blob) == \
            (len(data), P1.sha(data), R._git_blob_sha1(data)), name
    listed = R.verify_snapshot(R.DEFAULT_SOURCE, R.DEFAULT_MANIFEST)
    assert len(listed) == 360 and set(R.RAW_INPUTS) <= set(listed)


@pytest.mark.parametrize("tamper", ["changed", "extra", "missing", "manifest"])
def test_snapshot_tamper_is_refused_before_any_output(tmp_path, tamper):
    copy = tmp_path / "snap" / "source"  # snapshot layout; the output below must not overlap it
    shutil.copytree(SRC, copy / R.CASE)
    manifest = tmp_path / "snap" / "source_manifest.json"
    shutil.copy2(R.DEFAULT_MANIFEST, manifest)
    if tamper == "changed":
        f = copy / R.CASE / "topo.img"
        f.write_bytes(f.read_bytes().replace(b"0.349546015E+00", b"0.349546016E+00", 1))
        msg = "REMO/topo.img changed"
    elif tamper == "extra":
        (copy / R.CASE / "topo2.img").write_text("0\n")
        msg = "extra"
    elif tamper == "missing":
        (copy / R.CASE / "arm.doc").unlink()
        msg = "missing"
    else:
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        msg = "manifest .* hash differs"
    with pytest.raises(P1.PrepareError, match=msg):
        R.plan(FRACTIONS, copy, manifest)
    out = tmp_path / "out"
    with pytest.raises(P1.PrepareError, match=msg):
        R.prepare(out, FRACTIONS, source=copy, manifest=manifest)
    assert not out.exists() and not list(tmp_path.glob(".out-*"))


# ----------------------------------------------------------------------------- conversion
@pytest.mark.parametrize("stem", sorted(R.MAPS))
def test_idrisi_conversion_preserves_every_pixel_order_and_dimensions(stem):
    data, rec, doc = R.convert_map(R.DEFAULT_SOURCE, stem)
    lines = data.decode("ascii").split("\n")
    assert lines[:6] == list(R.ESRI_HEADER) and lines[-1] == "" and len(lines) == 6 + 22 + 1
    assert all(len(ln.split()) == 11 for ln in lines[6:28])
    src = _img_tokens(stem)
    assert len(src) == 242 and R.esri_tokens(rec["file"], data) == src  # verbatim, file order, no reprint
    assert [ln.split() for ln in lines[6:28]] == [src[r * 11:(r + 1) * 11] for r in range(22)]  # north-first rows
    assert (doc["rows"], doc["cols"], doc["resolution"]) == (22, 11, 0.5)
    assert rec["source"]["img"]["sha256"] == R.RAW_INPUTS[f"{stem}.img"][1]


def test_dem_spot_pixels_and_mask_census():
    rows = [ln.split() for ln in R.convert_map(R.DEFAULT_SOURCE, "topo")[0].decode().split("\n")[6:28]]
    assert rows[0][0] == "0.349546015E+00" and rows[0][8] == "0.363407999E+00"  # NW corner; DOC max
    assert rows[21][5] == "0.738793910E-01" and rows[21][0] == "0.214772999E+00"  # DOC min; SW corner
    assert rows[1][1] == "0.249546006E+00" and rows[20][1] == "0.133603007E+00"  # first/last interior of col 2
    arm = R.convert_map(R.DEFAULT_SOURCE, "arm")[1]["values"]
    assert (arm["n_interior"], arm["n_ring"], arm["interior_min"], arm["interior_max"]) == (180, 62, 1.0, 1.0)
    assert arm["unique_values"] == [-9999.0, 1.0]
    for stem in ("pave", "veget"):
        assert R.convert_map(R.DEFAULT_SOURCE, stem)[1]["values"]["unique_values"] == [0.0]


def test_doc_geometry_is_cell_centre_extents_with_recorded_translation():
    g = R.doc_geometry("topo.doc", R.parse_doc("topo.doc", (SRC / "topo.doc").read_bytes()))
    assert g["declared_span_m"] == [5.0, 10.5] and g["count_times_resolution_m"] == [5.5, 11.0]
    assert g["implied_source_lower_left_corner_m"] == [-0.75, -0.75]


@pytest.mark.parametrize("edit, msg", [
    ((b"columns     : 11", b"columns     : 12"), "rows x 12 columns"),
    ((b"resolution  : 0.5000000", b"resolution  : 0.4545000"), "resolution"),
    ((b"max. X      : 4.50000", b"max. X      : 5.00000"), "cell-centre"),
    ((b"data type   : real", b"data type   : integer"), "data type"),
    ((b"min. value  : 0.073879", b"min. value  : 0.070000"), "disagrees"),
])
def test_wrong_or_corrupted_doc_is_refused(tmp_path, edit, msg):
    doc = (SRC / "topo.doc").read_bytes()
    assert doc.count(edit[0]) == 1
    bad = doc.replace(*edit)
    with pytest.raises(P1.PrepareError, match=msg):
        parsed = R.parse_doc("topo.doc", bad)
        R.doc_geometry("topo.doc", parsed)
        values = [float(t) for t in _img_tokens("topo")]
        _require_minmax(parsed, values)


def _require_minmax(parsed, values):
    for key, actual in (("min. value", min(values)), ("max. value", max(values))):
        P1._require(R._declared_matches(parsed["fields"][key], actual), f"{key} disagrees")


@pytest.mark.parametrize("mutate, msg", [
    (lambda b: b.rsplit(b"\r\n", 2)[0] + b"\r\n", "241 values"),
    (lambda b: b.replace(b"0.349546015E+00\r\n0.349546015E+00", b"0.349546015E+00 0.349546015E+00", 1),
     "one value per record"),
    (lambda b: b.replace(b"0.349546015E+00", b"nan", 1), "plain number"),
    (lambda b: b.replace(b"0.349546015E+00", b"0.3_49", 1), "plain number"),
])
def test_wrong_or_corrupted_img_is_refused(mutate, msg):
    with pytest.raises(P1.PrepareError, match=msg):
        R.parse_img("topo.img", mutate((SRC / "topo.img").read_bytes()))


# ----------------------------------------------------------------------------- rainfall / composition / DAT
def test_rainfall_intervals_and_value_preservation():
    data, rec = R.remo_rainfall(R.DEFAULT_SOURCE)
    assert data.startswith(b"16:13:43.00\n16:14:43.00 28.3980363\n") and data.endswith(b"17:03:43.00 0\n")
    assert rec["start_s_of_day"] == 16 * 3600 + 13 * 60 + 43
    assert rec["intervals_s"] == [60.0] * 30 + [1200.0] and rec["duration_s"] == 3000.0 == R.STORMLENGTH_S
    assert rec["n_intervals"] == 31 and rec["intensities_mm_h"][-1] == 0.0 and min(rec["intensities_mm_h"][:30]) > 0
    assert rec["intensities_mm_h"][10] == 59.0871546 and rec["depth_mm"] == pytest.approx(569.5339375 / 60.0, rel=1e-10)
    assert rec["trailing_blank_records_dropped"] == 0 and rec["times_padded_to_hh_mm_ss_ss"] == 0


@pytest.mark.parametrize("bad, msg", [
    (None, "exactly six"), (["0.05", "0.75", "0.20", "0", "0"], "exactly six"),
    (["0.05", "0.75", "0.21", "0", "0", "0"], "sum to"), (["-0.05", "0.85", "0.20", "0", "0", "0"], "plain non-negative"),
    (["nan", "0.75", "0.20", "0", "0", "0"], "plain non-negative"), (["1_0", "0", "0", "0", "0", "0"], "plain"),
    (["1.5", "0", "0", "0", "0", "0"], "outside"),
])
def test_grain_fraction_argument_is_strict(bad, msg, tmp_path):
    with pytest.raises(P1.PrepareError, match=msg):
        R.grain_composition(bad)
    out = tmp_path / "out"
    with pytest.raises(P1.PrepareError, match=msg):
        R.prepare(out, bad)
    assert not out.exists()


def test_grain_composition_zeros_supported_and_candidate_only_recorded():
    c = R.grain_composition(FRACTIONS)
    assert c["values"] == [0.05, 0.75, 0.2, 0.0, 0.0, 0.0] and c["written_tokens"][3:] == ["0.0"] * 3
    assert "NOT an original-study grain measurement" in c["status"]
    one = R.grain_composition(["0", "0", "0", "1", "0", "0"])
    assert one["values"] == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    dat = R.audit_remo_dat(R.DEFAULT_SOURCE, P1.DEFAULT_UPSTREAM, P1.DEFAULT_MANIFEST)
    cand = dat["row_32_composition_candidate"]
    assert cand["values"] == [0.05, 0.75, 0.2, 0.0, 0.0, 0.0] and cand["status"].startswith("CANDIDATE ONLY")
    assert dat["row_24_stormlength_candidate_s"] == 3000.0 and "NO numeric row is interpreted" in dat["status"]
    row32 = next(a for a in dat["alignment_with_abbott_v1014"] if a["remo_row"] == 32)
    assert row32["abbott_ncf"] == [f"ab_phi{k}" for k in range(1, 7)]
    row33 = next(a for a in dat["alignment_with_abbott_v1014"] if a["remo_row"] == 33)
    assert any("ps_init_sd" in c for c in row33["abbott_v1014_comment"])


# ----------------------------------------------------------------------------- XML
def test_effective_xml_declared_edits_only():
    root_bytes = (P1.DEFAULT_REFERENCE / "mahleran_input.xml").read_bytes()
    xml, edits = R.effective_xml(root_bytes)
    tree, root = ET.fromstring(xml), ET.fromstring(root_bytes)
    assert tree.find("input_folder").get("value") == "./Input/REMO/"
    assert tree.find("stormlength").get("value") == "3000.0" and root.find("stormlength").get("value") == "5400.0"
    assert [tree.find("particle_size_map").find(f"phi_{k}").text for k in range(1, 7)] == list(R.PHI)
    assert tree.find("initial_soil-moisture_map").get("value") == ""
    for tag in ("friction_factor_mean", "final_infiltration_rate_mean", "wetting_front_suction_mean",
                "initial_soil_moisture_mean", "soil_thickness", "Raindrop_detachment_a_parameter_size",
                "Raindrop_detachment_b_parameter_size", "Raindrop_detachment_c_parameter_size"):
        assert ET.tostring(tree.find(tag)) == ET.tostring(root.find(tag)), tag
    for tag in ("time_step", "friction_factor_type", "active_layer_sensitivity", "flow-routing_solution_method",
                "update_topography", "runtype", "KE_model_type"):
        assert tree.find(tag).get("value") == root.find(tag).get("value"), tag
    assert len(edits) == 19


# ----------------------------------------------------------------------------- builds
@pytest.mark.parametrize("name", sorted(P1.HISTORICAL_BUILDS))
def test_historical_builds_refused_before_output(tmp_path, name, capsys):
    out = tmp_path / "out"
    with pytest.raises(P1.PrepareError, match="HISTORICAL"):
        R.prepare(out, FRACTIONS, build_name=name)
    assert R.main(["--output", str(out), "--build", name, "--grain-fractions", *FRACTIONS]) == 1
    assert "HISTORICAL" in capsys.readouterr().err and not out.exists()


def test_cli_requires_grain_fractions(tmp_path, capsys):
    out = tmp_path / "out"
    assert R.main(["--output", str(out)]) == 1
    assert "exactly six" in capsys.readouterr().err and not out.exists()


def test_capture_build_tree_is_admitted_and_checks(tmp_path):
    out = tmp_path / "capture"
    report = R.prepare(out, FRACTIONS, build_name=P1.DEFAULT_CAPTURE_BUILD)
    assert report["build"]["name"] == "capture_local_rain"
    assert R.check_prepared(out)["status"] == "verified"


# ----------------------------------------------------------------------------- prepared tree
def test_prepared_tree_binding_runner_fields_and_tamper_detection(prepared):
    out, report = prepared
    assert R.check_prepared(out)["status"] == "verified"
    for key in ("reference_root", "original_sha256", "prepared_sha256"):  # run_mahleran.py contract
        assert key in report
    assert report["prepared_sha256"] == P1.inventory(out) and report["original_sha256"] == P1.inventory(P1.DEFAULT_REFERENCE)
    assert report["build"]["name"] == P1.DEFAULT_LEDGER_BUILD
    info = json.loads((P1.BUILDS[P1.DEFAULT_LEDGER_BUILD]["build"] / "build.json").read_text())
    assert len(info["source_sha256"]) == 95 and all(P1.sha(out / n) == h for n, h in info["source_sha256"].items())
    assert P1.sha(out / P1.CORRECTED_INFILT_PATH) == P1.CORRECTED_INFILT_SHA256
    staged = sorted(p.name for p in (out / "Input" / R.CASE).iterdir())
    assert [p.name for p in (out / "Input").iterdir()] == [R.CASE]
    assert staged == sorted(set(P1.referenced_files((out / "mahleran_input.xml").read_bytes()).values()))
    assert report["grain_composition"]["equals_dat_row32_candidate"] is True
    assert report["upstream"]["manifest_sha256"] == R.MANIFEST_SHA256 and report["upstream"]["commit"] == R.UPSTREAM_COMMIT
    assert report["grid"]["translation_from_source_frame_m"] == [0.75, 0.75]
    for target, msg in ((out / "Input" / R.CASE / R.DEM, "case input"), (out / "mahleran_input.xml", "inventory")):
        original = target.read_bytes()
        target.write_bytes(original + b"\n")
        try:
            with pytest.raises(P1.PrepareError, match=msg):
                R.check_prepared(out)
        finally:
            target.write_bytes(original)
    extra = out / "Input" / R.CASE / "extra.asc"
    extra.write_text("x")
    try:
        with pytest.raises(P1.PrepareError, match="file set"):
            R.check_prepared(out)
    finally:
        extra.unlink()
    assert R.check_prepared(out)["status"] == "verified"
    with pytest.raises(P1.PrepareError, match="exists"):
        R.prepare(out, FRACTIONS)


def test_constant_maps_share_dem_header_and_hold_requested_values(prepared):
    out, _ = prepared
    folder = out / "Input" / R.CASE
    dem_header = (folder / R.DEM).read_text().split("\n")[:6]
    for name, want in [*zip(R.PHI, ["0.05", "0.75", "0.2", "0.0", "0.0", "0.0"]), (R.STYPE, "1"),
                       (R.THETA, "0.389999985694885")]:
        lines = (folder / name).read_text().split("\n")
        assert lines[:6] == dem_header and {t for ln in lines[6:28] for t in ln.split()} == {want}, name


# ----------------------------------------------------------------------------- actual MAPLE importer
def test_strict_importer_routing_and_parameters_accept_companion(prepared, tmp_path):
    """Existing strict paths, unchanged: recipe audit (MAPLE reader), D4 routing graph, Plot1 sediment parameters."""
    import numpy as np
    from maple_syrup.case_import import audit_plot1, load_recipe
    from maple_syrup.column_experiment import plot1_parameters
    from maple_syrup.routing import plot1_routing_graph
    out, report = prepared
    recipe = load_recipe(ROOT / "cases/remo_companion/recipe.yaml", mahleran_root=out)
    assert (recipe.legacy_nrows, recipe.legacy_ncols, recipe.cellsize_m) == (report["grid"]["nrows"],
                                                                            report["grid"]["ncols"], 0.5)
    assert recipe.corrected_maps == R.PHI and recipe.masked_input is None
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    audit = audit_plot1(recipe, case_dir)
    f = audit.fields
    assert f["elevation_source_m"].shape == (20, 9)
    topo = [float(t) for t in _img_tokens("topo")]
    assert f["elevation_source_m"][0, 0] == topo[20 * 11 + 1] and f["elevation_source_m"][19, 0] == topo[1 * 11 + 1]
    assert f["legacy_full_elevation_m"][0, 0] == topo[21 * 11] and f["legacy_full_elevation_m"][-1, -1] == topo[10]
    assert np.array_equal(f["elevation_source_m"], np.array(topo).reshape(22, 11)[1:-1, 1:-1][::-1])
    assert float(abs(f["vegetation_cover_fraction"]).max()) == 0.0 and float(abs(f["pavement_cover_fraction"]).max()) == 0.0
    assert np.all(f["rainfall_scaling"] == 1.0) and np.all(f["saturated_soil_moisture"] == 0.389999985694885)
    assert audit.report["grain_maps"]["correction_applied"] is False and audit.composition_table.shape == (1, 6)
    assert np.allclose(audit.composition_table[0], [0.05, 0.75, 0.2, 0.0, 0.0, 0.0], rtol=0.0, atol=1e-15)
    assert audit.report["rainfall"]["stormlength_s"] == 3000.0
    assert audit.report["terrain"]["d4_audit"]["n_interior_cells"] == 180
    # Expected for the supplied 'nosink' DEM; a refusal here is a genuine terrain finding, never to be bypassed.
    plot1_routing_graph(audit.fields, audit.report)
    host, _ = plot1_parameters(audit.report, audit.fields)
    assert float(host["ksat_m_per_s"].max()) == pytest.approx(0.00025e-3)


def test_default_recipe_root_is_refused():
    from maple_syrup.case_import import Plot1ImportError, audit_plot1, load_recipe
    recipe = load_recipe(ROOT / "cases/remo_companion/recipe.yaml")
    with pytest.raises(Plot1ImportError, match="input_folder"):
        audit_plot1(recipe, Path("/nonexistent-never-written"))
