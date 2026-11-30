"""Shrubland Big Plot user-selected standardized companion: pinned raw identity, exact pixel preservation, the exactly-2
shared-mask exclusion with property alignment, the grain_size data.xls derivation and its XML/map match, the declared
97 mm/h x 1200 s storm in a 3000 s window, refusals (wrong/missing inputs, historical build, output overlap) before any
output, strict check mode, and the actual masked MAPLE importer / routing admission with the declared policy. Reads real
inputs read-only; writes only under tmp_path. No Fortran, storm or GPU is run."""

from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import prepare_p1 as P1
import prepare_remo as R
import prepare_shrubland as S
import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = R.DEFAULT_SOURCE / S.GROUP
EXTRACT = ROOT / "agent_handoffs/tasks/mahleran_new_cases_20261106/spreadsheet_extract.json"
pytestmark = pytest.mark.skipif(
    not (R.DEFAULT_MANIFEST.is_file() and SRC.is_dir() and P1.DEFAULT_MANIFEST.is_file()
         and (P1.DEFAULT_REFERENCE / "mahleran_input.xml").is_file()
         and all((P1.BUILDS[n]["build"] / "build.json").is_file() for n in P1.CURRENT_BUILDS)),
    reason="snapshot, previous MAHLERAN_inputs archive, MAHLERAN reference or corrected builds not present")


def _tokens(data: bytes) -> list[str]:
    return [t for ln in data.decode("ascii").split("\n")[6:6 + S.NROWS] for t in ln.split()]


def _raw_tokens(name: str) -> list[str]:
    return _tokens(P1.lf_normalize(name, (SRC / name).read_bytes()))


@pytest.fixture(scope="module")
def planned():
    return S.plan()


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    out = tmp_path_factory.mktemp("shrubland") / "prepared"
    return out, S.prepare(out)


# ----------------------------------------------------------------------------- identity
def test_manifest_pin_and_all_28_raw_files():
    assert S.MANIFEST_SHA256 == P1.sha(R.DEFAULT_MANIFEST) == R.MANIFEST_SHA256
    listed = S.verify_snapshot(R.DEFAULT_SOURCE, R.DEFAULT_MANIFEST)
    assert len(listed) == 28 and set(S.RAW_INPUTS) <= set(listed)
    for name, (n, digest, blob) in S.RAW_INPUTS.items():
        data = (SRC / name).read_bytes()
        assert (len(data), P1.sha(data), R._git_blob_sha1(data)) == (n, digest, blob), name


@pytest.mark.parametrize("tamper", ["changed", "missing", "extra"])
def test_wrong_or_missing_raw_input_refused_before_output(tmp_path, tamper):
    snap = tmp_path / "snap"
    shutil.copytree(SRC, snap / "source" / S.GROUP)
    shutil.copy2(R.DEFAULT_MANIFEST, snap / "source_manifest.json")
    folder = snap / "source" / S.GROUP
    if tamper == "changed":
        f = folder / S.RAIN_RAW
        f.write_bytes(f.read_bytes().replace(b"-9999", b"1    ", 1))
        msg = "rainmask.asc changed"
    elif tamper == "missing":
        (folder / S.PAVE_RAW).unlink()
        msg = "missing"
    else:
        (folder / "extra.asc").write_text("x")
        msg = "extra"
    with pytest.raises(P1.PrepareError, match=msg):
        S.plan(snap / "source", snap / "source_manifest.json")
    out = tmp_path / "out"
    with pytest.raises(P1.PrepareError, match=msg):
        S.prepare(out, source=snap / "source", manifest=snap / "source_manifest.json")
    assert not out.exists() and not list(tmp_path.glob(".out-*"))


# ----------------------------------------------------------------------------- pixels and mask
def test_dem_staged_verbatim_and_cutsinks_not_selected(planned):
    raw = (SRC / S.DEM_RAW).read_bytes()
    assert planned["files"][S.DEM] == P1.lf_normalize(S.DEM_RAW, raw)
    tokens = _tokens(planned["files"][S.DEM])
    assert len(tokens) == 630 and sum(float(t) != -9999.0 for t in tokens) == 598
    assert tokens[0] == "3.5202" and tokens[12] == "3.598312" and tokens[34 * 18 + 5] == "1.629"
    a = planned["audit"]
    # by file inspection: 29 valid -> different valid heights, 14 valid heights -> NoData, none added
    assert a["cutsinks_valid_heights_changed"] == 29 and a["cutsinks_heights_added"] == 0
    assert a["cutsinks_valid_heights_removed"] == 14
    assert a["cutsinks_removed_north_first_1based"] == [[30, 1], [31, 17], [32, 2], [32, 3], [32, 15], [32, 16], [32, 17],
                                                       [33, 13], [33, 14], [34, 4], [34, 12], [35, 5], [35, 10], [35, 11]]
    changed = a["cutsinks_changed_north_first_1based"]
    assert [1, 2] in changed and [35, 8] in changed and [1, 1] not in changed  # 3.514615->3.514462, 1.635->1.629, 3.5202
    cut = _raw_tokens(S.CUTSINKS_RAW)
    assert (cut[1], cut[34 * 18 + 7]) == ("3.514462", "1.629") and (tokens[1], tokens[34 * 18 + 7]) == ("3.514615", "1.635")
    assert all(tokens[(r - 1) * 18 + c - 1] != "-9999" for r, c in a["cutsinks_removed_north_first_1based"])  # kept
    assert S.CUTSINKS_RAW in S.NOT_ADOPTED


def test_shared_mask_excludes_exactly_the_two_selected_cells(planned):
    raw, new = _raw_tokens(S.RAIN_RAW), _tokens(planned["files"][S.RM])
    diff = [i for i, (a, b) in enumerate(zip(raw, new)) if a != b]
    assert [S._nf(i) for i in diff] == [[31, 2], [33, 4]] and all(raw[i] == "1" and new[i] == "-9999" for i in diff)
    a = planned["active"]
    assert (a["rain_active_interior"], a["n_active"], a["n_inactive_interior"], a["area_m2"]) == (506, 504, 24, 504.0)
    assert a["full_field_cells"] == 630 and a["native_interior_cells"] == 528
    assert planned["files"][S.RM].decode().split("\n")[:6] == planned["files"][S.DEM].decode().split("\n")[:6]


def test_property_maps_align_with_the_inactive_interior(planned):
    active = [S._interior(i) and float(t) != -9999.0 for i, t in enumerate(_tokens(planned["files"][S.RM]))]
    inactive = [S._interior(i) and not active[i] for i in range(630)]
    dem_header = planned["files"][S.DEM].decode().split("\n")[:6]
    for name in (S.PAVE, S.THETA, *S.PHI):
        data = planned["files"][name]
        assert data.decode().split("\n")[:6] == dem_header, name
        toks = _tokens(data)
        assert [S._interior(i) and t == "-9999" for i, t in enumerate(toks)] == inactive, name
    raw_pave, pave = _raw_tokens(S.PAVE_RAW), _tokens(planned["files"][S.PAVE])
    assert all(pave[i] == raw_pave[i] for i in range(630) if active[i])  # active values verbatim
    assert all(pave[i] == ("-9999" if float(raw_pave[i]) == -999.0 else raw_pave[i]) for i in range(630) if not inactive[i])
    rec = next(r for r in planned["records"] if r["file"] == S.PAVE)
    assert rec["active_values_changed"] == 0
    assert rec["nodata_marker_normalized"]["n_tokens"] == sum(float(t) == -999.0 for t in raw_pave)
    for name, want in ((S.VEG, {"0"}), (S.STYPE, {"1"})):
        assert set(_tokens(planned["files"][name])) == want


# ----------------------------------------------------------------------------- grains / forcing / XML
def test_grain_derivation_matches_sheet_and_maps(planned):
    c = planned["grain_composition"]
    assert c["sheet_stored_ave"] == [0.13666666666666666, 0.32333333333333336, 0.1733333333333333,
                                     0.15333333333333335, 0.1733333333333333, 0.04]
    assert all(abs(a - b) <= 1e-15 for a, b in zip(c["recomputed"], c["sheet_stored_ave"]))
    assert c["source"]["sha256"] == S.RAW_INPUTS[S.GRAIN_XLS][1]
    for name, token in zip(S.PHI, c["written_tokens"]):
        assert {t for t in _tokens(planned["files"][name]) if t != "-9999"} == {token}
    xml = ET.fromstring(planned["xml"])
    assert [xml.find("particle_size_map").find(f"phi_{k}").text for k in range(1, 7)] == list(S.PHI)


@pytest.mark.skipif(not EXTRACT.is_file(), reason="Root spreadsheet extraction not present")
def test_transcription_equals_root_spreadsheet_extraction():
    rows = json.loads(EXTRACT.read_text())[f"{S.GROUP}/{S.GRAIN_XLS}"]["Sheet1"][2:8]
    assert [tuple(r[1:4]) for r in rows] == list(zip(*S.GRAIN_CUMULATIVE_PERCENT.values()))
    assert tuple(r[9] for r in rows) == S.GRAIN_SHEET_AVE


def test_rainfall_and_3000_s_window(planned):
    from prepare_companion import native_rain_records
    start, records = native_rain_records(planned["files"][S.RAIN_FILE])
    assert start == 0.0 and records == [(1200.0, 97.0), (3000.0, 0.0)]
    xml = ET.fromstring(planned["xml"])
    assert xml.find("stormlength").get("value") == "3000.0" and xml.find("time_step").get("value") == "1.0"
    for tag in ("final_infiltration_map", "initial_soil-moisture_map"):
        assert xml.find(tag).get("value") == ""
    assert len(planned["edits"]) == 19  # 3 folder/distribution + 9 map references + stormlength + 6 phi maps


# ----------------------------------------------------------------------------- builds / output refusals
@pytest.mark.parametrize("name", sorted(P1.HISTORICAL_BUILDS))
def test_historical_builds_refused_before_output(tmp_path, name, capsys):
    out = tmp_path / "out"
    with pytest.raises(P1.PrepareError, match="HISTORICAL"):
        S.prepare(out, build_name=name)
    assert S.main(["--output", str(out), "--build", name]) == 1
    assert "HISTORICAL" in capsys.readouterr().err and not out.exists()


def test_output_overlapping_the_snapshot_is_refused():
    out = R.DEFAULT_SOURCE / S.GROUP / "never_written"
    with pytest.raises(P1.PrepareError, match="overlaps"):
        S.prepare(out)
    assert not out.exists()


def test_prepared_tree_binding_and_check(prepared):
    out, report = prepared
    assert S.check_prepared(out)["status"] == "verified"
    assert report["build"]["name"] == P1.DEFAULT_LEDGER_BUILD and report["build"]["n_sources"] == 95
    assert P1.sha(out / P1.CORRECTED_INFILT_PATH) == P1.CORRECTED_INFILT_SHA256
    assert [p.name for p in (out / "Input").iterdir()] == [S.CASE]
    target = out / "Input" / S.CASE / S.RM
    original = target.read_bytes()
    target.write_bytes(original + b"\n")
    try:
        with pytest.raises(P1.PrepareError, match="case input"):
            S.check_prepared(out)
    finally:
        target.write_bytes(original)
    with pytest.raises(P1.PrepareError, match="exists"):
        S.prepare(out)


def test_capture_build_admitted(tmp_path):
    out = tmp_path / "capture"
    assert S.prepare(out, build_name=P1.DEFAULT_CAPTURE_BUILD)["build"]["name"] == "capture_local_rain"
    assert S.check_prepared(out)["status"] == "verified"


# ----------------------------------------------------------------------------- actual masked MAPLE import
def test_masked_importer_and_routing_admission(prepared, tmp_path):
    """Existing masked missing-terrain policy, unchanged. A refusal here is a genuine terrain/boundary finding to report,
    never something to bypass. The graph summary (outlets, storage) is printed for Root's record (pytest -s)."""
    import numpy as np
    from maple_syrup.case_import import audit_plot1, load_recipe
    from maple_syrup.routing import plot1_routing_graph
    out, _ = prepared
    recipe = load_recipe(ROOT / "cases/shrubland_companion/recipe.yaml", mahleran_root=out)
    assert recipe.masked_input["policy"] == "rainfall_scaling_nodata_inactive_missing_terrain"
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    audit = audit_plot1(recipe, case_dir)
    f, mi = audit.fields, audit.report["masked_input"]
    assert (mi["n_active"], mi["n_inactive_interior"]) == (504, 24) and f["active"].shape == (33, 16)
    for maple_rc in ([3, 0], [1, 2]):  # north-first (31, 2), (33, 4)
        assert maple_rc in mi["inactive_cells_maple_rc"] and not f["active"][tuple(maple_rc)]
    dem = np.array([float(t) for t in _raw_tokens(S.DEM_RAW)]).reshape(35, 18)
    assert np.array_equal(f["legacy_full_elevation_m"], dem[::-1])  # raw DEM (with NoData) is the authority
    assert audit.report["rainfall"]["stormlength_s"] == 3000.0
    assert float(abs(f["vegetation_cover_fraction"]).max()) == 0.0
    graph = plot1_routing_graph(f, audit.report, allow_masked_nodata=True, allow_pit_storage=True,
                                allow_flat_storage=True)
    summary = graph.summary()
    print(json.dumps({k: summary[k] for k in summary if k != "outlets"} | {"outlet_cells": summary["outlets"]}))
    assert summary["n_active"] == 504
