"""Task H: Wise 110801 companion with the USER-SELECTED common valid-data mask, the explicit missing-terrain masked
policy, and the explicit masked opt-in of the finite frozen-bed window utility.

Real objects only (pinned upstream archive, selected mask, local MAHLERAN reference, qualified MAPLE39 compiler/loader).
No Fortran, storm or GPU is run. The finite-window test is a few-second CPU PLUMBING check on Abbott with a declared
synthetic constant forcing: NOT a qualification. Every tamper works on a copy under tmp_path."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import prepare_abbott as PA
import prepare_p1 as P1
import prepare_wise as PW
import os
FIXTURE_ROOT = Path(os.environ.get("SYRUP_FIXTURE_ROOT", str(Path(__file__).resolve().parents[2])))  # external data/artifact root; see docs/additional_mahleran_cases/portable_fixtures.md

ISO = Path(__file__).resolve().parents[2]
RECIPE = ISO / "cases/wise_companion/recipe.yaml"
ABBOTT_RECIPE = ISO / "cases/abbott_companion/recipe.yaml"
UPSTREAM = (FIXTURE_ROOT / "cases/mahleran_inputs/source/Test3_Wise_110801")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _raw_nf(path: Path) -> np.ndarray:  # north-first full grid, CRLF / one-value-per-line tolerant
    return np.array([float(t) for t in path.read_bytes().decode("latin-1").split()[12:]]).reshape(59, 24)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    if not UPSTREAM.is_dir():
        pytest.skip(f"upstream MAHLERAN inputs absent: {UPSTREAM} (set SYRUP_FIXTURE_ROOT; see docs/additional_mahleran_cases/portable_fixtures.md)")
    before = {p.name: _sha(p) for p in UPSTREAM.iterdir()}
    mask_before = _sha(PW.SELECTION_DIR / PW.MASK)
    root = tmp_path_factory.mktemp("wise")
    report = PW.prepare(root / "prep")
    assert {p.name: _sha(p) for p in UPSTREAM.iterdir()} == before and _sha(PW.SELECTION_DIR / PW.MASK) == mask_before
    return root / "prep", report


@pytest.fixture(scope="module")
def imported(qualified, prepared, tmp_path_factory):
    from maple_syrup.case_import import generate_plot1_case, load_recipe
    out = tmp_path_factory.mktemp("wise_case") / "case"
    PW.check_prepared(prepared[0])
    summary = generate_plot1_case(load_recipe(RECIPE, mahleran_root=prepared[0]), out,
                                  expected_maple_root=qualified["expected_maple_root"])
    PW.check_prepared(prepared[0])
    return out, summary


# ----------------------------------------------------------------------------- preparation
def test_prepared_wise_transforms(prepared):
    out, r = prepared
    assert PW.check_prepared(out)["n_build_sources_verified"] == 95
    assert r["build"]["name"] == P1.DEFAULT_LEDGER_BUILD  # corrected ledger build (infilt.for:71 r2(i, j))
    assert P1.sha(out / P1.CORRECTED_INFILT_PATH) == P1.CORRECTED_INFILT_SHA256 == r["build"]["infilt_for_sha256"]
    assert r["active_mask"]["n_active"] == 1185 and r["active_mask"]["n_inactive_interior"] == 69
    assert r["active_mask"]["n_newly_inactive"] == 10 and r["active_mask"]["dem_nodata_total"] == 96
    assert r["selected_mask"]["status"].startswith("SELECTED") and r["selected_mask"]["sha256"] == PW.MASK_SHA256
    case = out / "Input" / PW.CASE
    assert _sha(case / PW.MASK) == PW.MASK_SHA256  # the selected mask, bytes unchanged
    # DEM: every token verbatim (no fill / resample), only line endings and row layout differ
    src_tokens = (UPSTREAM / PW.DEM).read_bytes().decode().split()[12:]
    assert PW.parse_raster(PW.DEM, (case / PW.DEM).read_bytes())[1] == src_tokens
    g = r["grain_closure"]
    assert g["raw_sum_unique"] == [0.9999] and g["n_active_cells"] == 1185 and g["effective_sum_max_abs_deviation_fp64"] == 0.0
    by_map = {rec["map"]: rec for rec in r["nodata_transform"]}
    assert by_map[PW.PAVE]["markers_normalized_to_-9999"] == 0 and by_map[PW.THETA]["markers_normalized_to_-9999"] == 96
    selected = sorted(map(tuple, r["selected_mask"]["cells_made_inactive_north_first_0based"]))
    for rec in by_map.values():
        assert sorted(tuple(c["north_first_0based"]) for c in rec["valid_cells_made_inactive"]) == selected
    # valid property tokens untouched elsewhere; every missing marker is the header's -9999
    raw = PW.parse_raster(PW.PAVE, P1.lf_normalize(PW.PAVE, (UPSTREAM / PW.PAVE).read_bytes()))[1]
    eff = PW.parse_raster(PW.PAVE, (case / PW.PAVE).read_bytes())[1]
    changed = [i for i in range(59 * 24) if raw[i] != eff[i]]
    assert sorted(divmod(i, 24) for i in changed) == selected
    for name in (PW.THETA, *PW.EFFECTIVE_PHI):
        assert "-9999.999" not in (case / name).read_text()
    rain = next(x for x in r["inputs"] if x["file"] == PW.RAIN)["rainfall"]
    assert rain["duration_s"] == 2640.0 and rain["n_intervals"] == 44
    assert any(f["dat"] == "110801w.dat" and f["files"] == ["110801W.dat"] for f in r["dat_audit"]["file_name_lines"])
    xml = (out / "mahleran_input.xml").read_text()
    assert f'<rainfall-scaling_map value="{PW.MASK}" />' in xml and '<stormlength value="5400.0" />' in xml


def test_prepare_refuses_an_unselected_or_changed_mask(prepared, tmp_path):
    fake = tmp_path / "sel"
    shutil.copytree(PW.SELECTION_DIR, fake)
    p = json.loads((fake / "proposal.json").read_text())
    p["status"] = "proposed"
    (fake / "proposal.json").write_text(json.dumps(p))
    with pytest.raises(P1.PrepareError, match="not SELECTED"):
        PW.plan(P1.DEFAULT_UPSTREAM, P1.DEFAULT_MANIFEST, P1.DEFAULT_REFERENCE, fake)
    shutil.copy2(PW.SELECTION_DIR / "proposal.json", fake / "proposal.json")
    (fake / PW.MASK).write_bytes((fake / PW.MASK).read_bytes() + b"\n")
    with pytest.raises(P1.PrepareError, match="selected mask bytes"):
        PW.plan(P1.DEFAULT_UPSTREAM, P1.DEFAULT_MANIFEST, P1.DEFAULT_REFERENCE, fake)


# ----------------------------------------------------------------------------- recipe policies
def _variant(tmp_path, base, mutate):
    import yaml
    raw = yaml.safe_load(base.read_text())
    mutate(raw)
    (tmp_path / "recipe").mkdir(exist_ok=True)
    path = tmp_path / "recipe" / "recipe.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def test_policies_are_explicit_and_g_record_unchanged(qualified, tmp_path):
    from maple_syrup.case_import import Plot1ImportError, load_recipe
    g = load_recipe(ABBOTT_RECIPE).masked_input
    assert set(g) == {"policy", "nodata_value", "expected_n_active", "expected_n_inactive", "inactive_bed_placeholder",
                      "routing"} and g["policy"] == "rainfall_scaling_nodata_inactive"
    w = load_recipe(RECIPE).masked_input
    assert w["policy"] == "rainfall_scaling_nodata_inactive_missing_terrain"
    assert w["inactive_terrain_placeholder"] == "minimum_active_elevation_bed_only"
    for base, mutate, msg in (
            (RECIPE, lambda r: r["masked_input"].pop("inactive_terrain_placeholder"), "exactly keys"),
            (RECIPE, lambda r: r["masked_input"].update(inactive_terrain_placeholder="interpolate"), "must be"),
            (ABBOTT_RECIPE, lambda r: r["masked_input"].update(inactive_terrain_placeholder="minimum_active_elevation_bed_only"),
             "exactly keys"),
            (RECIPE, lambda r: r["masked_input"].update(policy="fill_missing_terrain"), "policy must be one of")):
        with pytest.raises(Plot1ImportError, match=msg):
            load_recipe(_variant(tmp_path, base, mutate))


# ----------------------------------------------------------------------------- refusals BEFORE mutation
def _tampered(prepared, tmp_path, fname, cell, token):
    copy = tmp_path / "prep"
    shutil.copytree(prepared[0], copy)
    path = copy / "Input" / PW.CASE / fname
    header, tokens = PW.parse_raster(fname, path.read_bytes())
    tokens[cell[0] * 24 + cell[1]] = token
    path.write_bytes(PW.layout(header, tokens))
    return copy


@pytest.mark.parametrize("case,msg", [
    ("active_dem_nodata", "ACTIVE cell"),
    ("property_valid_on_newly_inactive", "does not coincide"),
    ("unnormalized_marker", "does not coincide"),
    ("g_policy_on_missing_terrain", "nodata/missing height"),
])
def test_invalid_wise_inputs_refused_before_any_output(qualified, prepared, tmp_path, case, msg):
    from maple_syrup.case_import import Plot1ImportError, generate_plot1_case, load_recipe
    sel = prepared[1]["selected_mask"]["cells_made_inactive_north_first_0based"][0]
    recipe = RECIPE
    if case == "active_dem_nodata":
        tree = _tampered(prepared, tmp_path, PW.DEM, (30, 10), "-9999")
    elif case == "property_valid_on_newly_inactive":
        tree = _tampered(prepared, tmp_path, PW.PAVE, tuple(sel), "28")
    elif case == "unnormalized_marker":
        tree = _tampered(prepared, tmp_path, PW.THETA, tuple(sel), "-9999.999")
    else:
        tree = prepared[0]
        recipe = _variant(tmp_path, RECIPE, lambda r: (r["masked_input"].pop("inactive_terrain_placeholder"),
                                                       r["masked_input"].update(policy="rainfall_scaling_nodata_inactive")))
    out = tmp_path / "never_created"
    with pytest.raises(Plot1ImportError, match=msg):
        generate_plot1_case(load_recipe(recipe, mahleran_root=tree), out, expected_maple_root=qualified["expected_maple_root"])
    assert not out.exists()


# ----------------------------------------------------------------------------- real MAPLE39 import
def test_wise_import_compiles_reloads_and_keeps_the_raw_terrain_authority(qualified, imported, prepared):
    from maple_syrup.case_import import verify_plot1_case
    case_dir, summary = imported
    assert summary["status"] == "ok"
    v = verify_plot1_case(case_dir, expected_maple_root=qualified["expected_maple_root"])
    f, rep = v.fields, v.report
    active = f["active"]
    assert active.shape == (57, 22) and int(active.sum()) == 1185 and int(f["inactive_interior"].sum()) == 69
    raw_sf = _raw_nf(UPSTREAM / PW.DEM)[::-1]
    assert np.array_equal(f["legacy_full_elevation_m"], raw_sf)  # raw DEM with nodata: hydraulic / source authority
    assert np.array_equal(f["elevation_source_m"], raw_sf[1:-1, 1:-1])  # graph crop identity
    known = f["terrain_known"]
    assert int((~known).sum()) == 58 and not np.any(~known & active)
    placeholder = rep["masked_input"]["placeholders"]["terrain"]
    assert placeholder["n_cells"] == 58 and placeholder["n_ring_nodata"] == 38
    assert placeholder["value_m"] == float(raw_sf[1:-1, 1:-1][active].min())
    bed = f["elevation_bed_placeholder_m"]
    assert np.array_equal(bed[known], raw_sf[1:-1, 1:-1][known]) and np.all(bed[~known] == placeholder["value_m"])
    offset = rep["bed"]["datum_offset_m"]
    compiled = np.asarray(v.case.topography_result.elevation_m)
    np.testing.assert_allclose(compiled[active], raw_sf[1:-1, 1:-1][active] + offset, rtol=0, atol=1e-12)
    np.testing.assert_allclose(f["elevation_maple_m"], bed + offset, rtol=0, atol=1e-12)
    assert np.all(f["rainfall_scaling"][active] == 1.0) and np.all(f["rainfall_scaling"][~active] == 0.0)
    final = f["phi_final"]
    assert np.abs(final.sum(-1) - 1.0).max() <= 1e-12
    voxel = np.asarray(v.case.voxel_column.mass_kg)
    assert np.all(voxel.sum(axis=(2, 3)) > 0.0)  # genuine finite MAPLE bed on every cell
    # native D4 audit (topog_attrib skip of NoData neighbours): no active cell drains into a cell without a height
    aspect = f["legacy_d4_aspect"]
    steps = {1: (1, 0), 2: (0, 1), 3: (-1, 0), 4: (0, -1)}  # MAPLE south-first: N = row + 1
    for r, c in zip(*np.nonzero(active & (aspect > 0)), strict=True):
        dr, dc = steps[int(aspect[r, c])]
        assert raw_sf[r + 1 + dr, c + 1 + dc] != -9999.0


def test_wise_graph_native_zero_outlet_refused_strictly_admitted_by_the_opt_in(qualified, imported):
    """MAPLE (r=0, c=8) = north-first (57, 9) exports east to an inactive cell and its legacy edge rule (topog_attrib
    265-293) reads the slope of its INACTIVE west neighbour (native slope 0): natively that outlet never drains.
    Task I: refused by every policy except the explicit masked + terminal-storage opt-in, which keeps the EXACT native
    outlet (receiver EXPORT, aspect E, slope 0, conveyance 0). (H: refused under every policy.)"""
    from maple_syrup.case_import import verify_plot1_case
    from maple_syrup.routing import EXPORT, RoutingGraphError, build_routing_graph, plot1_routing_graph
    from maple_syrup.sediment_experiment import prepare_verified_sediment_case
    v = verify_plot1_case(imported[0], expected_maple_root=qualified["expected_maple_root"])
    full_z, full_rm = v.fields["legacy_full_elevation_m"], v.fields["legacy_full_rainfall_scaling"]
    common = (full_z, full_rm < 0, np.full((57, 22), 21.45), 0.5)
    for policy, msg in (({}, "nodata"), ({"allow_masked_nodata": True}, r"unsupported sinks"),
                        ({"allow_masked_nodata": True, "allow_pit_storage": True}, "flat")):
        with pytest.raises(RoutingGraphError, match=msg):  # every strict/partial policy still refuses Wise
            build_routing_graph(*common, active_mask=v.fields["active"], nodata_value=-9999.0, **policy)
    g = plot1_routing_graph(v.fields, v.report, allow_masked_nodata=True, allow_pit_storage=True, allow_flat_storage=True)
    cell = (0, 8)
    assert bool(g.outlet[cell]) and int(g.receiver[cell]) == EXPORT and int(g.aspect[cell]) == 2
    assert g.slope[cell] == 0.0 and float(np.asarray(g.conveyance).reshape(57, 22)[cell]) == 0.0
    assert int(np.asarray(g.active).sum()) == 1185 and int(np.asarray(g.outlet).sum()) == 8
    p = prepare_verified_sediment_case(v, allow_masked_nodata=True, allow_pit_storage=True, allow_flat_storage=True)
    assert p["graph"].input_sha256 == g.input_sha256


# ----------------------------------------------------------------------------- finite window flag
def test_frozen_window_validates_the_masked_flag_before_work(qualified, tmp_path):
    import run_frozen_bed as RFB
    csv = tmp_path / "rain.csv"
    csv.write_text("start_s,end_s,logged_applied_rain_mm_h\n0,1,1\n")
    for kwargs, msg in (({"allow_masked_nodata": "yes"}, "must be bool"),
                        ({"allow_masked_nodata": True, "allow_flat_storage": True}, "needs it")):
        with pytest.raises(RFB.FrozenBedError, match=msg):
            RFB.run_frozen_bed(tmp_path / "no_case", tmp_path / "out", applied_rainfall_csv=csv, **kwargs)
        assert not (tmp_path / "out").exists()


@pytest.fixture(scope="module")
def abbott_case(qualified, tmp_path_factory):
    from maple_syrup.case_import import generate_plot1_case, load_recipe
    root = tmp_path_factory.mktemp("h_abbott")
    PA.prepare(root / "prep")
    generate_plot1_case(load_recipe(ABBOTT_RECIPE, mahleran_root=root / "prep"), root / "case",
                        expected_maple_root=qualified["expected_maple_root"])
    return root / "case"


def test_abbott_finite_window_plumbing_few_seconds(qualified, abbott_case, tmp_path):
    """PLUMBING ONLY (not a qualification): 4 s CPU frozen window on the actual MAPLE bed with a DECLARED synthetic
    constant 60 mm/h CSV; exercises the masked opt-in, the water budget and finite-bed invariants of the existing
    utility. Inactive cells receive no rain, hold no water and never exchange sediment."""
    import run_frozen_bed as RFB
    from maple_syrup.sediment_event import SedimentEventError
    csv_dir = tmp_path / "forcing"
    csv_dir.mkdir()
    csv = csv_dir / "synthetic_constant_60mm_h.csv"
    csv.write_text("start_s,end_s,logged_applied_rain_mm_h\n" + "".join(f"{t},{t + 1},60\n" for t in range(4)))
    common = dict(applied_rainfall_csv=csv, end_s=4.0, expected_maple_root=qualified["expected_maple_root"],
                  require_exchange=False, allow_pit_storage=True, allow_flat_storage=True)
    with pytest.raises(SedimentEventError, match="declares routing|without a masked"):
        RFB.run_frozen_bed(abbott_case, tmp_path / "refused", **common)
    assert not (tmp_path / "refused").exists()
    s = RFB.run_frozen_bed(abbott_case, tmp_path / "window", allow_masked_nodata=True, **common)
    policy = s["mode"]["routing_policy"]
    assert policy["allow_masked_nodata"] is True and policy["n_active_cells"] == 498
    assert policy["graph_policy"] == "masked_nodata=True;pit_storage=True;flat_storage=True"
    grids = {}
    for path in sorted((tmp_path / "window").glob("*.npz")):
        with np.load(path) as data:
            grids.update({k: np.asarray(data[k]) for k in data.files if k not in grids})
    active = grids["active"].astype(bool)
    for name in ("cumulative_rain_m", "depth_m", "soil_water_m"):
        if name in grids:
            assert np.all(grids[name][~active] == 0.0), name
    for name in ("cumulative_pickup_kg", "cumulative_deposition_kg"):
        if name in grids:
            assert np.all(grids[name][~active] == 0.0), name
    assert np.all(grids["cumulative_rain_m"][active] > 0.0)
