"""Task G: Abbott 300700 standardized companion and the explicit Plot1-schema `masked_input` opt-in.

Real objects only: the pinned upstream archive, the local MAHLERAN reference, the qualified MAPLE39 compiler/loader.
No Fortran, storm or GPU is run. The GPU test is PREPARATION-ONLY (the real device-side preparation is run with the
host backend; root runs the device). Every tamper works on a copy under tmp_path."""

from __future__ import annotations

import json
import shutil
import types
from pathlib import Path

import numpy as np
import pytest

import prepare_abbott as PA
import prepare_p1 as P1
import os
FIXTURE_ROOT = Path(os.environ.get("SYRUP_FIXTURE_ROOT", str(Path(__file__).resolve().parents[2])))  # external data/artifact root; see docs/additional_mahleran_cases/portable_fixtures.md

ISO = Path(__file__).resolve().parents[2]
RECIPE = ISO / "cases/abbott_companion/recipe.yaml"
UPSTREAM = (FIXTURE_ROOT / "cases/mahleran_inputs/source/Test2_Abbott_300700")


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    if not UPSTREAM.is_dir():
        pytest.skip(f"upstream MAHLERAN inputs absent: {UPSTREAM} (set SYRUP_FIXTURE_ROOT; see docs/additional_mahleran_cases/portable_fixtures.md)")
    root = tmp_path_factory.mktemp("abbott")
    upstream_before = {p.name: P1.sha(p) for p in UPSTREAM.iterdir()}
    report = PA.prepare(root / "prep")
    assert {p.name: P1.sha(p) for p in UPSTREAM.iterdir()} == upstream_before  # raw archive untouched
    return root / "prep", report


@pytest.fixture(scope="module")
def imported(qualified, prepared, tmp_path_factory):
    from maple_syrup.case_import import generate_plot1_case, load_recipe
    out = tmp_path_factory.mktemp("abbott_case") / "case"
    PA.check_prepared(prepared[0])
    summary = generate_plot1_case(load_recipe(RECIPE, mahleran_root=prepared[0]), out,
                                  expected_maple_root=qualified["expected_maple_root"])
    PA.check_prepared(prepared[0])  # the import read the prepared tree only
    return out, summary


# ----------------------------------------------------------------------------- preparation
def test_prepared_companion_transforms_and_check(prepared):
    out, r = prepared
    assert PA.check_prepared(out)["n_build_sources_verified"] == 95
    assert r["build"]["name"] == P1.DEFAULT_LEDGER_BUILD  # corrected ledger build (infilt.for:71 r2(i, j))
    assert P1.sha(out / P1.CORRECTED_INFILT_PATH) == P1.CORRECTED_INFILT_SHA256 == r["build"]["infilt_for_sha256"]
    g = r["grain_closure"]
    assert g["raw_sum_unique"] == [0.9999] and g["n_active_cells"] == 498
    assert g["effective_sum_max_abs_deviation_fp64"] == 0.0
    assert all(n == 498 for n in g["changed_tokens_by_map"].values())
    assert r["active_mask"] == {"n_active": 498, "n_inactive_interior": 63, "rule": "interior rainfall-scaling value != nodata"}
    by_file = {rec["file"]: rec for rec in r["inputs"]}
    for name in (PA.DEM, PA.RM, PA.PAVE, PA.THETA):
        assert by_file[name]["tokens_verbatim"] is True and by_file[name]["source"]["equals_reference_copy"]
    case = out / "Input" / PA.CASE
    # inactive / nodata / ring tokens of the effective grain maps are verbatim; active cells are closed exactly
    raw = {k: PA.parse_raster(k, P1.lf_normalize(k, (UPSTREAM / k).read_bytes()))[1] for k in PA.RAW_PHI}
    eff = {k: PA.parse_raster(k, (case / k).read_bytes())[1] for k in PA.EFFECTIVE_PHI}
    rm = PA.parse_raster(PA.RM, (case / PA.RM).read_bytes())[1]
    for i in range(35 * 19):
        r_, c_ = divmod(i, 19)
        active = 0 < r_ < 34 and 0 < c_ < 18 and float(rm[i]) != -9999.0
        cell = [float(eff[e][i]) for e in PA.EFFECTIVE_PHI]
        if active:
            assert sum(cell) == 1.0
        else:
            assert [eff[e][i] for e in PA.EFFECTIVE_PHI] == [raw[k][i] for k in PA.RAW_PHI]
    assert set(PA.parse_raster(PA.VEG_ZERO, (case / PA.VEG_ZERO).read_bytes())[1]) == {"0"}
    assert set(PA.parse_raster(PA.STYPE, (case / PA.STYPE).read_bytes())[1]) == {"1"}
    assert r["dat_audit"]["status"].startswith("inventory only")
    assert any(f["dat"] == "300700a.dat" and f["files"] == ["300700A.dat"] for f in r["dat_audit"]["file_name_lines"])
    rain = by_file[PA.RAIN]["rainfall"]
    assert rain["duration_s"] == 2220.0 and rain["n_intervals"] == 37
    xml = (out / "mahleran_input.xml").read_text()
    assert '<stormlength value="5400.0" />' in xml and '<flow-routing_solution_method value="5" />' in xml


def test_prepare_refusals_and_check_detects_tamper(prepared, tmp_path):
    out, _ = prepared
    with pytest.raises(P1.PrepareError, match="exists"):
        PA.prepare(out)
    copy = tmp_path / "copy"
    shutil.copytree(out, copy)
    target = copy / "Input" / PA.CASE / PA.EFFECTIVE_PHI[0]
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(P1.PrepareError, match="changed"):
        PA.check_prepared(copy)
    src = copy / "src" / "MAHLERAN.f90"
    if not src.exists():
        src = next(p for p in sorted((copy / "src").rglob("*")) if p.is_file())
    target.write_bytes(target.read_bytes()[:-1])
    src.write_bytes(src.read_bytes() + b"!")
    with pytest.raises(P1.PrepareError):
        PA.check_prepared(copy)


# ----------------------------------------------------------------------------- recipe opt-in: strict defaults unchanged
def test_strict_recipes_keep_their_record_shape(qualified):
    from maple_syrup.case_import import load_recipe
    for name in ("plot1", "plot2_companion", "plot3_companion", "plot4_companion"):
        recipe = load_recipe(ISO / f"cases/{name}/recipe.yaml")
        assert recipe.masked_input is None and "masked_input" not in recipe.as_record()
    masked = load_recipe(RECIPE)
    assert masked.as_record()["masked_input"]["routing"] == {"allow_masked_nodata": True, "allow_pit_storage": True,
                                                            "allow_flat_storage": True}


def _recipe_variant(tmp_path, mutate):
    import yaml
    raw = yaml.safe_load(RECIPE.read_text())
    mutate(raw)
    (tmp_path / "recipe").mkdir(exist_ok=True)
    path = tmp_path / "recipe" / "recipe.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


@pytest.mark.parametrize("mutate,msg", [
    (lambda r: r["masked_input"].update(policy="fill_everything"), "policy must be"),
    (lambda r: r["masked_input"].update(extra=1), "exactly keys"),
    (lambda r: r["masked_input"]["routing"].update(allow_masked_nodata=False), "must be true"),
    (lambda r: r["masked_input"]["routing"].update(allow_pit_storage=False), "needs allow_pit_storage"),
    (lambda r: r["masked_input"]["routing"].update(allow_pit_storage="yes"), "must be bool"),
    (lambda r: r["masked_input"].update(expected_n_active=0), "positive integer"),
    (lambda r: r["masked_input"].update(nodata_value=float("nan")), "finite"),
    (lambda r: r["masked_input"].update(inactive_bed_placeholder="dem_minimum"), "inactive_bed_placeholder"),
    (lambda r: r.update(unknown_section={}), "exactly keys"),
])
def test_invalid_masked_recipes_are_refused(qualified, tmp_path, mutate, msg):
    from maple_syrup.case_import import Plot1ImportError, load_recipe
    with pytest.raises(Plot1ImportError, match=msg):
        load_recipe(_recipe_variant(tmp_path, mutate))


# ----------------------------------------------------------------------------- refusals BEFORE mutation
def _tampered_tree(prepared, tmp_path, fname, cell, token):
    """Copy of the prepared tree with ONE raster token replaced (cell = full north-first row, col)."""
    copy = tmp_path / "prep"
    shutil.copytree(prepared[0], copy)
    path = copy / "Input" / PA.CASE / fname
    header, tokens = PA.parse_raster(fname, path.read_bytes())
    tokens[cell[0] * 19 + cell[1]] = token
    path.write_bytes(PA.layout(header, tokens))
    return copy


def _first_cells(prepared):
    rm = PA.parse_raster(PA.RM, (prepared[0] / "Input" / PA.CASE / PA.RM).read_bytes())[1]
    inside = [(r, c) for r in range(1, 34) for c in range(1, 18)]
    active = next(rc for rc in inside if float(rm[rc[0] * 19 + rc[1]]) != -9999.0)
    inactive = next(rc for rc in inside if float(rm[rc[0] * 19 + rc[1]]) == -9999.0)
    return active, inactive


@pytest.mark.parametrize("case,msg", [
    ("active_dem_nodata", "nodata/missing height"),
    ("inactive_dem_nodata", "nodata/missing height"),
    ("active_pave_nodata", "does not coincide"),
    ("inactive_pave_valid", "does not coincide"),
    ("active_theta_out_of_range", "outside the valid range"),
    ("active_rain_weight_zero", "neither the nodata marker nor positive"),
])
def test_invalid_masked_inputs_refused_before_any_output(qualified, prepared, tmp_path, case, msg):
    from maple_syrup.case_import import Plot1ImportError, generate_plot1_case, load_recipe
    act, ina = _first_cells(prepared)
    fname, cell, token = {"active_dem_nodata": (PA.DEM, act, "-9999"), "inactive_dem_nodata": (PA.DEM, ina, "-9999"),
                          "active_pave_nodata": (PA.PAVE, act, "-9999"), "inactive_pave_valid": (PA.PAVE, ina, "50"),
                          "active_theta_out_of_range": (PA.THETA, act, "1.5"),
                          "active_rain_weight_zero": (PA.RM, act, "0")}[case]
    tree = _tampered_tree(prepared, tmp_path, fname, cell, token)
    out = tmp_path / "never_created"
    with pytest.raises(Plot1ImportError, match=msg):
        generate_plot1_case(load_recipe(RECIPE, mahleran_root=tree), out, expected_maple_root=qualified["expected_maple_root"])
    assert not out.exists()


def test_declared_counts_must_match(qualified, prepared, tmp_path):
    from maple_syrup.case_import import Plot1ImportError, generate_plot1_case, load_recipe
    path = _recipe_variant(tmp_path, lambda r: r["masked_input"].update(expected_n_active=497))
    with pytest.raises(Plot1ImportError, match="498 active / 63 inactive"):
        generate_plot1_case(load_recipe(path, mahleran_root=prepared[0]), tmp_path / "x",
                            expected_maple_root=qualified["expected_maple_root"])
    assert not (tmp_path / "x").exists()


# ----------------------------------------------------------------------------- real MAPLE39 masked import
def test_masked_import_compiles_and_reverifies(qualified, imported, prepared):
    from maple_syrup.case_import import verify_plot1_case
    case_dir, summary = imported
    assert summary["status"] == "ok"
    v = verify_plot1_case(case_dir, expected_maple_root=qualified["expected_maple_root"])
    f, rep = v.fields, v.report
    active = f["active"]
    assert active.shape == (33, 17) and int(active.sum()) == 498 and int(f["inactive_interior"].sum()) == 63
    assert np.array_equal(f["inactive_interior"], ~active)
    # actual source identity: the full DEM (every cell finite) and the full rainfall-scaling map are kept
    dem_nf = np.array([float(t) for t in PA.parse_raster(PA.DEM, (prepared[0] / "Input" / PA.CASE / PA.DEM).read_bytes())[1]]
                      ).reshape(35, 19)
    assert np.array_equal(f["legacy_full_elevation_m"], dem_nf[::-1]) and np.array_equal(f["elevation_source_m"], dem_nf[::-1][1:-1, 1:-1])
    assert np.all(f["legacy_full_rainfall_scaling"][1:-1, 1:-1][~active] == -9999.0)
    # active properties exact; inactive placeholders bed-only and declared
    assert np.all(f["rainfall_scaling"][active] == 1.0) and np.all(f["rainfall_scaling"][~active] == 0.0)
    assert np.all(f["saturated_soil_moisture"] == 0.395)
    assert np.all(f["pavement_cover_fraction"][~active] == 0.0) and f["pavement_cover_fraction"][active].min() >= 0.28
    final = f["phi_final"]
    assert np.abs(final.sum(-1) - 1.0).max() <= 1e-12
    first = tuple(rep["masked_input"]["first_active_cell_maple_rc"])
    assert np.all(f["phi_normalized"][~active] == f["phi_normalized"][first])
    gravel = final[..., 4] + final[..., 5]
    np.testing.assert_allclose(gravel[active], f["pavement_cover_fraction"][active], rtol=0, atol=1e-15)
    m = rep["masked_input"]
    assert m["n_active"] == 498 and len(m["inactive_cells_maple_rc"]) == 63
    assert m["placeholders"]["plot1.rainfall_scaling"]["inactive_value"] == 0.0
    assert rep["terrain"]["interior_rmask_all_nonnegative"] is False
    assert rep["recipe"]["masked_input"]["policy"] == "rainfall_scaling_nodata_inactive"
    # the genuine finite MAPLE bed exists on every cell, active ones with their own resolved composition
    voxel = np.asarray(v.case.voxel_column.mass_kg)
    assert voxel.shape[:2] == (33, 17) and np.all(voxel.sum(axis=(2, 3)) > 0.0)


def test_real_graph_matches_root_probe_and_native_audit(qualified, imported):
    from maple_syrup.case_import import verify_plot1_case
    from maple_syrup.routing import RoutingGraphError, build_routing_graph, plot1_routing_graph
    v = verify_plot1_case(imported[0], expected_maple_root=qualified["expected_maple_root"])
    g = plot1_routing_graph(v.fields, v.report, allow_masked_nodata=True, allow_pit_storage=True, allow_flat_storage=True)
    assert int(np.asarray(g.active).sum()) == 498 and int(np.asarray(g.outlet).sum()) == 20
    assert int(np.asarray(g.pit_storage).sum()) == 0
    assert g.policy == "masked_nodata=True;pit_storage=True;flat_storage=True"
    active = v.fields["active"]
    assert np.array_equal(np.asarray(g.aspect)[active], v.fields["legacy_d4_aspect"][active])  # independent native audit
    # root's probe call on the ACTUAL raw upstream DEM / scaling map (CRLF tolerant parse), independent of the import
    def raw(name):
        tokens = (UPSTREAM / name).read_text("latin-1").split()[12:]
        return np.array([float(t) for t in tokens]).reshape(35, 19)[::-1]
    z, rm = raw(PA.DEM), raw(PA.RM)
    probe = build_routing_graph(z, rm < 0, np.full((33, 17), 21.45), 0.5, active_mask=rm[1:-1, 1:-1] >= 0,
                                nodata_value=-9999.0, allow_masked_nodata=True, allow_pit_storage=True,
                                allow_flat_storage=True)
    assert probe.input_sha256 == g.input_sha256 and np.array_equal(np.asarray(probe.outlet), np.asarray(g.outlet))
    with pytest.raises(RoutingGraphError, match="exactly for a masked_input import"):
        plot1_routing_graph(v.fields, v.report)
    stripped = {k: val for k, val in v.report.items() if k != "masked_input"}
    with pytest.raises(RoutingGraphError, match="exactly for a masked_input import"):
        plot1_routing_graph(v.fields, stripped, allow_masked_nodata=True)


def test_preparation_requires_the_declared_policy_exactly(qualified, imported):
    from maple_syrup.case_import import verify_plot1_case
    from maple_syrup.sediment_event import SedimentEventError
    from maple_syrup.sediment_experiment import prepare_verified_sediment_case
    v = verify_plot1_case(imported[0], expected_maple_root=qualified["expected_maple_root"])
    for kwargs in ({}, {"allow_masked_nodata": True}, {"allow_pit_storage": True, "allow_flat_storage": True},
                   {"allow_masked_nodata": True, "allow_pit_storage": True}):
        with pytest.raises(SedimentEventError, match="declares routing|without a masked"):
            prepare_verified_sediment_case(v, **kwargs)
    p = prepare_verified_sediment_case(v, allow_masked_nodata=True, allow_pit_storage=True, allow_flat_storage=True)
    active = v.fields["active"]
    assert np.array_equal(np.asarray(p["column"].active_mask), active)
    assert np.all(np.asarray(p["soil0"])[~active] == 0.0) and np.all(np.asarray(p["soil0"])[active] > 0.0)
    assert p["state0"].terrain.nodata_value == -9999.0 and p["graph"].policy.startswith("masked_nodata=True")
    assert p["schedule"].edges_s[-1] - p["schedule"].edges_s[0] == 2220.0 and p["end"] == 5400.0


def test_strict_case_refuses_masked_opt_in(qualified, prepared, tmp_path):
    """A strict Plot1 import never takes the masked path."""
    p1 = (FIXTURE_ROOT / "outputs/additional_mahleran_cases/input_p1/maple_case")
    if not p1.is_dir():
        pytest.skip("root p1 case absent")
    from maple_syrup.case_import import verify_plot1_case
    from maple_syrup.sediment_event import SedimentEventError
    from maple_syrup.sediment_experiment import prepare_verified_sediment_case
    v = verify_plot1_case(p1, expected_maple_root=qualified["expected_maple_root"])
    assert "masked_input" not in v.report and "active" not in v.fields
    with pytest.raises(SedimentEventError, match="without a masked_input import"):
        prepare_verified_sediment_case(v, allow_masked_nodata=True)


def test_legacy_case_and_gpu_preparation_forward_the_masked_policy(qualified, imported, monkeypatch):
    """PREPARATION-ONLY: the CPU LegacyCase is built (no step run) and the real device-side preparation is run with the
    host backend; the forwarded keywords and the existing host/device digest guard are exercised. Not a GPU result."""
    import maple_syrup.sediment_experiment as se
    from maple_syrup import legacy_driver as D
    from maple_syrup.legacy_case import LegacyCaseError, legacy_case_for
    from maple_syrup.legacy_gpu_driver import gpu_hydrology_inputs, plot1_graph_policy_kwargs
    monkeypatch.setenv("MAPLE_SYRUP_EXPECTED_MAPLE_ROOT", str(qualified["expected_maple_root"]))
    with pytest.raises(LegacyCaseError, match="plot1 only"):
        legacy_case_for("rfid", imported[0], allow_masked_nodata=True)
    case = legacy_case_for("plot1", imported[0], allow_pit_storage=True, allow_flat_storage=True, allow_masked_nodata=True)
    assert case.record["routing_policy"]["allow_masked_nodata"] is True and int(np.asarray(case.graph.active).sum()) == 498
    assert float(case.rainfall_scale.sum()) == 498.0
    kwargs = plot1_graph_policy_kwargs(case.graph)
    assert kwargs == {"allow_pit_storage": True, "allow_flat_storage": True, "allow_masked_nodata": True}
    real, calls = se.prepare_verified_sediment_case, []
    monkeypatch.setattr(se, "prepare_verified_sediment_case",
                        lambda verified, **kw: calls.append(dict(kw)) or real(verified, **{**kw, "backend": "numpy"}))
    graph, _column, _field, _storm = gpu_hydrology_inputs(case)
    assert calls == [{"backend": "cupy", "end_s": case.end_s, **kwargs}]
    assert graph.input_sha256 == case.graph.input_sha256 and graph.policy == case.graph.policy
    args = types.SimpleNamespace(allow_pit_storage=True, allow_flat_storage=True, allow_masked_nodata=True)
    record = D.routing_policy_record(case, args)["routing_policy"]
    assert record["allow_masked_nodata"] is True and record["n_active_cells"] == 498
    assert D.routing_policy_record(case, types.SimpleNamespace()) == {}  # strict receipts unchanged
