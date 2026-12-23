"""Actual-bundle tests of the additive `native_maple_terrain_20261222` profile (accepted current MAPLE 4b90cbaf).

Run in a FRESH interpreter whose PYTHONPATH selects Root's genuine materialized bundle (editable overlay + source/src)
and the candidate src, with SYRUP_CURRENT_MAPLE_BUNDLE naming that bundle. Without the variable every test skips (the
opt-in was not requested); a configured but wrong origin fails. Nothing native is substituted: the real
verify/recheck, resolver, compiler, loader, Dense preparation and MAPLE bed exchange run on an owned authored case.
CPU only; the CUDA test plans/associates only and executes nothing on a device.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import maple_syrup
from maple_syrup import native_case_profile as ncp
from maple_syrup import native_maple_terrain_20261222 as cur
from maple_syrup.provenance import source_tree_digest

import terrain_case as tc

BUNDLE = tc.configured_bundle()
pytestmark = pytest.mark.skipif(BUNDLE is None, reason="SYRUP_CURRENT_MAPLE_BUNDLE (genuine current MAPLE bundle) not configured")


def _syrup_digest() -> str:
    return source_tree_digest(Path(maple_syrup.__file__).resolve().parent).digest_sha256


def _maple_digest() -> str:
    import maple
    return source_tree_digest(Path(maple.__file__).resolve().parent).digest_sha256


@pytest.fixture(scope="module")
def origins():
    """Actual origins and source digests asserted before the module and again after it."""
    import maple
    before = (Path(maple.__file__).resolve(), _maple_digest(), _syrup_digest())
    assert before[0] == BUNDLE / "source" / "src" / "maple" / "__init__.py"
    assert before[1] == cur.PINS["package_digest"]
    assert Path(maple_syrup.__file__).resolve().parents[1] == tc.CANDIDATE / "src"
    yield before
    after = (Path(maple.__file__).resolve(), _maple_digest(), _syrup_digest())
    assert after == before, "MAPLE origin/digest or SYRUP source changed during the module"


@pytest.fixture(scope="module")
def profile(origins):
    return ncp.verify_source_profile(BUNDLE, profile=ncp.CURRENT_TERRAIN_PROFILE_NAME, expected_syrup_digest=origins[2])


@pytest.fixture(scope="module")
def admitted(profile, tmp_path_factory):
    case = tc.build_case(tmp_path_factory.mktemp("current_terrain"))
    return ncp.admit_package_case(profile, case), case


# ------------------------------------------------------------------------------------------- source verification
def test_verify_and_recheck_bind_the_genuine_bundle(profile, origins):
    assert profile.profile == cur.PROFILE_NAME and profile.maple_commit == cur.PINS["commit"] == "4b90cbaf31bf611e318fa2995bd161a97e92b6ca"
    assert profile.bundle_id == cur.REFERENCE_BUNDLE_ID == BUNDLE.name
    assert profile.package_digest == cur.PINS["package_digest"] and profile.project_digest == cur.PINS["project_digest"]
    assert profile.syrup_package_digest == origins[2] and profile.device_runtime_capability is False
    before = (profile.profile, profile.bundle_id, profile.package_digest, profile.syrup_package_digest)
    assert profile.recheck() is None
    assert (profile.profile, profile.bundle_id, profile.package_digest, profile.syrup_package_digest) == before
    import json
    manifest = (BUNDLE / "bundle-manifest.json").read_bytes()
    import hashlib
    assert hashlib.sha256(manifest).hexdigest() == cur.REFERENCE_MANIFEST_SHA256
    assert json.loads(manifest)["bundle_id"] == cur.REFERENCE_BUNDLE_ID


@pytest.mark.parametrize("name", ["PROFILE_NAME", "TERRAIN_PROFILE_NAME", "UPDATED_TERRAIN_PROFILE_NAME",
                                  "MANUAL_TERRAIN_PROFILE_NAME", "LATEST_TERRAIN_PROFILE_NAME", "CURRENT_PROFILE_NAME"])
def test_historical_profiles_refuse_the_current_bundle(name, origins):
    with pytest.raises(ncp.NativeCaseProfileError, match="origin|selected pinned source|package digest"):
        ncp.verify_source_profile(BUNDLE, profile=getattr(ncp, name))


def test_wrong_syrup_digest_and_cuda_name_in_cpu_process(origins):
    with pytest.raises(ncp.NativeCaseProfileError, match="SYRUP package digest"):
        ncp.verify_source_profile(BUNDLE, profile=ncp.CURRENT_TERRAIN_PROFILE_NAME, expected_syrup_digest="0" * 64)
    cuda_name = ncp.verify_source_profile(BUNDLE, profile=ncp.CURRENT_TERRAIN_CUDA_PROFILE_NAME)
    assert cuda_name.device_runtime_capability is True  # a source capability only; no device is touched


# ------------------------------------------------------------------------------------------- native admission
def test_resolve_compile_load_of_an_authored_imported_elevation_package(admitted):
    adm, case = admitted
    c = adm.compiled
    assert adm.profile_name == ncp.CURRENT_TERRAIN_PROFILE_NAME and adm.is_terrain
    assert tuple(f for f in c.__dataclass_fields__) == cur.PINS["compiled_fields"]
    assert c.case_import.elevation is not None and c.fixed_base is None and c.domain is None and c.leaf_vegetation is None
    assert c.fixed_base_admission is None  # CompiledCase memory admission record: none without a base
    assert adm.terrain["imported_elevation"] is True and adm.terrain["fixed_base"] is None
    assert [s[0] for s in adm.sources] and all(Path(s[2]).is_relative_to(case) for s in adm.sources)
    assert adm.recheck() is None
    re = ncp.load_admitted_case(ncp.verify_source_profile(BUNDLE, profile=ncp.CURRENT_TERRAIN_PROFILE_NAME), case, route="package")
    assert re.case_identity_sha256 == adm.case_identity_sha256
    np.testing.assert_array_equal(re.compiled.voxel_column.mass_kg, c.voxel_column.mass_kg)


def test_resolved_fixed_base_admission_is_the_native_record(profile, tmp_path):
    from maple.experiment import schema
    case = tc.build_case(tmp_path)
    res = schema.resolve_case_package(str(case))
    assert res.fixed_base_admission is None and not res.fixed_base.present
    assert ncp._check_resolved_fixed_base_admission(res, profile.profile, "t") is None
    assert ncp._check_resolved_fixed_base_admission(res, ncp.LATEST_TERRAIN_PROFILE_NAME, "t") is None  # older profile: not read


def test_raster_fixed_base_route_is_admitted_with_its_native_record(profile, tmp_path):
    from maple.experiment import schema
    z = tc.elevation_grid()
    case = tc.build_case(tmp_path, fixed_base={"elevation_m": {"builder": "uniform", "uniform": {"value": float(z.min() - 0.15)}}})
    res = schema.resolve_case_package(str(case))
    rec = ncp._check_resolved_fixed_base_admission(res, profile.profile, "t")
    assert rec is not None and rec["route"] == "raster_base" and rec is not res.fixed_base_admission
    adm = ncp.admit_package_case(profile, case)
    assert adm.compiled.fixed_base is not None and adm.terrain["fixed_base"] is not None
    assert adm.recheck() is None


def test_inconsistent_or_unadmitted_records_refuse(profile, tmp_path):
    import dataclasses
    from maple.experiment import schema
    z = tc.elevation_grid()
    case = tc.build_case(tmp_path, fixed_base={"elevation_m": {"builder": "uniform", "uniform": {"value": float(z.min() - 0.15)}}})
    res = schema.resolve_case_package(str(case))
    for bad, why in ((None, "no native admission record"),
                     ({**res.fixed_base_admission, "route": "periodic_ramp_aerodynamic_detrending"}, "not admitted"),
                     ({**res.fixed_base_admission, "sediment_boundary_x": "open"}, "another geometry")):
        with pytest.raises(ncp.NativeCaseProfileError, match=why):
            ncp._check_resolved_fixed_base_admission(dataclasses.replace(res, fixed_base_admission=bad), profile.profile, "t")
    absent = schema.resolve_case_package(str(tc.build_case(tmp_path / "b")))
    with pytest.raises(ncp.NativeCaseProfileError, match="although no base"):
        ncp._check_resolved_fixed_base_admission(dataclasses.replace(absent, fixed_base_admission={"route": "raster_base"}),
                                                 profile.profile, "t")


def _slope_envelope(case: Path) -> None:
    """The complete native periodic-ramp envelope (`PLANAR_PERIODIC_RAMP_REQUIRED_SETTINGS`) authored in slope.yaml."""
    import yaml
    (case / "slope.yaml").write_text(yaml.safe_dump({"regional_slope": {
        "enabled": True, "terrain": {"source": "fit_initial", "fit_region": "boundary"},
        "runtime": {"enabled": True, "aerodynamic_reference": "flat_reference_residual", "physical_edge_policy": "open_support"}}}))


def _closed_edges(raw):
    raw["geometry"]["surface_edge_policy"] = "closed"


def test_flat_planar_base_route_is_admitted(profile, tmp_path):
    from maple.experiment import schema
    z = tc.elevation_grid()
    case = tc.build_case(tmp_path, fixed_base={"planar": {"angle_deg": 0.0, "elevation_at_domain_center_m": float(z.min() - 0.15)}})
    res = schema.resolve_case_package(str(case))
    assert res.fixed_base_admission["route"] == "flat_plane"
    adm = ncp.admit_package_case(profile, case)
    assert adm.compiled.fixed_base is not None and adm.recheck() is None


def test_genuine_periodic_ramp_route_is_refused_before_compile(profile, tmp_path):
    """A genuinely authored planar ramp along a periodic axis WITH the complete native detrending envelope: MAPLE admits it
    (native wind support); the SYRUP profile refuses that route before any compile and writes nothing."""
    from maple.experiment import schema
    z = tc.elevation_grid()
    case = tc.build_case(tmp_path, fixed_base={"planar": {"angle_deg": 2.0, "upslope_azimuth_deg": 90.0,
                                                          "elevation_at_domain_center_m": float(z.min() - 0.15)}},
                         mutate=_closed_edges)
    _slope_envelope(case)
    res = schema.resolve_case_package(str(case))  # the genuine native resolver admits the envelope
    assert res.fixed_base_admission["route"] == "periodic_ramp_aerodynamic_detrending"
    with pytest.raises(ncp.NativeCaseProfileError, match="periodic_ramp_aerodynamic_detrending.*not admitted"):
        ncp.admit_package_case(profile, case)
    assert not (case / "processed").exists() and not (case / "provenance.yaml").exists()


def test_generated_terrain_without_imported_elevation_is_refused_before_compile(profile, tmp_path):
    def flat(raw):
        raw.pop("import")
        raw["topography"]["base"] = "flat"
    case = tc.build_case(tmp_path, mutate=flat)
    with pytest.raises(ncp.NativeCaseProfileError, match="import.elevation"):
        ncp.admit_package_case(profile, case)
    assert not (case / "processed").exists() and not (case / "provenance.yaml").exists()  # refused before native compile


def test_native_validation_failure_is_not_bypassed(profile, tmp_path):
    def bad_units(raw):
        raw["import"]["elevation"]["source"]["value_units"] = "feet"  # deliberately ambiguous: native refusal
    case = tc.build_case(tmp_path, mutate=bad_units)
    with pytest.raises(ncp.NativeCaseProfileError, match="native resolve refused"):
        ncp.admit_package_case(profile, case)
    assert not (case / "processed").exists()


def test_tampered_source_raster_refuses_recheck(profile, tmp_path):
    case = tc.build_case(tmp_path)
    adm = ncp.admit_package_case(profile, case)
    src = case / "source" / "elevation.asc"
    src.write_text(src.read_text().replace("0.2", "0.3", 1))
    with pytest.raises(ncp.NativeCaseProfileError, match="changed since admission"):
        adm.recheck()


# ------------------------------------------------------------------------------------------- Dense CPU + bed exchange
def test_dense_cpu_preparation_and_conservative_native_exchange(admitted):
    from maple_syrup import native_dense_profile as nd
    from maple_syrup import sediment_bed as sb
    adm, _case = admitted
    prep = nd.prepare_native_dense_case(adm, caller_reserve_bytes=1 << 20)
    assert prep.profile_name == nd.CURRENT_TERRAIN_PROFILE_NAME == cur.DENSE_PROFILE_NAME
    assert prep.package_digest == cur.PINS["package_digest"] and prep.backend == "numpy" and prep.shape == (tc.NY, tc.NX)
    assert prep.bed.voxel_column.mass_kg is adm.compiled.voxel_column.mass_kg  # one bed authority, no clone
    from maple.aeolian.flux.face_flux import FaceFluxResult
    from maple.water import WaterProcessDemand
    from maple_syrup.conservation import reservoir_bound_kg

    bed, ctx = prep.bed, prep.context
    leaves = [bed.voxel_column.mass_kg, bed.active_layer.mass_kg, bed.water.depth_m, bed.water.mobile_mass_by_cell_class_kg]
    saved = [np.array(a, copy=True) for a in leaves]
    src, dst = (1, 2), (1, 3)  # D4 neighbours (east crossing)
    ny, nx, nc = bed.active_layer.mass_kg.shape
    mobile0 = np.array(bed.water.mobile_mass_by_cell_class_kg, copy=True)
    before = np.asarray(sb.bed_inventory(bed)) + mobile0.sum(axis=(0, 1))
    layer = bed.active_layer.mass_kg[src]
    request = np.zeros((ny, nx, nc))
    request[src] = 0.25 * layer
    zeros = np.zeros_like(bed.active_layer.mass_kg)
    picked, pickup = sb.apply_bed_demand(bed, ctx, WaterProcessDemand(request, zeros))
    removed = np.asarray(pickup.actual_removal_by_cell_class_kg)[src].copy()
    assert removed.sum() > 0.0 and np.all(removed <= request[src] * (1 + 1e-12))  # served by the real holdings, never more
    pool = mobile0.copy()
    pool[dst] += removed
    with_pool = sb.with_water(picked, ctx, picked.water.depth_m, pool)
    xg, yg = np.zeros((ny, nx + 1, nc)), np.zeros((ny + 1, nx, nc))
    xn, yn = np.zeros_like(xg), np.zeros_like(yg)
    xg[src[0], dst[1]], xn[src[0], dst[1]] = removed, removed
    flux = FaceFluxResult(x_face_crossing_mass_kg=xg, y_face_crossing_mass_kg=yg,
                          x_face_net_crossing_mass_kg=xn, y_face_net_crossing_mass_kg=yn)
    deposit = np.zeros((ny, nx, nc))
    deposit[dst] = removed
    moved, result = sb.apply_bed_demand(with_pool, ctx, WaterProcessDemand(zeros, deposit, face_flux=flux))
    deposited = np.asarray(result.deposition_by_cell_class_kg)[dst]
    after = np.asarray(sb.bed_inventory(moved)) + np.asarray(moved.water.mobile_mass_by_cell_class_kg).sum(axis=(0, 1))
    slack = reservoir_bound_kg(16, before, after, removed, deposited)
    np.testing.assert_allclose(deposited, removed, rtol=0.0, atol=slack)  # class mass conserved through the real MAPLE bed
    np.testing.assert_allclose(after, before, rtol=0.0, atol=slack)
    np.testing.assert_array_equal(np.asarray(moved.water.depth_m), saved[2])  # no water created or removed by the bed exchange
    for a, b in zip(saved, leaves, strict=True):  # the caller's bed is never mutated
        np.testing.assert_array_equal(a, b)
    # refusal before mutation: an unphysical negative demand is refused by MAPLE and leaves every leaf untouched
    with pytest.raises(ValueError, match="(?i)negative|nonnegative|non-negative|>= ?0"):
        sb.apply_bed_demand(bed, ctx, WaterProcessDemand(-request, zeros))
    for a, b in zip(saved, leaves, strict=True):
        np.testing.assert_array_equal(a, b)


def test_layered_soil_owner_accepts_the_terrain_preparation(admitted, tmp_path):
    """The established layered-water fixture (`ncpcases.yaml_for`) on the genuine terrain Dense preparation: SYRUP's soil owner
    initializes from the actual MAPLE texture of this case (setup only: no event is advanced and no storage closure is asserted)."""
    import ncpcases as nc
    import yaml
    from maple_syrup import layered_case as layered
    from maple_syrup import native_dense_profile as nd
    adm, _case = admitted
    prep = nd.prepare_native_dense_case(adm, caller_reserve_bytes=1 << 20)
    path = tmp_path / "layered.yaml"
    path.write_text(yaml.safe_dump(nc.yaml_for(2)))
    setup = layered.prepare_layered_case(prep, layered.load_layered_config(path), caller_reserve_bytes=1 << 20,
                                         lifecycle_extra_reserve_bytes=1 << 20, available_bytes_fn=lambda: 1 << 40)
    assert setup.lifecycle_operator.shape == (tc.NY, tc.NX) and setup.lifecycle_operator.n_layers == 2
    assert setup.state.t_s == 0.0
    assert setup.identities is not None and dict(setup.plan)  # sealed setup identities and admitted plan exist


# ------------------------------------------------------------------------------------------- CUDA planning only
def test_cuda_registry_and_plan_on_the_real_admission(profile, tmp_path):
    from maple_syrup import dense_cuda_source as dcs
    from maple_syrup import native_dense_cuda_profile as ndc
    assert dcs._REGISTRY[dcs.PROFILE_NATIVE_TERRAIN_20261222]["package_sha256"] == cur.PINS["package_digest"] == _maple_digest()
    assert ndc._CUDA_ADMISSIONS[ncp.CURRENT_TERRAIN_CUDA_PROFILE_NAME] == (cur.DENSE_CUDA_PROFILE_NAME, dcs.PROFILE_NATIVE_TERRAIN_20261222)
    cuda_source = ncp.verify_source_profile(BUNDLE, profile=ncp.CURRENT_TERRAIN_CUDA_PROFILE_NAME)
    adm = ncp.admit_package_case(cuda_source, tc.build_case(tmp_path))
    plan = ndc.plan_native_dense_cuda(adm, device_id=0, caller_host_reserve_bytes=0, caller_device_reserve_bytes=0)
    assert plan.terrain_bytes == 0 and len(ndc._terrain_leaves(adm.compiled)) == 0  # no fixed base / footprint authored
    assert plan.n_leaf_occurrences > 0 and plan.transfer_bytes > 0
    # with an authored raster base the one genuine fixed-base leaf is counted in the plan (no device is touched)
    z = tc.elevation_grid()
    based = ncp.admit_package_case(cuda_source, tc.build_case(
        tmp_path / "b", fixed_base={"elevation_m": {"builder": "uniform", "uniform": {"value": float(z.min() - 0.15)}}}))
    based_plan = ndc.plan_native_dense_cuda(based, device_id=0, caller_host_reserve_bytes=0, caller_device_reserve_bytes=0)
    assert len(ndc._terrain_leaves(based.compiled)) >= 1 and based_plan.terrain_bytes > 0
    assert based_plan.n_leaf_occurrences > plan.n_leaf_occurrences
    # a CPU-profile admission is not a CUDA source admission
    cpu_adm = ncp.admit_package_case(ncp.verify_source_profile(BUNDLE, profile=ncp.CURRENT_TERRAIN_PROFILE_NAME),
                                     tc.build_case(tmp_path / "c"))
    with pytest.raises(ndc.NativeDenseCudaProfileError, match="admission, got 'native_maple_terrain_20261222_case_latitude_cpu_v1'"):
        ndc.plan_native_dense_cuda(cpu_adm, device_id=0, caller_host_reserve_bytes=0, caller_device_reserve_bytes=0)
