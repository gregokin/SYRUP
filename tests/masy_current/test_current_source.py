"""Current source qualification stays distinct; native parameters keep native meaning."""
import dataclasses
import os
import shutil
from pathlib import Path

import pytest

from maple_syrup import native_case_profile as ncp
from maple_syrup.pond_experiment import PondRunConfigError, hydraulic_from_parameters


def test_historical_and_current_terrain_pins_are_distinct():
    old = ncp._profile_pins(ncp.TERRAIN_CUDA_PROFILE_NAME)
    new = ncp._profile_pins(ncp.UPDATED_TERRAIN_CUDA_PROFILE_NAME)
    assert old["commit"] == "c4b9343706240d3f98e9abb9c7274958a45438cc"
    assert new["commit"] == "cac231e92ce963ee749a413be50ae8fd5d0c1e2c"
    assert old["package_digest"] != new["package_digest"]
    assert new["package_file_count"] == 425
    assert ncp._is_terrain(ncp.UPDATED_TERRAIN_CUDA_PROFILE_NAME)


def test_real_current_bundle_refuses_historical_profile_and_wrong_syrup():
    target = os.environ.get("MASY_CURRENT_MAPLE_BUNDLE")
    if target is None:
        pytest.skip("current committed MAPLE bundle explicitly required")
    source = ncp.verify_source_profile(target, profile=ncp.UPDATED_TERRAIN_PROFILE_NAME)
    source.recheck()
    assert source.profile == ncp.UPDATED_TERRAIN_PROFILE_NAME
    assert source.device_runtime_capability is False
    with pytest.raises(ncp.NativeCaseProfileError, match="selected profile"):
        ncp.verify_source_profile(target, profile=ncp.TERRAIN_PROFILE_NAME)
    with pytest.raises(ncp.NativeCaseProfileError, match="SYRUP package digest"):
        ncp.verify_source_profile(target, profile=ncp.UPDATED_TERRAIN_PROFILE_NAME, expected_syrup_digest="0" * 64)


def test_current_cuda_plan_counts_the_actual_fixed_base_and_domain_leaves(tmp_path):
    target, original = os.environ.get("MASY_CURRENT_MAPLE_BUNDLE"), os.environ.get("MASY_CURRENT_SYNTHETIC_CASE")
    if target is None or original is None:
        pytest.skip("explicit current bundle and authored synthetic case required")
    from maple_syrup import native_dense_cuda_profile as nd
    source = ncp.verify_source_profile(target, profile=ncp.UPDATED_TERRAIN_CUDA_PROFILE_NAME)
    case = tmp_path / "case"
    case.mkdir()
    for name in ("case.yaml", "model.yaml", "wind.yaml", "slope.yaml"):
        shutil.copyfile(Path(original) / name, case / name)
    shutil.copytree(Path(original) / "source", case / "source")
    admission = ncp.admit_package_case(source, case)
    plan = nd.plan_native_dense_cuda(admission, device_id=0,
        caller_host_reserve_bytes=0, caller_device_reserve_bytes=0)
    # Physical census of this genuine 16x8 fixture: 24 bed/fraction transfers,
    # one fixed-base raster and six domain rasters. This test touches no device.
    assert len(nd._terrain_leaves(admission.compiled)) == 7
    assert plan.n_leaf_occurrences == 31
    assert plan.transfer_bytes == 86384
    assert plan.terrain_bytes == 3328


def test_local_inertial_default_and_explicit_donor_have_same_physics_identity():
    default, a = hydraulic_from_parameters({"kind": "local_inertial"})
    donor, b = hydraulic_from_parameters({"kind": "local_inertial", "limiter": "donor"})
    off, c = hydraulic_from_parameters({"kind": "local_inertial", "limiter": "off"})
    assert default == donor and a["physical"] == b["physical"]
    assert a["physical"] != c["physical"] and off.limiter == "off"
    assert a["physical"]["friction_treatment"] == "implicit_quadratic"


@pytest.mark.parametrize("raw", [
    {}, {"kind": "other"}, {"kind": "local_inertial", "limiter": False},
    {"kind": "method5", "limiter": "donor"},
    {"kind": "implicit_pressure", "limiter": "donor"},
    {"kind": "local_inertial", "momentum_weight": 0.6},
])
def test_native_parameter_refusals(raw):
    with pytest.raises(PondRunConfigError):
        hydraulic_from_parameters(raw)


@pytest.mark.parametrize("raw, expected", [
    ({"kind": "local_inertial", "momentum_weight": 0.9}, "DampedHydraulicControl"),
    ({"kind": "method5"}, "Method5HydraulicControl"),
    ({"kind": "implicit_pressure"}, "ImplicitPressureHydraulicControl"),
])
def test_all_published_controls_are_typed_and_recorded(raw, expected):
    control, record = hydraulic_from_parameters(raw)
    assert type(control).__name__ == expected
    assert record["physical"]["class"] == expected
    assert set(dataclasses.asdict(control)) <= set(record["physical"])
