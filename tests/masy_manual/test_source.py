"""Separate manual-parameter source admission; no device or transport here."""
import os
from pathlib import Path
import shutil
import pytest
from maple_syrup import native_case_profile as ncp
from maple_syrup import native_dense_cuda_profile as nd
from maple_syrup import dense_cuda_source as dcs


def test_manual_names_do_not_retag_historical_sources():
    new = ncp._profile_pins(ncp.MANUAL_TERRAIN_PROFILE_NAME)
    old = ncp._profile_pins(ncp.UPDATED_TERRAIN_PROFILE_NAME)
    assert old["commit"] == "cac231e92ce963ee749a413be50ae8fd5d0c1e2c"
    assert new["commit"] != old["commit"]
    assert new["package_digest"] != old["package_digest"]
    assert nd._profiles(ncp.MANUAL_TERRAIN_CUDA_PROFILE_NAME)[1] == dcs.PROFILE_NATIVE_TERRAIN_20261205
    assert nd._profiles(ncp.UPDATED_TERRAIN_CUDA_PROFILE_NAME)[1] == dcs.PROFILE_NATIVE_TERRAIN_20261203


def test_genuine_manual_bundle_cannot_use_an_old_source_name():
    target = os.environ.get("MASY_MANUAL_MAPLE_BUNDLE")
    if not target:
        pytest.skip("explicit genuine manual-parameter bundle required")
    source = ncp.verify_source_profile(target, profile=ncp.MANUAL_TERRAIN_PROFILE_NAME)
    source.recheck()
    assert source.device_runtime_capability is False
    for profile in (ncp.UPDATED_TERRAIN_PROFILE_NAME, ncp.TERRAIN_PROFILE_NAME):
        with pytest.raises(ncp.NativeCaseProfileError, match="selected profile"):
            ncp.verify_source_profile(target, profile=profile)
    with pytest.raises(ncp.NativeCaseProfileError, match="SYRUP package digest"):
        ncp.verify_source_profile(target, profile=ncp.MANUAL_TERRAIN_PROFILE_NAME, expected_syrup_digest="0" * 64)


def test_genuine_case_keeps_native_manual_values_and_transfer_census(tmp_path):
    target, original = os.environ.get("MASY_MANUAL_MAPLE_BUNDLE"), os.environ.get("MASY_MANUAL_SYNTHETIC_CASE")
    if not target or not original:
        pytest.skip("explicit manual source and synthetic authored case required")
    case = tmp_path / "case"
    case.mkdir()
    for name in ("case.yaml", "model.yaml", "wind.yaml", "slope.yaml"):
        shutil.copyfile(Path(original) / name, case / name)
    shutil.copytree(Path(original) / "source", case / "source")
    source = ncp.verify_source_profile(target, profile=ncp.MANUAL_TERRAIN_CUDA_PROFILE_NAME)
    admission = ncp.admit_package_case(source, case)
    reduced = admission.compiled.config.reduced_detachment
    assert reduced.parameter_source == "manual" and reduced.user_prescribed
    assert reduced.coefficient_c == 3. and reduced.impact_threshold_m_s == .2
    plan = nd.plan_native_dense_cuda(admission, device_id=0, caller_host_reserve_bytes=0, caller_device_reserve_bytes=0)
    assert len(nd._terrain_leaves(admission.compiled)) == 7
    assert plan.n_leaf_occurrences == 31 and plan.transfer_bytes == 86384 and plan.terrain_bytes == 3328
