"""Actual source-bound current MAPLE admission; synthetic source-owned cases only."""
import dataclasses
import os
import shutil
import sys
from pathlib import Path

import pytest
import yaml

from maple_syrup import native_case_profile as ncp
from maple_syrup import native_dense_profile as nd
from maple_syrup.provenance import source_tree_digest


@pytest.fixture
def current_source():
    target = os.environ.get('SYRUP_TEST_MAPLE_20261222_BUNDLE')
    root = os.environ.get('SYRUP_TEST_MAPLE_20261222_ROOT')
    if not target or not root:
        pytest.skip('explicit current committed MAPLE bundle and source fixture required')
    package = Path(__file__).resolve().parents[1] / 'src/maple_syrup'
    digest = source_tree_digest(package).digest_sha256
    profile = ncp.verify_source_profile(target, profile=ncp.PLANAR_TERRAIN_PROFILE_NAME,
                                        expected_syrup_digest=digest)
    return profile, Path(root), Path(target), digest


def author(root, destination):
    shutil.copytree(root / 'cases/planar_fixed_bed_periodic', destination)
    case = yaml.safe_load((destination / 'case.yaml').read_text())
    case['location'] = {'latitude_deg': 32.}
    (destination / 'case.yaml').write_text(yaml.safe_dump(case, sort_keys=False))
    return destination


def test_current_planar_admission_and_dense_preparation_keep_native_arrays(current_source, tmp_path):
    profile, root, _, _ = current_source
    admission = ncp.admit_package_case(profile, author(root, tmp_path / 'case'))
    prepared = nd.prepare_native_dense_case(admission, caller_reserve_bytes=0,
                                            available_bytes_fn=lambda: 1 << 30)
    assert prepared.profile_name == nd.PLANAR_TERRAIN_PROFILE_NAME
    assert prepared.bed.voxel_column.mass_kg is admission.compiled.voxel_column.mass_kg
    assert prepared.bed.active_layer.mass_kg is admission.compiled.active_layer.mass_kg
    assert prepared.context.fixed_base.elevation_m is admission.compiled.fixed_base.elevation_m
    loaded = ncp.load_admitted_case(profile, tmp_path / 'case', route='package')
    assert loaded.case_identity_sha256 == admission.case_identity_sha256
    profile.recheck()


def test_current_bundle_does_not_rebind_old_profile_or_accept_wrong_syrup(current_source):
    _, _, bundle, digest = current_source
    with pytest.raises(ncp.NativeCaseProfileError):
        ncp.verify_source_profile(bundle, profile=ncp.LATEST_TERRAIN_PROFILE_NAME,
                                  expected_syrup_digest=digest)
    with pytest.raises(ncp.NativeCaseProfileError):
        ncp.verify_source_profile(bundle, profile=ncp.PLANAR_TERRAIN_PROFILE_NAME,
                                  expected_syrup_digest='0' * 64)


def test_missing_opt_in_refuses_before_compiled_outputs(current_source, tmp_path):
    profile, root, _, _ = current_source
    case = author(root, tmp_path / 'case')
    slope = yaml.safe_load((case / 'slope.yaml').read_text())
    slope['regional_slope']['runtime']['enabled'] = False
    (case / 'slope.yaml').write_text(yaml.safe_dump(slope, sort_keys=False))
    with pytest.raises(ncp.NativeCaseProfileError, match='regional_slope.runtime.enabled'):
        ncp.admit_package_case(profile, case)
    assert not (case / 'processed').exists()
    assert not (case / 'provenance.yaml').exists()


def test_historical_header_inspection_does_not_gain_analytic_admission(current_source, tmp_path):
    _, root, _, _ = current_source
    case = author(root, tmp_path / 'case')
    with pytest.raises(ncp.NativeCaseProfileError, match='requires an imported elevation'):
        ncp.inspect_headers(case, route='package', terrain=True)


def test_current_cuda_planning_remains_a_source_capability_not_a_device_launch(current_source, tmp_path):
    _, root, bundle, digest = current_source
    from maple_syrup import native_dense_cuda_profile as cuda
    source = ncp.verify_source_profile(bundle, profile=ncp.PLANAR_TERRAIN_CUDA_PROFILE_NAME,
                                       expected_syrup_digest=digest)
    admission = ncp.admit_package_case(source, author(root, tmp_path / 'case'))
    plan = cuda.plan_native_dense_cuda(admission, device_id=0,
        caller_host_reserve_bytes=0, caller_device_reserve_bytes=0)
    assert plan.profile_name == cuda.PLANAR_TERRAIN_PROFILE_NAME
    assert plan.terrain_bytes > 0
    assert 'cupy' not in sys.modules


def test_current_cuda_source_does_not_grant_wind_handoff(current_source):
    from maple_syrup import dense_cuda_source as dcs
    from maple_syrup import floating_wind_handoff_cuda as wind
    source = dcs.verify_dense_cuda_source(dcs.PROFILE_NATIVE_TERRAIN_20261222,
                                           available_bytes_fn=lambda: 1 << 30)
    with pytest.raises(dcs.DenseCudaSourceError, match='explicitly qualified terrain source'):
        wind._terrain_source_profile(source)
    assert 'cupy' not in sys.modules


def test_comsalt_external_water_route_refuses(current_source, tmp_path):
    from maple.core.parameters.particle_transport import (
        COMSALT_ROUTING_MODEL,
        resolve_particle_transport,
    )
    profile, root, _, _ = current_source
    admission = ncp.admit_package_case(profile, author(root, tmp_path / 'case'))
    # Deliberately alter the genuine resolved native config to the unsupported
    # route. This guard must refuse it irrespective of other native setup errors.
    unsupported = dataclasses.replace(admission.compiled.config,
        particle_transport=resolve_particle_transport({'routing_model': COMSALT_ROUTING_MODEL}))
    with pytest.raises(ncp.NativeCaseProfileError, match='native COMSALT external-water handoff is not qualified'):
        ncp._check_current_wind_route(unsupported, 'synthetic altered config')
