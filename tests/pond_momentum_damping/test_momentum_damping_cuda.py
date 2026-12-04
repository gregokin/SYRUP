"""CUDA q-centred kernels against the NumPy reference at the repository's existing CPU/GPU bound (rtol 2e-12, atol 1e-14) on IDENTICAL input
single steps, plus control sealing. REQUIRES a GPU: skipped (not passed) without one; Claude did not run it (no hardware receipt)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from momentum_helpers import damped, plain, random_case

from maple_syrup import experimental_hydrology as eh
from maple_syrup.experimental_hydrology import ExperimentalHydrologyError, damped_control, local_inertial_surface_core
from maple_syrup.surface_routing import build_surface_router

RTOL, ATOL = 2.0e-12, 1.0e-14


@pytest.fixture(scope="module")
def cp():
    backend = pytest.importorskip("maple.core.backend")
    if not backend.gpu_execution_available():
        pytest.skip("CuPy or a CUDA device is unavailable; the damped CUDA kernels are not exercised (no GPU claim)")
    return backend.cupy_module()


@pytest.mark.parametrize("theta", [1.0, 0.9, 0.8, 0.7])
@pytest.mark.parametrize("friction", ["lagged", "implicit_quadratic"])
@pytest.mark.parametrize("open_south", [False, True])
def test_cuda_single_step_matches_numpy(cp, theta, friction, open_south):
    graph, geo, z, h, qx, qy = random_case(13, open_south=open_south)
    control = damped_control(theta, friction_treatment=friction)
    ref = local_inertial_surface_core(geo, control, h, qx, qy, 0.04, 0.04, check_depth=True)
    dgraph, _geo2, *_ = random_case(13, open_south=open_south, xp=cp)
    router = build_surface_router("local_inertial", dgraph, backend="cuda", geometry=geo, control=control)
    got = router.step(eh.SurfaceState(0.0, cp.asarray(h), cp.asarray(qx), cp.asarray(qy)), 0.04)
    for name in ("depth_m", "qx_m2_s", "qy_m2_s"):
        np.testing.assert_allclose(cp.asnumpy(getattr(got.state, name)), getattr(ref.state, name), rtol=RTOL, atol=ATOL, err_msg=name)


def test_cuda_control_is_sealed_and_explicit_refuses(cp):
    graph, geo, z, h, qx, qy = random_case(13)
    dgraph, *_ = random_case(13, xp=cp)
    router = build_surface_router("local_inertial", dgraph, backend="cuda", geometry=geo, control=damped(0.8))
    assert router.describe()["control"]["momentum_weight"] == 0.8
    for bad in (damped(0.7), plain(), dataclasses.replace(damped(0.8), momentum_weight=True)):
        object.__setattr__(router, "_control", bad)
        with pytest.raises(ExperimentalHydrologyError):
            router.step(eh.SurfaceState(0.0, cp.asarray(h), cp.asarray(qx), cp.asarray(qy)), 0.04)
    with pytest.raises(ExperimentalHydrologyError, match="momentum_weight"):
        build_surface_router("explicit", dgraph, backend="cuda", control=damped(0.8, friction_treatment="lagged"))
