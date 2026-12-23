"""Synthetic IEEE-754 boundaries; no saved terrain, forcing or model state."""
from fractions import Fraction
import numpy as np
import pytest
from maple_syrup import floating_soil_layers as fl

U = float(np.nextafter(0., 1.))
BACKENDS = ["numpy", "numba", pytest.param("cuda", marks=pytest.mark.cuda)]


def namespace(backend):
    if backend == "numba":
        pytest.importorskip("numba")
    if backend != "cuda":
        return np
    from maple_syrup import floating_soil_layers_cuda as fcu
    try:
        return fcu._rc().require_cuda()
    except Exception as exc:
        pytest.skip(f"actual CUDA unavailable: {type(exc).__name__}: {exc}")


def host(a):
    return np.asarray(a.get() if hasattr(a, "get") else a)


def quota(backend):
    if backend != "cuda":
        return {}
    return dict(memory_budget_bytes=64 << 20, host_memory_budget_bytes=64 << 20,
        available_bytes_fn=lambda: int(namespace(backend).cuda.runtime.memGetInfo()[0]),
        host_available_bytes_fn=lambda: 1 << 30)


def column(backend, depth, *, bottom="open_through_base", layers=3, diffusion=0., **overrides):
    xp = namespace(backend)
    args = dict(theta_residual=.05, theta_field_capacity=.25, theta_saturation=.42,
        theta_evaporation_stress=.2, diffusivity_m2_s=diffusion, bottom_drainage=bottom)
    args.update(overrides)
    return fl.prepare_floating_column(np.arange(layers + 1, dtype=float) * .1,
        soil_depth_m=xp.array(depth, dtype=xp.float64), active_mask=xp.ones(len(depth), dtype=xp.bool_),
        cell_area_m2=.0625, backend=backend, **args, **quota(backend))


def test_zero_product_is_correct_rounding_of_a_strictly_positive_quantity():
    product = Fraction.from_float(.42) * Fraction.from_float(U)
    assert 0 < product < Fraction.from_float(U) / 2
    assert .42 * U == 0.
    assert .42 * np.nextafter(U, np.inf) == U


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("depth", [0., U, 2.*U, 3.*U, 1e-310,
    np.nextafter(.1, 0.), .1, np.nextafter(.1, np.inf), .35])
@pytest.mark.parametrize("layers", [1, 3])
def test_preparation_and_initialization_preserve_exact_depth_and_zero_water(backend, depth, layers):
    xp = namespace(backend)
    col = column(backend, [depth], layers=layers)
    assert host(col._maps["soil_depth"]).tobytes() == np.array([depth]).tobytes()
    for state_factory in (fl.floating_initial_state, fl.floating_continued_state):
        state = state_factory(col, xp.zeros((layers, 1)), **quota(backend))
        assert host(state.water_m).tobytes() == np.zeros((layers, 1)).tobytes()
    assert host(col._maps["bottom_open"]).astype(bool).tolist() == [bool(depth > 0.)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("initial", [False, True])
@pytest.mark.parametrize("depth", [0., U])
def test_smallest_positive_water_is_refused_at_zero_represented_capacity(backend, initial, depth):
    xp = namespace(backend)
    col = column(backend, [depth])
    water = np.zeros((3, 1)); water[0, 0] = U
    with pytest.raises(fl.FloatingSoilError):
        (fl.floating_initial_state if initial else fl.floating_continued_state)(col, xp.array(water), **quota(backend))


@pytest.mark.parametrize("backend", BACKENDS)
def test_positive_capacity_still_requires_strictly_unsaturated_initial_state(backend):
    xp = namespace(backend)
    col = column(backend, [2.*U])
    water = np.zeros((3, 1)); water[0, 0] = U
    with pytest.raises(fl.FloatingSoilError):
        fl.floating_initial_state(col, xp.array(water), **quota(backend))
    assert host(fl.floating_continued_state(col, xp.array(water), **quota(backend)).water_m)[0, 0] == U
    water[0, 0] = 2.*U
    with pytest.raises(fl.FloatingSoilError):
        fl.floating_continued_state(col, xp.array(water), **quota(backend))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bottom", ["closed", "open", "open_through_base"])
@pytest.mark.parametrize("diffusion", [0., 1e-8])
def test_native_step_returns_all_addition_at_zero_capacity_without_deleting_soil(backend, bottom, diffusion):
    xp = namespace(backend)
    col = column(backend, [U, .03], bottom=bottom, diffusion=diffusion)
    state = fl.floating_initial_state(col, xp.zeros((3, 2)), **quota(backend))
    added = np.zeros((3, 2)); added[0, 0] = .001
    result = fl.floating_step(col, state, 1., added_water_m=xp.array(added),
        potential_evaporation_m_s=xp.zeros(2), **quota(backend))
    assert host(result.state.water_m)[:, 0].tolist() == [0., 0., 0.]
    assert host(result.surface_return_m)[0] == .001
    assert host(result.drainage_m)[0] == 0.
    assert abs(result.budget.residual_m3) <= result.budget.bound_m3
    assert host(col._maps["soil_depth"])[0] == U
    assert host(state.water_m).tobytes() == np.zeros((3, 2)).tobytes()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bottom", ["closed", "open", "open_through_base"])
@pytest.mark.parametrize("new_depth", [0., U])
def test_selected_reconciliation_accounts_all_water_and_keeps_untouched_column(backend, bottom, new_depth):
    xp = namespace(backend)
    col = column(backend, [.03, .03], bottom=bottom)
    before = np.zeros((3, 2)); before[0] = [.003, .005]
    state = fl.floating_initial_state(col, xp.array(before), **quota(backend))
    view = fl.floating_geometry_view(col, xp.array([new_depth, .03]), **quota(backend))
    candidate = fl.reconcile_floating_selected(col, state, view, xp.array([True, False]), **quota(backend))
    after = host(candidate.state.water_m)
    returned = host(candidate.surface_return_m)[0]
    exported = host(candidate.bottom_export_m)[0]
    assert after[:, 0].tolist() == [0., 0., 0.]
    assert after[:, 1].tobytes() == before[:, 1].tobytes()
    assert returned + exported == before[:, 0].sum()
    assert exported == (.003 if bottom == "open_through_base" and new_depth > 0. else 0.)
    assert host(state.water_m).tobytes() == before.tobytes()
    assert host(view._maps["soil_depth"])[0] == new_depth


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("diffusion", [0., 1e-8])
def test_adjacent_positive_subnormal_layers_still_refuse_nonfinite_pair_arithmetic(backend, diffusion):
    xp = namespace(backend)
    with pytest.raises(fl.FloatingSoilError):
        fl.prepare_floating_column(np.array([0., U, 2.*U]), theta_residual=0., theta_field_capacity=.25,
            theta_saturation=.42, theta_evaporation_stress=.2, diffusivity_m2_s=diffusion,
            soil_depth_m=xp.array([2.*U]), active_mask=xp.ones(1, dtype=xp.bool_),
            cell_area_m2=1., backend=backend, **quota(backend))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("invalid", [dict(theta_saturation=0.), dict(theta_saturation=np.nan),
    dict(theta_saturation=np.inf), dict(theta_field_capacity=.5), dict(theta_residual=-.1),
    dict(diffusivity_m2_s=np.inf), dict(diffusivity_m2_s=-1.)])
def test_raw_property_refusals_remain_strict_at_the_tiny_geometry(backend, invalid):
    with pytest.raises(fl.FloatingSoilError):
        column(backend, [U], **invalid)
