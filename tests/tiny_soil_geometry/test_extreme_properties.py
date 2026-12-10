"""Zero represented capacity can also arise from tiny theta at ordinary depth."""
import numpy as np
import pytest
from maple_syrup import floating_soil_layers as fl, subsurface as ss
from test_zero_capacity import BACKENDS, U, column, host, namespace, quota


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("zero_layer,layers", [(1, 3), (0, 2)])
@pytest.mark.parametrize("mode", ["constant", "tietjen_donor_depth"])
def test_tiny_theta_with_valid_positive_neighbors_has_no_exchange_or_water_loss(backend, zero_layer, layers, mode):
    xp = namespace(backend)
    residual, fc, sat = np.full(layers, .05), np.full(layers, .25), np.full(layers, .42)
    residual[zero_layer] = fc[zero_layer] = 0.
    sat[zero_layer] = U
    kwargs = dict(theta_residual=xp.array(residual), theta_field_capacity=xp.array(fc),
        theta_saturation=xp.array(sat), diffusion_mode=mode)
    if mode == "tietjen_donor_depth":
        kwargs.update(diffusivity_m2_s=None, interface_conductivity_m_s=xp.full(layers - 1, 1e-6), diffusion_coefficient=.7)
    col = column(backend, [.35], layers=layers, diffusion=1e-6, bottom="closed", **kwargs)
    water = np.full((layers, 1), .01); water[zero_layer] = 0.
    state = fl.floating_initial_state(col, xp.array(water), **quota(backend))
    added = np.zeros((layers, 1)); added[zero_layer] = .001
    result = fl.floating_step(col, state, 1., added_water_m=xp.array(added),
        potential_evaporation_m_s=xp.array([1e-6 if zero_layer == 0 else 0.]), **quota(backend))
    assert host(result.state.water_m).tobytes() == water.tobytes()
    assert host(result.diffusion_m).tolist() == np.zeros((layers - 1, 1)).tolist()
    assert host(result.surface_return_m).tolist() == [.001]
    assert host(result.drainage_m).tolist() == [0.]
    assert host(result.evaporation_m).tolist() == host(result.evaporation_unmet_m).tolist() == [0.]
    assert host(fl.floating_moisture(col, result.state, **quota(backend)))[zero_layer, 0] == 0.
    assert abs(result.budget.residual_m3) <= result.budget.bound_m3
    positive = water.copy(); positive[zero_layer] = U
    for factory in (fl.floating_initial_state, fl.floating_continued_state):
        with pytest.raises(fl.FloatingSoilError):
            factory(col, xp.array(positive), **quota(backend))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("depth", [0., U])
def test_negative_zero_water_is_valid_and_keeps_its_bits(backend, depth):
    xp = namespace(backend)
    col = column(backend, [depth])
    negative_zero = np.zeros((3, 1)); negative_zero[0, 0] = -0.
    for factory in (fl.floating_initial_state, fl.floating_continued_state):
        assert host(factory(col, xp.array(negative_zero), **quota(backend)).water_m).tobytes() == negative_zero.tobytes()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bottom", ["closed", "open", "open_through_base"])
def test_pulse_keeps_existing_fit_failure_and_open_base_drainage_rules(backend, bottom):
    xp = namespace(backend)
    col = column(backend, [U], bottom=bottom)
    state = fl.floating_initial_state(col, xp.zeros((3, 1)), **quota(backend))
    kwargs = dict(recharge_depth_m=.001, potential_evaporation_m_s=xp.zeros(1), **quota(backend))
    if bottom != "open_through_base":
        with pytest.raises(ss.SubsurfaceFitFailure):
            fl.floating_step_with_recharge(col, state, 1., **kwargs)
    else:
        result = fl.floating_step_with_recharge(col, state, 1., **kwargs)
        assert host(result.state.water_m).tolist() == [[0.], [0.], [0.]]
        assert host(result.drainage_m).tolist() == [.001]
        assert host(result.surface_return_m).tolist() == [0.]
        assert abs(result.budget.residual_m3) <= result.budget.bound_m3
    assert host(state.water_m).tobytes() == np.zeros((3, 1)).tobytes()
    assert host(col._maps["soil_depth"])[0] == U


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bottom", ["closed", "open", "open_through_base"])
@pytest.mark.parametrize("selected", [False, True])
def test_full_and_selected_reconcile_cover_tiny_exposed_and_reappearing_soil(backend, bottom, selected):
    xp = namespace(backend)
    col = column(backend, [U, 0., .03, .03], bottom=bottom)
    water = np.zeros((3, 4)); water[0, 2:] = [.005, .003]
    state = fl.floating_initial_state(col, xp.array(water), **quota(backend))
    view = fl.floating_geometry_view(col, xp.array([0., U, .03, U]), **quota(backend))
    if selected:
        result = fl.reconcile_floating_selected(col, state, view, xp.array([True, True, False, True]), **quota(backend))
    else:
        result = fl.reconcile_floating(col, state, view, **quota(backend))
    after = host(result.state.water_m)
    assert after[:, [0, 1, 3]].tolist() == np.zeros((3, 3)).tolist()
    assert after[:, 2].tobytes() == water[:, 2].tobytes()
    assert np.sum(host(result.surface_return_m)) + np.sum(host(result.bottom_export_m)) == .003
    assert host(state.water_m).tobytes() == water.tobytes()
    assert host(view._maps["soil_depth"]).tobytes() == np.array([0., U, .03, U]).tobytes()
