"""Synthetic analytical water controls for the explicit shallow basal boundary."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from maple_syrup import floating_matrix_infiltration as fm
from maple_syrup import floating_soil_layers as fl
from maple_syrup import native_floating_soil as nfs
from maple_syrup import subsurface as ss

EDGES = np.array([0.0, 0.1, 0.2, 0.3])
DEPTH = np.array([0.0, 0.05, 0.15, 0.3, 0.31, 0.05])
ACTIVE = np.array([True, True, True, True, True, False])


def column(backend="numpy", bottom="open_through_base", mode="constant", depth=DEPTH):
    if backend == "numba":
        pytest.importorskip("numba")
    kw = dict(diffusivity_m2_s=np.zeros(2)) if mode == "constant" else dict(
        diffusion_coefficient=0.001, interface_conductivity_m_s=np.zeros(2))
    return fl.prepare_floating_column(EDGES, theta_residual=0.05, theta_field_capacity=0.2,
        theta_saturation=0.4, theta_evaporation_stress=0.25, diffusion_mode=mode,
        bottom_drainage=bottom, soil_depth_m=depth.copy(), active_mask=ACTIVE.copy(),
        cell_area_m2=0.0625, backend=backend, **kw)


def thickness(col):
    return np.stack([fl.porous_thickness(col, k) for k in range(3)])


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("mode", ["constant", "tietjen_donor_depth"])
@pytest.mark.parametrize("theta", [0.1, 0.2, 0.35])
def test_actual_porous_storage_and_gravity_without_saturation(backend, mode, theta):
    col = column(backend=backend, mode=mode)
    h = thickness(col)
    water = theta * h
    water[:, ~ACTIVE] = np.array([[7.0], [8.0], [9.0]])  # legal inactive placeholders
    state = fl.floating_continued_state(col, water, 17.0)
    out = fl.floating_step(col, state, 0.001, added_water_m=np.zeros_like(water),
                           potential_evaporation_m_s=np.zeros(6))
    expected = np.minimum(theta, 0.2) * h[:, ACTIVE]
    np.testing.assert_allclose(out.state.water_m[:, ACTIVE], expected, rtol=0, atol=2e-17)
    np.testing.assert_allclose(out.drainage_m[ACTIVE], np.maximum(theta - 0.2, 0) * h[:, ACTIVE].sum(axis=0),
                               rtol=0, atol=2e-17)
    np.testing.assert_array_equal(out.state.water_m[:, ~ACTIVE], water[:, ~ACTIVE])
    zero = (h == 0) & ACTIVE[None, :]
    np.testing.assert_array_equal(out.state.water_m[zero], np.zeros(zero.sum()))
    assert out.drainage_m[0] == 0 and out.drainage_m[-1] == 0
    assert np.all(out.surface_return_m == 0)
    assert out.state.t_s == 17.001
    assert np.array_equal(state.water_m, water)  # the accepted parent is immutable
    before = water[:, ACTIVE].sum() * col.cell_area_m2
    after = out.state.water_m[:, ACTIVE].sum() * col.cell_area_m2
    assert abs(before - after - out.drainage_m[ACTIVE].sum() * col.cell_area_m2) < 1e-17


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_zero_time_does_not_drain_and_repeated_positive_step_does_not_reexport(backend):
    col = column(backend=backend)
    w = 0.35 * thickness(col)
    state = fl.floating_continued_state(col, w)
    kw = dict(added_water_m=np.zeros_like(w), potential_evaporation_m_s=np.zeros(6))
    zero = fl.floating_step(col, state, 0, **kw)
    assert np.array_equal(zero.state.water_m, w) and np.all(zero.drainage_m == 0)
    first = fl.floating_step(col, state, 1, **kw)
    second = fl.floating_step(col, first.state, 1, **kw)
    assert np.array_equal(second.state.water_m, first.state.water_m)
    assert np.all(second.drainage_m == 0)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_exposed_bed_matrix_intake_and_surface_pool_are_unchanged(backend):
    col = column(backend=backend)
    state = fl.floating_continued_state(col, 0.1 * thickness(col))
    op = fm.prepare_floating_matrix(col, conductivity_m_s=1e-5, suction_m=0.1, vegetation_factor=1.0)
    history = fm.floating_matrix_history(op, wetting_m=0.01, cumulative_intake_m=0.02)
    pool = np.full(6, 0.01)
    out = fm.floating_matrix_step(op, pool, pool.copy(), np.where(ACTIVE, 0.001, 0.0), state, history, 1.0)
    assert out.intake_m[0] == 0 and out.surface_pool_m[0] == pool[0]
    assert np.all(out.state.water_m[:, 0] == 0)
    assert out.history.wetting_m[0] == history.wetting_m[0]
    assert out.history.cumulative_intake_m[0] == history.cumulative_intake_m[0]
    assert out.intake_m[1] > 0


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_cover_change_drains_once_and_complete_exposure_returns_water_to_surface(backend):
    old = column(backend=backend)
    water = 0.35 * thickness(old)
    state = fl.floating_continued_state(old, water, 123.0)
    depth = DEPTH.copy()
    depth[1] = 0.025
    depth[2] = 0.0
    new = fl.floating_geometry_view(old, depth)
    selected = np.array([False, True, True, False, False, False])
    out = fl.reconcile_floating_selected(old, state, new, selected)
    assert out.state.t_s == 123.0
    assert abs(out.state.water_m[0, 1] - 0.2 * 0.025) < 1e-17
    assert abs(out.bottom_export_m[1] - (water[:, 1].sum() - 0.2 * 0.025)) < 1e-17
    assert out.surface_return_m[1] == 0
    assert out.bottom_export_m[2] == 0
    assert abs(out.surface_return_m[2] - water[:, 2].sum()) < 1e-17
    assert np.all(out.state.water_m[:, 2] == 0)
    assert np.array_equal(out.state.water_m[:, ~selected], water[:, ~selected])
    repeat = fl.reconcile_floating_selected(new, out.state, new, selected)
    assert np.all(repeat.bottom_export_m == 0) and np.all(repeat.surface_return_m == 0)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_existing_open_and_closed_behavior_and_deep_equivalence(backend):
    cover = 0.35 * thickness(column())
    kw = dict(added_water_m=np.zeros_like(cover), potential_evaporation_m_s=np.zeros(6))
    old = column(backend=backend, bottom="open")
    new = column(backend=backend)
    a = fl.floating_step(old, fl.floating_continued_state(old, cover), 1, **kw)
    b = fl.floating_step(new, fl.floating_continued_state(new, cover), 1, **kw)
    assert a.drainage_m[1] == 0 and a.drainage_m[3] == 0
    assert b.drainage_m[1] > 0 and b.drainage_m[3] > 0
    assert a.drainage_m[4] == b.drainage_m[4]
    assert np.array_equal(a.state.water_m[:, 4], b.state.water_m[:, 4])
    closed = column(backend=backend, bottom="closed")
    c = fl.floating_step(closed, fl.floating_continued_state(closed, cover), 1, **kw)
    assert np.all(c.drainage_m == 0)
    assert old.sha256 != new.sha256 != closed.sha256


def native_config(bottom="open_through_base", *, supplied_cells=None):
    matrix = dict(matrix_conductivity_m_s=1e-5)
    if supplied_cells is not None:
        matrix = dict(matrix_conductivity_mode="texture_ks", property_mode="supplied_final",
            latent_saturated_conductivity_m_s=1e-5,
            overrides=dict(theta_33_override=np.full((3, supplied_cells), .2),
                           theta_saturation_override=np.full((3, supplied_cells), .4),
                           saturated_conductivity_override_m_s=np.full((1, supplied_cells), 1e-5)))
    return nfs.native_floating_config(layer_thickness_m=(.1, .1, .1),
        grain_texture=np.tile([1., 0., 0.], (4, 1)), organic_matter_percent=np.zeros(3),
        bulk_density_kg_m3=1250., latent_theta_field_capacity=np.full(3, .2),
        latent_theta_saturation=np.full(3, .4), theta_residual=.05, theta_evaporation_stress=.25,
        diffusivity_m2_s=np.zeros(2), bottom_drainage=bottom, matrix_suction_m=.1,
        matrix_vegetation_factor=1., initial_wetting_m=0., initial_cumulative_intake_m=0., **matrix)


def test_native_configuration_identity_and_geometry_semantics():
    new, old, closed = native_config(), native_config("open"), native_config("closed")
    assert new.bottom_drainage == "open_through_base"
    assert len({new.sha256, old.sha256, closed.sha256}) == 3
    assert old.sha256 == native_config("open").sha256
    H = float(new.nominal_edges_m[-1])
    assert not nfs._geometry_changed(new, np.array([H]), np.array([H + .01]))[0]
    assert nfs._geometry_changed(old, np.array([H]), np.array([H + .01]))[0]
    assert nfs._geometry_changed(new, np.array([.05]), np.array([0.]))[0]
    with pytest.raises(ss.SubsurfaceError):
        ss.soil_layers(EDGES, theta_residual=.05, theta_field_capacity=.2, theta_saturation=.4,
                       theta_evaporation_stress=.25, diffusivity_m2_s=np.zeros(2), bottom_drainage="open_through_base")


def test_real_native_shallow_owner_uses_only_existing_sediment():
    path = Path(__file__).resolve().parents[1] / "phase2_compact_soil_profile/texture_fixtures.py"
    spec = importlib.util.spec_from_file_location("shallow_basal_synthetic_bed", path)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    vc, al, geometry, grains, mres = fixture.stratified_dense(shallow_cells=())
    vc.mass_kg.fill(0)
    al.mass_kg.fill(0)
    desired = np.array([.05, .15, 0.])
    for i, depth in enumerate(desired):
        cap = min(depth, geometry.active_layer_thickness_m)
        al.mass_kg[0, i, 0] = cap * fixture.PER_M
        remaining = depth - cap
        for k in range(vc.mass_kg.shape[2]):
            held = min(remaining, geometry.voxel_dz_m)
            vc.mass_kg[0, i, k, 0] = held * fixture.PER_M
            remaining -= held
        assert remaining == 0
    bed = nfs.NativeBed(vc, al, geometry, grains, mres, np.ones((1, 3), bool))
    owner = nfs.initialize_native_floating_soil(bed, native_config(supplied_cells=3), initial_relative_saturation=.25, batch_cells=2)
    np.testing.assert_allclose(owner.depth_m, desired, rtol=0, atol=3e-17)
    assert owner.column.bottom_drainage == "open_through_base"
    assert np.all(owner.state.water_m[:, 2] == 0)
    assert np.all(owner.state.water_m[1:, 0] == 0)
