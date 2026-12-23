"""Real native sediment exchange and touched-depth vertical continuation.

All beds are constructed from synthetic scalar heights by MAPLE constructors;
no retained landscape/forcing/state payload or fabricated completion is used.
"""
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import numpy as np
import pytest

from test_zero_capacity import BACKENDS, U, host, namespace, quota


def builders():
    path = Path(__file__).resolve().parents[1] / "phase2_floating_pond" / "fpond_builders.py"
    spec = spec_from_file_location("tiny_native_builders", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def native_case(backend, heights, bottom):
    from maple_syrup import native_floating_soil as nfs, floating_pond as fp, spatial_soil_layers as sp
    from maple_syrup.experimental_storm import ExperimentalControl
    from maple_syrup.pond_event import PondEvent, PondEventControl
    from maple_syrup.rainfall import constant_rainfall
    from maple_syrup.sediment_physics import plot1_sediment_parameters

    xp = namespace(backend)
    fb = builders()
    bed, context = fb.ph.make_bed(np.array([heights]), xp=xp)
    override = {"theta_33_override": np.full((3, 2), .25),
        "theta_saturation_override": np.full((3, 2), .42),
        "saturated_conductivity_override_m_s": np.full((1, 2), 2e-6)}
    config = fb.config(backend=backend, bottom=bottom, property_mode="supplied_final", overrides=override,
        matrix_conductivity_mode="texture_ks", matrix_conductivity_m_s=None,
        latent_saturated_conductivity_m_s=2e-6)
    native_quota = quota(backend)
    native_quota.setdefault("available_bytes_fn", sp.default_host_available_bytes)
    owner = nfs.initialize_native_floating_soil(fb.native_bed(bed, context), config,
        initial_relative_saturation=.25, **native_quota)
    vertical = fp.FloatingPondVertical(owner, **native_quota)
    topology = fb.ph.make_topology(bed, [], allow_closed=True)
    event = PondEvent(context, None, plot1_sediment_parameters(xp=xp), constant_rainfall(0., 1., 0.), topology,
        control=PondEventControl(backend=backend, time=ExperimentalControl(max_dt_s=1.)), floating_vertical=vertical)
    state = event.initial_state(bed, vertical.initial_soil_water())
    return fb, bed, context, vertical, state


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bottom", ["closed", "open", "open_through_base"])
def test_real_native_move_retains_minimum_positive_soil_through_geometry_view(backend, bottom):
    xp = namespace(backend)
    fb, bed, context, vertical, state = native_case(backend, [2.*U, 0.], bottom)
    before = vertical._payload(state.hydraulic.soil_water_m)
    original_water = host(before.state.water_m).tobytes()
    child = fb.ph.move_mass(bed, context, (0, 0), (0, 1), U, xp=xp)
    hyd, receipt = vertical.after_exchange(child, context, state.hydraulic,
        xp.ones((1, 2), dtype=xp.bool_), xp.ones((1, 2), dtype=xp.bool_))
    after = vertical._payload(hyd.soil_water_m)
    assert host(before.depth_m).tolist() == [2.*U, 0.]
    assert host(after.depth_m).tolist() == [U, U]
    assert receipt["n_touched"] == receipt["n_depth_changed"] == receipt["n_reconciled"] == 2
    assert host(after.state.water_m).tobytes() == np.zeros((3, 2)).tobytes()
    assert host(before.state.water_m).tobytes() == original_water
    assert receipt["surface_return_m3"] == receipt["bottom_export_m3"] == 0.
    # This is the actual native material inventory, not a substituted depth.
    assert np.all(host(child.active_layer.mass_kg).sum(axis=-1) > 0.)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bottom", ["closed", "open", "open_through_base"])
def test_real_complete_native_pickup_returns_preexisting_water_without_erasing_it(backend, bottom):
    xp = namespace(backend)
    h = .00048828125
    fb, bed, context, vertical, state = native_case(backend, [h, h], bottom)
    before = vertical._payload(state.hydraulic.soil_water_m)
    water = host(before.state.water_m).copy()
    assert water[:, 0].sum() > 0.
    child = fb.ph.move_mass(bed, context, (0, 0), (0, 1), 2.*h, xp=xp)
    hyd, receipt = vertical.after_exchange(child, context, state.hydraulic,
        xp.ones((1, 2), dtype=xp.bool_), xp.ones((1, 2), dtype=xp.bool_))
    after = vertical._payload(hyd.soil_water_m)
    assert host(after.depth_m).tolist() == [0., 2.*h]
    assert host(after.state.water_m)[:, 0].tolist() == [0., 0., 0.]
    assert host(hyd.depth_m)[0, 0] == water[:, 0].sum()
    assert receipt["surface_return_m3"] == water[:, 0].sum() * context.geometry.dx_m * context.geometry.dy_m
    assert receipt["bottom_export_m3"] == 0.
    assert host(before.state.water_m).tobytes() == water.tobytes()
