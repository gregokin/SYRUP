"""Real native bed refresh under the explicit covered-base drainage boundary."""
import numpy as np
import pytest
from builders import config, set_cell_from, stratified
from maple_syrup import native_floating_soil as nfs


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_remaining_cover_exports_and_exposure_returns_water_with_exactly_once_adoption(backend):
    if backend == "numba":
        pytest.importorskip("numba")
    bed = stratified()
    cfg = config(backend=backend, bottom="open_through_base")
    owner = nfs.initialize_native_floating_soil(bed, cfg, initial_relative_saturation=.9)
    before = owner.state.water_m.copy()
    child = set_cell_from(bed, 0, 2)  # genuine shallow column from the native fixture
    child.voxel_column.mass_kg[0, 1].fill(0)
    child.active_layer.mass_kg[0, 1].fill(0)
    candidate = nfs.stage_native_refresh(owner, bed, child, mode="depth")
    assert np.array_equal(owner.state.water_m, before) and owner.is_current
    assert candidate.bottom_export_m[0] > 0 and candidate.surface_return_m[0] == 0
    assert candidate.bottom_export_m[1] == 0
    assert abs(candidate.surface_return_m[1] - before[:, 1].sum()) < 1e-15
    assert np.all(candidate.state.water_m[:, 1] == 0)
    assert abs(before[:, 0].sum() - candidate.state.water_m[:, 0].sum() - candidate.bottom_export_m[0]) < 1e-15
    assert np.array_equal(candidate.matrix_history.wetting_m, owner.matrix_history.wetting_m)
    assert np.array_equal(candidate.matrix_history.cumulative_intake_m, owner.matrix_history.cumulative_intake_m)
    fresh = nfs.adopt_native_refresh(owner, candidate)
    assert fresh.is_current and not owner.is_current
    assert fresh.config.sha256 == cfg.sha256 and fresh.column.bottom_drainage == "open_through_base"
    with pytest.raises(nfs.NativeStaleError):
        nfs.adopt_native_refresh(owner, candidate)
    noop = nfs.stage_native_refresh(fresh, child, child, mode="depth")
    assert np.all(noop.bottom_export_m == 0) and np.all(noop.surface_return_m == 0)
