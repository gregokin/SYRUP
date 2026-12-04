"""Correction 1 / item 5: a VALID masked (inactive-cell) domain with the floating vertical for every hydraulic option, plus the separate invalid-water-on-inactive refusal."""
from __future__ import annotations

import numpy as np
import pytest
from fpond_builders import ph
from sbuild import RAIN, make

from maple_syrup.pond_event import PondEventError

SCHEMES = ["local_inertial", "implicit", "method5"]


def masked(scheme, **kw):
    mask = np.ones((3, 4), bool)
    mask[2, :] = False  # the north row is outside the domain
    depth = np.where(mask, 0.001, 0.0)  # water ONLY on active cells
    outlets = ph.east_outlets(3, 4)[:2]  # only ACTIVE cells declare outlets
    return mask, make(scheme, mask=mask, outlets=outlets, depth=depth, saturation=0.5, splash=True, **kw)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_valid_masked_domain_runs_keeps_inactive_cells_untouched_and_closes(scheme):
    mask, (ev, st, bed, ctx, vert, owner) = masked(scheme)
    inactive = ~mask
    w0 = vert.current_water(st.hydraulic.soil_water_m)
    d0 = np.asarray(vert.current_payload(st.hydraulic.soil_water_m).depth_m).copy()
    hist0 = vert.current_payload(st.hydraulic.soil_water_m).history
    j0, i0 = np.array(hist0.wetting_m, copy=True), np.array(hist0.cumulative_intake_m, copy=True)
    voxel0, active0 = np.array(st.bed.voxel_column.mass_kg, copy=True), np.array(st.bed.active_layer.mass_kg, copy=True)
    assert voxel0.shape[:2] == (3, 4) and active0.shape[:2] == (3, 4)
    for _ in range(40):
        st = ev.step(st, RAIN, 0.2).state
    flat = inactive.reshape(-1)
    pay = vert.current_payload(st.hydraulic.soil_water_m)
    assert np.array_equal(w0[:, flat], vert.current_water(st.hydraulic.soil_water_m)[:, flat])  # inactive soil water unchanged
    assert np.array_equal(d0[flat], np.asarray(pay.depth_m)[flat])  # inactive canonical depth unchanged
    assert np.array_equal(j0[..., flat] if j0.ndim > 1 else j0[flat], np.asarray(pay.history.wetting_m)[..., flat] if j0.ndim > 1 else np.asarray(pay.history.wetting_m)[flat])
    assert np.array_equal(i0[..., flat] if i0.ndim > 1 else i0[flat], np.asarray(pay.history.cumulative_intake_m)[..., flat] if i0.ndim > 1 else np.asarray(pay.history.cumulative_intake_m)[flat])
    assert float(st.hydraulic.depth_m[inactive].sum()) == 0.0 and float(st.hydraulic.soil_water_m[inactive].sum()) == 0.0
    assert not np.asarray(st.bed.water.mobile_mass_by_cell_class_kg)[inactive].any()
    assert np.array_equal(voxel0[inactive], np.asarray(st.bed.voxel_column.mass_kg)[inactive]) and np.array_equal(active0[inactive], np.asarray(st.bed.active_layer.mass_kg)[inactive])  # inactive bed unchanged
    # no-flow boundaries: nothing crosses the faces of the inactive row (north faces of row 1, south faces of row 2)
    assert np.all(st.hydraulic.qy_m2_s[2, :] == 0.0) and np.all(st.hydraulic.qy_m2_s[3, :] == 0.0)
    a = ev.audit(st)
    assert a["water"]["closes"] and a["sediment"]["closes"]
    assert float(np.asarray(st.sediment.pickup_cell).sum()) > 0.0  # the active cells genuinely exchanged


@pytest.mark.parametrize("scheme", SCHEMES)
def test_water_on_an_inactive_cell_is_still_refused(scheme):
    mask = np.ones((3, 4), bool)
    mask[2, :] = False
    with pytest.raises(PondEventError, match="inactive cell"):
        make(scheme, mask=mask, outlets=ph.east_outlets(3, 4)[:2], depth=0.001, saturation=0.5)
