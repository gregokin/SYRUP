"""DIRECT native adversarial limiter fixture (declared steep-drop numerical UNIT fixture; NOT the Plot 1 boundary and NOT a subcritical-physics qualification).
Genuine MAPLE bed (1x1, z=0.2 m, depth 3 mm), genuine PondTopology with two real positive-drop outlets (external ring 1.0 m lower), friction 0.1 (native minimum),
no infiltration, no rain, real PondEvent.step at dt 0.5 (gravity-wave CFL ~0.24 < 0.5). Raw normal-flow outflow of each face (~1.6e-3 m3) exceeds the cell's
available water (7.5e-4 m3): the default control must REJECT negative water; the donor caps both outlets by ONE factor, export ~ available water."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pond_event"))
import pond_helpers as ph  # noqa: E402

from maple_syrup.experimental_hydrology import LIMITER_SAFETY, HydraulicControl, HydraulicStepRejected, damped_control  # noqa: E402
from maple_syrup.experimental_storm import ExperimentalControl  # noqa: E402
from maple_syrup.pond_event import PondEventControl  # noqa: E402
from maple_syrup.rainfall import constant_rainfall  # noqa: E402

AVAILABLE_M3 = 0.003 * 0.5 * 0.5


@pytest.fixture(params=["numpy", "numba"])
def backend(request):
    if request.param == "numba":
        pytest.importorskip("numba")
    return request.param


def build(backend, limiter, weight=1.0):
    be = SimpleNamespace(hydraulics=backend, xp=np)
    bed, ctx = ph.make_bed(np.full((1, 1), 0.2), depth=0.003)
    topo = ph.make_topology(bed, [(0, 0, 0, 1), (0, 0, -1, 0)], friction=0.1, drop=1.0)
    hyd = (HydraulicControl(friction_treatment="implicit_quadratic", limiter=limiter) if weight == 1.0
           else damped_control(weight, friction_treatment="implicit_quadratic", limiter=limiter))
    ctl = PondEventControl(backend=backend, time=ExperimentalControl(max_dt_s=0.5, min_dt_s=1 / 1024, max_retries=12, max_steps=1000), hydraulic=hyd)
    ev = ph.make_event(bed, ctx, topo, backend=be, schedule=constant_rainfall(0.0, 100.0, 0.0), splash=False, control=ctl)
    return ev, ev.initial_state(bed, np.zeros(ev.shape))


@pytest.mark.parametrize("weight", [1.0, 0.99])
def test_off_rejects_negative_water_and_donor_caps_both_outlets(backend, weight):
    ev_off, s_off = build(backend, "off", weight)
    with pytest.raises(HydraulicStepRejected, match="negative depth"):
        ev_off.step(s_off, 0.0, 0.5)
    ev, st = build(backend, "donor", weight)
    out = ev.step(st, 0.0, 0.5)
    m = out.record.metrics
    assert m["limited_cells"] == 1 and m["limited_volume_m3"] > 0.0
    new = out.state
    h = np.asarray(new.hydraulic.depth_m)
    assert h[0, 0] >= 0.0 and h[0, 0] <= 1e-12  # drained to (at most) the native safety margin, never negative, never clipped
    # export equals the available water within the native LIMITER_SAFETY margin: the limited outlet face volumes are the ledger export
    export = float(np.asarray(new.water.export))
    assert export == pytest.approx(AVAILABLE_M3 * LIMITER_SAFETY, rel=1e-9) and export <= AVAILABLE_M3
    # both outlets share ONE factor: stored (limited) face momenta equal the limited fluxes whose volumes sum to the export
    qx, qy = np.asarray(new.hydraulic.qx_m2_s), np.asarray(new.hydraulic.qy_m2_s)
    vol = 0.5 * 0.5 * (qx[0, 1] + (-qy[0, 0]))  # east face outward + south face outward (sign convention: south outlet flux is negative = out)
    assert vol == pytest.approx(export, rel=1e-9)
    assert qx[0, 1] > 0.0 and qy[0, 0] < 0.0
    # raw (unlimited) outflow of each face exceeds the whole available volume: limited_volume_m3 is the REMOVED outflow, not a water loss
    assert m["limited_volume_m3"] > AVAILABLE_M3
    au = ev.audit(new)
    assert au["water"]["closes"] and au["sediment"]["closes"]  # native water/class budgets close with the limited faces (sediment moved by the same flux)
