"""Stage B: the approved wet-interevent day (surface E on the remaining pool + post-cap soil E, ONE gravity step, then the surface algorithm) with the IMPLICIT option on the real device vs its matched CPU twin, through the
genuine CUDA event<->daily bridge (the same fixture family as the existing default-option GPU definition `test_wet_pit_day_matches_the_deep_cpu_twin...`). Method 5 + wet E is the bounded explicit refusal (tested in
test_coupled). SYRUP_RELEASE_GPU=1 on a free GPU0 only."""
from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from gbuild import needs_gpu

pytestmark = needs_gpu
_T = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("bridge_gpu_defs_for_stage_b", _T / "phase2_floating_event_daily_bridge_cuda" / "test_gpu_definitions.py")
bd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bd)

from refresh_fixtures import assert_matched

from maple_syrup import floating_daily as fd
from maple_syrup.pond_event import PondEvent
from maple_syrup.pond_implicit_pressure import ImplicitPressureHydraulicControl


def implicit_factory(ev):
    def factory(v, topology=None, schedule=None):
        ctl = replace(ev.control, hydraulic=ImplicitPressureHydraulicControl())
        return PondEvent(ev.context, None, ev.sediment, ev.schedule if schedule is None else schedule, ev._initial_topology if topology is None else topology, control=ctl, policy=ev.policy, splash=ev.splash,
                         floating_vertical=v)
    return factory


class ISide(bd.Side):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.factory = implicit_factory(self.ev)  # every event of the lifecycle/day uses the implicit option; none is built with another kind


def test_wet_day_implicit_matches_the_cpu_twin_and_closes(tmp_path):
    kw = bd.pit_kwargs()
    g, c = ISide(tmp_path / "g", kw, True), ISide(tmp_path / "c", kw, False)
    assert_matched(g.ev, g.st, g.vert, c.ev, c.st, c.vert, False)
    g.boundary()
    c.boundary()
    assert float(bd.host(g.b.surface_depth_m).max()) > 0.0 and float(np.asarray(c.b.surface_depth_m).max()) > 0.0
    sg, rg = g.day(g.b, 0)
    sc, rc_ = c.day(c.b, 0)
    assert rg.outcome == rc_.outcome == "interevent" and float(rg.state.t_s) == float(rc_.state.t_s) == float(g.b.t_s) + fd.DAY_S
    np.testing.assert_allclose(bd.w(rg.state), np.asarray(rc_.state.water.water_m), **bd.TOL)
    np.testing.assert_allclose(bd.host(rg.state.surface[0]), np.asarray(rc_.state.surface[0]), **bd.TOL)
    led_g, led_c = rg.state.ledger, rc_.state.ledger
    assert led_g.last_day_evaporation_m3 > 0.0 and abs(led_g.last_residual_m3) <= led_g.last_bound_m3 and abs(led_c.last_residual_m3) <= led_c.last_bound_m3
    np.testing.assert_allclose(led_g.last_day_evaporation_m3, led_c.last_day_evaporation_m3, rtol=1e-9)
