"""The approved wet-interevent fragments (`_FloatingSolver.step_day`) through the genuine event<->daily bridge with the implicit-pressure surface option (a closed shallow film: method 5 refuses this terrain by
design). E runs only inside the interevent day; the storm/recession steps carry none."""
from __future__ import annotations

import numpy as np
import pytest
from bridge_builders import AVAIL, RUN, complete

from maple_syrup import floating_event_daily_bridge as br
from maple_syrup import floating_event_lifecycle as lc
from maple_syrup import recharge as rc
from maple_syrup import soil_evaporation as se
from maple_syrup.experimental_storm import ExperimentalControl
from maple_syrup.pond_event import PondEvent
from maple_syrup.pond_implicit_pressure import ImplicitPressureHydraulicControl

PART = se.EvaporationPartition(1.25, 0.5, 1.0, 0.125, 0.75)




def implicit_factory(tmp_path):
    """Owner, bed and an event factory that NEVER builds a default event: every event it makes carries the implicit control from the start (no wrong-kind prebinding of the shared vertical)."""
    import numpy as np
    from bridge_builders import PondCompletionPolicy
    from fpond_builders import ph
    from sbuild import make

    z = ph.basin() - 0.08
    depth = np.maximum(float(z.min()) + 0.0015 - z, 0.0)
    pol = PondCompletionPolicy(hold_s=1.0, max_depth_change_m=1e-4, max_unit_discharge_m2_s=1e-3, deposit_mobile_at_flow_end=True)
    ev0, _st0, bed, _c, _v, owner = make("implicit", surface=z, depth=depth, closed=True, bottom="open", saturation=0.6, splash=False, rain_mm_h=0.0, end_s=2.0, max_dt_s=1.0, policy=pol)

    def factory(vert, topology=None, schedule=None):
        return PondEvent(ev0.context, None, ev0.sediment, ev0.schedule if schedule is None else schedule, ev0._initial_topology if topology is None else topology, control=ev0.control,
                         policy=ev0.policy, splash=ev0.splash, floating_vertical=vert)

    return owner, bed, factory


def test_wet_day_with_implicit_pressure_closes_and_applies_e_once(tmp_path):
    owner, bed, factory = implicit_factory(tmp_path)
    lin, occ, st = lc.open_floating_event(owner, bed, factory, available_bytes_fn=AVAIL)
    assert occ.event.control.hydraulic.__class__ is ImplicitPressureHydraulicControl
    assert set(occ.event.vertical._bound_kinds) == {"implicit"}  # the shared vertical was bound ONCE, to its true kind (no default-event prebinding)
    h = complete(occ.event, st)
    b = lc.close_occurrence(lin, occ, occ.event.completion_capability(h, h.state), h.state, available_bytes_fn=AVAIL)
    assert float(np.asarray(b.surface_depth_m).max()) > 0.0
    day = br.open_day(lin, b, partition=PART, run_digest=RUN, available_bytes_fn=AVAIL)
    n = day.ctx.n_cells
    pl = rc.plan_daily_rain(0.0, 0.0, 5.0, run_digest=RUN, ordinal=0)
    t0 = day.t_s
    ctl = ExperimentalControl(max_dt_s=3600.0, min_dt_s=1 / 1024, max_retries=30, max_steps=2_000_000)
    res = br.wet_day_action(day, plan=pl, pet_terrain_m_s=np.full(n, 3e-8), cover=np.full(n, 0.3), event_factory=factory, available_bytes_fn=AVAIL, day_control=ctl)
    assert res.outcome == "interevent" and res.state.t_s == t0 + 86400.0
    led = res.state.ledger
    assert led.last_day_evaporation_m3 > 0.0 and abs(led.last_residual_m3) <= led.last_bound_m3
