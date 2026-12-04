"""Builders of the Stage-A layered-scheme suite: the SAME real MAPLE bed / cold native floating owner / vertical as `fpond_builders.make`, with an explicit hydraulic control (local-inertial,
implicit pressure or method 5)."""
from __future__ import annotations

import numpy as np
from fpond_builders import AVAIL, config, native_bed, ph

from maple_syrup import floating_pond as fp
from maple_syrup import native_floating_soil as nfs
from maple_syrup.experimental_hydrology import HydraulicControl
from maple_syrup.experimental_storm import ExperimentalControl
from maple_syrup.pond_event import PondEvent, PondEventControl
from maple_syrup.pond_implicit_pressure import ImplicitPressureHydraulicControl
from maple_syrup.pond_method5 import Method5HydraulicControl
from maple_syrup.rainfall import constant_rainfall
from maple_syrup.sediment_physics import plot1_sediment_parameters
from maple_syrup.splash import splash_parameters

RAIN = 100.0 / 3.6e6
CONTROLS = {
    # EXPLICIT off: the unmodified historical local-inertial baseline these controls compare against (the default is now donor)
    "local_inertial": lambda: HydraulicControl(friction_treatment="implicit_quadratic", limiter="off"),
    "implicit": ImplicitPressureHydraulicControl,
    "method5": Method5HydraulicControl,
    # the opt-in donor limiter on the genuine router
    "donor": lambda: HydraulicControl(friction_treatment="implicit_quadratic", limiter="donor"),
}


def make(scheme, *, surface=None, depth=0.0, backend="numpy", bottom="open", saturation=0.5, rain_mm_h=100.0, end_s=100.0, splash=False, max_dt_s=0.2, closed=False, mobile=None, policy=None,
         mask=None, spec=None, outlets=None, **cfg_kw):
    """`(event, state, bed, ctx, vertical, owner)`; `scheme` in CONTROLS."""
    z = ph.plane() if surface is None else surface
    bed, ctx = ph.make_bed(z, depth=depth, mobile=mobile, spec=spec)
    if closed:
        topo = ph.make_topology(bed, [], allow_closed=True)
    else:
        topo = ph.make_topology(bed, ph.east_outlets(*z.shape) if outlets is None else outlets, drop=0.02, active=mask)
    owner = nfs.initialize_native_floating_soil(native_bed(bed, ctx, mask), config(backend=backend, bottom=bottom, **cfg_kw), initial_relative_saturation=saturation, available_bytes_fn=AVAIL)
    vert = fp.FloatingPondVertical(owner, available_bytes_fn=AVAIL)
    ctl = PondEventControl(backend=backend, hydraulic=CONTROLS[scheme](), time=ExperimentalControl(max_dt_s=max_dt_s, min_dt_s=1.0 / 1024.0, max_retries=12, max_steps=50_000))
    sp = splash_parameters(np.linspace(0.4, 3.0, ph.NC), xp=np) if splash else None
    ev = PondEvent(ctx, None, plot1_sediment_parameters(xp=np), constant_rainfall(0.0, end_s, rain_mm_h), topo, control=ctl, policy=policy, splash=sp, floating_vertical=vert)
    state = ev.initial_state(bed, vert.initial_soil_water())
    return ev, state, bed, ctx, vert, owner


def run(ev, st, n, rate=RAIN, dt=0.2):
    for _ in range(n):
        st = ev.step(st, rate, dt).state
    return st


def host_state_bytes(ev, st, vert):
    out = {"depth": st.hydraulic.depth_m, "soil": st.hydraulic.soil_water_m, "qx": st.hydraulic.qx_m2_s, "qy": st.hydraulic.qy_m2_s,
           "W": vert.current_water(st.hydraulic.soil_water_m), "D": vert.current_payload(st.hydraulic.soil_water_m).depth_m,
           "mobile": st.bed.water.mobile_mass_by_cell_class_kg, "active": st.bed.active_layer.mass_kg}
    return {k: np.ascontiguousarray(np.asarray(v)).tobytes() for k, v in out.items()}
