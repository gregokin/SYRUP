"""Event fixtures for the momentum-damping tests/experiments: the ORIGINAL native communicating three-cell lake of
tests/phase2_floating_checkpoint/test_terminal.py::lake (3x5, 0.5 m cells, closed profile bottom, rim 0.14 m, wet bed 0.12/0.10/0.12 m,
initial eta 0.135 m, 0.1 kg mobile sediment in the centre, no rain/splash/E/T/growth, max dt 1 s, original controls and gates) rebuilt
here with an explicit hydraulic control (the shared helpers are NOT changed; `fpond_builders.make` has no control argument)."""
from __future__ import annotations

import numpy as np

import fpond_builders as fb
from fpond_builders import ph
from maple_syrup import floating_pond as fp
from maple_syrup import native_floating_soil as nfs
from maple_syrup.experimental_hydrology import HydraulicControl

try:  # absent in the BASE source (default-bitwise comparison)
    from maple_syrup.experimental_hydrology import damped_control
except ImportError:  # pragma: no cover
    damped_control = None
from maple_syrup.experimental_storm import ExperimentalControl
from maple_syrup.pond_event import PondCompletionPolicy, PondEvent, PondEventControl
from maple_syrup.rainfall import constant_rainfall
from maple_syrup.sediment_physics import plot1_sediment_parameters

NEAR_SATURATION = float(np.nextafter(1.0, 0.0))


def hydraulic_control(theta: float | None):
    """None = the pond default control (plain implicit-quadratic HydraulicControl, exactly what PondEventControl() builds)."""
    if theta is None:
        return HydraulicControl(friction_treatment="implicit_quadratic")
    return damped_control(theta, friction_treatment="implicit_quadratic")


def lake(*, theta=None, communicating=True, saturation=NEAR_SATURATION, hold_s=1.0, max_dt_s=1.0, backend="numpy", end_s=2.0, one_cell=False, control=None):
    if one_cell:  # isolated one-wet-cell fixture of the repo (two neighbours raised to the rim)
        z = ph.basin() - 0.08
        z[1, 1] = z[1, 3] = 0.14
    else:
        z = (ph.basin() - 0.08) if communicating else None
        if z is None:
            z = ph.basin() - 0.08
            z[1, 1] = z[1, 3] = 0.14
    depth = np.maximum(0.135 - z, 0.0)
    mob = np.zeros((3, 5, 6)); mob[1, 2, 2] = 1.0e-1
    policy = PondCompletionPolicy(hold_s=hold_s, deposit_mobile_at_flow_end=True)
    bed, ctx = ph.make_bed(z, depth=depth, mobile=mob)
    topo = ph.make_topology(bed, [], allow_closed=True)
    cfg = fb.config(backend=backend, bottom="closed")
    owner = nfs.initialize_native_floating_soil(fb.native_bed(bed, ctx), cfg, initial_relative_saturation=saturation, available_bytes_fn=fb.AVAIL)
    vert = fp.FloatingPondVertical(owner, available_bytes_fn=fb.AVAIL, preferential=None)
    ctl = PondEventControl(backend=backend, time=ExperimentalControl(max_dt_s=max_dt_s, min_dt_s=1.0 / 1024.0, max_retries=12, max_steps=50_000),
                           hydraulic=hydraulic_control(theta) if control is None else control)
    ev = PondEvent(ctx, None, plot1_sediment_parameters(xp=np), constant_rainfall(0.0, end_s, 0.0), topo, control=ctl, policy=policy, splash=None, floating_vertical=vert)
    state = ev.initial_state(bed, vert.initial_soil_water())
    return ev, state, vert
