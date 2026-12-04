"""Stage A: `surface_step(col, state, dt)` on an externally computed column stage is BIT-IDENTICAL to the historical `step` (bucket column then the surface algorithm) for both experimental options, over the
run-on branches of method 5 (no run-on / partial / complete) -- the layered composition reuses the unchanged surface arithmetic."""
from __future__ import annotations

import numpy as np
import pytest
from m5_helpers import params_for, plane_topology

from maple_syrup.infiltration import column_step
from maple_syrup.pond_hydraulics import build_pond_hydraulics
from maple_syrup.pond_implicit_pressure import ImplicitPressureHydraulicControl, build_implicit_pressure_surface
from maple_syrup.pond_method5 import Method5HydraulicControl, build_method5_surface

RAIN = 60.0 / 3.6e6


def arrays(step):
    st = step.state
    out = [st.depth_m, st.soil_water_m, st.qx_m2_s, st.qy_m2_s, step.velocity_m_s, step.face_volume_m3["x"], step.face_volume_m3["y"], step.used_flux_m2_s["x"], step.used_flux_m2_s["y"],
           step.face_flow_depth_m["x"], step.face_flow_depth_m["y"], np.asarray(step.export_m3), np.asarray(step.outlet_discharge_m3_s)]
    for name in ("q_old_face_m2_s", "mean_flux_m2_s", "carried_q_face_m2_s"):
        v = getattr(step, name, None)
        if v is not None:
            out += [v["x"], v["y"]]
    return [np.ascontiguousarray(a).tobytes() for a in out]


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("ksat", [0.0, 1.0e-6, 5.0e-4])
@pytest.mark.parametrize("scheme", ["implicit", "method5"])
def test_surface_step_is_the_historical_step_bit_for_bit(scheme, ksat, backend):
    if backend == "numba":
        pytest.importorskip("numba")
    topo = plane_topology(drop=0.02)
    params = params_for(topo, ksat=ksat)
    control = ImplicitPressureHydraulicControl() if scheme == "implicit" else Method5HydraulicControl()
    pond = build_pond_hydraulics(topo, params, backend=backend, control=control)
    solver = pond.solver
    surf = build_implicit_pressure_surface(topo, backend=backend, control=control) if scheme == "implicit" else build_method5_surface(topo, backend=backend, control=control)
    depth = np.full(topo.shape, 0.004)
    depth[:, ::2] = 0.0
    state = solver.initial_state(depth, np.full(topo.shape, 0.01))
    rate = np.full(topo.shape, RAIN)
    for _ in range(3):  # a few accepted steps so the carried q / momentum are non-trivial
        ref = solver.step(rate, state, 0.05)
        col = column_step(params, state.depth_m, state.soil_water_m, rate, 0.05)
        got = surf.surface_step(col, state, 0.05)
        assert arrays(ref) == arrays(got)
        state = ref.state


def test_surface_only_solvers_refuse_the_bucket_step():
    topo = plane_topology()
    for surf in (build_implicit_pressure_surface(topo, backend="numpy", control=ImplicitPressureHydraulicControl()), build_method5_surface(topo, backend="numpy", control=Method5HydraulicControl())):
        state = surf.initial_state(np.zeros(topo.shape), np.zeros(topo.shape))
        with pytest.raises(Exception, match="surface-only"):
            surf.step(np.zeros(topo.shape), state, 0.1)


def test_vectorised_static_tables_of_the_cuda_solver_equal_the_cpu_loop_tables_bitwise():
    """The CUDA solver's host staging tables (`pond_implicit_cuda.build_static_tables`, NO loop over cells) are bitwise the tables of the CPU constructor loops, on several real topologies (plane, four-direction,
    wide, tall). Pure NumPy: no CuPy is imported."""
    from m5_helpers import four_direction_topology

    from maple_syrup.pond_implicit_cuda import build_static_tables
    from maple_syrup.pond_implicit_pressure import ImplicitPressurePondSolver

    for topo in (plane_topology(), plane_topology(ny=5, nx=3), plane_topology(ny=2, nx=9, drop=0.01), four_direction_topology()):
        ref = ImplicitPressurePondSolver(topo, None, ImplicitPressureHydraulicControl(), "numpy")
        tab = build_static_tables(topo.geometry)
        for k in ("face_type", "face_friction", "face_kb", "face_sign", "faces", "neighbors", "a", "b"):
            assert np.array_equal(tab[k], getattr(ref, k)), k
            assert tab[k].dtype == getattr(ref, k).dtype or k in ("face_sign",), (k, tab[k].dtype, getattr(ref, k).dtype)
