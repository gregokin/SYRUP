"""Experimental conservative implicit-pressure local-inertial Pond hydraulics.

Retains old face momentum and new-flux quadratic Darcy friction. Pressure is
backward in time; internal face depth is frozen after the unchanged column
step, and normal-flow outlets use the solved NEW depth. These are explicit
first-order temporal choices, not MAHLERAN numerical identity. Pond filling,
bidirectional head-driven flow and overflow remain represented.

Unknown pressure increment delta has volume V=max(h_column+delta,0). A negative
argument is a dry pressure multiplier, NOT negative water. Every cell equation
V-h_column+dt/dx div(q)=0 must pass the existing 32-epsilon local and global
balance gates. No inequality residual, clipped continuity depth or water floor.
A bounded red/black safeguarded coordinate-Newton solve finds this equation;
nonconvergence rejects before mutation. Its global convergence is NOT claimed.
See root_coordinate_design.md in the experiment task and Casulli (2009),
doi:10.1002/fld.1896 for the volume-law inspiration. The implementation is not
an implementation of that paper's complete algorithm/theorem.

NumPy reference and Numba CPU; the CUDA form (real red/black RawKernels, `pond_implicit_cuda`, Stage B) lives in its own module and is qualified separately; windowed storage remains refused.
Scratch/storage O(cells+faces); same-colour D4 updates are independent (the CUDA kernels rely on exactly that). No global-convergence claim.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from maple_syrup.experimental_hydrology import (
    HydraulicState, HydraulicStep, HydraulicStepRejected, ExperimentalHydrologyError,
    advance_time, check_positive_dt, check_state_time, validate_hydraulic_state,
)
from maple_syrup.infiltration import ColumnParameters, column_step
from maple_syrup.pond_hydraulics import PondHydraulics, PondHydraulicsError, metadata_routing_graph
from maple_syrup.pond_network import PondTopology
from maple_syrup.routing import BALANCE_RTOL, GRAVITY_M_S2


class ImplicitPressureError(PondHydraulicsError):
    """Invalid or unsupported implicit-pressure request (no fallback)."""


@dataclass(frozen=True)
class ImplicitPressureHydraulicControl:
    cfl_max: float = 0.5
    max_sweeps: int = 256
    max_scalar_iterations: int = 96
    friction_treatment: str = "implicit_quadratic"
    limiter: str = "off"

    def validated(self):
        if isinstance(self.cfl_max, bool) or not isinstance(self.cfl_max, (int, float, np.integer, np.floating)):
            raise ImplicitPressureError("cfl_max must be a real number")
        if not math.isfinite(self.cfl_max) or not 0.0 < self.cfl_max <= 0.5:
            raise ImplicitPressureError("cfl_max must be finite and in (0, 0.5]")
        for name, cap in (("max_sweeps", 4096), ("max_scalar_iterations", 256)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 1 <= value <= cap:
                raise ImplicitPressureError(f"{name} must be an integer in [1, {cap}]")
        if self.friction_treatment != "implicit_quadratic":
            raise ImplicitPressureError("implicit pressure requires new-flux implicit_quadratic Darcy friction")
        if self.limiter != "off":
            raise ImplicitPressureError("a post-solve donor limiter would invalidate the solved equations; combination unqualified")
        return self


def is_implicit_pressure_control(control):
    return isinstance(control, ImplicitPressureHydraulicControl)


@dataclass(frozen=True, eq=False)
class ImplicitPressureStep(HydraulicStep):
    nonlinear_sweeps: int = 0
    scalar_iterations: int = 0
    dry_multiplier_cells: int = 0
    minimum_pressure_argument_m: float = 0.0
    stage_note: str = ("implicit new face momentum / frozen post-column internal face depth; "
                       "normal-flow outlet flux / implicit NEW outlet depth")


class ImplicitPressurePondSolver:
    xp = np
    method = "implicit_pressure"

    def __init__(self, topology, params, control, backend):
        if backend not in ("numpy", "numba"):
            raise ImplicitPressureError("implicit pressure supports numpy/numba CPU only; CUDA is not qualified, never downgraded")
        if not isinstance(control, ImplicitPressureHydraulicControl):
            raise ImplicitPressureError("control must be ImplicitPressureHydraulicControl")
        self.control = control.validated()
        if not isinstance(topology, PondTopology):
            raise ImplicitPressureError("topology must be PondTopology")
        if params is not None:  # params None = the SURFACE-ONLY solver served by the floating layered vertical (it supplies the column stage; `step` is then refused)
            if not isinstance(params, ColumnParameters) or params.xp is not np:
                raise ImplicitPressureError("implicit pressure requires host NumPy ColumnParameters")
            if tuple(params.shape) != topology.shape or not np.array_equal(params.active_mask, topology.active):
                raise ImplicitPressureError("column and topology shape/active mask must match")
        self.topology, self.params, self.geometry = topology, params, topology.geometry
        self.shape, self.implementation = topology.shape, backend
        g = self.geometry
        self.face_type = np.concatenate((g.fx_type.ravel(), g.fy_type.ravel()))
        self.face_friction = np.concatenate((g.fx_fric.ravel(), g.fy_fric.ravel()))
        self.face_kb = np.concatenate((g.fx_kb.ravel(), g.fy_kb.ravel()))
        self.face_sign = np.concatenate((g.fx_sign.ravel(), g.fy_sign.ravel()))
        ny, nx = self.shape
        self.nfx = ny * (nx + 1)
        nf, nc = self.face_type.size, ny * nx
        self.faces = np.empty((nc, 4), dtype=np.int64)
        self.neighbors = np.full((nc, 4), -1, dtype=np.int64)
        self.a, self.b = np.full(nf, -1, dtype=np.int64), np.full(nf, -1, dtype=np.int64)
        for r in range(ny):
            for c in range(nx):
                i = r * nx + c
                fi = (r * (nx + 1) + c, r * (nx + 1) + c + 1,
                      self.nfx + r * nx + c, self.nfx + (r + 1) * nx + c)
                self.faces[i] = fi
                for side, (rr, cc) in enumerate(((r, c-1), (r, c+1), (r-1, c), (r+1, c))):
                    f = fi[side]
                    if self.face_type[f] == 1:
                        j = rr * nx + cc
                        self.neighbors[i, side] = j
                        self.a[f], self.b[f] = (i, j) if side in (1, 3) else (j, i)
                    elif self.face_type[f] == 2:
                        self.a[f] = i
        for arr in (self.face_type, self.face_friction, self.face_kb, self.face_sign, self.faces, self.neighbors, self.a, self.b):
            arr.flags.writeable = False
        from maple_syrup._pond_implicit_kernel import kernel
        self._solve = kernel(backend == "numba")

    def validate_state(self, state):
        g = self.geometry
        validate_hydraulic_state(np, state, method="local_inertial", shape=self.shape,
                                 faces=(g.fx_type, g.fx_sign, g.fy_type, g.fy_sign))

    def initial_state(self, depth_m, soil_water_m, *, t_s=0.0):
        for name, value in (("depth_m", depth_m), ("soil_water_m", soil_water_m)):
            if type(value) is not np.ndarray or value.dtype != np.float64 or value.shape != self.shape:
                raise ExperimentalHydrologyError(f"{name} must be host float64 with shape {self.shape}")
        ny, nx = self.shape
        state = HydraulicState(check_state_time(t_s, "t_s"), depth_m.copy(), soil_water_m.copy(),
                               np.zeros((ny, nx+1)), np.zeros((ny+1, nx)))
        self.validate_state(state)
        return state

    def describe(self):
        return {"method": self.method, "implementation": self.implementation, "control": vars(self.control),
                "momentum": "retained old q, backward pressure, new-flux quadratic Darcy friction; no q-centering",
                "volume": "V=max(h_column+pressure_increment,0), exact cell equations; no residual inequality",
                "numerics": "bounded red/black safeguarded scalar Newton; native 32eps cell/global gates, CFL enforced",
                "temporal": "frozen post-column internal face depth; normal-flow outlet at NEW depth",
                "limits": "experimental CPU only; no global convergence/GPU/windowed/floating qualification",
                "geometry": self.geometry.summary()}

    def step(self, rain_rate_m_per_s: Any, state: HydraulicState, dt_s: float):
        if self.params is None:
            raise ImplicitPressureError("this is the surface-only solver of a layered vertical: it has no bucket column (use surface_step with the vertical's column stage)")
        self.validate_state(state)
        dt = check_positive_dt(dt_s)
        t_new = advance_time(check_state_time(state.t_s, "state.t_s"), dt)
        col = column_step(self.params, state.depth_m, state.soil_water_m, rain_rate_m_per_s, dt)
        return self._surface(col, state, dt, t_new)

    def surface_step(self, col: Any, state: HydraulicState, dt_s: float):
        """The SURFACE half of `step` on an externally computed column stage `col` (an `infiltration.ColumnStep`: post-column depth, soil water and fluxes) of the SAME interval from `state`.
        Used by the floating layered vertical, which has already run its own vertical stage; the algorithm below is the one `step` runs after its bucket column. Pure; a rejection raises
        `HydraulicStepRejected` before any result exists."""
        self.validate_state(state)
        dt = check_positive_dt(dt_s)
        t_new = advance_time(check_state_time(state.t_s, "state.t_s"), dt)
        if col.dt_s != dt:
            raise ImplicitPressureError(f"the column stage covers {col.dt_s!r} s, the surface step {dt!r} s")
        return self._surface(col, state, dt, t_new)

    def _surface(self, col: Any, state: HydraulicState, dt: float, t_new: float):
        hc = col.depth_m
        g, ctl = self.geometry, self.control
        dx, area = g.dx_m, g.dx_m * g.dx_m
        flat = np.asarray(hc).ravel()
        eta = (g.z + hc).ravel()
        wet = self.face_type == 1
        hf = np.zeros(self.face_type.size)
        hf[wet] = np.maximum(np.maximum(eta[self.a[wet]], eta[self.b[wet]])
                            - np.maximum(g.z.ravel()[self.a[wet]], g.z.ravel()[self.b[wet]]), 0.0)
        outlet = self.face_type == 2
        hf[outlet] = flat[self.a[outlet]]
        initial_cfl = (dt / dx) * math.sqrt(2.0 * GRAVITY_M_S2 * float(hf.max()))
        if initial_cfl > ctl.cfl_max:
            raise HydraulicStepRejected(f"implicit pressure gravity-wave CFL {initial_cfl} exceeds {ctl.cfl_max}")
        internal = wet & (hf > 0.0)
        coeff = np.zeros(hf.shape)
        coeff[internal] = ((GRAVITY_M_S2 * hf[internal]) * dt) / dx
        if np.any(internal & (coeff <= 0.0)):
            raise HydraulicStepRejected("implicit pressure positive face coefficient underflowed; precision insufficient, no floor applied")
        qold = np.concatenate((state.qx_m2_s.ravel(), state.qy_m2_s.ravel()))
        old_n = np.zeros(hf.shape)
        old_n[internal] = qold[internal] - coeff[internal] * (eta[self.b[internal]] - eta[self.a[internal]])
        if not np.all(np.isfinite(old_n)) or not np.all(np.isfinite(coeff)):
            raise HydraulicStepRejected("implicit pressure produced nonfinite frozen momentum/coefficient")
        hflat, qflat, pressure, sweeps, scalar_iters, failed, worst = self._solve(
            flat, g.active.ravel(), self.shape[1], self.faces, self.neighbors, self.face_type,
            self.a, self.b, self.face_sign, old_n, coeff, hf, self.face_friction, self.face_kb,
            dt, dx, ctl.max_sweeps, ctl.max_scalar_iterations)
        if failed:
            raise HydraulicStepRejected(f"implicit pressure nonlinear solve rejected (code {failed}, sweeps {sweeps}, max residual {worst:g} m)")
        # Factored pressure evaluation preserves exact scalar dry constraints without
        # snapping a flux. Check its rearrangement against the original full numerator
        # at the native FP64 coefficient, scaled by the terms BEFORE cancellation.
        idx = np.flatnonzero(internal)
        aa, bb = self.a[idx], self.b[idx]
        with np.errstate(all="ignore"):
            reference_n = old_n[idx] + coeff[idx] * (pressure[aa] - pressure[bb])
            from_a = coeff[idx] * (pressure[aa] - (pressure[bb] - old_n[idx]/coeff[idx]))
            from_b = -coeff[idx] * (pressure[bb] - (pressure[aa] + old_n[idx]/coeff[idx]))
            factored_n = np.where((hflat[bb] == 0.0) & (hflat[aa] > 0.0), from_b, from_a)
            nscale = np.abs(old_n[idx]) + coeff[idx]*(np.abs(pressure[aa])+np.abs(pressure[bb]))
        if not np.all(np.isfinite(factored_n)) or np.any(np.abs(factored_n-reference_n) > BALANCE_RTOL*nscale):
            raise HydraulicStepRejected("implicit pressure numerator rearrangement exceeded native FP64 roundoff bound")
        h = hflat.reshape(self.shape)
        qx = qflat[:self.nfx].reshape(g.fx_type.shape)
        qy = qflat[self.nfx:].reshape(g.fy_type.shape)
        west, east, south, north = qx[:, :-1], qx[:, 1:], qy[:-1], qy[1:]
        divergence = (east-west) + (north-south)
        balance = np.where(g.active, np.abs((h-hc) + (dt/dx)*divergence), 0.0)
        scale = np.where(g.active, (hc+h) + (dt/dx)*((np.abs(west)+np.abs(east))+(np.abs(south)+np.abs(north))), 0.0)
        storage = area * float(np.sum(h-hc))
        outward = float(np.sum(qflat[outlet] * self.face_sign[outlet]))
        export = (dt*dx)*outward
        residual = storage+export
        tolerance = BALANCE_RTOL * (int(g.active.sum())+2) * area * float(np.sum(scale))
        hf[outlet] = hflat[self.a[outlet]]
        max_cfl = max(initial_cfl, (dt/dx)*math.sqrt(2.0*GRAVITY_M_S2*float(hf.max())))
        if max_cfl > ctl.cfl_max:
            raise HydraulicStepRejected(f"implicit pressure gravity-wave CFL {max_cfl} exceeds {ctl.cfl_max}")
        safe = np.where(h > 0.0, h, 1.0)
        ux = np.where(h > 0.0, 0.5*(west+east)/safe, 0.0)
        uy = np.where(h > 0.0, 0.5*(south+north)/safe, 0.0)
        with np.errstate(all="ignore"):
            velocity = np.sqrt(ux*ux + uy*uy)
        if not all(np.all(np.isfinite(v)) for v in (h, qx, qy, velocity, balance, scale)):
            raise HydraulicStepRejected("implicit pressure nonfinite accepted-state candidate")
        if np.any(h < 0.0) or np.any(balance > BALANCE_RTOL*scale) or not math.isfinite(residual) or abs(residual) > tolerance:
            raise HydraulicStepRejected("implicit pressure native local/global water balance failed; nothing clipped")
        new_state = HydraulicState(t_new, h, col.soil_water_m, qx, qy)
        return ImplicitPressureStep(
            method=self.method, implementation=self.implementation, dt_s=dt, state=new_state, column=col,
            velocity_m_s=velocity, face_volume_m3={"x": (dt*dx)*qx, "y": (dt*dx)*qy},
            used_flux_m2_s={"x": qx, "y": qy}, export_m3=export, outlet_discharge_m3_s=dx*outward,
            storage_change_m3=storage, budget_residual_m3=residual, max_cfl=max_cfl,
            max_cell_balance_residual_m=float(np.max(balance)), limited_cells=0, limited_volume_m3=0.0,
            cfl_kind="gravity-wave CFL (max post-column and solved outlet face depths)",
            face_flow_depth_m={"x": hf[:self.nfx].reshape(g.fx_type.shape), "y": hf[self.nfx:].reshape(g.fy_type.shape)},
            nonlinear_sweeps=int(sweeps), scalar_iterations=int(scalar_iters),
            dry_multiplier_cells=int(np.count_nonzero(g.active.ravel() & (flat+pressure < 0.0))),
            minimum_pressure_argument_m=float(np.min((flat+pressure)[g.active.ravel()])))


def build_implicit_pressure_surface(topology, *, backend, control):
    """The SURFACE-ONLY implicit-pressure solver (no bucket column) for the floating layered vertical (`floating_pond`)."""
    return ImplicitPressurePondSolver(topology, None, control, backend)


def build_implicit_pressure_pond(topology, params, *, backend, control):
    if not isinstance(params, ColumnParameters):  # the BUCKET builder stays strict: only `build_implicit_pressure_surface` serves the surface-only (floating vertical) solver
        raise ImplicitPressureError("implicit pressure requires host NumPy ColumnParameters (a missing bucket column is refused; the floating vertical uses the surface-only solver)")
    solver = ImplicitPressurePondSolver(topology, params, control, backend)
    graph = metadata_routing_graph(topology)
    return PondHydraulics(topology=topology, solver=solver, backend=backend, params=params,
                          control=control, graph=graph, graph_kind="implicit_pressure")
