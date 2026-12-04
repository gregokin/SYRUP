"""POND METHOD-5 HYDRAULIC OPTION -- the literal MAHLERAN method-5 directed (D4) hydraulic step as an explicit, opt-in alternative
to the local-inertial hydraulics of the Pond event. Everything else of the Pond event (bucket column, multi-face characteristic
transport, native MAPLE bed exchange, net-elevation gate, quiet/settlement completion, checkpoint codec) is reused unchanged.

REUSE, NEVER COPIED. The conservative method-5 step is `storm.coupled_step` (the accepted `infiltration.column_step` followed by
`routing.route_step`, "array" or compiled "numba" sweep); the D4 graph is `routing.build_routing_graph`; the initial/rebased
discharge is `storm.initial_state`; the state consistency test is `storm._validate_state`. This module adds only (a) a typed
control, (b) the construction of the graph from the TRUE held Pond topology and its EXACT declared outlet faces, (c) the honest
placement of the cell discharge on the physical D4 out-faces, (d) the typed step and (e) the solver wrapper that satisfies the
protocol `PondHydraulics` uses (`xp`, `initial_state`, `validate_state`, `step`, `describe`).

WHAT THIS IS NOT. Method 5 is a DIRECTED, one-receiver-per-cell scheme with an algebraic discharge `q = k h^{3/2}` (no retained
momentum, no pressure gradient, no backwater). It does not represent bidirectional or pressure-driven pond flow, ponding, spill or
closed-lake behaviour, and nothing here claims it does. Sinks, flats and undeclared exterior receivers are REFUSED when the graph
is built (no filling, breaching, smoothing or tie-routing).

STATE. Each active cell has exactly one outgoing D4 face (its aspect receiver; for an outlet cell the declared ring face). Because
the descent is strict, a face can be the out-face of at most one of its two cells, so the cell discharge `q` (m2/s, >= 0) is stored
in the existing `HydraulicState.qx_m2_s` / `qy_m2_s` at that face with the physical sign convention of the Pond (+east / +north):
east out-face `qx[r, c+1] = +q`, west `qx[r, c] = -q`, north `qy[r+1, c] = +q`, south `qy[r, c] = -q`; every other face is exactly 0.
That placement is an exact bijection, so the carried `q_old` is recovered BIT FOR BIT at the next step, the existing checkpoint arrays
and the event's quiet metrics (max unit discharge, outlet discharge = dx sum|q| over outlet faces) keep their meaning, and no field or
codec version is added. `validate_state` refuses anything that is not such a state (a local-inertial momentum state, a flux on a
non-out face, the wrong sign, a `q` inconsistent with `k h^{3/2}` within the root tolerance).

THREE DIFFERENT FACE QUANTITIES (never conflated).
  * face VOLUME `step.face_volume_m3` (signed, +east/+north) = `route.face_volume_m3` = dx dt (q_old + q_new)/2 -- the conservative
    TRAPEZOIDAL volume that crossed the face. It feeds the water ledger, the export and the sediment advection weights.
  * `step.used_flux_m2_s` = the END-of-step discharge `q_new` (the flux of the stage) scattered on the same faces, paired with
    `step.face_flow_depth_m` = the bisection flow depth `h_flow` it belongs to. For this method `used_flux_m2_s` is therefore NOT the
    flux the volumes were made of (that is the trapezoidal mean, exposed explicitly as `Method5Step.mean_flux_m2_s`); the typed step
    `Method5Step` carries `q_old_face_m2_s` and `mean_flux_m2_s` so the distinction is explicit, never silent.
  * the stored state `qx/qy` = `q_new` (the next step's `q_old`).
The velocity the wet laws receive (through the UNCHANGED `face_speed_diagnostics`) is `used_flux / face_flow_depth = q_new / h_flow
= k sqrt(h_flow)` (the native `RouteStep.velocity_m_s`): stage-consistent and bounded (-> 0 as h -> 0). It is NOT `qbar / h_end`.

REFRESH. A net-elevation refresh changes the D4 directions, slopes and conveyance `k` on some cells, so the carried `q` generally no
longer satisfies `q = k_new h^{3/2}` (the route would refuse it). `Method5PondSolver.rebase_state(state)` therefore re-derives `q`
from the CURRENT depth on the NEW graph (exactly what the accepted method-5 event does at a reroute, `sediment_event`: `initial_state(new_graph, ...)`)
and re-places it on the new out-faces. Depth, soil water, time and `next_dt_cap_s` are untouched, so water is conserved; only the next
step's `q_old` of cells whose `k` changed differs (by |k_new/k_old - 1| of that cell's flux). It is called ONLY when a refresh actually
rebuilt the geometry (see `PondEvent._after_refresh`); a stale state is never validated against the new faces before it is rebased.

CUDA (Stage B) is a separate module, `pond_method5_cuda`, reusing the existing CUDA route; the floating vertical is served through `surface_step`.
UNSUPPORTED (refused before any owner mutation): windowed bed storage, sinks/flats/undeclared exterior drops/friction < 0.1/nodata on active cells.
The control has no friction treatment, CFL or limiter: it does not pretend to (the local-inertial/donor options do not exist here).

Units: depths m, unit discharge m2/s, volumes m3, time s, FP64, host NumPy. Row 0 = south; faces `x (ny, nx+1)`, `y (ny+1, nx)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from maple_syrup.experimental_hydrology import (
    ExperimentalHydrologyError,
    HydraulicState,
    HydraulicStep,
    HydraulicStepRejected,
    advance_time,
    check_dt_cap,
    check_positive_dt,
    check_state_time,
    validate_hydraulic_state,
)
from maple_syrup.infiltration import ColumnParameters
from maple_syrup.pond_bed import steepest_d4_descent
from maple_syrup.pond_hydraulics import PondHydraulics, PondHydraulicsError
from maple_syrup.pond_network import PondTopology
from maple_syrup.routing import (
    DEFAULT_BISECTION_ITERATIONS,
    DEFAULT_COURANT_MAX,
    DEFAULT_ROOT_TOLERANCE_M,
    LEGACY_FRICTION_FLOOR,
    RoutingError,
    RoutingGraph,
    RoutingGraphError,
    RoutingStepRejected,
    build_routing_graph,
    route_step,
)
from maple_syrup.storm import StormControl, StormError, StormState, _validate_state, coupled_step, initial_state

__all__ = [
    "METHOD5_BACKENDS",
    "Method5Error",
    "Method5HydraulicControl",
    "Method5PondSolver",
    "Method5Step",
    "build_method5_graph",
    "build_method5_pond",
    "is_method5_control",
]

METHOD5_BACKENDS = ("numpy", "numba")
_IMPLEMENTATION = {"numpy": "array", "numba": "numba"}
STAGE_NOTE = ("method-5 stage: face_flow_depth_m is the Crank-Nicolson bisection flow depth h_flow of the accepted route (implicit root depth, NOT the "
              "post-rain/pre-continuity depth of the local-inertial stage); face_velocity = used_flux/h_flow with used_flux = the END-of-step discharge q_new "
              "= k sqrt(h_flow)")
CFL_KIND = "method-5 Courant q_old dt / (h_old dx)"


class Method5Error(PondHydraulicsError):
    """Unsupported option, terrain or state of the Method-5 hydraulics; raised before any result exists (a recoverable Courant /
    negative-right-hand-side rejection is `HydraulicStepRejected`, never this class)."""


# --- typed control -----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Method5HydraulicControl:
    """Numerical options of the method-5 step (the `routing.route_step` options). A SEPARATE class on purpose: the checkpoint codec
    hashes the dataclass fields (and the class name) of the control, so selecting this scheme through `PondEventControl(hydraulic=...)`
    changes only the identity of events that choose it; every existing control and digest is untouched. No friction treatment, CFL
    or limiter exists here (the Darcy-Weisbach conveyance is inside the graph's `k`)."""

    courant_max: float = DEFAULT_COURANT_MAX
    bisection_iterations: int = DEFAULT_BISECTION_ITERATIONS
    root_tolerance_m: float = DEFAULT_ROOT_TOLERANCE_M

    def validated(self) -> Method5HydraulicControl:
        for name in ("courant_max", "root_tolerance_m"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise Method5Error(f"{name} must be a real number, got {type(value).__name__}")
        if isinstance(self.bisection_iterations, bool) or not isinstance(self.bisection_iterations, (int, np.integer)):
            raise Method5Error(f"bisection_iterations must be an int, got {self.bisection_iterations!r}")
        from maple_syrup.routing import _check_step_options  # the route's own range checks (one implementation)

        try:
            _check_step_options(1.0, self.courant_max, self.bisection_iterations, self.root_tolerance_m, "array")
        except RoutingError as exc:
            raise Method5Error(str(exc)) from None
        return self


def is_method5_control(control: Any) -> bool:
    return isinstance(control, Method5HydraulicControl)


# --- graph from the true held topology ---------------------------------------------------------------------------------
def build_method5_graph(topology: PondTopology) -> RoutingGraph:
    """The legacy D4 routing graph of the HELD Pond topology: elevation = `topology.source_z_full` (ring included), export receivers =
    the ring cells across the topology's DECLARED outlet faces ONLY (the same rule `pond_bed.steepest_d4_descent` uses), active mask and
    Darcy-Weisbach friction of the topology. The strict policy applies: sinks/flats, receivers that are neither active nor declared
    export (the legacy code would lose that water), nodata on an active cell, non-square cells and friction below 0.1 are REFUSED
    (`Method5Error`) before anything exists. Declared outlets whose ring cell is not the steepest descent simply carry no flow.
    The direction authority is cross-checked against `steepest_d4_descent` (strict `>`, N-E-S-W): any disagreement refuses."""
    if not isinstance(topology, PondTopology):
        raise Method5Error(f"topology must be a PondTopology, got {type(topology).__name__}")
    active = np.asarray(topology.active)
    if np.any(np.asarray(topology.friction)[active] < LEGACY_FRICTION_FLOOR):
        raise Method5Error(f"method 5 needs friction >= {LEGACY_FRICTION_FLOOR} on every active cell (route_water.for floors ff to 0.1)")
    ny, nx = topology.shape
    export = np.zeros((ny + 2, nx + 2), dtype=np.bool_)
    for o in topology.outlets:
        export[o.row + 1 + o.d_row, o.col + 1 + o.d_col] = True
    try:
        graph = build_routing_graph(np.array(topology.source_z_full, dtype=np.float64), export, np.array(topology.friction, dtype=np.float64),
                                    topology.dx_m, active_mask=np.array(active), nodata_value=topology.nodata_value)
    except RoutingGraphError as exc:
        raise Method5Error(f"unsupported terrain for the literal method-5 hydraulics (nothing is filled, breached or tie-routed): {exc}") from None
    _slope, aspect = steepest_d4_descent(topology.source_z_full, active, topology.dx_m, topology.outlets)
    if not np.array_equal(np.asarray(graph.aspect)[active], aspect[active]):
        raise Method5Error("the legacy D4 direction of the routing graph disagrees with the Pond's steepest_d4_descent on an active cell")
    return graph


# --- placement of the cell discharge on the physical D4 out-faces --------------------------------------------------------
class _Placement:
    """Static index arrays of the one-out-face-per-cell placement of a graph (host, derived from `graph.aspect`; owns no state)."""

    def __init__(self, graph: RoutingGraph):
        aspect, active = np.asarray(graph.aspect), np.asarray(graph.active)
        self.shape = tuple(graph.shape)
        self.east = np.nonzero(active & (aspect == 2))
        self.west = np.nonzero(active & (aspect == 4))
        self.north = np.nonzero(active & (aspect == 1))
        self.south = np.nonzero(active & (aspect == 3))
        if int(active.sum()) != sum(len(a[0]) for a in (self.east, self.west, self.north, self.south)):
            raise Method5Error("an active cell has no D4 out-face (pit/flat storage is unsupported)")

    def scatter(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ny, nx = self.shape
        x, y = np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx))
        (re, ce), (rw, cw), (rn, cn), (rs, cs) = self.east, self.west, self.north, self.south
        x[re, ce + 1] = values[re, ce]
        x[rw, cw] = 0.0 - values[rw, cw]  # +0.0 for a zero value (never -0.0)
        y[rn + 1, cn] = values[rn, cn]
        y[rs, cs] = 0.0 - values[rs, cs]
        return x, y

    def gather(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        ny, nx = self.shape
        q = np.zeros((ny, nx))
        (re, ce), (rw, cw), (rn, cn), (rs, cs) = self.east, self.west, self.north, self.south
        q[re, ce] = x[re, ce + 1]
        q[rw, cw] = 0.0 - x[rw, cw]
        q[rn, cn] = y[rn + 1, cn]
        q[rs, cs] = 0.0 - y[rs, cs]
        return q


# --- typed step -------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Method5Step(HydraulicStep):
    """`HydraulicStep` of one method-5 step with the distinctions the base class cannot express. Inherited fields keep the base meaning where it
    holds: `face_volume_m3` the signed TRAPEZOIDAL volumes (dx dt (q_old+q_new)/2), `velocity_m_s` the native `k sqrt(h_flow)`, `export_m3` the
    volume through the D4 outlet faces, `storage_change_m3`/`budget_residual_m3`/`max_cell_balance_residual_m` the ROUTE-stage values (the column
    stage is in `column`), `max_cfl` the largest `q_old dt/(h_old dx)` (admissible iff <= `courant_max`), `limited_*` 0 (no limiter exists).
    DIFFERENT FROM THE BASE CONVENTION: `used_flux_m2_s` is the END-of-step discharge q_new (paired with `face_flow_depth_m` = h_flow it
    belongs to, so `stage_face_diagnostics` yields q_new/h_flow = k sqrt(h_flow)); it is NOT the flux the volumes were made of.
    Added fields: `q_old_face_m2_s` = the discharge the route actually used as q_old (`route.old_discharge_m2_s`, i.e. AFTER the column stage's
    run-on / infiltration adjustment of the carried flux) placed on the out-faces, so `face_volume = dx dt (q_old_face + used_flux)/2` holds exactly;
    `carried_q_face_m2_s` = the stored pre-column state flux (differs from `q_old_face_m2_s` only when the run-on branch changed it);
    `stage_note` = the truthful stage description used by `stage_face_diagnostics`; `mean_flux_m2_s` = face volume / (dx dt) = the
    trapezoidal mean flux. All three face fields are dicts `{"x", "y"}` with the Pond signs."""

    q_old_face_m2_s: Any = None
    mean_flux_m2_s: Any = None
    carried_q_face_m2_s: Any = None
    stage_note: str | None = STAGE_NOTE


# --- solver -----------------------------------------------------------------------------------------------------------------
class Method5PondSolver:
    """The method-5 solver behind `PondHydraulics` (CPU NumPy host arrays). `backend` "numpy" runs the "array" sweep, "numba" the compiled one."""

    xp = np

    def __init__(self, topology: PondTopology, graph: RoutingGraph, params: ColumnParameters, control: Method5HydraulicControl, backend: str):
        if backend not in METHOD5_BACKENDS:
            raise Method5Error(f"the method-5 hydraulics support backends {METHOD5_BACKENDS}, got {backend!r} (CUDA is refused, never downgraded)")
        self.implementation = backend
        self.topology, self.graph, self.params, self.control = topology, graph, params, control
        self.shape = tuple(graph.shape)
        self.dx_m = float(graph.dx_m)
        self.place = _Placement(graph)
        self._storm_control = StormControl(courant_max=control.courant_max, bisection_iterations=control.bisection_iterations,
                                           root_tolerance_m=control.root_tolerance_m, implementation=_IMPLEMENTATION[backend]).validated()
        g = topology.geometry
        self._faces = (g.fx_type, g.fx_sign, g.fy_type, g.fy_sign)

    # -- state -------------------------------------------------------------------------------------------------------------
    def initial_state(self, depth_m: Any, soil_water_m: Any, *, t_s: float = 0.0) -> HydraulicState:
        """Validated copy with the consistent discharge `q = k h^{3/2}` (storm.initial_state) placed on the D4 out-faces (zero for a dry start)."""
        for name, array in (("depth_m", depth_m), ("soil_water_m", soil_water_m)):
            if type(array) is not np.ndarray or array.dtype != np.float64 or tuple(array.shape) != self.shape:
                raise ExperimentalHydrologyError(f"{name} must be a host float64 array with shape {self.shape}")
        try:
            ss = initial_state(self.graph, depth_m, soil_water_m, t_s=t_s)
        except StormError as exc:
            raise ExperimentalHydrologyError(str(exc)) from None
        qx, qy = self.place.scatter(ss.discharge_m2_s)
        state = HydraulicState(check_state_time(t_s, "t_s"), np.array(depth_m, copy=True), np.array(soil_water_m, copy=True), qx, qy)
        self.validate_state(state)
        return state

    def validate_state(self, state: HydraulicState) -> None:
        validate_hydraulic_state(np, state, method="local_inertial", shape=self.shape, faces=self._faces)
        check_dt_cap(state.next_dt_cap_s)
        q = self.place.gather(state.qx_m2_s, state.qy_m2_s)
        if np.any(q < 0.0):
            raise ExperimentalHydrologyError("method-5 state: the flux on a cell's D4 out-face must point out of the cell (q >= 0)")
        ex, ey = self.place.scatter(q)
        if not (np.array_equal(ex, state.qx_m2_s) and np.array_equal(ey, state.qy_m2_s)):
            raise ExperimentalHydrologyError("not a method-5 state: face flux outside the cells' D4 out-faces (e.g. a local-inertial momentum state or a stale pre-refresh placement)")
        try:
            _validate_state(self.graph, StormState(float(state.t_s), state.depth_m, state.soil_water_m, q), self.control.root_tolerance_m)
        except StormError as exc:
            raise ExperimentalHydrologyError(f"method-5 state: {exc}") from None

    def rebase_state(self, state: HydraulicState) -> HydraulicState:
        """Re-derive `q = k h^{3/2}` from the CURRENT depth on THIS (new) graph and place it on the new out-faces after a geometry rebuild. Depth,
        soil water, time and `next_dt_cap_s` are returned exactly as given (water is untouched). Only the structure of `state` is checked (its old
        placement is meaningless on the new faces and is deliberately NOT validated); the result is fully validated."""
        if not isinstance(state, HydraulicState):
            raise ExperimentalHydrologyError(f"state must be a HydraulicState, got {type(state).__name__}")
        try:
            ss = initial_state(self.graph, state.depth_m, state.soil_water_m, t_s=state.t_s)
        except StormError as exc:
            raise ExperimentalHydrologyError(str(exc)) from None
        qx, qy = self.place.scatter(ss.discharge_m2_s)
        out = replace(state, qx_m2_s=qx, qy_m2_s=qy)
        self.validate_state(out)
        return out

    def reconcile_depth_source(self, state: HydraulicState, changed: np.ndarray) -> HydraulicState:
        """After an ACTUAL local depth source/sink on UNCHANGED geometry (the floating vertical's capacity return joining the surface after a real exchange, ordinary or terminal): re-derive the algebraic
        `q = k h^{3/2}` of the CHANGED cells only (`changed`: host `(ny, nx)` bool map of the cells whose depth the vertical changed) from their actual new depth on THIS graph and re-place it on their D4 out-faces.
        Unchanged cells keep their carried q bit for bit; depth, soil water (the SAME registered array), time, cap and the graph are untouched, so no water, history, clock or terrain changes (this is NOT a reroute and NOT
        `rebase_state`). The caller passes only a depth the vertical itself produced; the result is fully validated. An empty `changed` returns the very same state."""
        if not isinstance(state, HydraulicState):
            raise ExperimentalHydrologyError(f"state must be a HydraulicState, got {type(state).__name__}")
        changed = np.asarray(changed, dtype=bool)
        if changed.shape != self.shape:
            raise ExperimentalHydrologyError(f"changed must be a bool map of shape {self.shape}")
        if not changed.any():
            return state
        try:
            ss = initial_state(self.graph, state.depth_m, state.soil_water_m, t_s=state.t_s)
        except StormError as exc:
            raise ExperimentalHydrologyError(str(exc)) from None
        q = np.where(changed, np.asarray(ss.discharge_m2_s), self.place.gather(state.qx_m2_s, state.qy_m2_s))
        qx, qy = self.place.scatter(q)
        out = replace(state, qx_m2_s=qx, qy_m2_s=qy)
        self.validate_state(out)
        return out

    def describe(self) -> dict[str, Any]:
        return {"method": "method5", "implementation": self.implementation, "scheme": "literal MAHLERAN method 5 (directed D4, CN depth + bisection, algebraic q)",
                "control": {"courant_max": self.control.courant_max, "bisection_iterations": self.control.bisection_iterations,
                            "root_tolerance_m": self.control.root_tolerance_m}, "graph": self.graph.summary(), "cfl_kind": CFL_KIND,
                "state": "cell q placed on the D4 out-faces (+east/+north); volumes trapezoidal; used_flux = q_new",
                "not": "no retained momentum, no bidirectional/pressure-driven flow, no ponding/spill claim"}

    # -- one step ----------------------------------------------------------------------------------------------------------
    def step(self, rain_rate_m_per_s: Any, state: HydraulicState, dt_s: float) -> Method5Step:
        """Pure: fresh outputs, raises before a result exists, never writes an input. A recoverable Courant / negative right-hand-side
        rejection of the route is `HydraulicStepRejected` (retry the SAME state with a smaller dt); every other error propagates untouched."""
        if not isinstance(state, HydraulicState):
            raise ExperimentalHydrologyError(f"state must be a HydraulicState, got {type(state).__name__}")
        if self.params is None:
            raise Method5Error("this is the surface-only solver of a layered vertical: it has no bucket column (use surface_step with the vertical's column stage)")
        t_state = check_state_time(state.t_s, "state.t_s")
        self.validate_state(state)
        dt = check_positive_dt(dt_s)
        t_new = advance_time(t_state, dt)
        q_prev = self.place.gather(state.qx_m2_s, state.qy_m2_s)
        storm_state = StormState(t_state, state.depth_m, state.soil_water_m, q_prev)
        try:
            cs = coupled_step(self.graph, self.params, rain_rate_m_per_s, storm_state, dt, self._storm_control)
        except RoutingStepRejected as exc:
            raise HydraulicStepRejected(str(exc)) from None
        return self._assemble(cs.route, cs.column, t_new, dt, q_prev)

    def surface_step(self, col: Any, state: HydraulicState, dt_s: float) -> Method5Step:
        """The ROUTE half of `storm.coupled_step` on an externally computed column stage `col` (`infiltration.ColumnStep`, the layered vertical's composed fluxes) of the same interval from `state`:
        the legacy run-on classification of the carried discharge (post-column `q_old`: complete / no run-on / partial, exactly `storm.coupled_step`), then the unchanged `routing.route_step`.
        No second column stage is run. Pure; a recoverable Courant / negative right-hand-side rejection is `HydraulicStepRejected` before any result exists."""
        if not isinstance(state, HydraulicState):
            raise ExperimentalHydrologyError(f"state must be a HydraulicState, got {type(state).__name__}")
        t_state = check_state_time(state.t_s, "state.t_s")
        self.validate_state(state)
        dt = check_positive_dt(dt_s)
        t_new = advance_time(t_state, dt)
        if col.dt_s != dt:
            raise Method5Error(f"the column stage covers {col.dt_s!r} s, the surface step {dt!r} s")
        q_prev = self.place.gather(state.qx_m2_s, state.qy_m2_s)
        h, graph = state.depth_m, self.graph
        shape = self.shape
        rain, intake = col.rain_m, col.intake_m
        with np.errstate(all="ignore"):  # the same arithmetic and order as storm.coupled_step (asserted bitwise in the tests)
            hpre = np.maximum(h - np.maximum(intake - rain, 0.0), 0.0)
            k = graph.conveyance.reshape(shape)
            active = graph.active_flat.reshape(shape)
            complete = active & (intake >= h + rain)
            hpre = np.where(complete, 0.0, hpre)
            no_runon = active & ~complete & (intake <= rain)
            partial = active & ~complete & ~no_runon
            recomputed = (np.sqrt(hpre) * hpre) * k
            q_old = np.where(complete, 0.0, np.where(no_runon, q_prev, np.where(partial, recomputed, 0.0)))
        sc = self._storm_control
        try:
            route = route_step(graph, col.depth_m, hpre, dt, old_discharge_m2_s=q_old, courant_max=sc.courant_max, bisection_iterations=sc.bisection_iterations,
                               root_tolerance_m=sc.root_tolerance_m, implementation=sc.implementation, root_solver=sc.root_solver, newton_max_iterations=sc.newton_max_iterations)
        except RoutingStepRejected as exc:
            raise HydraulicStepRejected(str(exc)) from None
        return self._assemble(route, col, t_new, dt, q_prev)

    def _assemble(self, route: Any, col: Any, t_new: float, dt: float, q_prev: np.ndarray) -> Method5Step:
        q_new = np.asarray(route.discharge_m2_s)
        qx, qy = self.place.scatter(q_new)
        vx, vy = self.place.scatter(np.asarray(route.face_volume_m3))
        # the route's face volume is non-negative; scatter re-applies the Pond sign of the cell's out-direction (outflow of the donor)
        ox, oy = self.place.scatter(np.asarray(route.old_discharge_m2_s))  # the q_old the route used (post run-on adjustment), not the carried state
        cx, cy = self.place.scatter(q_prev)
        dx_dt = self.dx_m * dt
        mean_x, mean_y = vx / dx_dt, vy / dx_dt
        dx_, dy_ = self.place.scatter(np.asarray(route.flow_depth_m))
        # flow depth is a magnitude on the out-face (never a signed quantity): undo the west/south negation
        fd_x, fd_y = np.abs(dx_), np.abs(dy_)
        new_state = HydraulicState(t_new, np.asarray(route.depth_m), np.asarray(col.soil_water_m), qx, qy)
        return Method5Step(
            method="method5", implementation=self.implementation, dt_s=dt, state=new_state, column=col, velocity_m_s=np.asarray(route.velocity_m_s),
            face_volume_m3={"x": vx, "y": vy}, used_flux_m2_s={"x": np.array(qx, copy=True), "y": np.array(qy, copy=True)},
            export_m3=route.export_m3, outlet_discharge_m3_s=route.outlet_discharge_m3_s, storage_change_m3=route.storage_change_m3,
            budget_residual_m3=route.budget_residual_m3, max_cfl=route.max_courant_old,
            max_cell_balance_residual_m=route.max_cell_balance_residual_m, limited_cells=0, limited_volume_m3=0.0, cfl_kind=CFL_KIND,
            face_flow_depth_m={"x": fd_x, "y": fd_y}, q_old_face_m2_s={"x": ox, "y": oy}, carried_q_face_m2_s={"x": cx, "y": cy}, mean_flux_m2_s={"x": mean_x, "y": mean_y})


# --- construction -----------------------------------------------------------------------------------------------------------
def build_method5_surface(topology: PondTopology, *, backend: str, control: Method5HydraulicControl) -> Method5PondSolver:
    """The SURFACE-ONLY method-5 solver (no bucket column) for the floating layered vertical: the same typed control, backend check and strict D4 graph (flats, pits and undeclared
    exterior drops are refused here, before any result exists)."""
    if not isinstance(control, Method5HydraulicControl):
        raise Method5Error(f"control must be a Method5HydraulicControl, got {type(control).__name__}")
    if backend not in METHOD5_BACKENDS:
        raise Method5Error(f"the method-5 hydraulics support backends {METHOD5_BACKENDS}, got {backend!r}: CUDA/CuPy is not qualified here and never downgraded")
    control = control.validated()
    graph = build_method5_graph(topology)
    return Method5PondSolver(topology, graph, None, control, backend)


def build_method5_pond(topology: PondTopology, params: ColumnParameters, *, backend: str, control: Method5HydraulicControl) -> PondHydraulics:
    """`PondHydraulics` whose solver is the method-5 step on the D4 graph of `topology`. Every unsupported option raises before anything is built."""
    if not isinstance(control, Method5HydraulicControl):
        raise Method5Error(f"control must be a Method5HydraulicControl, got {type(control).__name__}")
    if backend not in METHOD5_BACKENDS:
        raise Method5Error(f"the method-5 hydraulics support backends {METHOD5_BACKENDS}, got {backend!r}: CUDA/CuPy is not qualified here and never downgraded")
    control = control.validated()
    if not isinstance(topology, PondTopology):
        raise Method5Error(f"topology must be a PondTopology, got {type(topology).__name__}")
    if not isinstance(params, ColumnParameters) or params.xp is not np:
        raise Method5Error("params must be NumPy ColumnParameters (host CPU backend)")
    if tuple(params.shape) != topology.shape or not np.array_equal(np.asarray(params.active_mask), topology.active):
        raise Method5Error("params must match the topology shape and active mask")
    graph = build_method5_graph(topology)
    solver = Method5PondSolver(topology, graph, params, control, backend)
    return PondHydraulics(topology=topology, solver=solver, backend=backend, params=params, control=control, graph=graph, graph_kind="method5")
