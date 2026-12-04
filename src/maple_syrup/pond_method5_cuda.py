"""CUDA form of the literal MAHLERAN method-5 pond hydraulics (Stage B), for the bucket column AND the floating/layered vertical.

Reuse, not a new solver: the conservative step is the EXISTING device route `routing.route_step(..., implementation="cuda")` on a CuPy `RoutingGraph` (`routing_cuda`: level or one-block ordered sweep, device bisection,
one batched flag read); the bucket form calls the existing `hydrology_cuda.prepared_coupled_step` (device column + run-on classification + route). This module adds only what the CPU `Method5PondSolver` adds around the
route, on the device: the placement of the cell discharge on the D4 out-faces (device index tables built once from the host graph's `aspect`), the carried-q run-on classification for an externally supplied column
stage (`surface_step`, the arithmetic and operand order of `storm.coupled_step`), the typed `Method5Step`, state validation (one batched flag read), `rebase_state` (real net reroute) and
`reconcile_depth_source` (a local capacity source/sink on unchanged geometry: q = k h^{3/2} of ONLY the changed cells).

Strictness is unchanged: flats, pits, undeclared exterior drops, friction < 0.1 and nodata on an active cell are refused when the (host) graph is built, before any device array exists. Importing this module never
imports CuPy.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from maple_syrup import pond_cuda_guard as G
from maple_syrup.experimental_hydrology import (
    ExperimentalHydrologyError,
    HydraulicState,
    HydraulicStepRejected,
    advance_time,
    check_dt_cap,
    check_positive_dt,
    check_state_time,
    validate_hydraulic_state,
)
from maple_syrup.pond_hydraulics import PondHydraulics
from maple_syrup.pond_method5 import (
    CFL_KIND,
    Method5Error,
    Method5HydraulicControl,
    Method5Step,
    _Placement,
    build_method5_graph,
)
from maple_syrup.pond_network import PondTopology
from maple_syrup.routing import RoutingStepRejected, build_routing_graph, route_step
from maple_syrup.storm import StormControl, StormError, StormState, _validate_state, initial_state


class _DevicePlacement:
    """Device copies of the host `_Placement` index lists (int64) and the deterministic fancy-index scatter/gather (the one-out-face bijection: no two writers per face)."""

    def __init__(self, host: _Placement, cp: Any):
        self.cp, self.shape = cp, host.shape
        up = lambda pair: (G.to_device_counted(cp, pair[0], np.int64), G.to_device_counted(cp, pair[1], np.int64))  # noqa: E731  counted cold uploads, dtype fixed
        self.east, self.west, self.north, self.south = up(host.east), up(host.west), up(host.north), up(host.south)
        self.n_index_bytes = 2 * 8 * sum(len(p[0]) for p in (host.east, host.west, host.north, host.south))

    def scatter(self, values: Any):
        cp = self.cp
        ny, nx = self.shape
        x, y = cp.zeros((ny, nx + 1)), cp.zeros((ny + 1, nx))
        (re, ce), (rw, cw), (rn, cn), (rs, cs) = self.east, self.west, self.north, self.south
        x[re, ce + 1] = values[re, ce]
        x[rw, cw] = 0.0 - values[rw, cw]
        y[rn + 1, cn] = values[rn, cn]
        y[rs, cs] = 0.0 - values[rs, cs]
        return x, y

    def gather(self, x: Any, y: Any):
        cp = self.cp
        ny, nx = self.shape
        q = cp.zeros((ny, nx))
        (re, ce), (rw, cw), (rn, cn), (rs, cs) = self.east, self.west, self.north, self.south
        q[re, ce] = x[re, ce + 1]
        q[rw, cw] = 0.0 - x[rw, cw]
        q[rn, cn] = y[rn + 1, cn]
        q[rs, cs] = 0.0 - y[rs, cs]
        return q


def model_bytes(shape: tuple[int, int]) -> dict:
    """Declared device model of the method-5 surface solver (conservative): the device graph (about 20 per-cell arrays + level tables), placement lists, the routing context (`CudaRoutingContext.static_bytes`
    is also reported by the instrumented tests) and the arrays of one step (classification 6 N, route outputs ~8 N, typed step fields ~16 N plus six face arrays)."""
    ny, nx = shape
    n = ny * nx
    nf = ny * (nx + 1) + (ny + 1) * nx
    granule = 512  # CuPy pool granularity per allocation (measured: stage_b/results/memory1.json)
    static = (40 * n + 8 * n) * 8 + 4096 + granule * 40
    step = (6 * n + 8 * n + 16 * n + 6 * nf) * 8 + 4096 + granule * 220
    return {"device_static_bytes": int(static), "device_step_bytes": int(step), "host_staging_peak_bytes": int(64 * n * 8 + 8192)}


class CudaMethod5Surface:
    """Surface-only method-5 solver on the device (the column stage is supplied)."""

    implementation = "cuda"
    method = "method5"

    def __init__(self, topology: PondTopology, control: Method5HydraulicControl, *, available_bytes_fn: Any = None, reserve_bytes: int = 0, host_available_bytes_fn: Any = None,
                 host_reserve_bytes: int = 0, memory_budget_bytes: Any = None, host_memory_budget_bytes: Any = None):
        """Optional memory quota (device/host readers, reserves, budgets; the real default readers when absent): the device static model and the host staging peak are admitted BEFORE any owned allocation
        (current device first, reserves once), the hot step admits its arrays, the placement/face-table uploads are counted `to_device` copies. The device routing graph itself is uploaded by the existing
        `build_routing_graph(xp=cupy)` and `prepare_cuda_routing` (existing code, not counted by MAPLE's transfer counters; covered by the declared model)."""
        if not isinstance(control, Method5HydraulicControl):
            raise Method5Error(f"control must be a Method5HydraulicControl, got {type(control).__name__}")
        self.control = control.validated()
        if not isinstance(topology, PondTopology):
            raise Method5Error(f"topology must be a PondTopology, got {type(topology).__name__}")
        from maple_syrup import routing_cuda

        host_graph = build_method5_graph(topology)  # the strict host build + the steepest_d4_descent cross-check (refusals BEFORE any device array)
        cp = routing_cuda._cupy()
        self.cp, self.device_id = cp, routing_cuda._current_device_id(cp)
        self.quota = G.quota_of(available_bytes_fn=available_bytes_fn, reserve_bytes=reserve_bytes, host_available_bytes_fn=host_available_bytes_fn, host_reserve_bytes=host_reserve_bytes,
                                memory_budget_bytes=memory_budget_bytes, host_memory_budget_bytes=host_memory_budget_bytes)
        m = model_bytes(tuple(host_graph.shape))
        G.admit(cp, self.device_id, m["device_static_bytes"], m["host_staging_peak_bytes"], self.quota, "the CUDA method-5 solver construction (device graph, placement tables, host staging)")  # BEFORE any owned array
        self.topology, self.shape = topology, tuple(host_graph.shape)
        self.dx_m = float(host_graph.dx_m)
        active = np.asarray(topology.active)
        ny, nx = topology.shape
        export = np.zeros((ny + 2, nx + 2), dtype=np.bool_)
        for o in topology.outlets:
            export[o.row + 1 + o.d_row, o.col + 1 + o.d_col] = True
        self.graph = build_routing_graph(np.array(topology.source_z_full, dtype=np.float64), export, np.array(topology.friction, dtype=np.float64), topology.dx_m, active_mask=np.array(active),
                                         nodata_value=topology.nodata_value, xp=cp)
        self.place = _DevicePlacement(_Placement(host_graph), cp)
        g = topology.geometry
        self.d_faces = tuple(G.to_device_counted(cp, np.asarray(a), np.asarray(a).dtype) for a in (g.fx_type, g.fx_sign, g.fy_type, g.fy_sign))
        ny_, nx_ = self.shape
        self._static_spec = tuple((f"d_faces[{i}]", np.asarray(a).dtype, (ny_, nx_ + 1) if i < 2 else (ny_ + 1, nx_)) for i, a in enumerate((g.fx_type, g.fx_sign, g.fy_type, g.fy_sign)))
        self._storm_control = StormControl(courant_max=control.courant_max, bisection_iterations=control.bisection_iterations, root_tolerance_m=control.root_tolerance_m, implementation="cuda").validated()
        self.graph_summary = host_graph.summary()

    @property
    def xp(self):
        return self.cp

    def _guard(self):
        from maple_syrup import routing_cuda

        cp = self.cp
        if routing_cuda._current_device_id(cp) != self.device_id:
            raise Method5Error(f"the current CUDA device differs from the solver's device {self.device_id}; no migration (refused before any launch)")
        for i, arr in enumerate(self.d_faces):  # metadata of the static device tables (attribute reads only)
            name, dtype, shape = self._static_spec[i]
            G.check_array(cp, arr, name, dtype=dtype, shape=shape, device_id=self.device_id, error=Method5Error)
        for label, pair in (("east", self.place.east), ("west", self.place.west), ("north", self.place.north), ("south", self.place.south)):
            for j, arr in enumerate(pair):
                G.check_array(cp, arr, f"placement.{label}[{j}]", dtype=np.int64, shape=None, device_id=self.device_id, error=Method5Error)
        return cp

    def _check_inputs(self, cp: Any, state: HydraulicState | None = None, col: Any = None) -> None:
        """Per-array metadata of every raw input BEFORE any reduction, gather/scatter or route kernel (dtype, shape, contiguity, ACTUAL device id)."""
        ny, nx = self.shape
        e, did = Method5Error, self.device_id
        if state is not None:
            for name, shape in (("depth_m", self.shape), ("soil_water_m", self.shape), ("qx_m2_s", (ny, nx + 1)), ("qy_m2_s", (ny + 1, nx))):
                G.check_array(cp, getattr(state, name), f"state.{name}", dtype=np.float64, shape=shape, device_id=did, error=e)
        if col is not None:
            for name in ("depth_m", "soil_water_m", "rain_m", "intake_m", "saturation_return_m", "drainage_m"):
                G.check_array(cp, getattr(col, name), f"column stage {name}", dtype=np.float64, shape=self.shape, device_id=did, error=e)

    def _admit_step(self) -> None:
        m = model_bytes(self.shape)
        G.admit(self.cp, self.device_id, m["device_step_bytes"], 4096, self.quota, "the CUDA method-5 step (classification, route outputs, typed step arrays)")

    # -- state ------------------------------------------------------------------------------------------------------
    def initial_state(self, depth_m: Any, soil_water_m: Any, *, t_s: float = 0.0) -> HydraulicState:
        cp = self._guard()
        for name, array in (("depth_m", depth_m), ("soil_water_m", soil_water_m)):
            G.check_array(cp, array, name, dtype=np.float64, shape=self.shape, device_id=self.device_id, error=Method5Error)
        try:
            ss = initial_state(self.graph, depth_m, soil_water_m, t_s=t_s)
        except StormError as exc:
            raise ExperimentalHydrologyError(str(exc)) from None
        qx, qy = self.place.scatter(ss.discharge_m2_s)
        state = HydraulicState(check_state_time(t_s, "t_s"), depth_m.copy(), soil_water_m.copy(), qx, qy)
        self.validate_state(state)
        return state

    def validate_state(self, state: HydraulicState) -> None:
        from maple.core.backend import DeferredChecks, true_flag

        cp = self._guard()
        if not isinstance(state, HydraulicState):
            raise ExperimentalHydrologyError(f"state must be a HydraulicState, got {type(state).__name__}")
        self._check_inputs(cp, state)  # metadata BEFORE any reduction
        validate_hydraulic_state(cp, state, method="local_inertial", shape=self.shape, faces=self.d_faces)
        check_dt_cap(state.next_dt_cap_s)
        q = self.place.gather(state.qx_m2_s, state.qy_m2_s)
        ex, ey = self.place.scatter(q)
        checks = DeferredChecks()
        checks.forbid(true_flag(q < 0.0), "method-5 state: the flux on a cell's D4 out-face must point out of the cell (q >= 0)")
        checks.forbid(true_flag(~((ex == state.qx_m2_s).all() & (ey == state.qy_m2_s).all())),
                      "not a method-5 state: face flux outside the cells' D4 out-faces (e.g. a local-inertial momentum state or a stale pre-refresh placement)")
        try:
            checks.resolve()
        except ValueError as exc:
            raise ExperimentalHydrologyError(str(exc)) from None
        try:
            _validate_state(self.graph, StormState(float(state.t_s), state.depth_m, state.soil_water_m, q), self.control.root_tolerance_m)
        except StormError as exc:
            raise ExperimentalHydrologyError(f"method-5 state: {exc}") from None

    def rebase_state(self, state: HydraulicState) -> HydraulicState:
        """Real net reroute: q = k h^{3/2} from the CURRENT depth on THIS graph (depth, soil, time, cap untouched)."""
        cp = self._guard()
        if not isinstance(state, HydraulicState):
            raise ExperimentalHydrologyError(f"state must be a HydraulicState, got {type(state).__name__}")
        self._check_inputs(cp, state)
        try:
            ss = initial_state(self.graph, state.depth_m, state.soil_water_m, t_s=state.t_s)
        except StormError as exc:
            raise ExperimentalHydrologyError(str(exc)) from None
        qx, qy = self.place.scatter(ss.discharge_m2_s)
        out = replace(state, qx_m2_s=qx, qy_m2_s=qy)
        self.validate_state(out)
        return out

    def reconcile_depth_source(self, state: HydraulicState, changed: Any) -> HydraulicState:
        """Local capacity source/sink on UNCHANGED geometry: q = k h^{3/2} of ONLY the changed cells (`changed`: device bool `(ny, nx)` map). Unchanged cells keep q bit for bit; depth, soil (same array), clock, cap and
        graph are untouched. No host read is taken to decide whether anything changed (an all-False mask re-places the carried q unchanged)."""
        cp = self._guard()
        if not isinstance(state, HydraulicState):
            raise ExperimentalHydrologyError(f"state must be a HydraulicState, got {type(state).__name__}")
        self._check_inputs(cp, state)
        G.check_array(cp, changed, "changed", dtype=np.bool_, shape=self.shape, device_id=self.device_id, error=Method5Error)
        try:
            ss = initial_state(self.graph, state.depth_m, state.soil_water_m, t_s=state.t_s)
        except StormError as exc:
            raise ExperimentalHydrologyError(str(exc)) from None
        q = cp.where(changed, ss.discharge_m2_s, self.place.gather(state.qx_m2_s, state.qy_m2_s))
        qx, qy = self.place.scatter(q)
        out = replace(state, qx_m2_s=qx, qy_m2_s=qy)
        self.validate_state(out)
        return out

    def describe(self) -> dict:
        from maple_syrup import routing_cuda

        return {"method": "method5", "implementation": "cuda", "scheme": "literal MAHLERAN method 5 (directed D4, CN depth + bisection, algebraic q) on the existing CUDA route",
                "control": {"courant_max": self.control.courant_max, "bisection_iterations": self.control.bisection_iterations, "root_tolerance_m": self.control.root_tolerance_m},
                "graph": self.graph_summary, "device_id": self.device_id, "model_bytes": model_bytes(self.shape), "routing_kernels": routing_cuda.kernel_provenance(), "cfl_kind": CFL_KIND,
                "not": "no retained momentum, no bidirectional/pressure-driven flow, no ponding/spill claim"}

    # -- one step ---------------------------------------------------------------------------------------------------
    def surface_step(self, col: Any, state: HydraulicState, dt_s: float) -> Method5Step:
        cp = self._guard()
        if not isinstance(state, HydraulicState):
            raise ExperimentalHydrologyError(f"state must be a HydraulicState, got {type(state).__name__}")
        t_state = check_state_time(state.t_s, "state.t_s")
        self._check_inputs(cp, state, col)  # per-array metadata first
        self.validate_state(state)
        dt = check_positive_dt(dt_s)
        t_new = advance_time(t_state, dt)
        if col.dt_s != dt:
            raise Method5Error(f"the column stage covers {col.dt_s!r} s, the surface step {dt!r} s")
        self._admit_step()
        q_prev = self.place.gather(state.qx_m2_s, state.qy_m2_s)
        h, graph, shape = state.depth_m, self.graph, self.shape
        rain, intake = col.rain_m, col.intake_m
        with np.errstate(all="ignore"):  # the arithmetic and order of storm.coupled_step, on the device
            hpre = cp.maximum(h - cp.maximum(intake - rain, 0.0), 0.0)
            k = graph.conveyance.reshape(shape)
            active = graph.active_flat.reshape(shape)
            complete = active & (intake >= h + rain)
            hpre = cp.where(complete, 0.0, hpre)
            no_runon = active & ~complete & (intake <= rain)
            partial = active & ~complete & ~no_runon
            recomputed = (cp.sqrt(hpre) * hpre) * k
            q_old = cp.where(complete, 0.0, cp.where(no_runon, q_prev, cp.where(partial, recomputed, 0.0)))
        sc = self._storm_control
        try:
            route = route_step(graph, col.depth_m, hpre, dt, old_discharge_m2_s=q_old, courant_max=sc.courant_max, bisection_iterations=sc.bisection_iterations,
                               root_tolerance_m=sc.root_tolerance_m, implementation="cuda", root_solver=sc.root_solver, newton_max_iterations=sc.newton_max_iterations)
        except RoutingStepRejected as exc:
            raise HydraulicStepRejected(str(exc)) from None
        return self._assemble(route, col, t_new, dt, q_prev)

    def _assemble(self, route: Any, col: Any, t_new: float, dt: float, q_prev: Any) -> Method5Step:
        cp = self.cp
        qx, qy = self.place.scatter(route.discharge_m2_s)
        vx, vy = self.place.scatter(route.face_volume_m3)
        ox, oy = self.place.scatter(route.old_discharge_m2_s)
        cx, cy = self.place.scatter(q_prev)
        dx_dt = self.dx_m * dt
        mean_x, mean_y = vx / dx_dt, vy / dx_dt
        dx_, dy_ = self.place.scatter(route.flow_depth_m)
        fd_x, fd_y = cp.abs(dx_), cp.abs(dy_)
        new_state = HydraulicState(t_new, route.depth_m, col.soil_water_m, qx, qy)
        return Method5Step(
            method="method5", implementation="cuda", dt_s=dt, state=new_state, column=col, velocity_m_s=route.velocity_m_s, face_volume_m3={"x": vx, "y": vy},
            used_flux_m2_s={"x": qx.copy(), "y": qy.copy()}, export_m3=route.export_m3, outlet_discharge_m3_s=route.outlet_discharge_m3_s, storage_change_m3=route.storage_change_m3,
            budget_residual_m3=route.budget_residual_m3, max_cfl=route.max_courant_old, max_cell_balance_residual_m=route.max_cell_balance_residual_m, limited_cells=0, limited_volume_m3=0.0,
            cfl_kind=CFL_KIND, face_flow_depth_m={"x": fd_x, "y": fd_y}, q_old_face_m2_s={"x": ox, "y": oy}, carried_q_face_m2_s={"x": cx, "y": cy}, mean_flux_m2_s={"x": mean_x, "y": mean_y})


class CudaMethod5PondSolver(CudaMethod5Surface):
    """The BUCKET form: the existing device coupled step (column + run-on classification + route), assembled into the typed step."""

    def __init__(self, topology: PondTopology, params: Any, control: Method5HydraulicControl, **quota: Any):
        G.precheck_bucket_params(params, topology, error=Method5Error)  # class/namespace/metadata of EVERY parameter array before any owned static or read
        super().__init__(topology, control, **quota)
        from maple_syrup import hydrology_cuda as hc

        self.params = params
        self.hydrology = hc.prepare_cuda_hydrology(self.graph, params)

    def step(self, rain_rate_m_per_s: Any, state: HydraulicState, dt_s: float) -> Method5Step:
        from maple_syrup import hydrology_cuda as hc

        cp = self._guard()
        t_state = check_state_time(state.t_s, "state.t_s")
        self._check_inputs(cp, state)
        if hasattr(rain_rate_m_per_s, "device"):
            G.check_array(cp, rain_rate_m_per_s, "rain_rate_m_per_s", dtype=np.float64, shape=self.shape, device_id=self.device_id, error=Method5Error)
        self.validate_state(state)
        dt = check_positive_dt(dt_s)
        self._admit_step()
        t_new = advance_time(t_state, dt)
        q_prev = self.place.gather(state.qx_m2_s, state.qy_m2_s)
        storm_state = StormState(t_state, state.depth_m, state.soil_water_m, q_prev)
        try:
            cs = hc.prepared_coupled_step(self.hydrology, rain_rate_m_per_s, storm_state, dt, self._storm_control)
        except RoutingStepRejected as exc:
            raise HydraulicStepRejected(str(exc)) from None
        return self._assemble(cs.route, cs.column, t_new, dt, q_prev)


def build_method5_cuda_surface(topology: PondTopology, control: Method5HydraulicControl, **quota: Any) -> CudaMethod5Surface:
    return CudaMethod5Surface(topology, control, **quota)


def build_method5_cuda_pond(topology: PondTopology, params: Any, *, control: Method5HydraulicControl, **quota: Any) -> PondHydraulics:
    solver = CudaMethod5PondSolver(topology, params, control, **quota)
    return PondHydraulics(topology=topology, solver=solver, backend="cuda", params=params, control=control, graph=solver.graph, graph_kind="method5")


__all__ = ["CudaMethod5PondSolver", "CudaMethod5Surface", "build_method5_cuda_pond", "build_method5_cuda_surface", "model_bytes"]
