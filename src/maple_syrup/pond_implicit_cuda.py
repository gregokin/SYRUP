"""CUDA implicit-pressure pond solver (Stage B): the SAME surface algorithm as `pond_implicit_pressure.ImplicitPressurePondSolver`, on the device, for BOTH the bucket column and the floating/layered vertical.

Importing this module never imports CuPy; constructing a solver does (and needs a current CUDA device; there is NO host fallback).

Structure.  `CudaImplicitPressureSurface` is the surface-only solver: `surface_step(col, state, dt)` consumes an externally computed column stage `col` (`infiltration.ColumnStep` of device arrays) exactly as the CPU
`surface_step` does. `CudaImplicitPondSolver` is the bucket form (`PondHydraulics.solver`): the genuine device column `hydrology_cuda.prepared_column_step`, then the same `surface_step`.

Device work.  The nonlinear red/black solve and its closure test are real RawKernels (`_pond_implicit_cuda_kernels`); the cheap elementwise parts of the step (face depths, frozen momentum, accepted-state
checks, velocity) are CuPy device array operations in the CPU's operand order. No array of N or nf elements is downloaded: the host reads are bounded scalar packets (`HOST_READ_BOUND` below) taken through the
counted `maple.core.backend.to_host`.

Host reads per accepted/rejected step: ONE solver-state packet (8 words) per batch of `SWEEP_BATCH` predicated sweeps (at least one), then ONE result packet (`PACKET_WORDS` doubles). The batches are predicated on
the device (`done || failed`), so the result equals "stop at the first closed sweep" exactly. Bound: `1 + ceil(max_sweeps / SWEEP_BATCH)` solver packets + 1 result packet; plus the reads of the entry validation
(`validate_hydraulic_state`, one batched flag read) and of the column stage, which are reported separately by the instrumented tests.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from maple_syrup import _pond_implicit_cuda_kernels as K
from maple_syrup import pond_cuda_guard as G
from maple_syrup.experimental_hydrology import (
    ExperimentalHydrologyError,
    HydraulicState,
    HydraulicStepRejected,
    advance_time,
    check_positive_dt,
    check_state_time,
    validate_hydraulic_state,
)
from maple_syrup.pond_hydraulics import PondHydraulics, PondHydraulicsError, metadata_routing_graph
from maple_syrup.pond_implicit_pressure import (
    ImplicitPressureError,
    ImplicitPressureHydraulicControl,
    ImplicitPressureStep,
)
from maple_syrup.pond_network import PondTopology
from maple_syrup.routing import BALANCE_RTOL, GRAVITY_M_S2

SWEEP_BATCH = 8
PACKET_WORDS = 20
THREADS = 128
SCALAR_RTOL_EPS = 4.0
NATIVE_RTOL_EPS = 32.0
_MODULES: dict = {}


def host_read_bound(max_sweeps: int) -> dict:
    """Upper bound of the counted host reads and bytes of the surface algorithm of ONE step (see the module docstring)."""
    batches = 1 + math.ceil(int(max_sweeps) / SWEEP_BATCH)
    return {"solver_packets": batches, "solver_packet_bytes": K.STATE_WORDS * 8, "result_packets": 1, "result_packet_bytes": PACKET_WORDS * 8,
            "total_reads": batches + 1, "total_bytes": batches * K.STATE_WORDS * 8 + PACKET_WORDS * 8}


def build_static_tables(geometry: Any) -> dict:
    """VECTORISED host tables of the solver (no Python loop over cells), bitwise equal to the loops of `ImplicitPressurePondSolver.__init__` (tested): `face_type, face_friction, face_kb, face_sign`
    (x faces then y faces), `faces (N, 4)`, `neighbors (N, 4)`, `a, b (nf)`, `nfx`. Face order of a cell: west, east, south, north."""
    g = geometry
    ny, nx = g.fx_type.shape[0], g.fx_type.shape[1] - 1
    face_type = np.concatenate((np.asarray(g.fx_type).ravel(), np.asarray(g.fy_type).ravel()))
    face_friction = np.concatenate((np.asarray(g.fx_fric).ravel(), np.asarray(g.fy_fric).ravel()))
    face_kb = np.concatenate((np.asarray(g.fx_kb).ravel(), np.asarray(g.fy_kb).ravel()))
    face_sign = np.concatenate((np.asarray(g.fx_sign).ravel(), np.asarray(g.fy_sign).ravel()))
    nfx, nf, nc = ny * (nx + 1), face_type.size, ny * nx
    r, c = np.divmod(np.arange(nc, dtype=np.int64), nx)
    i = np.arange(nc, dtype=np.int64)
    faces = np.stack((r * (nx + 1) + c, r * (nx + 1) + c + 1, nfx + r * nx + c, nfx + (r + 1) * nx + c), axis=1)
    candidate = np.stack((i - 1, i + 1, i - nx, i + nx), axis=1)
    internal = face_type[faces] == 1
    neighbors = np.where(internal, candidate, -1)
    a = np.full(nf, -1, dtype=np.int64)
    b = np.full(nf, -1, dtype=np.int64)
    for side in range(4):  # four vectorised assignments (not a loop over cells)
        mask = internal[:, side]
        f = faces[mask, side]
        if side in (1, 3):
            a[f], b[f] = i[mask], candidate[mask, side]
        else:
            a[f], b[f] = candidate[mask, side], i[mask]
    outlet = face_type[faces] == 2
    for side in range(4):
        mask = outlet[:, side]
        a[faces[mask, side]] = i[mask]
    return {"face_type": face_type, "face_friction": face_friction, "face_kb": face_kb, "face_sign": face_sign, "faces": faces, "neighbors": neighbors, "a": a, "b": b, "nfx": nfx}


def _module(cp: Any, device_id: int):
    """Compiled kernels per (device, kernel-source digest): compiled ONCE (NVRTC, `--fmad=false`); a compile failure raises (no fallback)."""
    key = (device_id, K.source_sha256())
    if key not in _MODULES:
        mod = cp.RawModule(code=K.SOURCE, options=K.COMPILE_OPTIONS)
        _MODULES[key] = {name: mod.get_function(name) for name in K.KERNEL_NAMES}
    return _MODULES[key]


ALLOCATOR_GRANULE = 512  # the CuPy pool rounds every allocation up to a multiple of 512 B: counted per array (measured in `stage_b/results/memory1.json`: the O(N) slope of the model matched, the intercept did not)
STATIC_ARRAYS = 32  # device arrays owned for the life of the solver (tables, masks, indices, face-geometry copies)
STEP_ALLOCATIONS = 220  # device temporaries one step allocates (CuPy elementwise results, packets, kernel arguments' arrays)


def static_model_bytes(shape: tuple[int, int]) -> dict:
    """Declared device/host model of the static tables (N cells, nf faces), including the allocator granularity of the owned arrays."""
    ny, nx = shape
    n = ny * nx
    nf = ny * (nx + 1) + (ny + 1) * nx
    device = (n * 4 * 8) * 2 + nf * 8 * 2 + nf * 4 + nf * 8 * 3 + n * 8 + n * 1 + 4 * (ny * (nx + 1) + (ny + 1) * nx) * 8  # faces, neighbors, a, b, face_type(int32), friction/kb/sign, z, active, face-geometry copies
    device += ALLOCATOR_GRANULE * STATIC_ARRAYS
    host = device + 12 * n * 8  # staged copy + the builder's index temporaries (the fixed interpreter/CuPy allowance of 64 KiB is added by the composed admission, `fcu.admit`)
    return {"device_static_bytes": int(device), "host_staging_peak_bytes": int(host)}


def step_model_bytes(shape: tuple[int, int]) -> int:
    """Declared device bytes of the arrays one step owns at the same time (delta, depth, hc/eta, per-face hf/coeff/old_n/q, flags, outputs, packet temporaries), a conservative upper bound."""
    ny, nx = shape
    n = ny * nx
    nf = ny * (nx + 1) + (ny + 1) * nx
    return int((8 * n + 14 * nf + 6 * n) * 8 + 4096 + ALLOCATOR_GRANULE * STEP_ALLOCATIONS)


class CudaImplicitPressureSurface:
    """Surface-only implicit-pressure solver on the device (`params`-free: the column stage is supplied)."""

    implementation = "cuda"
    method = "implicit_pressure"

    def __init__(self, topology: PondTopology, control: ImplicitPressureHydraulicControl, *, available_bytes_fn: Any = None, reserve_bytes: int = 0, host_available_bytes_fn: Any = None,
                 host_reserve_bytes: int = 0, memory_budget_bytes: Any = None, host_memory_budget_bytes: Any = None):
        """Optional memory quota (device and host readers/reserves/budgets; the real default readers when absent): the DEVICE static model and the HOST staging peak are admitted BEFORE any owned allocation
        (current device first, reserves counted once), the hot step admits its own arrays, and every cold upload is a counted `to_device`."""
        if not isinstance(control, ImplicitPressureHydraulicControl):
            raise ImplicitPressureError("control must be ImplicitPressureHydraulicControl")
        self.control = control.validated()
        if not isinstance(topology, PondTopology):
            raise ImplicitPressureError("topology must be PondTopology")
        from maple_syrup import routing_cuda

        cp = routing_cuda._cupy()  # typed CudaUnavailableError when CuPy / a device is missing: no fallback
        self.cp = cp
        self.device_id = routing_cuda._current_device_id(cp)
        self.quota = G.quota_of(available_bytes_fn=available_bytes_fn, reserve_bytes=reserve_bytes, host_available_bytes_fn=host_available_bytes_fn, host_reserve_bytes=host_reserve_bytes,
                                memory_budget_bytes=memory_budget_bytes, host_memory_budget_bytes=host_memory_budget_bytes)
        self.topology, g = topology, topology.geometry
        self.geometry = g
        self.shape = topology.shape
        ny, nx = self.shape
        self.nx, self.n_cells = nx, ny * nx
        m = static_model_bytes(self.shape)
        G.admit(cp, self.device_id, m["device_static_bytes"], m["host_staging_peak_bytes"], self.quota, "the CUDA implicit-pressure solver construction (static tables + host staging)")  # BEFORE any owned array
        host = build_static_tables(g)
        self.nfx, self.n_faces = host["nfx"], host["face_type"].size
        self.dx, self.area = float(g.dx_m), float(g.dx_m) * float(g.dx_m)
        self.n_active = int(np.count_nonzero(g.active))
        up = lambda a, dt: G.to_device_counted(cp, a, dt)  # noqa: E731  COLD uploads through MAPLE's counted `to_device`, dtype fixed (raw-pointer kernels read these buffers as that type)
        self.d_faces, self.d_neighbors = up(host["faces"].reshape(-1), np.int64), up(host["neighbors"].reshape(-1), np.int64)
        self.d_a, self.d_b = up(host["a"], np.int64), up(host["b"], np.int64)
        self.d_type = up(host["face_type"], np.int32)
        # the geometry stores the face sign as an INTEGER array: converted to float64 explicitly (the kernel reads double*)
        self.d_friction, self.d_kb, self.d_sign = (up(host[k], np.float64) for k in ("face_friction", "face_kb", "face_sign"))
        self.d_z = up(np.asarray(g.z).reshape(-1), np.float64)
        self.d_active = up(np.asarray(g.active).astype(np.uint8).reshape(-1), np.uint8)
        self.d_active_b = self.d_active.astype(bool)
        a_safe, b_safe = np.where(host["a"] < 0, 0, host["a"]), np.where(host["b"] < 0, 0, host["b"])
        self.d_a_safe, self.d_b_safe = up(a_safe, np.int64), up(b_safe, np.int64)
        ft = host["face_type"]
        self.d_wet_face = up(ft == 1, np.bool_)
        self.d_outlet_idx = up(np.flatnonzero(ft == 2), np.int64)
        self.d_zmax_face = cp.maximum(self.d_z[self.d_a_safe], self.d_z[self.d_b_safe])
        self.d_outlet_face = up(ft == 2, np.bool_)
        self.d_fx = (up(np.asarray(g.fx_type), np.asarray(g.fx_type).dtype), up(np.asarray(g.fx_sign), np.asarray(g.fx_sign).dtype), up(np.asarray(g.fy_type), np.asarray(g.fy_type).dtype),
                     up(np.asarray(g.fy_sign), np.asarray(g.fy_sign).dtype))
        eps = float(np.finfo(np.float64).eps)
        self.scalar_rtol, self.native_rtol = SCALAR_RTOL_EPS * eps, NATIVE_RTOL_EPS * eps
        for name, dtype in (("d_faces", np.int64), ("d_neighbors", np.int64), ("d_a", np.int64), ("d_b", np.int64), ("d_type", np.int32), ("d_friction", np.float64), ("d_kb", np.float64),
                            ("d_sign", np.float64), ("d_z", np.float64), ("d_active", np.uint8)):
            arr = getattr(self, name)
            if arr.dtype != dtype or not arr.flags.c_contiguous:  # refused before any raw-pointer kernel can read a wrong type
                raise ImplicitPressureError(f"static table {name} must be a contiguous {np.dtype(dtype).name} device array, got {arr.dtype}")
        self._static_spec = tuple((name, np.dtype(dt), tuple(getattr(self, name).shape)) for name, dt in (("d_faces", np.int64), ("d_neighbors", np.int64), ("d_a", np.int64), ("d_b", np.int64),
                                  ("d_type", np.int32), ("d_friction", np.float64), ("d_kb", np.float64), ("d_sign", np.float64), ("d_z", np.float64), ("d_active", np.uint8)))
        self.kernels = _module(cp, self.device_id)
        self.static_bytes = int(sum(x.nbytes for x in vars(self).values() if hasattr(x, "nbytes") and hasattr(x, "device")))
        self.static_bytes += sum(x.nbytes for x in self.d_fx)
        self.reads = 0  # packets read by this solver (host counter; the instrumented tests also count `to_host`)
        self.last_solve = {}

    @property
    def xp(self):
        return self.cp

    # -- guards ---------------------------------------------------------------------------------------------------
    def _guard(self) -> Any:
        from maple_syrup import routing_cuda

        cp = self.cp
        if routing_cuda._current_device_id(cp) != self.device_id:
            raise ImplicitPressureError(f"the current CUDA device differs from the solver's device {self.device_id}; no migration or peer access (refused before any launch)")
        for name, dtype, shape in self._static_spec:  # metadata of every static device table (type, dtype, shape, contiguity, ACTUAL device id): attribute reads only, no device access
            G.check_array(cp, getattr(self, name), name, dtype=dtype, shape=shape, device_id=self.device_id, error=ImplicitPressureError)
        return cp

    def _check_inputs(self, cp: Any, state: HydraulicState | None = None, col: Any = None) -> None:
        """Per-array metadata of every raw input BEFORE any reduction or kernel: the state's four arrays and the column stage's five float arrays (dtype, shape, contiguity, ACTUAL device id)."""
        ny, nx = self.shape
        e, did = ImplicitPressureError, self.device_id
        if state is not None:
            for name, shape in (("depth_m", self.shape), ("soil_water_m", self.shape), ("qx_m2_s", (ny, nx + 1)), ("qy_m2_s", (ny + 1, nx))):
                G.check_array(cp, getattr(state, name), f"state.{name}", dtype=np.float64, shape=shape, device_id=did, error=e)
        if col is not None:
            for name in ("depth_m", "soil_water_m", "rain_m", "intake_m", "saturation_return_m", "drainage_m"):
                G.check_array(cp, getattr(col, name), f"column stage {name}", dtype=np.float64, shape=self.shape, device_id=did, error=e)

    def _admit_step(self) -> None:
        """The hot step's own arrays (device model) and its packet (host) from the SAME readers/reserves, before any output is allocated."""
        G.admit(self.cp, self.device_id, step_model_bytes(self.shape), K.STATE_WORDS * 8 + PACKET_WORDS * 8, self.quota, "the CUDA implicit-pressure step (delta/depth/face work arrays, outputs, packets)")

    def validate_state(self, state: HydraulicState) -> None:
        cp = self._guard()
        if not isinstance(state, HydraulicState):
            raise ExperimentalHydrologyError(f"state must be a HydraulicState, got {type(state).__name__}")
        self._check_inputs(cp, state)  # metadata BEFORE `validate_hydraulic_state` (which reduces)
        validate_hydraulic_state(cp, state, method="local_inertial", shape=self.shape, faces=self.d_fx)

    def initial_state(self, depth_m: Any, soil_water_m: Any, *, t_s: float = 0.0) -> HydraulicState:
        cp = self._guard()
        for name, value in (("depth_m", depth_m), ("soil_water_m", soil_water_m)):
            G.check_array(cp, value, name, dtype=np.float64, shape=self.shape, device_id=self.device_id, error=ImplicitPressureError)
        ny, nx = self.shape
        state = HydraulicState(check_state_time(t_s, "t_s"), depth_m.copy(), soil_water_m.copy(), cp.zeros((ny, nx + 1)), cp.zeros((ny + 1, nx)))
        self.validate_state(state)
        return state

    def describe(self) -> dict:
        return {"method": self.method, "implementation": self.implementation, "control": vars(self.control), "device_id": self.device_id, "kernels": K.provenance(),
                "host_read_bound": host_read_bound(self.control.max_sweeps), "static_bytes": self.static_bytes, "step_model_bytes": step_model_bytes(self.shape),
                "geometry": self.geometry.summary(),
                "temporal": "frozen post-column internal face depth; normal-flow outlet at NEW depth", "limits": "experimental; no global convergence claim"}

    # -- the surface half of one step -------------------------------------------------------------------------------
    def surface_step(self, col: Any, state: HydraulicState, dt_s: float) -> ImplicitPressureStep:
        from maple.core.backend import to_host

        cp = self._guard()
        if not isinstance(state, HydraulicState):
            raise ExperimentalHydrologyError(f"state must be a HydraulicState, got {type(state).__name__}")
        self._check_inputs(cp, state, col)  # per-array metadata first: nothing below runs on a malformed or foreign-device buffer
        self.validate_state(state)
        dt = check_positive_dt(dt_s)
        t_new = advance_time(check_state_time(state.t_s, "state.t_s"), dt)
        if col.dt_s != dt:
            raise ImplicitPressureError(f"the column stage covers {col.dt_s!r} s, the surface step {dt!r} s")
        self._admit_step()
        ctl = self.control
        hc = col.depth_m
        N, nf, dx, area = self.n_cells, self.n_faces, self.dx, self.area
        flat = hc.reshape(-1)
        eta = self.d_z + flat
        hf = cp.zeros(nf)
        hw = cp.maximum(cp.maximum(eta[self.d_a_safe], eta[self.d_b_safe]) - self.d_zmax_face, 0.0)
        hf = cp.where(self.d_wet_face, hw, hf)
        hf[self.d_outlet_idx] = flat[self.d_a_safe[self.d_outlet_idx]]
        initial_cfl = (dt / dx) * cp.sqrt(2.0 * GRAVITY_M_S2 * hf.max())
        internal = self.d_wet_face & (hf > 0.0)
        coeff = cp.where(internal, ((GRAVITY_M_S2 * hf) * dt) / dx, 0.0)
        underflow = cp.any(internal & (coeff <= 0.0))
        qold = cp.concatenate((state.qx_m2_s.reshape(-1), state.qy_m2_s.reshape(-1)))
        old_n = cp.where(internal, qold - coeff * (eta[self.d_b_safe] - eta[self.d_a_safe]), 0.0)
        nonfinite_prep = ~(cp.all(cp.isfinite(old_n)) & cp.all(cp.isfinite(coeff)))
        prep_bad = (initial_cfl > ctl.cfl_max) | underflow | nonfinite_prep
        st = cp.zeros(K.STATE_WORDS, dtype=np.uint64)
        st[6] = np.uint64(ctl.max_sweeps)
        st[1] = cp.where(prep_bad, np.uint64(3), np.uint64(0))
        delta = cp.zeros(N)
        depth = cp.zeros(N)
        q = cp.zeros(nf)
        kn = self.kernels
        gN, gF = (N + THREADS - 1) // THREADS, (nf + THREADS - 1) // THREADS
        i64, f64 = np.int64, np.float64
        dtdx = f64(dt / dx)
        dt64 = f64(dt)

        def closure_sequence():
            kn["pond_implicit_depth"]((gN,), (THREADS,), (i64(N), self.d_active, flat, delta, depth, st))
            kn["pond_implicit_flux"]((gF,), (THREADS,), (i64(nf), self.d_type, self.d_a, self.d_b, self.d_sign, delta, depth, old_n, coeff, hf, self.d_friction, self.d_kb, dt64, q, st))
            kn["pond_implicit_residual"]((gN,), (THREADS,), (i64(N), self.d_active, flat, depth, q, self.d_faces, dtdx, f64(self.native_rtol), st))
            kn["pond_implicit_finalize"]((1,), (1,), (st,))

        def sweep():
            kn["pond_implicit_begin"]((1,), (1,), (st,))
            for colour in (0, 1):
                kn["pond_implicit_sweep"]((gN,), (THREADS,), (np.int32(colour), i64(N), i64(self.nx), self.d_active, delta, flat, self.d_faces, self.d_neighbors, self.d_type, old_n, coeff, hf,
                                                              self.d_friction, self.d_kb, dt64, dtdx, i64(ctl.max_scalar_iterations), f64(self.scalar_rtol), st))
            closure_sequence()

        closure_sequence()  # the initial (zero-sweep) state is checked first, exactly as the CPU does
        n_reads, words = 0, None
        for _ in range(1 + math.ceil(ctl.max_sweeps / SWEEP_BATCH)):
            for _k in range(SWEEP_BATCH):
                sweep()
            words = to_host(st)
            n_reads += 1
            if int(words[0]) or int(words[1]):
                break
        # ---- the accepted-state checks of the CPU body, as device array operations on the solved arrays
        pressure = delta
        aa, bb = self.d_a_safe, self.d_b_safe
        with np.errstate(all="ignore"):
            reference_n = old_n + coeff * (pressure[aa] - pressure[bb])
            coeff_safe = cp.where(internal, coeff, 1.0)
            from_a = coeff * (pressure[aa] - (pressure[bb] - old_n / coeff_safe))
            from_b = -coeff * (pressure[bb] - (pressure[aa] + old_n / coeff_safe))
            factored = cp.where((depth[bb] == 0.0) & (depth[aa] > 0.0), from_b, from_a)
            nscale = cp.abs(old_n) + coeff * (cp.abs(pressure[aa]) + cp.abs(pressure[bb]))
            numer_bad = cp.any(internal & (~cp.isfinite(factored) | (cp.abs(factored - reference_n) > BALANCE_RTOL * nscale)))
        h = depth.reshape(self.shape)
        ny, nx = self.shape
        qx = q[:self.topology.geometry.fx_type.size].reshape(ny, nx + 1)
        qy = q[self.topology.geometry.fx_type.size:].reshape(ny + 1, nx)
        west, east, south, north = qx[:, :-1], qx[:, 1:], qy[:-1], qy[1:]
        divergence = (east - west) + (north - south)
        active2 = self.d_active_b.reshape(self.shape)
        balance = cp.where(active2, cp.abs((h - hc) + (dt / dx) * divergence), 0.0)
        scale = cp.where(active2, (hc + h) + (dt / dx) * ((cp.abs(west) + cp.abs(east)) + (cp.abs(south) + cp.abs(north))), 0.0)
        storage = area * cp.sum(h - hc)
        outward = cp.sum(q[self.d_outlet_idx] * self.d_sign[self.d_outlet_idx])
        export = (dt * dx) * outward
        residual = storage + export
        tolerance = BALANCE_RTOL * (self.n_active + 2) * area * cp.sum(scale)
        hf_out = hf.copy()
        hf_out[self.d_outlet_idx] = depth[self.d_a_safe[self.d_outlet_idx]]
        max_cfl = cp.maximum(initial_cfl, (dt / dx) * cp.sqrt(2.0 * GRAVITY_M_S2 * hf_out.max()))
        safe = cp.where(h > 0.0, h, 1.0)
        ux = cp.where(h > 0.0, 0.5 * (west + east) / safe, 0.0)
        uy = cp.where(h > 0.0, 0.5 * (south + north) / safe, 0.0)
        velocity = cp.sqrt(ux * ux + uy * uy)
        finite_out = cp.all(cp.isfinite(h)) & cp.all(cp.isfinite(qx)) & cp.all(cp.isfinite(qy)) & cp.all(cp.isfinite(velocity)) & cp.all(cp.isfinite(balance)) & cp.all(cp.isfinite(scale))
        h_neg = cp.any(h < 0.0)
        balance_bad = cp.any(balance > BALANCE_RTOL * scale)
        res_bad = ~cp.isfinite(residual) | (cp.abs(residual) > tolerance)
        flat_p = flat + pressure
        dry_mult = cp.count_nonzero(self.d_active_b & (flat_p < 0.0))
        min_p = cp.min(cp.where(self.d_active_b, flat_p, cp.inf))
        worst = st[5:6].view(np.float64)[0]
        packet = cp.stack([initial_cfl, underflow.astype(np.float64), nonfinite_prep.astype(np.float64), st[0].astype(np.float64), st[1].astype(np.float64), st[2].astype(np.float64),
                           st[3].astype(np.float64), worst, numer_bad.astype(np.float64), max_cfl, (~finite_out).astype(np.float64), h_neg.astype(np.float64),
                           balance_bad.astype(np.float64), residual, tolerance, dry_mult.astype(np.float64), min_p, res_bad.astype(np.float64), cp.zeros(()), cp.zeros(())])
        p = to_host(packet)
        n_reads += 1
        self.reads += n_reads
        (init_cfl, f_under, f_nonfin, done, failed, sweeps, total_local, worst_h, f_numer, mcfl, f_nonout, f_hneg, f_bal, resid_h, tol_h, dry_h, minp_h, f_res) = (float(x) for x in p[:18])
        self.last_solve = {"sweeps": int(sweeps), "scalar_iterations": int(total_local), "solver_packets": n_reads - 1, "reads": n_reads, "done": bool(done), "failed": int(failed)}
        if init_cfl > ctl.cfl_max:
            raise HydraulicStepRejected(f"implicit pressure gravity-wave CFL {init_cfl} exceeds {ctl.cfl_max}")
        if f_under:
            raise HydraulicStepRejected("implicit pressure positive face coefficient underflowed; precision insufficient, no floor applied")
        if f_nonfin:
            raise HydraulicStepRejected("implicit pressure produced nonfinite frozen momentum/coefficient")
        if int(failed):
            raise HydraulicStepRejected(f"implicit pressure nonlinear solve rejected (code {int(failed)}, sweeps {int(sweeps)}, max residual {worst_h:g} m)")
        if f_numer:
            raise HydraulicStepRejected("implicit pressure numerator rearrangement exceeded native FP64 roundoff bound")
        if mcfl > ctl.cfl_max:
            raise HydraulicStepRejected(f"implicit pressure gravity-wave CFL {mcfl} exceeds {ctl.cfl_max}")
        if f_nonout:
            raise HydraulicStepRejected("implicit pressure nonfinite accepted-state candidate")
        if f_hneg or f_bal or f_res:
            raise HydraulicStepRejected("implicit pressure native local/global water balance failed; nothing clipped")
        new_state = HydraulicState(t_new, h, col.soil_water_m, qx, qy)
        return ImplicitPressureStep(
            method=self.method, implementation=self.implementation, dt_s=dt, state=new_state, column=col, velocity_m_s=velocity,
            face_volume_m3={"x": (dt * dx) * qx, "y": (dt * dx) * qy}, used_flux_m2_s={"x": qx, "y": qy}, export_m3=export, outlet_discharge_m3_s=dx * outward,
            storage_change_m3=storage, budget_residual_m3=residual, max_cfl=max_cfl, max_cell_balance_residual_m=cp.max(balance), limited_cells=0, limited_volume_m3=0.0,
            cfl_kind="gravity-wave CFL (max post-column and solved outlet face depths)",
            face_flow_depth_m={"x": hf_out[:self.nfx].reshape(qx.shape), "y": hf_out[self.nfx:].reshape(qy.shape)},
            nonlinear_sweeps=int(sweeps), scalar_iterations=int(total_local), dry_multiplier_cells=int(dry_h), minimum_pressure_argument_m=float(minp_h))


class CudaImplicitPondSolver(CudaImplicitPressureSurface):
    """The BUCKET form: the genuine device column stage, then the SAME `surface_step`."""

    def __init__(self, topology: PondTopology, params: Any, control: ImplicitPressureHydraulicControl, **quota: Any):
        G.precheck_bucket_params(params, topology, error=ImplicitPressureError)  # class/namespace/metadata of EVERY parameter array before any owned static or read
        super().__init__(topology, control, **quota)
        from maple_syrup import hydrology_cuda as hc

        self.params = params
        graph = metadata_routing_graph(topology, self.cp)
        self.hydrology = hc.prepare_cuda_hydrology(graph, params)

    def step(self, rain_rate_m_per_s: Any, state: HydraulicState, dt_s: float):
        from maple_syrup import hydrology_cuda as hc

        cp = self._guard()
        self._check_inputs(cp, state)  # before the validator reduces and before the column kernels read the state
        if hasattr(rain_rate_m_per_s, "device"):
            G.check_array(cp, rain_rate_m_per_s, "rain_rate_m_per_s", dtype=np.float64, shape=self.shape, device_id=self.device_id, error=ImplicitPressureError)
        self.validate_state(state)
        dt = check_positive_dt(dt_s)
        self._admit_step()  # the bucket step admits BEFORE the column stage allocates its outputs (the column's own temporaries are the existing code's and are not modelled here)
        col = hc.prepared_column_step(self.hydrology, state.depth_m, state.soil_water_m, rain_rate_m_per_s, dt)
        return self.surface_step(col, state, dt)


def build_implicit_pressure_cuda_surface(topology: PondTopology, control: ImplicitPressureHydraulicControl, **quota: Any) -> CudaImplicitPressureSurface:
    return CudaImplicitPressureSurface(topology, control, **quota)


def build_implicit_pressure_cuda_pond(topology: PondTopology, params: Any, *, control: ImplicitPressureHydraulicControl, **quota: Any) -> PondHydraulics:
    solver = CudaImplicitPondSolver(topology, params, control, **quota)
    graph = metadata_routing_graph(topology, solver.cp)
    return PondHydraulics(topology=topology, solver=solver, backend="cuda", params=params, control=control, graph=graph, graph_kind="implicit_pressure")


__all__ = ["CudaImplicitPondSolver", "CudaImplicitPressureSurface", "build_implicit_pressure_cuda_pond", "build_implicit_pressure_cuda_surface", "build_static_tables", "host_read_bound", "static_model_bytes",
           "step_model_bytes", "PondHydraulicsError"]
