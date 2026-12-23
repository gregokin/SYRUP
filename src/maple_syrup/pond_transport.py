"""Multi-face characteristic mobile-sediment transport for the pond (local-inertial) backend.

Pure operator, no bed access. It generalises the single-receiver `characteristic_transport` operator to cells
that can send mass through up to four D4 faces whose water-flux sign may change from step to step. It is the
lateral operator `T` of the later pond event wrapper:

    native pickup cap -> THIS OPERATOR on the ACTUAL pickup -> native deposit/export -> phase reconciliation

The native MAPLE active/voxel bed stays the only inventory. This module neither mutates nor creates mass: it
returns requests (`Dep`, `E`) and the pool `T = remaining + Dep + E` that MAPLE validates, exactly as
`sediment_transport.TransportStep` documents. Nothing here was run by its author (file-only tools).

Network (`FaceNetwork`)
-----------------------
Static, validated, frozen, built once from the host active mask plus either explicit exterior open-face
booleans (`face_network`), typed geometry face arrays (`face_network_from_geometry`, codes of
`LocalInertialGeometry`: 0 closed, 1 interior, 2 exterior outlet) or a `PondTopology`-like object
(`face_network_from_pond_topology`, thin duck-typed adapter reading `.active`, `.dx_m`, `.geometry.fx_type/
fy_type/fx_sign/fy_sign`; no import from the provisional reference tree). Faces follow MAPLE's layout: x faces
`(ny, nx + 1)` positive EAST, y faces `(ny + 1, nx)` positive NORTH, row 0 = south. Rules:

- interior faces are open only between two ACTIVE cells; nothing crosses an inactive cell; interior holes
  (inactive cells) stay closed; a typed interior face of type 0 between active cells is a wall;
- export leaves only through a designated outlet (an exterior face of an active cell); no implied open sides;
- periodic boundaries and external sediment inflow are explicitly refused (`periodic=True`,
  `external_inflow=True`, `external_inflow_kg` at the step) -- they are outside the initial scope.

Per cell the four directions are `0 = east (+col), 1 = north (+row), 2 = west, 3 = south`.

Water versus sediment
---------------------
Each accepted physical step supplies the SIGNED ACTUAL water volumes through every face (`water_volume_x_m3`
`(ny, nx+1)`, `water_volume_y_m3` `(ny+1, nx)`, m3, + east/north). Only their sign and ratio are used, as a
splitting rule: the outward volume of a cell through face d is `max(sign_d * volume, 0)`; the cell's outflow
weights are those volumes normalised to sum 1 (scaled by the largest first, so a 1e-300 or 1e300 magnitude
cannot overflow; a weight that underflows to 0 is a genuine ratio below ~1e-308, the mass goes to the other
faces). The sediment velocity `v` [m/s] and the exponential inverse distance `r = 1/L` [1/m] are separate
per-cell/class inputs: virtual sediment velocity is NOT the water velocity. Non-finite volumes, nonzero volume
on a closed face and water flowing INTO the domain through an outlet are refused before anything is computed.

Transport law (same as `characteristic_transport`, per substep `dt`, `Courant v dt / dx <= 0.5`)
------------------------------------------------------------------------------------------
Mobile mass is a set of packets at distance `x in [0, dx)` from the cell's upstream face. ACTUAL pickup is a new
packet at `x = 0` in the first substep. A packet moves at its class `v`; over a travelled distance `s` it keeps
`exp(-r s)` and deposits `m (-expm1(-r s))` in the cell traversed. It reaches the downstream face after
`tau = (dx - x) / v`; with the Courant limit it crosses AT MOST ONE face per substep. At the crossing the
survivor is split over the cell's current positive-outflow faces by water-volume weight (`survivor * w_d`); the
part for an outlet is an export request of the source cell (held at the actual export edge cell), the part for
an interior face arrives in that neighbour, advances for the remaining `dt - tau` at the RECEIVER's `v` and `r`,
may deposit on the way, may settle completely if the receiver's `settle_mask` says so, and otherwise starts a
new packet at `x = v_receiver (dt - tau)`. Eventual survival of mass to a face is `exp(-dx / L)` whatever
`dx / L` is; the wrongly corrected well-mixed `L / (L + dx)` transmission is not used. With exactly one
outflow face of weight 1 per cell the operator performs the same arithmetic as `characteristic_step` (tested).

Choices to be aware of (approximations, not hidden clips)
---------------------------------------------------------
- FLOW-BLOCKING: a cell with no positive outflow face for the step has no advection progress: its effective
  `v` is 0 (no travel, hence no hazard deposition `v r`), its packets and phase are preserved exactly, a pickup
  stays at `x = 0`, and mass arriving there stays at `x = 0`. It deposits only through an explicit
  `settle_mask`; it NEVER exports and nothing is deleted. The alternative (moving mass against the water or
  along the terrain) would invent transport the actual water does not do. The velocity of such a cell is
  therefore not Courant-checked; every cell WITH outflow is checked and violations raise
  `TransportStepRejected`, never a clip. `blocked_cell` reports which cells were treated this way.
- SCALAR PROGRESS: `x` is one scalar distance from "the" upstream face. Mass that enters through one face and
  leaves through another (turning flow, e.g. entering from the east and leaving north) keeps its scalar
  progress `v_r (dt - tau)` rather than a geometric path; the distance to the face it leaves through is always
  `dx - x`. Each cell has the same face-to-face length `dx`.
- VOLUME WEIGHTING: the split uses the step's water volumes for the whole step (weights frozen across the
  substeps), not instantaneous per-substep flux, and not the sediment concentration. A flux that reverses
  within the step is represented only by its net volume sign.
- SUBSTEP ORDER: weights are fixed per call; changing flow directions between calls need no state beyond the
  phase positions (scalar `x` carries over).

Merging (unchanged from `characteristic_transport`)
---------------------------------------------------
Candidates landing in one cell/class/bin are merged to one hazard-preserving logarithmic mean
`x = L log(sum m exp(x/L) / sum m)` (`expm1`/`log1p` shifted by the largest position when `r (xmax - xmin) <=
NARROW_SPREAD`, else a log-sum-exp shifted by the largest `log m + r x`; mass-weighted mean for `r = 0`).
Only round-off containment inside the constituents' range is applied; no mass is adjusted.

Bookkeeping contracts
---------------------
Returns the unchanged `TransportStep` (`T = remaining + Dep + E`, MAPLE face layout including export
crossings, gross and net) plus `phase_after` on the REMAINING pool. Two distinct accountings:

- PRE-NATIVE POOL: `T` still contains the export request `E` until native MAPLE removes it, so per cell
  `T - (M + P) = In_internal - Out_internal` (`internal_transfer_in/out`, `divergence_kg`, which exclude
  export). Total class `sum T = sum (M + P)` before any bed request.
- FULL FACE CROSSINGS: the x/y face arrays include the export crossings. Their net divergence
  `D = (x_net[c+1] - x_net[c]) + (y_net[r+1] - y_net[r]) = Out_internal + E - In_internal`, hence
  `D = (M + P) - (T - E)`, NOT `(M + P) - T`; after native removal of `Dep` and `E`,
  `remaining = (M + P) - D - Dep`. At a cell without export `D` equals `(M + P) - T`.

Residuals are FP64 round-off judged by MAPLE's
`summation_error_bound_kg` with the declared `operation_count`; they are reported, never clipped or hidden, and
the tolerance is not widened for mass.

Backends: `implementation="array"` is namespace generic (NumPy or CuPy): loops only over the 4 directions and
the substeps, no Python loop over cells, no host/device transfer per step. Memory is `n nc 5 (B + 1)` slots
times a few arrays. The Numba/CUDA kernels of the single-receiver operator are NOT provided here; asking for
them raises an explicit `TransportError`.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
from maple.surface.voxels._numerics import summation_error_bound_kg

from maple_syrup.characteristic_transport import (
    _BELOW_ANY_LOG_WEIGHT,
    _BELOW_ANY_POSITION,
    DEFAULT_COURANT_MAX,
    MAX_SUBSTEPS,
    NARROW_SPREAD,
    PhaseState,
    _phase_checks,
    _real,
    _require,
    _strict_int,
    bin_index,
    empty_phase_state,
    fraction_sum_tolerance,
)
from maple_syrup.sediment_transport import (
    TransportError,
    TransportStep,
    TransportStepRejected,
)

__all__ = [
    "DIRECTIONS",
    "IMPLEMENTATIONS",
    "FaceNetwork",
    "PondTransportStep",
    "empty_phase_state",
    "face_network",
    "face_network_from_geometry",
    "face_network_from_pond_topology",
    "operation_count",
    "outflow_weights",
    "pond_transport_step",
    "validate_phase",
]

_EPS = float(np.finfo(np.float64).eps)
IMPLEMENTATIONS = ("array",)
# (d_row, d_col) of directions 0..3: east, north, west, south.
DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0))
_DIR_SIGN = (1.0, 1.0, -1.0, -1.0)  # sign of the outward normal in the x/y face convention
_DIR_IS_X = (True, False, True, False)
_COURANT_REJECTION = "pond sediment Courant number v dt / (n_substeps dx) exceeds"
_SCHEMA = b"maple_syrup.pond_transport.face_network.v1"


# --- network ------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class FaceNetwork:
    """Frozen multi-face D4 network, placed once in `xp`.

    `open_dir`, `outlet_dir` `(n, 4)` bool: the face of the cell in that direction is open (interior or outlet) /
    an exterior outlet; `neighbor` `(n, 4)` int64: flat index of the interior neighbour (the cell itself where
    the face is closed or an outlet); `face_row`, `face_col` `(n, 4)` int64: nominal index of the face in the
    x (east/west) or y (north/south) face array, always in range (closed faces carry exactly zero flux);
    `fx_type`, `fy_type` int8 and `fx_sign`, `fy_sign` float64 (outward sign on outlets, else 0) in face layout;
    `outlet_cell_flat` `(n,)`: the cell has an outlet; `active_flat` `(n,)`. Host copies and a digest bind it.
    """

    shape: tuple[int, int]
    dx_m: float
    n_cells: int
    n_active: int
    active_flat: Any
    open_dir: Any
    outlet_dir: Any
    neighbor: Any
    face_row: Any
    face_col: Any
    fx_type: Any
    fy_type: Any
    fx_sign: Any
    fy_sign: Any
    outlet_cell_flat: Any
    active_host: np.ndarray
    fx_type_host: np.ndarray
    fy_type_host: np.ndarray
    n_outlet_faces: int
    input_sha256: str
    xp: ModuleType


def _host(array: Any, name: str, dtype: Any, shape: tuple[int, ...]) -> np.ndarray:
    if type(array) is not np.ndarray or array.dtype != np.dtype(dtype) or tuple(array.shape) != shape:
        got = f"{type(array).__name__} {getattr(array, 'dtype', '')} {getattr(array, 'shape', '')}"
        raise TransportError(f"{name} must be a host {np.dtype(dtype)} numpy array of shape {shape}, got {got}")
    return array


def _scope(periodic: Any, external_inflow: Any) -> None:
    if periodic is not False:
        raise TransportError("periodic boundaries are not supported in the initial pond transport scope")
    if external_inflow is not False:
        raise TransportError("external sediment inflow is not supported in the initial pond transport scope")


def _build(active: Any, fx_type: Any, fy_type: Any, dx_m: Any, fx_sign: Any, fy_sign: Any,
           xp: ModuleType | None, footprint: bool = False) -> FaceNetwork:
    """`footprint` False (default): the historical rules, unchanged. True (explicit opt-in): a type-2 face may also sit
    between an ACTIVE cell and an INACTIVE interior cell; its outward sign points from the active donor to the excluded
    cell, only the donor owns it (`open_dir` / `outlet_dir` / `outlet_cell_flat`), and the excluded cell owns no face, so
    export is requested at the donor and nothing is ever sent to, or deposited in, the excluded cell."""
    from maple.core.backend import freeze, to_device

    if type(footprint) is not bool:
        raise TransportError("footprint must be a bool")

    namespace = np if xp is None else xp
    if type(active) is not np.ndarray or active.ndim != 2 or active.dtype != np.bool_ or min(active.shape) < 1:
        raise TransportError("active must be a host bool (ny, nx) numpy array with ny, nx >= 1")
    ny, nx = active.shape
    if not active.any():
        raise TransportError("no active cell")
    dx = _real(dx_m, "dx_m")
    if not (math.isfinite(dx) and dx > 0.0):
        raise TransportError(f"dx_m must be finite and > 0, got {dx_m!r}")
    fx = _host(fx_type, "fx_type", np.int8, (ny, nx + 1))
    fy = _host(fy_type, "fy_type", np.int8, (ny + 1, nx))
    for name, f in (("fx_type", fx), ("fy_type", fy)):
        if not np.isin(f, (0, 1, 2)).all():
            raise TransportError(f"{name} codes must be 0 (closed), 1 (interior) or 2 (outlet)")

    # Face rules. Interior position = not on the outer ring of faces.
    both_x = np.zeros((ny, nx + 1), dtype=bool)
    both_x[:, 1:-1] = active[:, :-1] & active[:, 1:]
    adjacent_x = np.zeros((ny, nx + 1), dtype=bool)
    adjacent_x[:, 0], adjacent_x[:, nx] = active[:, 0], active[:, nx - 1]
    both_y = np.zeros((ny + 1, nx), dtype=bool)
    both_y[1:-1, :] = active[:-1, :] & active[1:, :]
    adjacent_y = np.zeros((ny + 1, nx), dtype=bool)
    adjacent_y[0, :], adjacent_y[ny, :] = active[0, :], active[ny - 1, :]
    if footprint:  # an interior face with EXACTLY one active side is an admissible footprint export face
        adjacent_x[:, 1:-1] = active[:, :-1] ^ active[:, 1:]
        adjacent_y[1:-1, :] = active[:-1, :] ^ active[1:, :]
    for name, f, both, adjacent in (("x", fx, both_x, adjacent_x), ("y", fy, both_y, adjacent_y)):
        if np.any((f == 1) & ~both):
            raise TransportError(f"an interior {name} face must join two ACTIVE interior cells (no flux across "
                                 "inactive cells; interior holes are closed)")
        if np.any((f == 2) & ~adjacent):
            raise TransportError(f"an {name} outlet must be an EXTERIOR face of an ACTIVE cell")
    sign_x = np.zeros((ny, nx + 1), dtype=np.int8)
    sign_x[:, 0], sign_x[:, nx] = -1, 1
    sign_y = np.zeros((ny + 1, nx), dtype=np.int8)
    sign_y[0, :], sign_y[ny, :] = -1, 1
    if footprint:  # outward = from the active donor toward the excluded side (+1: donor west/south, -1: donor east/north)
        sign_x[:, 1:-1] = np.where(active[:, :-1] & ~active[:, 1:], 1, np.where(active[:, 1:] & ~active[:, :-1], -1, 0))
        sign_y[1:-1, :] = np.where(active[:-1, :] & ~active[1:, :], 1, np.where(active[1:, :] & ~active[:-1, :], -1, 0))
    sign_x, sign_y = np.where(fx == 2, sign_x, 0).astype(np.int8), np.where(fy == 2, sign_y, 0).astype(np.int8)
    for name, given, expected in (("fx_sign", fx_sign, sign_x), ("fy_sign", fy_sign, sign_y)):
        if given is not None and not (type(given) is np.ndarray and given.shape == expected.shape
                                      and np.array_equal(given, expected)):
            raise TransportError(f"{name} does not equal the outward sign of the designated outlet faces")

    n = ny * nx
    idx = np.arange(n, dtype=np.int64)
    r, c = np.divmod(idx, nx)
    ftype = np.stack([fx[r, c + 1], fy[r + 1, c], fx[r, c], fy[r, c]], axis=1)
    neighbor = np.stack([idx + 1, idx + nx, idx - 1, idx - nx], axis=1)
    neighbor = np.where(ftype == 1, neighbor, idx[:, None])
    face_row = np.stack([r, r + 1, r, r], axis=1)
    face_col = np.stack([c + 1, c, c, c], axis=1)
    flat_active = active.reshape(-1)
    if footprint:  # the excluded side of a footprint export face owns nothing: only the active donor sees the face
        ftype = np.where(flat_active[:, None], ftype, 0)
        neighbor = np.where(ftype == 1, neighbor, idx[:, None])
    if np.any((ftype != 0) & ~flat_active[:, None]):
        raise TransportError("internal error: an open face belongs to an inactive cell")
    digest = hashlib.sha256(_SCHEMA)
    for part in (active, fx, fy):
        digest.update(f"{part.dtype}{part.shape}".encode())
        digest.update(np.ascontiguousarray(part).tobytes())
    digest.update(repr(dx).encode())
    if footprint:  # opt-in only: the historical digest is unchanged
        digest.update(b"footprint_outlets.v1")

    def runtime(a, dtype):
        return freeze(to_device(np.ascontiguousarray(np.asarray(a, dtype=dtype)), namespace))

    return FaceNetwork(
        shape=(ny, nx), dx_m=dx, n_cells=n, n_active=int(flat_active.sum()),
        active_flat=runtime(flat_active, np.bool_), open_dir=runtime(ftype != 0, np.bool_),
        outlet_dir=runtime(ftype == 2, np.bool_), neighbor=runtime(neighbor, np.int64),
        face_row=runtime(face_row, np.int64), face_col=runtime(face_col, np.int64),
        fx_type=runtime(fx, np.int8), fy_type=runtime(fy, np.int8),
        fx_sign=runtime(sign_x, np.float64), fy_sign=runtime(sign_y, np.float64),
        outlet_cell_flat=runtime((ftype == 2).any(axis=1), np.bool_),
        active_host=freeze(active.copy()), fx_type_host=freeze(fx.copy()), fy_type_host=freeze(fy.copy()),
        n_outlet_faces=int(np.count_nonzero(fx == 2) + np.count_nonzero(fy == 2)),
        input_sha256=digest.hexdigest(), xp=namespace)


def face_network(active: np.ndarray, dx_m: float, outlet_x: np.ndarray | None = None,
                 outlet_y: np.ndarray | None = None, *, periodic: bool = False, external_inflow: bool = False,
                 xp: ModuleType | None = None) -> FaceNetwork:
    """Network from the host `active (ny, nx)` mask and explicit exterior open-face booleans `outlet_x
    (ny, nx + 1)`, `outlet_y (ny + 1, nx)` (None = none). Interior faces between two active cells are open in
    both directions. A True entry anywhere but on the exterior ring of faces, or next to an inactive cell, is
    refused. No outlet at all is a legitimate closed domain."""
    _scope(periodic, external_inflow)
    if type(active) is not np.ndarray or active.ndim != 2 or active.dtype != np.bool_ or min(active.shape) < 1:
        raise TransportError("active must be a host bool (ny, nx) numpy array with ny, nx >= 1")
    ny, nx = active.shape
    ox = np.zeros((ny, nx + 1), dtype=bool) if outlet_x is None else _host(outlet_x, "outlet_x", np.bool_, (ny, nx + 1))
    oy = np.zeros((ny + 1, nx), dtype=bool) if outlet_y is None else _host(outlet_y, "outlet_y", np.bool_, (ny + 1, nx))
    fx = np.zeros((ny, nx + 1), dtype=np.int8)
    fx[:, 1:-1] = (active[:, :-1] & active[:, 1:])
    fy = np.zeros((ny + 1, nx), dtype=np.int8)
    fy[1:-1, :] = (active[:-1, :] & active[1:, :])
    fx[ox], fy[oy] = 2, 2
    return _build(active, fx, fy, dx_m, None, None, xp)


def face_network_from_geometry(active: np.ndarray, fx_type: np.ndarray, fy_type: np.ndarray, dx_m: float, *,
                               fx_sign: np.ndarray | None = None, fy_sign: np.ndarray | None = None,
                               periodic: bool = False, external_inflow: bool = False,
                               xp: ModuleType | None = None, footprint_outlets: bool = False) -> FaceNetwork:
    """Network from typed face arrays (`LocalInertialGeometry` codes: 0 closed, 1 interior active-active,
    2 exterior outlet). Optional `fx_sign`/`fy_sign` are cross-checked against the outward direction.
    `footprint_outlets=True` (explicit opt-in, default False = unchanged) also admits a type-2 face between an active
    donor and an inactive interior cell (see `_build`)."""
    _scope(periodic, external_inflow)
    return _build(active, fx_type, fy_type, dx_m, fx_sign, fy_sign, xp, footprint_outlets)


def face_network_from_pond_topology(topology: Any, *, xp: ModuleType | None = None) -> FaceNetwork:
    """Thin adapter for a `PondTopology`-like object (`.active`, `.dx_m`, `.geometry` with `fx_type`, `fy_type`,
    `fx_sign`, `fy_sign`). The geometry's open faces are the explicit outlets; its interior faces the static
    bidirectional topology. Nothing else of the topology (escape levels, elevations) is read or retained."""
    try:
        geometry = topology.geometry
        active, dx = topology.active, topology.dx_m
        parts = (geometry.fx_type, geometry.fy_type, geometry.fx_sign, geometry.fy_sign)
    except AttributeError as exc:
        raise TransportError(f"topology lacks the attributes the adapter reads: {exc}") from None
    if not np.array_equal(np.asarray(geometry.active), np.asarray(active)):
        raise TransportError("topology.active differs from topology.geometry.active")
    # the footprint rules apply ONLY when the topology carries the explicit exterior face elevations (the opt-in)
    footprint = getattr(topology, "exterior_face_elevation_m", None) is not None
    return _build(np.array(active, copy=True), np.array(parts[0], copy=True), np.array(parts[1], copy=True), dx,
                  np.array(parts[2], copy=True), np.array(parts[3], copy=True), xp, footprint)


# --- water volumes -> outflow weights ----------------------------------------------------------------
def _volume_checks(network: FaceNetwork, vx: Any, vy: Any, checks: Any) -> None:
    from maple.core.backend import finite_flag, true_flag

    if not isinstance(network, FaceNetwork):
        raise TransportError("network must be a FaceNetwork")
    xp = network.xp
    ny, nx = network.shape
    _require({"water_volume_x_m3": vx}, (ny, nx + 1), xp, np.float64)
    _require({"water_volume_y_m3": vy}, (ny + 1, nx), xp, np.float64)
    checks.require(finite_flag(vx), "water_volume_x_m3 must be finite everywhere")
    checks.require(finite_flag(vy), "water_volume_y_m3 must be finite everywhere")
    checks.forbid(true_flag((network.fx_type == 0) & (vx != 0.0)), "water_volume_x_m3 must be 0 on closed faces")
    checks.forbid(true_flag((network.fy_type == 0) & (vy != 0.0)), "water_volume_y_m3 must be 0 on closed faces")
    # Only actual outlet faces (sign +-1) are multiplied: a non-finite volume elsewhere is reported by the
    # finite check above and must not raise an inf * 0 warning here.
    checks.forbid(true_flag((network.fx_type == 2) & (xp.where(network.fx_sign != 0.0, vx, 0.0) * network.fx_sign < 0.0)),
                  "water flows INTO the domain through an x outlet face")
    checks.forbid(true_flag((network.fy_type == 2) & (xp.where(network.fy_sign != 0.0, vy, 0.0) * network.fy_sign < 0.0)),
                  "water flows INTO the domain through a y outlet face")


def _weights(network: FaceNetwork, vx: Any, vy: Any) -> tuple[Any, Any]:
    """`(weights (n, 4), has_outflow (n,))`: positive outward volumes normalised to sum 1 per cell (scaled by the
    largest first, so no overflow); cells without a positive outward volume have all weights 0."""
    xp = network.xp
    outward = xp.stack([(vx if _DIR_IS_X[d] else vy)[network.face_row[:, d], network.face_col[:, d]] * _DIR_SIGN[d]
                        for d in range(4)], axis=1)
    outward = xp.where(outward > 0.0, outward, 0.0)
    peak = outward.max(axis=1)
    has = peak > 0.0
    scaled = outward / xp.where(has, peak, 1.0)[:, None]
    total = scaled.sum(axis=1)
    return scaled / xp.where(has, total, 1.0)[:, None], has


def outflow_weights(network: FaceNetwork, water_volume_x_m3: Any, water_volume_y_m3: Any) -> Any:
    """Validated outflow weights `(ny, nx, 4)` (direction order `DIRECTIONS`), each active cell with outflow
    summing to 1, others 0. Raises `TransportError` for non-finite, closed-face or outlet-inflow volumes."""
    from maple.core.backend import DeferredChecks

    checks = DeferredChecks()
    _volume_checks(network, water_volume_x_m3, water_volume_y_m3, checks)
    try:
        checks.resolve()
    except ValueError as exc:
        raise TransportError(str(exc)) from None
    weight, _ = _weights(network, water_volume_x_m3, water_volume_y_m3)
    ny, nx = network.shape
    return weight.reshape(ny, nx, 4)


def operation_count(n_substeps: int, n_bins: int) -> int:
    """Roundings per cell/class element feeding the mass identities. Per substep and slot: the product, decay
    (`expm1`/`exp` and product), assignment and sums into the cell total (about 12, as in the single-receiver
    operator) plus, for each of the four directions, the weight product, the receiver decay, the arrival products
    and the scatters into the receiver totals (about 12 each) -> 60 per slot (`B + 1` slots), plus the endpoint
    combinations. A declared count for `summation_error_bound_kg`, not a physical floor."""
    return int(n_substeps) * 60 * (int(n_bins) + 1) + 8


def validate_phase(network: FaceNetwork, mobile_kg: Any, phase: PhaseState) -> None:
    """Raise `TransportError` unless `mobile_kg` is a valid `(ny, nx, nc)` FP64 mobile field (finite, >= 0, 0 on
    inactive cells) and `phase` a valid partition of it (one batched flag read)."""
    from maple.core.backend import DeferredChecks, finite_flag, is_array, negative_flag, true_flag

    if not isinstance(network, FaceNetwork):
        raise TransportError("network must be a FaceNetwork")
    ny, nx = network.shape
    if not is_array(mobile_kg) or len(mobile_kg.shape) != 3 or mobile_kg.shape[-1] < 1:
        raise TransportError("mobile_kg must be a (ny, nx, nc) array")
    _require({"mobile_kg": mobile_kg}, (ny, nx, int(mobile_kg.shape[-1])), network.xp, np.float64)
    checks = DeferredChecks()
    checks.require(finite_flag(mobile_kg), "mobile_kg must be finite everywhere")
    checks.forbid(negative_flag(mobile_kg), "mobile_kg must be >= 0 everywhere")
    inactive = (~network.active_flat).reshape(ny, nx)[..., None]
    checks.forbid(true_flag(inactive & (mobile_kg != 0.0)), "mobile_kg must be 0 on inactive cells")
    _phase_checks(phase, mobile_kg, network, checks)
    try:
        checks.resolve()
    except ValueError as exc:
        raise TransportError(str(exc)) from None


# --- result -------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class PondTransportStep:
    """`transport` is the unchanged `TransportStep` contract (`mobile_before_by_class_kg` is `sum (M + P)`).
    `phase_after` partitions `mobile_remaining_kg = T - Dep - E`. `mobile_before_kg = M + P`;
    `arrival_deposition_kg` is the part of the deposition booked in a cell by mass that entered it this step;
    `crossing_kg = Out + E` per source cell; `face_crossing_by_direction_kg` `(ny, nx, nc, 4)` is what each cell
    sent through each face (direction order `DIRECTIONS`, outlets included); `outflow_weight` `(ny, nx, 4)`;
    `blocked_cell` `(ny, nx)` bool: active cells without outflow this step (no advection progress)."""

    transport: TransportStep
    phase_after: PhaseState
    mobile_before_kg: Any
    mobile_remaining_kg: Any
    arrival_deposition_kg: Any
    crossing_kg: Any
    face_crossing_by_direction_kg: Any
    outflow_weight: Any
    blocked_cell: Any
    n_bins: int
    implementation: str


# --- representable subnormal partitions -------------------------------------------------------
# A positive FP64 subnormal is an integer number of 2**-1074 kg quanta, and its unsigned bit pattern is
# exactly that integer. Independent products can otherwise create or lose quanta (e.g. both halves of
# 1 quantum round to zero). Close ONLY a defective subnormal partition, before any part is consumed.
# The initial owner-cell M+P must also be below the normal format range (zero included). For arrival decay
# the owner is the RECEIVER. A normal owner's unchanged relative bound covers its tail-product roundings.
# This is floating-point-format classification, not a physical cutoff; no mass or tolerance is changed.
_FIRST_NORMAL_BITS = np.uint64(1 << 52)
_MAGNITUDE_BITS = np.uint64((1 << 63) - 1)
_PARTITION_TILE = 1024
_PARTITION_OPTIONS = ("--fmad=false", "--prec-div=true", "--prec-sqrt=true", "--ftz=false")
_PARTITION_MODULES: dict[int, Any] = {}
_PARTITION_SOURCE = r'''
typedef unsigned long long U;
__device__ U bits(double x) { return (U)__double_as_longlong(x); }
__device__ U magnitude(double x) { return bits(x) & ((1ULL << 63) - 1ULL); }
__device__ double value(U x) { return __longlong_as_double((long long)x); }
__device__ bool small(U x) { return x > 0ULL && x < (1ULL << 52); }
__device__ U count(U mass, double prefix, double total) {
    // Divide FIRST: identical prefixes at zero weights stay identical, including trailing zeros.
    return __double2ull_rn((prefix / total) * (double)mass);
}
extern "C" __global__ void phase_parts(
    const double* total, const double* fraction, double* parts, const double* owner,
    long long rows, long long nc, long long nb,
    long long t0, long long t1, long long f0, long long f1, long long f2,
    long long p0, long long p1, long long p2, long long o0, long long o1) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    long long cell = i / nc, cls = i % nc;
    U mass = bits(total[cell*t0 + cls*t1]);
    if (!small(mass) || magnitude(owner[cell*o0 + cls*o1]) >= (1ULL << 52)) return;
    long long f = cell*f0 + cls*f1, p = cell*p0 + cls*p1;
    U legacy = 0ULL;
    double norm = 0.0;
    for (long long b=0; b<nb; ++b) {
        legacy += magnitude(parts[p+b*p2]);
        norm = norm + fraction[f+b*f2];
    }
    if (legacy == mass) return;
    double prefix = 0.0;
    U previous = 0ULL;
    for (long long b=0; b<nb; ++b) {
        prefix = prefix + fraction[f+b*f2];
        U current = count(mass, prefix, norm);
        parts[p+b*p2] = value(current-previous);
        previous = current;
    }
}
extern "C" __global__ void binary_parts(
    const double* total, double* left, double* right, const bool* settled,
    const double* owner, const long long* receiver,
    long long size, long long nc, long long nb, int has_settled, int has_receiver,
    long long t0, long long t1, long long t2,
    long long l0, long long l1, long long l2,
    long long r0, long long r1, long long r2, long long s0, long long s1,
    long long o0, long long o1, long long q0) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    long long cell = i / (nc*nb), cls = (i/nb) % nc, b = i % nb;
    if (has_settled && settled[cell*s0 + cls*s1]) return;
    U mass = bits(total[cell*t0 + cls*t1 + b*t2]);
    if (!small(mass)) return;
    long long owner_cell = has_receiver ? receiver[cell*q0] : cell;
    if (magnitude(owner[owner_cell*o0 + cls*o1]) >= (1ULL << 52)) return;
    long long l = cell*l0 + cls*l1 + b*l2, r = cell*r0 + cls*r1 + b*r2;
    U a = magnitude(left[l]), z = magnitude(right[r]);
    // Do not repair invalid products; original output validation remains authoritative.
    if ((left[l] < 0.0) || (right[r] < 0.0)) return;
    if (a > mass || z > mass || a+z == mass) return;
    // Retain the better-resolved smaller part; ties retain the existing lost/deposited part.
    if (a <= z) right[r] = value(mass-a);
    else left[l] = value(mass-z);
}
extern "C" __global__ void direction_parts(
    const double* total, const double* wint, const double* wexit, double* inside, double* outside,
    const double* owner,
    long long size, long long nc, long long nb, int direction,
    long long t0, long long t1, long long t2,
    long long w0, long long w1, long long e0, long long e1,
    long long a0, long long a1, long long a2, long long z0, long long z1, long long z2,
    long long o0, long long o1) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    long long cell = i / (nc*nb), cls = (i/nb) % nc, b = i % nb;
    double mass_value = total[cell*t0 + cls*t1 + b*t2];
    U mass = bits(mass_value);
    if (!small(mass) || magnitude(owner[cell*o0 + cls*o1]) >= (1ULL << 52)) return;
    U legacy = 0ULL;
    double norm = 0.0, lower = 0.0, upper = 0.0;
    for (int d=0; d<4; ++d) {
        double wi = wint[cell*w0 + d*w1], we = wexit[cell*e0 + d*e1];
        legacy += magnitude(mass_value*wi) + magnitude(mass_value*we);
        if (d == direction) lower = norm;
        norm = norm + (wi+we);
        if (d == direction) upper = norm;
    }
    if (legacy == mass) return;
    U allocation = count(mass, upper, norm) - count(mass, lower, norm);
    bool interior = wint[cell*w0 + direction*w1] > 0.0;
    bool exterior = wexit[cell*e0 + direction*e1] > 0.0;
    inside[cell*a0 + cls*a1 + b*a2] = interior ? value(allocation) : 0.0;
    outside[cell*z0 + cls*z1 + b*z2] = exterior ? value(allocation) : 0.0;
}
'''


def _partition_kernel(xp: ModuleType, name: str, arrays: tuple[Any, ...]) -> Any:
    """Lazy, device-bound numerical kernels. No CPU fallback, upload, or additional device volume."""
    device = int(xp.cuda.runtime.getDevice())
    if any(int(array.device.id) != device for array in arrays):
        raise TransportError("subnormal partition arrays must belong to the current CUDA device")
    try:
        module = _PARTITION_MODULES.get(device)
        if module is None:
            module = xp.RawModule(code=_PARTITION_SOURCE, options=_PARTITION_OPTIONS)
            _PARTITION_MODULES[device] = module
        return module.get_function(name)
    except Exception as exc:
        raise TransportError(f"subnormal partition CUDA kernel is unavailable: {exc}") from exc


def _strides(array: Any) -> tuple[np.int64, ...]:
    return tuple(np.int64(stride // array.itemsize) for stride in array.strides)


def _repair_phase_parts(xp: ModuleType, total: Any, fraction: Any, parts: Any, owner: Any) -> None:
    """Close defective subnormal phase expansion in existing bin order, preserving every zero weight.

    Cumulative shares are normalized by their OWN final prefix, then rounded half-even to integer quanta.
    Equal prefixes stay equal. The endpoint is already exactly one: no arbitrary last bin absorbs mass.
    Legacy-correct partitions, zeros and normal totals are byte-identical. Inputs are never written.
    """
    n, nc, nb = parts.shape
    if xp is not np:
        kernel = _partition_kernel(xp, "phase_parts", (total, fraction, parts, owner))
        size = n * nc
        kernel(((size + 255) // 256,), (256,),
               (total, fraction, parts, owner, np.int64(size), np.int64(nc), np.int64(nb),
                *_strides(total), *_strides(fraction), *_strides(parts), *_strides(owner)))
        return
    for start in range(0, total.size, _PARTITION_TILE):
        mass = total.flat[start:start + _PARTITION_TILE].view(np.uint64)
        selected = (mass > 0) & (mass < _FIRST_NORMAL_BITS)
        selected &= (owner.flat[start:start + _PARTITION_TILE].view(np.uint64) & _MAGNITUDE_BITS) < _FIRST_NORMAL_BITS
        if not selected.any():
            continue
        index = start + np.flatnonzero(selected)
        cell, cls = index // nc, index % nc
        units = mass[selected]
        legacy = (parts[cell, cls, :].view(np.uint64) & _MAGNITUDE_BITS).sum(axis=-1, dtype=np.uint64)
        wrong = legacy != units
        if not wrong.any():
            continue
        cell, cls, units = cell[wrong], cls[wrong], units[wrong]
        prefix = np.cumsum(fraction[cell, cls, :], axis=-1, dtype=np.float64)
        prefix /= prefix[:, -1:]
        prefix *= units[:, None].astype(np.float64)
        np.rint(prefix, out=prefix)
        counts = prefix.astype(np.uint64)
        counts[:, 1:] -= counts[:, :-1]
        parts[cell, cls, :] = counts.view(np.float64)


def _repair_binary_parts(xp: ModuleType, total: Any, left: Any, right: Any, owner: Any,
                         settled: Any = None, receiver: Any = None) -> None:
    """Keep the smaller rounded part and assign its exact complement to the other; left wins ties.

    Both output buffers are fresh caller-owned temporaries. Explicit settling is excluded: its inventory
    goes to the separate settled ledger. Invalid products are left for the unchanged validation to refuse.
    """
    n, nc, nb = total.shape
    if xp is not np:
        arrays = ((total, left, right, owner) + (() if settled is None else (settled,))
                  + (() if receiver is None else (receiver,)))
        kernel = _partition_kernel(xp, "binary_parts", arrays)
        size = total.size
        kernel(((size + 255) // 256,), (256,),
               (total, left, right, total if settled is None else settled,
                owner, total if receiver is None else receiver,
                np.int64(size), np.int64(nc), np.int64(nb), np.int32(settled is not None),
                np.int32(receiver is not None),
                *_strides(total), *_strides(left), *_strides(right),
                *((np.int64(0), np.int64(0)) if settled is None else _strides(settled)),
                *_strides(owner), np.int64(0) if receiver is None else _strides(receiver)[0]))
        return
    for start in range(0, total.size, _PARTITION_TILE):
        end = min(total.size, start + _PARTITION_TILE)
        mass = total.flat[start:end].view(np.uint64)
        selected = (mass > 0) & (mass < _FIRST_NORMAL_BITS)
        owner_index = np.arange(start, end) // nb
        if receiver is not None:
            owner_index = receiver.flat[owner_index // nc] * nc + owner_index % nc
        selected &= (owner.flat[owner_index].view(np.uint64) & _MAGNITUDE_BITS) < _FIRST_NORMAL_BITS
        if settled is not None:
            selected &= ~settled.flat[np.arange(start, end) // nb]
        if not selected.any():
            continue
        left_values, right_values = left.flat[start:end], right.flat[start:end]
        a = left_values.view(np.uint64) & _MAGNITUDE_BITS
        z = right_values.view(np.uint64) & _MAGNITUDE_BITS
        selected &= (a <= mass) & (z <= mass) & (a + z != mass)
        selected &= (left_values >= 0.0) & (right_values >= 0.0)
        index = start + np.flatnonzero(selected)
        units, a, z = mass[selected], a[selected], z[selected]
        keep_left = a <= z
        right.flat[index[keep_left]] = (units[keep_left] - a[keep_left]).view(np.float64)
        left.flat[index[~keep_left]] = (units[~keep_left] - z[~keep_left]).view(np.float64)


def _repair_direction_parts(xp: ModuleType, total: Any, wint: Any, wexit: Any, direction: int,
                            inside: Any, outside: Any, owner: Any) -> None:
    """One slice of a JOINT four-direction partition, before that direction is consumed.

    The full legacy split is tested on every call; a closed direction's equal CDF endpoints allocate zero.
    Interior and exterior supports are disjoint by construction of `wint`/`wexit` from the native network.
    """
    n, nc, nb = total.shape
    if xp is not np:
        kernel = _partition_kernel(xp, "direction_parts", (total, wint, wexit, inside, outside, owner))
        size = total.size
        kernel(((size + 255) // 256,), (256,),
               (total, wint, wexit, inside, outside, owner, np.int64(size), np.int64(nc), np.int64(nb),
                np.int32(direction), *_strides(total), *_strides(wint), *_strides(wexit),
                *_strides(inside), *_strides(outside), *_strides(owner)))
        return
    for start in range(0, total.size, _PARTITION_TILE):
        values = total.flat[start:start + _PARTITION_TILE]
        mass = values.view(np.uint64)
        selected = (mass > 0) & (mass < _FIRST_NORMAL_BITS)
        owner_bits = owner.flat[np.arange(start, start + len(values)) // nb].view(np.uint64) & _MAGNITUDE_BITS
        selected &= owner_bits < _FIRST_NORMAL_BITS
        if not selected.any():
            continue
        index = start + np.flatnonzero(selected)
        cell = index // (nc * nb)
        values, units = values[selected], mass[selected]
        wi, we = wint[cell, :], wexit[cell, :]
        legacy = (((values[:, None] * wi).view(np.uint64) & _MAGNITUDE_BITS).sum(axis=-1, dtype=np.uint64)
                  + ((values[:, None] * we).view(np.uint64) & _MAGNITUDE_BITS).sum(axis=-1, dtype=np.uint64))
        wrong = legacy != units
        if not wrong.any():
            continue
        index, cell, units = index[wrong], cell[wrong], units[wrong]
        prefix = np.cumsum(wi[wrong] + we[wrong], axis=-1, dtype=np.float64)
        lower = 0.0 if direction == 0 else prefix[:, direction - 1] / prefix[:, -1]
        upper = prefix[:, direction] / prefix[:, -1]
        counts = np.rint(upper * units).astype(np.uint64) - np.rint(lower * units).astype(np.uint64)
        allocation = counts.view(np.float64)
        inside.flat[index] = np.where(wint[cell, direction] > 0.0, allocation, 0.0)
        outside.flat[index] = np.where(wexit[cell, direction] > 0.0, allocation, 0.0)


# --- array substep ---------------------------------------------------------------------------
def _substep_array(xp: ModuleType, net: FaceNetwork, W: Any, X: Any, P: Any, V: Any, R: Any, S: Any, owner: Any, wint: Any,
                   wexit: Any, dx: float, dt: float, nb: int) -> tuple:
    """One substep on masses `W (n, nc, B)`, positions `X`, pickup packet `P (n, nc)` at `x = 0`. `V` is the
    EFFECTIVE velocity (0 without outflow). `wint`/`wexit` `(n, 4)` split weights to interior/outlet faces.
    Generalises `characteristic_transport._substep_array` to four receivers."""
    from maple.core.backend import scatter_add, scatter_max, scatter_min

    n, nc = V.shape
    k0 = nb + 1
    Wc = xp.concatenate([W, P[..., None]], axis=-1)
    Xc = xp.concatenate([X, xp.zeros((n, nc, 1), dtype=np.float64)], axis=-1)
    S3, V3, R3 = S[..., None], V[..., None], R[..., None]
    travel = V3 * dt
    cross = (Xc + travel >= dx) & ~S3  # same expression as the non-crossing position below
    travel_src = xp.where(cross, dx - Xc, travel)
    lost = xp.where(S3, 0.0, Wc * (-xp.expm1(-R3 * travel_src)))
    survivor = xp.where(S3, 0.0, Wc * xp.exp(-R3 * travel_src))
    _repair_binary_parts(xp, Wc, lost, survivor, owner, S)
    dep_decay = lost.sum(axis=-1)
    settled = xp.where(S3, Wc, 0.0).sum(axis=-1)
    crossing = xp.where(cross, survivor, 0.0)
    positive_v = V3 > 0.0
    # tau = (dx - x) / v <= dt mathematically; FP may exceed dt by round-off, so the remainder is floored at 0.
    remaining = xp.where(cross & positive_v, dt - travel_src / xp.where(positive_v, V3, 1.0), 0.0)
    remaining = xp.maximum(remaining, 0.0)

    self_cell = xp.broadcast_to(xp.arange(n, dtype=np.int64)[:, None, None], (n, nc, k0))
    masses = [xp.where(cross, 0.0, survivor)]
    positions = [Xc + travel]
    cells = [self_cell]
    export = xp.zeros((n, nc), dtype=np.float64)
    out_internal = xp.zeros((n, nc), dtype=np.float64)
    in_internal = xp.zeros((n, nc), dtype=np.float64)
    arrival_decay = xp.zeros((n, nc), dtype=np.float64)
    arrival_settled = xp.zeros((n, nc), dtype=np.float64)
    sent = []
    for d in range(4):
        receiver = net.neighbor[:, d]
        amount = crossing * wint[:, d][:, None, None]
        amount_exit = crossing * wexit[:, d][:, None, None]
        _repair_direction_parts(xp, crossing, wint, wexit, d, amount, amount_exit, owner)
        to_cell, to_exit = amount.sum(axis=-1), amount_exit.sum(axis=-1)
        export = export + to_exit
        out_internal = out_internal + to_cell
        S_r3 = S[receiver][..., None]
        R_r3 = R[receiver][..., None]
        distance = V[receiver][..., None] * remaining  # <= v_r dt <= courant_max dx < dx
        moving = xp.where(S_r3, 0.0, amount)
        lost_arrival = moving * (-xp.expm1(-R_r3 * distance))
        survivor_arrival = moving * xp.exp(-R_r3 * distance)
        _repair_binary_parts(xp, moving, lost_arrival, survivor_arrival, owner, receiver=receiver)
        settled_arrival = xp.where(S_r3, amount, 0.0)
        scatter_add(in_internal, receiver, to_cell)
        scatter_add(arrival_decay, receiver, lost_arrival.sum(axis=-1))
        scatter_add(arrival_settled, receiver, settled_arrival.sum(axis=-1))
        sent.append(to_cell + to_exit)
        masses.append(survivor_arrival)
        positions.append(distance)
        cells.append(xp.broadcast_to(receiver[:, None, None], (n, nc, k0)))

    dest_mass = xp.concatenate(masses, axis=-1)
    dest_x = xp.concatenate(positions, axis=-1)
    dest_cell = xp.concatenate(cells, axis=-1)
    has = dest_mass > 0.0
    dest_bin = bin_index(dest_x, dx, nb, xp)
    cls = xp.arange(nc, dtype=np.int64)[None, :, None]
    key = (dest_cell * nc + cls) * nb + dest_bin

    size = n * nc * nb
    mass_new = xp.zeros(size, dtype=np.float64)
    scatter_add(mass_new, key, dest_mass)
    xmax = xp.full(size, _BELOW_ANY_POSITION, dtype=np.float64)
    scatter_max(xmax, key, xp.where(has, dest_x, _BELOW_ANY_POSITION))
    above = 2.0 * dx
    xmin = xp.full(size, above, dtype=np.float64)
    scatter_min(xmin, key, xp.where(has, dest_x, above))
    R_bin = xp.broadcast_to(R[:, :, None], (n, nc, nb)).reshape(-1)
    r_cand = R_bin[key]  # the DESTINATION cell's r
    safe_cand = xp.where(has, dest_mass, 1.0)
    # NARROW form (shift by the largest position, expm1/log1p, accurate as r -> 0) and WIDE form (shift by the
    # largest log-weight, positive sum) selected per bin, as in characteristic_transport.
    weight = xp.where(has, xp.expm1(r_cand * (dest_x - xmax[key])), 0.0)
    dsum = xp.zeros(size, dtype=np.float64)
    scatter_add(dsum, key, dest_mass * weight)
    log_weight = xp.where(has, xp.log(safe_cand) + r_cand * dest_x, _BELOW_ANY_LOG_WEIGHT)
    smax = xp.full(size, _BELOW_ANY_LOG_WEIGHT, dtype=np.float64)
    scatter_max(smax, key, log_weight)
    esum = xp.zeros(size, dtype=np.float64)
    scatter_add(esum, key, xp.where(has, xp.exp(log_weight - smax[key]), 0.0))
    msum = xp.zeros(size, dtype=np.float64)
    scatter_add(msum, key, dest_mass * dest_x)
    occupied = mass_new > 0.0
    safe_mass = xp.where(occupied, mass_new, 1.0)
    safe_r = xp.where(R_bin > 0.0, R_bin, 1.0)
    narrow = xmax + xp.log1p(dsum / safe_mass) / safe_r
    wide = (smax + xp.log(xp.where(occupied, esum, 1.0)) - xp.log(safe_mass)) / safe_r
    x_log = xp.where(R_bin * (xmax - xmin) <= NARROW_SPREAD, narrow, wide)
    x_rep = xp.where(R_bin > 0.0, x_log, msum / safe_mass)
    x_rep = xp.minimum(xp.maximum(x_rep, xmin), xmax)  # round-off containment only
    x_rep = xp.where(occupied, x_rep, 0.0)
    return (mass_new.reshape(n, nc, nb), x_rep.reshape(n, nc, nb), dep_decay, settled, export, out_internal,
            in_internal, arrival_decay, arrival_settled, xp.stack(sent, axis=-1))


# --- step -----------------------------------------------------------------------------------
def pond_transport_step(
    network: FaceNetwork,
    mobile_before_kg: Any,
    phase: PhaseState,
    pickup_kg: Any,
    sediment_velocity_m_s: Any,
    deposition_rate_per_m: Any,
    settle_mask: Any,
    water_volume_x_m3: Any,
    water_volume_y_m3: Any,
    dt_s: float,
    *,
    n_substeps: int = 1,
    courant_max: float = DEFAULT_COURANT_MAX,
    implementation: str = "array",
    external_inflow_kg: Any = None,
) -> PondTransportStep:
    """Apply the multi-face characteristic operator for `dt_s` (module docstring).

    `mobile_before_kg` `(ny, nx, nc)` is the PRE-pickup MAPLE mobile mass that `phase` partitions; `pickup_kg`
    the ACTUAL class pickup of this step (never a demand), injected once at `x = 0` in the first substep.
    `sediment_velocity_m_s` (>= 0, m/s), `deposition_rate_per_m` (>= 0, 1/m, 0 = no deposition), FP64 and
    `settle_mask` bool, all `(ny, nx, nc)`. `water_volume_*_m3` are the signed actual face volumes of the
    accepted physical step. Pure: raises `TransportError` (or the recoverable `TransportStepRejected` for the
    Courant limit) before anything is returned; no input is modified."""
    from maple.core.backend import (
        DeferredChecks,
        errstate,
        finite_flag,
        freeze,
        negative_flag,
        pairwise_bound_scale_factor,
        pairwise_sum_over_leading_axes,
        scatter_add,
        true_flag,
    )

    if not isinstance(network, FaceNetwork):
        raise TransportError("network must be a FaceNetwork (use face_network*)")
    if external_inflow_kg is not None:
        raise TransportError("external sediment inflow is not supported in the initial pond transport scope")
    if implementation not in IMPLEMENTATIONS:
        raise TransportError(f"implementation must be one of {IMPLEMENTATIONS}, got {implementation!r}; the "
                             "compiled Numba/CUDA kernels are not provided for the multi-face operator")
    xp = network.xp
    ny, nx = network.shape
    n = network.n_cells
    dt = _real(dt_s, "dt_s")
    if not (math.isfinite(dt) and dt > 0.0):
        raise TransportError(f"dt_s must be finite and > 0, got {dt_s!r}")
    cr_max = _real(courant_max, "courant_max")
    if not (0.0 < cr_max <= DEFAULT_COURANT_MAX):
        raise TransportError(f"courant_max must lie in (0, {DEFAULT_COURANT_MAX}] (one face crossing per packet "
                             f"per substep), got {courant_max!r}")
    n_sub = _strict_int(n_substeps, "n_substeps", 1, MAX_SUBSTEPS)
    shape = getattr(mobile_before_kg, "shape", None)
    nc = int(shape[-1]) if shape is not None and len(shape) == 3 else 0
    if nc < 1:
        raise TransportError(f"mobile_before_kg must be (ny, nx, nc) with nc >= 1, got shape {shape}")
    shape3 = (ny, nx, nc)
    floats = {"mobile_before_kg": mobile_before_kg, "pickup_kg": pickup_kg,
              "sediment_velocity_m_s": sediment_velocity_m_s, "deposition_rate_per_m": deposition_rate_per_m}
    _require(floats, shape3, xp, np.float64)
    _require({"settle_mask": settle_mask}, shape3, xp, np.bool_)

    checks = DeferredChecks()
    for name, array in floats.items():
        checks.require(finite_flag(array), f"{name} must be finite everywhere")
        checks.forbid(negative_flag(array), f"{name} must be >= 0 everywhere")
    _volume_checks(network, water_volume_x_m3, water_volume_y_m3, checks)
    _phase_checks(phase, mobile_before_kg, network, checks)
    nb = phase.n_bins
    active = network.active_flat
    inactive2 = (~active)[:, None]
    M = mobile_before_kg.reshape(n, nc)
    P = pickup_kg.reshape(n, nc)
    V_in = sediment_velocity_m_s.reshape(n, nc)
    R = deposition_rate_per_m.reshape(n, nc)
    S = settle_mask.reshape(n, nc)
    F = phase.fraction.reshape(n, nc, nb)
    X = phase.position_m.reshape(n, nc, nb)
    checks.forbid(true_flag(inactive2 & (M != 0.0)), "mobile_before_kg must be 0 on inactive cells")
    checks.forbid(true_flag(inactive2 & (P != 0.0)), "pickup_kg must be 0 on inactive cells")
    checks.forbid(true_flag(inactive2 & (V_in != 0.0)), "sediment_velocity_m_s must be 0 on inactive cells")

    dx = network.dx_m
    dt_sub = dt / n_sub
    with errstate(xp=xp, all="ignore"):
        weight, has_out = _weights(network, water_volume_x_m3, water_volume_y_m3)
        # Flow-blocking: no outflow face -> no advection progress (effective velocity 0); see module docstring.
        V = xp.where(has_out[:, None], V_in, 0.0)
        a = V * (dt_sub / dx)
        max_courant = xp.max(xp.where(active[:, None], a, 0.0))
        checks.require(finite_flag(a), "pond sediment Courant number overflowed FP64")
        checks.forbid(true_flag(active[:, None] & (a > cr_max)),
                      f"{_COURANT_REJECTION} courant_max = {cr_max}; step rejected (retry with a smaller dt or "
                      "more substeps)")
        exponent = (V * dt_sub) * R  # v dt <= courant_max dx is bounded, so only an extreme r can overflow
        max_exponent = xp.max(xp.where(active[:, None], exponent, 0.0))
        checks.require(finite_flag(exponent), "deposition hazard v r dt overflowed FP64")
    try:
        checks.resolve()
    except ValueError as exc:
        message = str(exc)
        raise (TransportStepRejected if message.startswith(_COURANT_REJECTION) else TransportError)(message) from None

    with errstate(xp=xp, all="ignore"):
        wint = xp.where(network.outlet_dir, 0.0, weight)
        wexit = xp.where(network.outlet_dir, weight, 0.0)
        before = M + P
        W = M[..., None] * F
        _repair_phase_parts(xp, M, F, W, before)
        Xw = X
        dep_decay = xp.zeros((n, nc), dtype=np.float64)
        settled = xp.zeros((n, nc), dtype=np.float64)
        export = xp.zeros((n, nc), dtype=np.float64)
        out_internal = xp.zeros((n, nc), dtype=np.float64)
        in_internal = xp.zeros((n, nc), dtype=np.float64)
        arrival = xp.zeros((n, nc), dtype=np.float64)
        sent = xp.zeros((n, nc, 4), dtype=np.float64)
        no_pickup = xp.zeros((n, nc), dtype=np.float64)
        for k in range(n_sub):
            packet = P if k == 0 else no_pickup  # pickup injected ONCE
            (W, Xw, d_decay, d_settled, d_export, d_out, d_in, d_arr_decay, d_arr_settled,
             d_sent) = _substep_array(xp, network, W, Xw, packet, V, R, S, before, wint, wexit, dx, dt_sub, nb)
            dep_decay += d_decay + d_arr_decay
            settled += d_settled + d_arr_settled
            export += d_export
            out_internal += d_out
            in_internal += d_in
            arrival += d_arr_decay + d_arr_settled
            sent += d_sent

        remaining = W.sum(axis=-1)
        deposition = dep_decay + settled
        T = (remaining + deposition) + export
        divergence = in_internal - out_internal
        cell_balance = (T - before) - divergence
        cell_scale = xp.maximum(xp.maximum(before, T), xp.maximum(in_internal, out_internal))
        n_ops = operation_count(n_sub, nb)
        cell_tol = summation_error_bound_kg(n_ops, cell_scale)

        before_total = pairwise_sum_over_leading_axes(before)
        after_total = pairwise_sum_over_leading_axes(T)
        dep_total = pairwise_sum_over_leading_axes(deposition)
        exp_total = pairwise_sum_over_leading_axes(export)
        in_total = pairwise_sum_over_leading_axes(in_internal)
        out_total = pairwise_sum_over_leading_axes(out_internal)
        residual = after_total - before_total
        pairwise = pairwise_bound_scale_factor(n)
        tolerance = summation_error_bound_kg(
            n_ops, xp.maximum(xp.maximum(before_total, after_total), xp.maximum(in_total, out_total))) \
            + 2.0 * pairwise * (before_total + after_total)

        occupied = remaining > 0.0
        canonical = xp.zeros((1, 1, nb), dtype=np.float64)
        canonical[..., 0] = 1.0
        fraction_new = xp.where(occupied[..., None], W / xp.where(occupied, remaining, 1.0)[..., None], canonical)
        position_new = xp.where(W > 0.0, Xw, 0.0)

        # Face crossings in MAPLE layout; each direction scatters onto its nominal face (closed faces get 0).
        crossing = out_internal + export
        x_gross = xp.zeros((ny, nx + 1, nc), dtype=np.float64)
        y_gross = xp.zeros((ny + 1, nx, nc), dtype=np.float64)
        x_net = xp.zeros((ny, nx + 1, nc), dtype=np.float64)
        y_net = xp.zeros((ny + 1, nx, nc), dtype=np.float64)
        for d in range(4):
            gross, net = (x_gross, x_net) if _DIR_IS_X[d] else (y_gross, y_net)
            index = (network.face_row[:, d], network.face_col[:, d])
            scatter_add(gross, index, sent[:, :, d])
            scatter_add(net, index, sent[:, :, d] * _DIR_SIGN[d])

    checks = DeferredChecks()
    produced = (("mobile_after_transfer", T), ("deposition_request", deposition), ("export_request", export),
                ("internal_transfer_in", in_internal), ("internal_transfer_out", out_internal),
                ("x_face_gross", x_gross), ("y_face_gross", y_gross), ("x_face_net", x_net),
                ("y_face_net", y_net), ("decay_deposition", dep_decay), ("settled", settled),
                ("phase fraction", fraction_new), ("phase position", position_new), ("remaining mass", W),
                ("direction crossing", sent))
    for name, array in produced:
        checks.require(finite_flag(array), f"pond transport produced non-finite {name}")
    for name, array in produced:
        if name not in ("x_face_net", "y_face_net"):
            checks.forbid(negative_flag(array), f"pond transport produced negative {name}")
    checks.forbid(true_flag(export > T), "export request exceeds the post-transfer pool")
    checks.forbid(true_flag(deposition > T), "deposition request exceeds the post-transfer pool")
    checks.forbid(true_flag((deposition + export) > T * (1.0 + 4.0 * _EPS)),
                  "deposition plus export requests exceed the post-transfer pool")
    checks.forbid(true_flag(xp.abs(cell_balance) > cell_tol),
                  "per-cell mobile balance T - (M + P) = in - out violated beyond FP64 tolerance")
    checks.require(finite_flag(residual), "per-class budget residual is non-finite")
    checks.forbid(true_flag(xp.abs(residual) > tolerance),
                  "per-class mobile mass not conserved by the transfer beyond the declared FP64 bound")
    checks.forbid(true_flag(xp.abs(fraction_new.sum(axis=-1) - 1.0) > fraction_sum_tolerance(nb)),
                  "phase fractions after the step do not sum to 1 within the declared bound")
    checks.forbid(true_flag(position_new >= dx), "phase position after the step reached dx")
    bins = xp.arange(nb, dtype=np.int64).reshape(1, 1, nb)
    checks.forbid(true_flag((W > 0.0) & (bin_index(position_new, dx, nb, xp) != bins)),
                  "phase position after the step left its bin")
    checks.forbid(true_flag(export[~network.outlet_cell_flat] != 0.0), "export requested at a cell without outlet")
    try:
        checks.resolve()
    except ValueError as exc:
        raise TransportError(str(exc)) from None

    def grid(array):
        return array.reshape(shape3)

    transport = TransportStep(
        dt_s=dt, n_substeps=n_sub,
        mobile_after_transfer_kg=grid(T), deposition_request_kg=grid(deposition), export_request_kg=grid(export),
        decay_deposition_kg=grid(dep_decay), settled_kg=grid(settled),
        internal_transfer_in_kg=grid(in_internal), internal_transfer_out_kg=grid(out_internal),
        divergence_kg=grid(divergence),
        x_face_gross_kg=x_gross, y_face_gross_kg=y_gross, x_face_net_kg=x_net, y_face_net_kg=y_net,
        mobile_before_by_class_kg=before_total, mobile_after_by_class_kg=after_total,
        deposition_request_by_class_kg=dep_total, export_request_by_class_kg=exp_total,
        budget_residual_by_class_kg=residual, budget_tolerance_by_class_kg=tolerance,
        max_courant=max_courant, max_decay_exponent=max_exponent,
        max_cell_balance_residual_kg=xp.max(xp.abs(cell_balance)),
    )
    phase_after = PhaseState(fraction=freeze(fraction_new.reshape(ny, nx, nc, nb)),
                             position_m=freeze(position_new.reshape(ny, nx, nc, nb)),
                             dx_m=dx, n_bins=nb, xp=xp)
    return PondTransportStep(
        transport=transport, phase_after=phase_after, mobile_before_kg=grid(before),
        mobile_remaining_kg=grid(remaining), arrival_deposition_kg=grid(arrival), crossing_kg=grid(crossing),
        face_crossing_by_direction_kg=sent.reshape(ny, nx, nc, 4), outflow_weight=weight.reshape(ny, nx, 4),
        blocked_cell=(active & ~has_out).reshape(ny, nx), n_bins=nb, implementation=implementation)
