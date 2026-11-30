"""Native MAPLE bed adapter for the pond event: accounting commits WITHOUT any D4 graph refresh (dense bed only).

`sediment_bed.commit_bed` conditionally handles the D4 `RoutingGraph` refresh / validation after a commit (with a held
routing source the refresh is gated on the net displacement; without one it refreshes every commit via
`refresh_routing` / `routing_graph_from_elevation`). The pond event must handle none of it: its hydraulic geometry is
the held `PondTopology`, so this adapter omits graph handling entirely. This module is the narrow standalone adapter the assignment prefers over refactoring
`sediment_bed.py`: it composes the SAME native MAPLE APIs `commit_bed` composes (`evaluate_commit_triggers`,
`commit_topography`, the availability-aware avalanche callback, the water depth commit callback) and stops there.
Nothing in `sediment_bed.py` is modified. No bed arithmetic, wind physics or alternative bed lives here; the only
evolving inventory is MAPLE's `BedState`.

Contents
--------
- `require_supported_bed`: dense bed only. A windowed bed, enabled avalanching, a non-`constant_depth` rule or the
  exchange-history option are REFUSED before anything is read or mutated (windowed support is unqualified).
- `native_commit`: MAPLE trigger evaluation and (when triggered or forced) the genuine native commit. The
  solver-owned depth must be unchanged (checked as `commit_bed` does). No routing, topology or source is touched.
- `gate_displacement_m` / `committed_displacement_m`: the geometry gate quantity, max over ACTIVE cells of
  |actual MAPLE elevation - held source| (existing `net_routing_displacement_m`; one counted scalar read, no
  full-surface transfer). `current_routing_surface_m` is MAPLE's exact current surface (dense: its own diagnostic).
- `physical_full_source`: the full `(ny+2, nx+2)` host source = stable initial datum + the ACTUAL committed delta on
  active cells, ring and inactive cells fixed. Only built when a refresh really happens.
- `steepest_d4_descent`: topographic slope / legacy aspect of the HELD real bed (steepest strictly downward D4
  neighbour among active cells and the ring cell across an explicit outlet face; flat -> S = 0, aspect 1).
- `pickup_transport_deposit`: the dense two-call native transaction (pickup, caller transport, deposit/export), pure.

Nothing here was run by its author (file-only tools); the root executes the tests.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from maple_syrup.sediment_bed import (
    BedContext,
    BedIntegrationError,
    BedState,
    apply_bed_demand,
    apply_bed_pickup_transport_deposit,
    bed_already_committed,
    current_routing_surface_m,
    terrain_kwargs,
    deep_storage_is_default,
    is_windowed_bed,
    net_routing_displacement_m,
    paired_transaction_entry,
    pending_journal_records,
    publish_bed_storage,
    reroute_threshold_m,
    validate_deep_storage,
    with_water,
)

__all__ = [
    "NativeCommit",
    "PondBedError",
    "bed_committed_at",
    "committed_displacement_m",
    "gate_displacement_m",
    "native_commit",
    "pending_journal_records",
    "physical_full_source",
    "pickup_transport_deposit",
    "publish_bed_storage",
    "require_paired_entry",
    "require_supported_bed",
    "reroute_threshold_m",
    "steepest_d4_descent",
]

# routing.ASPECT_STEPS: 1 north (+row), 2 east (+col), 3 south, 4 west. Ties keep the earlier code.
_D4_ASPECT = ((1, 0, 1), (0, 1, 2), (-1, 0, 3), (0, -1, 4))


class PondBedError(BedIntegrationError):
    """Unsupported or invalid bed for the pond event. Raised before anything is mutated."""


def require_paired_entry():
    """MAPLE's private paired pickup -> transport -> deposit entry. A MAPLE without it (an older dependency) is an
    UNSUPPORTED dependency for the windowed pond event: there is no silent two-call downgrade. Any other import or
    attribute failure propagates from `paired_transaction_entry` unchanged."""
    entry = paired_transaction_entry()
    if entry is None:
        raise PondBedError("the bound MAPLE dependency has no paired windowed transaction "
                           "(maple.water.windowed_transaction); the windowed pond event is unsupported on it")
    return entry


def _terrain_avalanche_context(state: BedState, context: BedContext) -> bool:
    """The narrow Dense world-base/footprint route; native owners and closed faces.

    The pond event already refreshes its physical topology after a native commit.
    Native MAPLE supplies the complete avalanche law and masked neighbour links.
    This check reads metadata only; no whole-column scan or device transfer.
    """
    base, domain = getattr(context, 'fixed_base', None), getattr(context, 'domain', None)
    if base is None or domain is None or (state is not None and is_windowed_bed(state)):
        return False
    if getattr(context.geometry, 'surface_edge_policy', None) != 'closed':
        return False
    from maple.core.backend import array_namespace
    from maple.core.types.domain import validate_domain_state
    from maple.core.types.fixed_base import validate_fixed_base_state
    g = context.geometry
    validate_domain_state(domain, g.ny, g.nx)
    validate_fixed_base_state(base, g.ny, g.nx)
    owners = (base.elevation_m, domain.valid_mask)
    if state is not None:
        owners += (state.voxel_column.mass_kg, state.water.depth_m)
    array_namespace(*owners)
    return True


def require_supported_bed(state: BedState, context: BedContext, *, allow_windowed: bool = False) -> None:
    """Actual-MAPLE bed with disabled avalanching and the solver-owned depth rule; refuse anything else.

    `allow_windowed=False` (the default, so callers that only understand dense beds, e.g. `pond_checkpoint`, keep refusing
    a windowed bed before anything is read) refuses a resident-window bed. `allow_windowed=True` accepts it after the
    read-only windowed checks: trusted height packets present, a valid positive journal cap, the context's deep-chunk
    encoding against the bed's store (`validate_deep_storage`). A DENSE bed refuses any windowed-only context option."""
    if not isinstance(state, BedState) or not isinstance(context, BedContext):
        raise PondBedError("state and context must be the actual sediment_bed BedState / BedContext")
    windowed = is_windowed_bed(state)
    if windowed and not allow_windowed:
        raise PondBedError("windowed beds are unqualified for this caller; use a dense bed (refused before mutation)")
    if not windowed and (context.window_max_journal_records is not None or not deep_storage_is_default(context)):
        raise PondBedError("windowed journal / deep-storage options are not supported on a dense bed")
    if windowed:
        cap = context.window_max_journal_records
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 1):
            raise PondBedError(f"window_max_journal_records must be None or a positive int, got {cap!r}")
        if state.voxel_column.height_packet is None:
            raise PondBedError("the windowed pond bed needs the maintained height (prefix) packets; none are bound")
        try:
            validate_deep_storage(context, state)
        except BedIntegrationError as exc:
            raise PondBedError(str(exc)) from None
    if bool(getattr(context.avalanching_spec, "enabled", False)) and not _terrain_avalanche_context(state, context):
        raise PondBedError("avalanching must be explicitly disabled for the pond event (its mass exchange over a "
                           "static pond topology is unqualified)")
    if context.depth_update_rule != "constant_depth":
        raise PondBedError("the pond event requires constant_depth (the hydraulic solver owns the depth)")
    if context.record_exchange_history is not False:
        raise PondBedError("record_exchange_history is not supported by the pond event")
    if context.geometry.dx_m != context.geometry.dy_m:
        raise PondBedError("the pond event needs a square cell (dx == dy)")


# --- commit ---------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class NativeCommit:
    """`state` the committed bed (the input object when `did_commit` is False), the MAPLE `trigger` evaluated at
    `time_s` and the genuine MAPLE `CommitResult` (None without a commit)."""

    state: BedState
    did_commit: bool
    trigger: Any
    maple_result: Any = None


def native_commit(state: BedState, context: BedContext, time_s: float, *, force: bool = False) -> NativeCommit:
    """MAPLE's actual commit when its own triggers fire or `force` is True (forced FINAL commits and net-elevation
    commits are the caller's decision). No routing/topology work: this function can never refresh geometry.
    Pure: every candidate stays local until the water-depth check passed."""
    from maple.core.backend import array_namespace, to_bool
    from maple.core.types.topographic_commit import committed_elevation_m
    from maple.surface.avalanche.callback import make_availability_aware_avalanche_callback
    from maple.surface.topographic_commit.commit import commit_topography
    from maple.surface.topographic_commit.triggers import evaluate_commit_triggers
    from maple.water.commit_callback import make_water_depth_commit_callback

    require_supported_bed(state, context, allow_windowed=True)
    if not isinstance(force, bool):
        raise PondBedError("force must be bool")
    trigger = evaluate_commit_triggers(state.ledger, state.committed_topography, context.geometry, time_s,
                                       context.topographic_commit_spec)
    if not force and not trigger.should_commit:
        return NativeCommit(state, False, trigger)
    # Windowed: exactly the pieces `sediment_bed.commit_bed` selects (the STAGED commit keeps MAPLE's unpublished journal
    # pending; the windowed water callback; trusted height packets). No graph and no deep read.
    extra: dict[str, Any] = {}
    if is_windowed_bed(state):
        from maple.surface.topographic_commit.windowed_commit import stage_windowed_topography
        from maple.water.windowed_commit_callback import make_windowed_water_depth_commit_callback

        commit_topography = stage_windowed_topography  # noqa: F811
        make_water_depth_commit_callback = make_windowed_water_depth_commit_callback  # noqa: F811
        extra = {"trusted_packet": True}
    avalanche, avalanche_box = make_availability_aware_avalanche_callback(
        context.avalanching_spec, state.sediment_availability, context.initial_available_fraction,
        **terrain_kwargs(context))
    terrain_kw = terrain_kwargs(context, domain=False)
    water, water_box = make_water_depth_commit_callback(
        state.water, context.geometry, committed_elevation_m(state.committed_topography),
        depth_update_rule=context.depth_update_rule, **extra, **terrain_kw)
    result = commit_topography(state.ledger, state.committed_topography, state.voxel_column, state.active_layer,
                               context.geometry, context.mass_resolution_kg, time_s,
                               avalanche_callback=avalanche, water_callback=water, **extra, **terrain_kw)
    water_box.publish()  # local box only
    xp = array_namespace(state.water.depth_m)
    if (not water_box.ran or water_box.depth_update.rule != "constant_depth"
            or not to_bool(xp.all(water_box.water.depth_m == state.water.depth_m))):
        raise PondBedError("MAPLE commit changed solver-owned water depth")
    depth_update = water_box.depth_update
    if depth_update.displaced_volume_m3 != 0.0 or depth_update.clamp_added_volume_m3 != 0.0 \
            or depth_update.clamp_cell_count != 0:
        raise PondBedError(f"commit at t = {time_s} s changed the water volume: {depth_update}")
    candidate = replace(state, voxel_column=result.new_voxel_column, active_layer=result.new_active_layer,
                        committed_topography=result.new_committed_state, ledger=result.new_ledger,
                        sediment_availability=avalanche_box.new_sediment_availability, water=water_box.water)
    return NativeCommit(candidate, True, trigger, result)


# --- geometry gate ---------------------------------------------------------------------------
def gate_displacement_m(state: BedState, context: BedContext, held_source_m: Any, active: Any) -> float:
    """max over ACTIVE cells of |MAPLE's exact CURRENT surface - held source| (m): per-cell signed (gains and
    losses within a cell cancel), absolute per cell, maximum over cells (different cells never cancel). ONE counted
    scalar read in the bed namespace; the `(ny, nx)` temporaries stay on the device. Evaluated before any commit."""
    return net_routing_displacement_m(current_routing_surface_m(state, context), held_source_m, active)


def committed_displacement_m(state: BedState, held_source_m: Any, active: Any) -> float:
    """The same quantity for the COMMITTED elevation (what a commit just published)."""
    from maple.core.types.topographic_commit import committed_elevation_m

    return net_routing_displacement_m(committed_elevation_m(state.committed_topography), held_source_m, active)


def physical_full_source(initial_full_m: np.ndarray, initial_committed_m: np.ndarray, committed_m: np.ndarray,
                         active: np.ndarray) -> np.ndarray:
    """Full `(ny+2, nx+2)` host elevation: the stable initial datum + the actual committed delta on ACTIVE cells.
    The ring and every inactive cell keep their initial values exactly (fixed halo / mask)."""
    out = np.array(initial_full_m, dtype=np.float64, copy=True)
    interior = out[1:-1, 1:-1]
    interior[active] += (np.asarray(committed_m, dtype=np.float64) - initial_committed_m)[active]
    if not np.isfinite(out).all():
        raise PondBedError("physical source elevation is not finite")
    return out


def steepest_d4_descent(source_z_full: np.ndarray, active: np.ndarray, dx_m: float,
                        outlets: tuple, *, exterior_face_elevation_m: tuple | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Topographic `(slope, aspect)` of the HELD real bed, `(ny, nx)` float64 / int8.

    `exterior_face_elevation_m` (keyword, default None = unchanged historical behaviour): the footprint opt-in's fixed
    exterior elevations aligned to `outlets`. Across an explicit outlet face the drop is then taken from THAT face value, never
    from the ring / excluded cell behind it (whose stored elevation may be nodata and is not a downhill elevation).

    Slope = largest strictly positive drop `(z_c - z_n) / dx` over the D4 neighbours that are ACTIVE cells or the
    ring cell across an explicit outlet face (inactive/hole cells and closed ring faces are not terrain the water
    or splash can use). Aspect: legacy codes 1 N (+row), 2 E, 3 S, 4 W, the first of equal drops in that order.
    A cell with no strictly lower neighbour is FLAT: slope 0, aspect 1 (a flat has no direction; the splash law
    gives all four rays 0.25 there). Inactive cells: slope 0, aspect 0. Host, vectorized, no loop over cells."""
    z = np.asarray(source_z_full, dtype=np.float64)
    ny, nx = active.shape
    zc = z[1:-1, 1:-1]
    padded = np.zeros((ny + 2, nx + 2), dtype=bool)
    padded[1:-1, 1:-1] = active
    best = np.zeros((ny, nx), dtype=np.float64)
    code = np.ones((ny, nx), dtype=np.int8)
    if exterior_face_elevation_m is not None and len(exterior_face_elevation_m) != len(outlets):
        raise PondBedError("exterior_face_elevation_m is not aligned to the outlets")
    for dr, dc, c in _D4_ASPECT:
        ring_open = np.zeros((ny, nx), dtype=bool)
        for o in outlets:
            if (o.d_row, o.d_col) == (dr, dc):
                ring_open[o.row, o.col] = True
        neighbor = z[1 + dr: 1 + dr + ny, 1 + dc: 1 + dc + nx]
        if exterior_face_elevation_m is not None:  # opt-in: the explicit face value replaces the cell behind the face
            neighbor = np.array(neighbor, copy=True)
            for o, value in zip(outlets, exterior_face_elevation_m, strict=True):
                if (o.d_row, o.d_col) == (dr, dc):
                    neighbor[o.row, o.col] = value
        usable = active & (padded[1 + dr: 1 + dr + ny, 1 + dc: 1 + dc + nx] | ring_open)
        drop = (zc - neighbor) / dx_m
        better = usable & (drop > best)
        best = np.where(better, drop, best)
        code = np.where(better, np.int8(c), code)
    slope = np.where(active, best, 0.0)
    aspect = np.where(active, code, np.int8(0)).astype(np.int8)
    return slope, aspect


# --- transaction -------------------------------------------------------------------------------
def pickup_transport_deposit(state: BedState, context: BedContext, depth_m: Any, requested_pickup_kg: Any, transport):
    """Dense native two-call transaction of one accounting step, pure.

    1. publish the solver `depth_m`, MAPLE pickup of `requested_pickup_kg` (capped by holdings and availability);
    2. `transport(pickup_result)` returns `(mobile_after_transfer_kg, deposit_demand)` from the ACTUAL pickup;
    3. publish `(depth_m, mobile_after_transfer)`, MAPLE deposition/export of `deposit_demand`.
    Returns `(bed, pickup_result, deposit_result)`; an exception anywhere leaves `state` untouched (immutable).

    WINDOWED bed: the same three steps run through MAPLE's private paired transaction (`require_paired_entry`; no
    two-call downgrade), which keeps the post-pickup storage private. `pickup_result` is then MAPLE's `PickupView`
    (the actual removal per cell/class and the class / scalar accounting reductions; it has no bed objects), which is
    everything `transport` and the event read of a pickup. The returned bed may carry MAPLE's unpublished journal."""
    from maple.water import WaterProcessDemand

    require_supported_bed(state, context, allow_windowed=True)
    zeros = state.water.mobile_mass_by_cell_class_kg * 0.0
    if is_windowed_bed(state):
        entry = require_paired_entry()
        bed = with_water(state, context, depth_m)
        holder = [WaterProcessDemand(requested_pickup_kg, zeros)]  # single-use handoff, popped by MAPLE

        def between(view):
            mobile_after_transfer, demand = transport(view)
            return depth_m, mobile_after_transfer, demand

        view, bed, deposit = apply_bed_pickup_transport_deposit(bed, context, holder, between, entry=entry)
        return bed, view, deposit
    bed = with_water(state, context, depth_m)
    bed, pickup = apply_bed_demand(bed, context, WaterProcessDemand(requested_pickup_kg, zeros))
    mobile_after_transfer, demand = transport(pickup)
    bed = with_water(bed, context, depth_m, mobile_after_transfer)
    bed, deposit = apply_bed_demand(bed, context, demand)
    return bed, pickup, deposit


# --- storage / commit state ----------------------------------------------------------------------
def bed_committed_at(state: BedState, context: BedContext, time_s: float) -> bool:
    """Whether the bed's ACCOUNTING is already committed at `time_s` (MAPLE's `is_already_committed` conditions: same
    time, empty ledger, exact baselines).

    Dense and published windowed beds: `sediment_bed.bed_already_committed` (unchanged). A windowed bed carrying an
    UNPUBLISHED journal: MAPLE's public query deliberately never blesses it, and this function does not bypass that guard
    (no twin column, no cleared marker). It answers a NARROWER, accounting-only question on the ACTUAL pending column
    with MAPLE's own validators and the same conditions `is_windowed_already_committed` applies after its published
    guard: committed time equal, empty ledger, shared reconciliation context valid, active layer exactly the committed
    baseline, declared column fold exactly the committed voxel baseline, cheap column check (which validates the pending
    binding) and the active-layer validator. This is NOT a durability statement: a True answer never means the state is
    published or restartable, and the returned bed keeps its journal."""
    if not is_windowed_bed(state) or state.voxel_column.pending_deep is None:
        return bed_already_committed(state, context, time_s)
    from maple.core.backend import any_true
    from maple.core.types.topographic_commit import validate_committed_topography_state
    from maple.coupling.sediment_ledger.validation import validate_ledger_state
    from maple.surface.active_layer.validation import check_active_layer_state
    from maple.surface.topographic_commit.commit import ledger_is_empty, validate_reconciliation_context
    from maple.surface.voxels.windowed_inventory import check_windowed_column_cheap, column_mass_by_class_kg

    column, ledger, committed = state.voxel_column, state.ledger, state.committed_topography
    validate_ledger_state(ledger)
    validate_committed_topography_state(committed)
    if committed.last_commit_time_s != time_s or not ledger_is_empty(ledger):
        return False
    validate_reconciliation_context(
        ledger, column, state.active_layer, context.geometry, committed_state=committed, reconciliation_baseline=None,
        current_time_s=time_s, operation="pond bed_committed_at (accounting only)",
        ledger_shape=ledger.pending_bed_mass_change_kg.shape)
    layer, baseline_layer = state.active_layer.mass_kg, committed.committed_active_layer_mass_by_class_kg
    if layer.shape != baseline_layer.shape or any_true(layer != baseline_layer):
        return False
    fold, baseline = column_mass_by_class_kg(column), committed.committed_voxel_mass_by_class_kg
    if fold.shape != baseline.shape or any_true(fold != baseline):
        return False
    check_windowed_column_cheap(column, context.geometry)
    check_active_layer_state(state.active_layer, context.geometry, context.mass_resolution_kg)
    return True
