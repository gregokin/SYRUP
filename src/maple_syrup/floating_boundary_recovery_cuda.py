"""N1: INITIAL PHYSICAL LEGACY RECOVERY of an accepted Dense CUDA lifecycle boundary. Written WITHOUT a GPU: nothing here was executed on a device.

SCOPE (read this before using it)
---------------------------------
One bounded foundation: from a genuine CURRENT *recovered* native CUDA owner (`native_floating_soil.initialize_native_floating_soil_from_saved_state`: the saved accepted W / J / I at the saved real clock on the saved bed)
and the complete saved native `BedState`, publish a live `(lineage, boundary, wind_context)` at that SAME clock which carries the accepted physical state as it was saved:

* the PONDED SURFACE WATER of the bed (`bed.water.depth_m`, e.g. ~0.19 m of standing water) is RETAINED bit for bit -- a user's "dry wind" approximation never zeroes physical water;
* the HISTORICAL FACE FLUXES `qx_m2_s` / `qy_m2_s` supplied by the caller are RETAINED bit for bit (private device copies made by the native constructor);
* the ROUTING REFERENCE `routing = (topology, held_source_m, datum)` supplied by the caller is CARRIED: the topology with its ACTUAL generation (a topology rebuilt after an outlet closure is generation >= 1 and is
  never relabelled generation 0), the held routing source and the TRUE ORIGINAL datum (rebuilt by the caller from the frozen genesis through the native graph build). Nothing is rebuilt from the current terrain;
* W, J, I, the canonical depth, the property maps and the clock are the recovered owner's, by reference.

This is NOT a checkpoint restore and claims none of its guarantees. The CALLER supplies the independently authenticated evidence that the arrays are the accepted snapshot (file digests, the closure receipt, the
genesis manifest); this module proves only that they form a valid native state: every check below is an owning native validator. NO original completion token, prefix accounting, occurrence history, lifecycle
`seq`, historical property generation, execution-epoch chain, column/operator identity or cold witness of the lost process is reconstructed, and none is fabricated: the lifecycle ledger is a NEW EPOCH whose
`storage0_m3` is the REAL current storage (soil + surface, resident reductions), every rain / drainage / export / return counter is zero and `n_occurrences` / `n_refreshes` are 0; `seq` is 0. The provenance stays
inside the lifecycle's CLOSED vocabulary (so the unchanged `stage_wind_handoff` / `begin_occurrence` accept the boundary): `property_basis="initial_full"` is literally true (the recovered owner's property context is a
full native initialization of the saved bed) and `execution_epoch` is the digest of an explicit `legacy_physical_recovery` preimage. The legacy-recovery label and that preimage are published in a sealed scalar record
(`recovery_record(boundary)`); no verified-restore token is involved or minted.

What it never does: it does not call `PondEvent.initial_state` or the dry-only `floating_wind_handoff_cuda.start_wind_boundary` (both unchanged), force a commit, reroute, change availability, finalise, dry, reset or
re-initialise anything, and it integrates no physical time (no hydrology, E/T, wind or water step).

TRANSACTION `recover_accepted_boundary_cuda(owner, bed, event_factory, *, routing, qx_m2_s, qy_m2_s, bed_context, terrain_source, limits, available_bytes_fn, host_available_bytes_fn, reserve_bytes, host_reserve_bytes,
memory_budget_bytes, host_memory_budget_bytes, batch_cells, before_publish=None) -> (lineage, boundary, wind_context)`
The order is the owning `start_wind_boundary`'s (its private gate / quota / terrain / bed-metadata / admission helpers are reused, not copied): limits -> genuine current recovered CUDA owner -> CURRENT-device gate ->
strict two-pool quota -> static context / factory / batch -> terrain pairing (`native_terrain_20261123` source association, native fixed-base / domain validators) -> resident bed-leaf metadata -> dimension limits ->
routing and face-flux METADATA -> admitted mask download -> footprint and topology-mask agreement -> native bed / device checks -> the composed admission (limits, then the real readers; device and host separately) ->
values: no water-borne sediment, no water on NoData, finite face fluxes, the FULL native bed validity at the saved clock (`pond_checkpoint._native_checks` through `floating_wind_handoff._native_valid`: partition,
availability, ledger / committed / water validators, reconciliation context and the ledger reconciliation) -> the actual `FloatingPondVertical` on the owner -> `event_factory(vertical, topology)` (the factory builds
the static event ON THE CARRIED TOPOLOGY, exactly as `begin_occurrence` calls it) -> `lifecycle._admit_native` -> the ACTUAL `PondEvent.continued_state` (clock and cold source witness of the owner against the bed,
routing topology identity and generation, `bed depth == carried depth`, then the native full state validation: held source reproduces the topology source EXACTLY from the datum, the router's own face validation,
inactive-cell convention, phase) -> `lifecycle._admit_state` -> retention proofs (carried routing objects by identity, depth and face fluxes bitwise, the owner's W/J/I by identity) -> static descriptor agreement ->
real storage -> record -> mint (`WindContext` in the owning CUDA adapter's window, `BoundaryRoot` / `Boundary` in the lifecycle's window; constructors only) -> optional `before_publish(lineage, boundary, context)`
with the cold bounded content-integrity audit around it -> the owner is RETIRED LAST and the lineage head installed with it. Every refusal before that leaves the owner current, truthful and retryable and
publishes nothing; a native stale-owner refusal never transfers authority.

MEMORY. Device-first; the device and host pools are admitted separately from explicit real readers under explicit positive caps and the explicit `WindHandoffLimits` (`max_scan_bytes`), BEFORE any scan, copy or
download: the native initialization model of the actual bed plus this module's declared terms (native-validity scratch, face-flux copies and comparison temporaries, depth comparisons, the two host depth rows and the
host routing source the native continued-state validation transfers, hash scratch, the scalar record). Bounded cold-path arrays only; nothing is added to any hot loop. Dense CUDA only; no vegetation or preferential
operator (a recovered owner carries neither); no large-domain / windowed claim.
"""
from __future__ import annotations

import hashlib
import json
import weakref
from typing import Any

import numpy as np

from maple_syrup import dense_cuda_source as dcs
from maple_syrup import floating_event_lifecycle as lc
from maple_syrup import floating_event_lifecycle_cuda as flc
from maple_syrup import floating_pond as fp
from maple_syrup import floating_soil_layers as fsl
from maple_syrup import floating_soil_layers_cuda as fcu
from maple_syrup import floating_wind_handoff as wh
from maple_syrup import floating_wind_handoff_cuda as whc
from maple_syrup import native_floating_soil as nfs
from maple_syrup import native_floating_soil_cuda as ncuda
from maple_syrup import sediment_bed as sb
from maple_syrup.sediment_bed import BedContext

PROFILE = 'maple-syrup-floating-boundary-recovery-cuda/1'
RECORD_SCHEMA = 'maple_syrup.floating_boundary_recovery_record.cuda.v1'
RECOVERY_KIND = nfs.RECOVERY_KIND
EPOCH_KIND = 'maple_syrup.execution_epoch.legacy_physical_recovery/1'
BoundaryRecoveryError = whc.WindHandoffError
BoundaryRecoveryLimitError = whc.WindHandoffLimitError
_RECORDS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()  # published recovered boundary -> its canonical scalar record text (private)

__all__ = ['PROFILE', 'RECORD_SCHEMA', 'RECOVERY_KIND', 'EPOCH_KIND', 'BoundaryRecoveryError', 'BoundaryRecoveryLimitError', 'recover_accepted_boundary_cuda', 'recovery_record']


def recovery_record(boundary: Any) -> Any:
    """The scalar legacy-recovery record of a boundary PUBLISHED by `recover_accepted_boundary_cuda` (a fresh dict), or None for every other object (a boundary of the ordinary lifecycle, a later wind/water successor,
    a refused proposal). Descriptive provenance; never an authority, a restore token or a physical checksum."""
    if type(boundary) is not lc.Boundary or boundary not in lc._RECORDS:
        return None
    text = _RECORDS.get(boundary)
    return None if text is None else json.loads(text)


def _routing_meta(cp: Any, dev: int, routing: Any, ny: int, nx: int) -> tuple:
    """METADATA of the carried routing reference (types, shapes, residency; no value is read). The physical agreement (held source + datum reproduce the topology source exactly; topology identity and generation are the
    event's) is proven later by the native `PondEvent.continued_state`."""
    from maple_syrup.pond_event import PondDatum
    from maple_syrup.pond_network import PondTopology

    if type(routing) is not tuple or len(routing) != 3:
        raise BoundaryRecoveryError('routing must be the tuple (topology, held_source_m, datum) of the accepted boundary')
    topology, held, datum = routing
    if not isinstance(topology, PondTopology) or tuple(topology.shape) != (ny, nx):
        raise BoundaryRecoveryError('routing topology must be the native PondTopology of this grid')
    gen = topology.generation
    if isinstance(gen, (bool, np.bool_)) or not isinstance(gen, (int, np.integer)) or int(gen) < 0:
        raise BoundaryRecoveryError('routing topology generation must be its actual non-negative integer generation')
    whc._array(cp, dev, held, 'held routing source')
    if held.dtype != cp.float64 or tuple(held.shape) != (ny, nx):
        raise BoundaryRecoveryError('held routing source must be a resident float64 (ny, nx) array')
    if not isinstance(datum, PondDatum):
        raise BoundaryRecoveryError('routing datum must be the native PondDatum (the true original full bed and its committed elevation)')
    for name, a, shape in (('initial_full_m', datum.initial_full_m, (ny + 2, nx + 2)), ('initial_committed_m', datum.initial_committed_m, (ny, nx))):
        if type(a) is not np.ndarray or a.dtype != np.float64 or tuple(a.shape) != shape:
            raise BoundaryRecoveryError(f'routing datum {name} must be a host float64 array of shape {shape}')
    return topology, held, datum


def _face_meta(cp: Any, dev: int, a: Any, shape: tuple, what: str) -> None:
    whc._array(cp, dev, a, what)
    if a.dtype != cp.float64 or tuple(a.shape) != shape:
        raise BoundaryRecoveryError(f'{what} must be a resident float64 array of shape {shape}')


def recover_accepted_boundary_cuda(owner, bed, event_factory, *, routing, qx_m2_s, qy_m2_s, bed_context, terrain_source, limits, available_bytes_fn, host_available_bytes_fn, reserve_bytes, host_reserve_bytes,
                                   memory_budget_bytes, host_memory_budget_bytes, batch_cells, accepted_evidence_path, accepted_evidence_sha256, before_publish=None):
    """Publish the accepted boundary of a legacy physical recovery (module docstring). Returns `(lineage, boundary, wind_context)`; the recovered owner is retired LAST. Typed refusals (`WindHandoffError` /
    `WindHandoffLimitError`, the native memory errors and the native `PondEventError` / `FloatingPondError` of the actual constructors) leave the owner current and publish nothing."""
    limits = wh._limits(limits)
    if type(owner) is not nfs.NativeFloatingSoil or not owner.is_current or owner.column.backend != 'cuda':
        raise BoundaryRecoveryError('a genuine current native CUDA owner is required')
    origin = nfs.native_recovery_record(owner)
    if origin is None or origin.get('kind') != RECOVERY_KIND:
        raise BoundaryRecoveryError('the owner is not a saved-state recovery owner (initialize_native_floating_soil_from_saved_state); a cold-initialized or refreshed owner starts through the ordinary lifecycle')
    cp, dev = flc._gate(owner.column)
    q = whc._q(available_bytes_fn, reserve_bytes, host_available_bytes_fn, host_reserve_bytes, memory_budget_bytes, host_memory_budget_bytes)
    B = fsl._count(batch_cells, 'batch_cells', minimum=1)
    if B > limits.max_batch_cells or not isinstance(bed_context, BedContext) or not callable(event_factory):
        raise BoundaryRecoveryError('genuine static context, factory and admitted batch required')
    before_publish = wh._callback(before_publish, 'before_publish')
    ny, nx = int(bed_context.geometry.ny), int(bed_context.geometry.nx)
    K = len(bed_context.grain_classes.classes)
    N = ny * nx
    # Terrain: the explicit pairing with the native_terrain_20261123 source association (refused for a terrain-free context); metadata / structural only.
    tid = whc._terrain_pairing(cp, dev, bed_context, sb.terrain_identity(bed_context), terrain_source, ny, nx)
    V = whc._bed_meta(cp, dev, bed, ny, nx, K)
    if N > limits.max_cells or V > limits.max_voxels or K > limits.max_classes or owner.column.n_cells != N:
        raise BoundaryRecoveryLimitError('native case dimensions exceed explicit handoff limits')
    topology, held_source, datum = _routing_meta(cp, dev, routing, ny, nx)
    _face_meta(cp, dev, qx_m2_s, (ny, nx + 1), 'saved face flux qx_m2_s')
    _face_meta(cp, dev, qy_m2_s, (ny + 1, nx), 'saved face flux qy_m2_s')
    t0 = wh._clock(owner.state.t_s, 'the recovered owner clock')
    if origin.get('t_s_hex') != t0.hex() or origin.get('config_sha256') != owner.config.sha256 or origin.get('source_witness') != owner.binding.source_witness:
        raise BoundaryRecoveryError('the recovery record does not describe this owner (clock, configuration or cold witness)')
    # The mask download itself is admitted before the first transfer (plus the footprint mask on a terrain context: one bounded N-byte download).
    fcu.admit(cp, dev, 0, N * (2 if tid else 1) + fcu.HASH_CHUNK_BYTES, q, 'accepted-boundary recovery host mask')
    from maple_syrup import floating_checkpoint_cuda as fcc
    active = np.ascontiguousarray(fcc.d2h(owner.column._maps['active']).reshape(ny, nx))
    if tid is not None and bed_context.domain is not None:
        valid = np.ascontiguousarray(fcc.d2h(bed_context.domain.valid_mask)).reshape(ny, nx).astype(bool, copy=False)
        if np.any(active & ~valid):
            raise BoundaryRecoveryError('a hydraulically active cell lies outside the native domain footprint (NoData)')
        del valid
    if not np.array_equal(np.asarray(topology.active), active):
        raise BoundaryRecoveryError("the carried routing topology's active mask differs from the recovered owner's active-mask pattern")
    nb = wh._native_bed(bed_context, bed, active)
    nfs._check_bed(nb, owner.config)
    ncuda._check_devices(nb, dev)
    model = ncuda.estimate_cuda_memory(None, nb, owner.config, batch_cells=B)
    face_bytes = 8 * (ny * (nx + 1) + (ny + 1) * nx)
    terrain_d = (8 * N + 8 * N * K) if tid else 0  # fused NoData water predicate temporaries (device)
    # DEVICE: native-validity scratch (as the owning start), the constructor's private face-flux copies, the finite / bitwise comparison temporaries of the faces and two depth-sized comparison temporaries
    extra_d = bed.voxel_column.mass_kg.nbytes + bed.active_layer.mass_kg.nbytes + terrain_d + 3 * face_bytes + 16 * N
    # HOST: hash scratch, the two depth rows and the held routing source the native continued-state validation transfers, its full-source rebuild ((ny+2, nx+2)) and the scalar record
    extra_h = fcu.HASH_CHUNK_BYTES + 3 * 8 * N + 2 * 8 * (ny + 2) * (nx + 2) + limits.max_receipt_bytes + (12 << 20)
    planned_d, planned_h = whc._admit(cp, dev, model, q, limits, 'accepted-boundary recovery', extra_d=extra_d, extra_h=extra_h, scan=True)
    # ---- values, only after admission
    if bool(flc._scalar(cp.any(bed.water.mobile_mass_by_cell_class_kg != 0.0))):
        raise BoundaryRecoveryError('the saved bed carries unresolved water-borne sediment: an accepted boundary has none (nothing is erased or reset)')
    if tid is not None:
        whc._terrain_water_dry(bed, bed_context, 'recovered boundary')  # NoData cells only: the ponded water of real cells is retained
    if not bool(flc._scalar(cp.all(cp.isfinite(qx_m2_s)))) or not bool(flc._scalar(cp.all(cp.isfinite(qy_m2_s)))):
        raise BoundaryRecoveryError('the saved face fluxes must be finite on every face')
    wh._native_valid(bed, bed_context, t0, 'recovered CUDA')
    vert = fp.FloatingPondVertical(owner, preferential=None, batch_cells=B, **q)
    source_integrity = whc._integrity(cp, (owner, bed, routing, qx_m2_s, qy_m2_s, bed_context))
    event = event_factory(vert, topology)  # the caller's static factory builds the event ON THE CARRIED TOPOLOGY, outside every mint window
    lc._admit_native(event, vert)
    if event.control.backend != 'cuda' or event.control.bed_storage != 'dense' or tuple(event.shape) != (ny, nx):
        raise BoundaryRecoveryError('the recovery event must be the same Dense CUDA case')
    # The ACTUAL native continued-state constructor: carried routing, the bed's own (ponded) depth, the saved face fluxes, the owner's derived soil water at the saved clock. Never `initial_state`.
    state = event.continued_state(bed, vert.initial_soil_water(), routing=(topology, held_source, datum), depth_m=bed.water.depth_m, qx_m2_s=qx_m2_s, qy_m2_s=qy_m2_s, t_s=t0)
    lc._admit_state(event, vert, state, bed, t0)
    if whc._integrity(cp, (owner, bed, routing, qx_m2_s, qy_m2_s, bed_context)) != source_integrity:
        raise BoundaryRecoveryError('physical or static state changed during the recovery event factory')
    from maple_syrup.legacy_boundary_evidence_cuda import verify_accepted_evidence_cuda
    accepted_evidence = verify_accepted_evidence_cuda(accepted_evidence_path, accepted_evidence_sha256,
        cp=cp, owner=owner, bed=bed, routing=routing, qx_m2_s=qx_m2_s, qy_m2_s=qy_m2_s)
    hyd = state.hydraulic
    # ---- retention proofs: nothing was rebuilt, rerouted, dried or reset by the constructor
    if state.topology is not topology or state.held_source_m is not held_source or state.datum is not datum:
        raise BoundaryRecoveryError('the native state does not carry the supplied routing reference (topology, held source, original datum) by identity')
    if hyd.qx_m2_s is qx_m2_s or hyd.qy_m2_s is qy_m2_s or not whc._same(cp, hyd.qx_m2_s, qx_m2_s) or not whc._same(cp, hyd.qy_m2_s, qy_m2_s):
        raise BoundaryRecoveryError('the saved face fluxes were not retained bit for bit in private copies')
    if not whc._same(cp, hyd.depth_m, bed.water.depth_m):
        raise BoundaryRecoveryError('the ponded surface depth of the saved bed was not retained bit for bit')
    if float(hyd.t_s).hex() != t0.hex() or float(owner.state.t_s).hex() != t0.hex():
        raise BoundaryRecoveryError('the native state clock is not the saved clock')
    try:
        payload = vert.current_payload(hyd.soil_water_m)
    except fp.FloatingPondError as exc:
        raise BoundaryRecoveryError(f'the native state soil water is not the recovered owner payload: {exc}') from None
    if payload.state is not owner.state or payload.history is not owner.matrix_history or payload.column is not owner.column or payload.matrix_op is not owner.matrix_op:
        raise BoundaryRecoveryError("the native state's current payload is not the recovered owner's W / J / I / law by identity")
    held = vert.held_template()
    if held.source_witness != owner.binding.source_witness or held.config_sha256 != owner.config.sha256:
        raise BoundaryRecoveryError('the vertical template differs from the recovered owner (witness / configuration)')
    descriptor = nfs._descriptor(nb)
    if nfs._descriptor(wh._native_bed(event.context, bed, active)) != descriptor:
        raise BoundaryRecoveryError('static event and bed context describe different native cases')
    # ---- the NEW-EPOCH lifecycle ledger: the REAL current storage; every flux counter zero; no prefix totals
    area = float(owner.column.cell_area_m2)
    storage = flc._storage_m3(vert, state, hyd.depth_m, q, cp, dev, 'accepted-boundary recovery storage')
    surface_m3 = flc._scalar(cp.sum(hyd.depth_m)) * area
    led = dict(storage0_m3=storage, rain_m3=0.0, drainage_m3=0.0, outlet_export_m3=0.0, bottom_export_m3=0.0, surface_return_m3=0.0, bound_m3=0.0, n_refreshes=0, n_occurrences=0)
    preimage = '|'.join((EPOCH_KIND, PROFILE, RECOVERY_KIND, held.source_witness, t0.hex(), owner.column.sha256, owner.matrix_op.sha256, owner.config.sha256, str(topology.topology_sha256), str(int(topology.generation)), accepted_evidence_sha256))
    epoch = hashlib.sha256(preimage.encode()).hexdigest()
    prov = dict(cold_anchor_witness=held.source_witness, property_basis='initial_full', execution_epoch=epoch, cold_content_hash=None, area_m2=area, backend='cuda')
    lc._check_provenance_cuda(prov, held.source_witness)  # stays inside the lifecycle's closed CUDA vocabulary: the unchanged wind / occurrence paths accept the boundary
    lc._balance_check(led, storage)
    rec = dict(schema=RECORD_SCHEMA, profile=PROFILE, kind=RECOVERY_KIND, verified_checkpoint=False, completion_token_reconstructed=False, prefix_accounting_reconstructed=False,
               evidence=accepted_evidence,
               clock=dict(t_s_hex=t0.hex()),
               epoch=dict(kind=EPOCH_KIND, execution_epoch=epoch, preimage=preimage, property_basis='initial_full', generation=int(owner.binding.generation), seq=0),
               owner=dict(origin),
               ledger=dict(basis='new epoch at the recovered accepted boundary; real current storage; no prefix totals', storage0_m3_hex=float(storage).hex(), surface_m3_hex=float(surface_m3).hex(),
                           rain_m3=0.0, drainage_m3=0.0, outlet_export_m3=0.0, bottom_export_m3=0.0, surface_return_m3=0.0, n_refreshes=0, n_occurrences=0),
               routing=dict(carried=True, rebuilt_from_current_terrain=False, topology_sha256=str(topology.topology_sha256), identity_sha256=str(topology.identity_sha256), generation=int(topology.generation)),
               surface=dict(ponded_water='retained bitwise from the saved bed', face_fluxes='supplied historical values retained bitwise', water_borne_sediment='none'),
               physics=dict(time_integrated_s=0.0, commit_forced=False, rerouted=False, availability_changed=False, finalised=False, dried_or_reset=False),
               context=dict(descriptor_sha256=descriptor, source_witness=held.source_witness, config_sha256=owner.config.sha256, shape=[ny, nx], n_classes=K, representation='dense', backend='cuda', device_id=int(dev)),
               plan=dict(device_bytes=int(planned_d), host_bytes=int(planned_h), batch_cells=int(B), n_cells=int(N), n_voxels=int(V)),
               limits=limits.as_record(), terrain=tid,
               terrain_source=None if tid is None else dict(profile=dcs.PROFILE_NATIVE_TERRAIN_20261123, package_sha256=terrain_source.package_sha256),
               scope='Dense CUDA initial physical legacy recovery; no physical time, commit, reroute, reset or prefix accounting; not a checkpoint restore')
    text = wh._json(rec)
    if len(text.encode()) > limits.max_receipt_bytes:
        raise BoundaryRecoveryLimitError('recovery scalar record exceeds explicit cap')
    # ---- mint: constructors only, each in its OWNING window; everything refusable above has passed
    lineage = lc.FloatingEventLineage()
    with whc._minting():
        ctx = whc.WindContext(bed_context, (ny, nx), K, descriptor, held.source_witness, owner.config.sha256, dev, tid)
    d = owner.column._maps['soil_depth']
    with lc._minting():
        root = lc.BoundaryRoot(owner.column, owner.matrix_op, None, owner.ks_m_s, d, d, owner.matrix_history, owner.state, owner.config, int(owner.binding.generation), held.source_witness, bed, vert._host_active,
                               vert._edges_host, owner.depth_m)
        boundary = lc.Boundary('boundary', root, bed, hyd.depth_m, hyd.qx_m2_s, hyd.qy_m2_s, (state.topology, state.held_source_m, state.datum), t0, led, prov, 0, None, None, None)
    proposal = (lineage, boundary, ctx)  # the return carrier exists before the retirement
    _RECORDS[boundary] = text  # every bookkeeping slot exists before the head moves
    published = False
    try:
        if before_publish is not None:
            # The coordinator may stage its own binding / receipt before retirement. It sees a proposal, never a second accepted water authority.
            expected = whc._integrity(cp, proposal)
            before_publish(*proposal)
            if whc._integrity(cp, proposal) != expected or _RECORDS.get(boundary) != text:
                raise BoundaryRecoveryError('recovery proposal changed during before_publish; nothing was published')
        if not owner.is_current:
            raise BoundaryRecoveryError('owner superseded during recovery publication')
        stale = False
        try:
            nfs.retire_native_owner_to_lineage(owner)  # the ONLY owner mutation, LAST
        except nfs.NativeStaleError:
            stale = True
            raise
        finally:
            # A failure before retirement leaves the recovered owner current and truthful. If an interrupt arrives just after retirement, expose the real new head.
            # A native stale-owner refusal never transfers authority to this recovery.
            if not stale and owner._authority.current is None:
                lineage._head = boundary
                published = True
    finally:
        if not published:
            _RECORDS.pop(boundary, None)
    return proposal
