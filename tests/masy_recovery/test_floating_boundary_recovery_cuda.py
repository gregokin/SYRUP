"""N1 CUDA tests: `initialize_native_floating_soil_from_saved_state` (cuda owner) and `floating_boundary_recovery_cuda.recover_accepted_boundary_cuda` on Root's REAL Dense CUDA case (`tests/recovery_harness.py`).
Authored WITHOUT a GPU and never executed by the author; Root runs them on real hardware.

Counterpart method (no mock physics): a LIVE accepted boundary of the same case is the reference -- the harness' real `live` boundary when supplied (ponding, non-zero face fluxes, a closure generation), otherwise the
native `floating_wind_handoff_cuda.start_wind_boundary` of a fresh cold owner on the harness bed. Its W / J / I / surface depth / face fluxes / held routing source are downloaded like the legacy diagnostic snapshot
(cold counted `to_host`), re-uploaded as NEW device arrays, recovered through the two N1 APIs, and every physical leaf is compared BITWISE with the live counterpart.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import recovery_harness as rh

cp = pytest.importorskip("cupy")
nfs = pytest.importorskip("maple_syrup.native_floating_soil")
from maple.core.backend import to_device, to_host  # noqa: E402
from maple_syrup import floating_boundary_recovery_cuda as fbr  # noqa: E402
from maple_syrup import floating_event_lifecycle as lc  # noqa: E402
from maple_syrup import floating_pond as fp  # noqa: E402
from maple_syrup import floating_soil_layers as fsl  # noqa: E402
from maple_syrup import floating_wind_handoff as wh  # noqa: E402
from maple_syrup import floating_wind_handoff_cuda as whc  # noqa: E402
from maple_syrup import subsurface as ss  # noqa: E402
from maple_syrup.pond_event import PondEventError  # noqa: E402

REFUSALS = (lc.LifecycleError, ss.SubsurfaceError, ss.SubsurfaceMemoryError, PondEventError, fp.FloatingPondError)


def host(a) -> np.ndarray:
    return np.ascontiguousarray(to_host(a))


def up(a: np.ndarray):
    return to_device(np.ascontiguousarray(a), cp)


def same(dev_a, dev_b) -> bool:
    a, b = host(dev_a), host(dev_b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.fixture(scope="module")
def case():
    h = rh.cuda_harness()
    bc = h["bed_context"]
    h["native_bed"] = nfs.NativeBed(h["bed"].voxel_column, h["bed"].active_layer, bc.geometry, bc.grain_classes, bc.mass_resolution_kg, h["active_mask"])
    return h


@pytest.fixture(scope="module")
def live(case, tmp_path_factory):
    """The LIVE counterpart `(lineage, boundary, wind_context, bed)` and its downloaded snapshot (host arrays, as a legacy diagnostic NPZ would hold them)."""
    q = case["quota"]
    if case.get("live") is not None:
        lineage, boundary, ctx = case["live"]
        lc._expect(lineage, boundary, lc.Boundary)
        bed = boundary.bed
    else:
        bed = case["bed"]
        cold = nfs.initialize_native_floating_soil(case["native_bed"], case["config"], initial_relative_saturation=0.6, batch_cells=case["batch_cells"], **q)
        lineage, boundary, ctx = whc.start_wind_boundary(cold, bed, case["event_factory"], bed_context=case["bed_context"], limits=case["limits"], batch_cells=case["batch_cells"],
                                                       terrain_source=case["terrain_source"], **q)
    root = boundary.root
    snap = dict(W=host(root.water_state.water_m), J=host(root.history.wetting_m), I=host(root.history.cumulative_intake_m), h=host(boundary.surface_depth_m), qx=host(boundary.qx_m2_s),
                qy=host(boundary.qy_m2_s), held=host(boundary.routing[1]), t_s=float(boundary.t_s))
    result = dict(lineage=lineage, boundary=boundary, ctx=ctx, bed=bed, snap=snap)
    # The reference is a GENUINE live accepted native Boundary. A trusted test
    # attestation must bind that accepted payload; arbitrary valid owner seeds
    # do not establish completion. No historical capability is fabricated.
    from maple_syrup.legacy_boundary_evidence_cuda import SCHEMA, _fields
    array_table, scalar_table = {}, {}
    rows = list(_fields(bed, "bed")) + [("soil_water_m", root.water_state.water_m), ("wetting_m", root.history.wetting_m),
        ("cumulative_intake_m", root.history.cumulative_intake_m), ("surface_depth_m", boundary.surface_depth_m),
        ("qx_m2_s", boundary.qx_m2_s), ("qy_m2_s", boundary.qy_m2_s), ("routing_source_m", boundary.routing[1]),
        ("datum_initial_full_m", boundary.routing[2].initial_full_m), ("datum_initial_committed_m", boundary.routing[2].initial_committed_m)]
    for name, value in rows:
        if hasattr(value, 'dtype') and hasattr(value, 'shape'):
            a = host(value); h = hashlib.sha256(b'legacy-accepted-boundary-v1')
            h.update(f'{name}|{a.dtype}|{tuple(a.shape)}\0'.encode()); h.update(memoryview(a).cast('B'))
            array_table[name] = dict(dtype=a.dtype.str, shape=list(a.shape), sha256=h.hexdigest())
        else: scalar_table[name] = {'float_hex': value.hex()} if type(value) is float else value
    topology = boundary.routing[0]
    fixture_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    proof = dict(schema=SCHEMA, accepted_time_hex=float(boundary.t_s).hex(), config_sha256=case['config'].sha256,
        arrays=array_table, bed_scalars=scalar_table,
        routing=dict(topology_sha256=topology.topology_sha256,source_sha256=topology.source_sha256,identity_sha256=topology.identity_sha256,generation=int(topology.generation)),
        source_evidence={key:fixture_hash for key in ('snapshot','setup','failure','closures','fixed_outlets','original_source_lock','input_manifest','genesis_manifest')})
    raw = (json.dumps(proof, sort_keys=True, allow_nan=False)+'\n').encode()
    path = tmp_path_factory.mktemp('genuine_accepted_evidence')/'fixture.json'; path.write_bytes(raw)
    result.update(accepted_evidence_path=path, accepted_evidence_sha256=hashlib.sha256(raw).hexdigest())
    return result


def _native_bed(case, bed):
    bc = case["bed_context"]
    return nfs.NativeBed(bed.voxel_column, bed.active_layer, bc.geometry, bc.grain_classes, bc.mass_resolution_kg, case["active_mask"])


def _owner(case, live, *, t_s=None, **over):
    s = live["snap"]
    args = dict(water_m=up(s["W"]), wetting_m=up(s["J"]), cumulative_intake_m=up(s["I"]), t_s=s["t_s"] if t_s is None else t_s, batch_cells=case["batch_cells"], **case["quota"])
    args.update(over)
    return nfs.initialize_native_floating_soil_from_saved_state(_native_bed(case, live["bed"]), case["config"], **args)


def _routing(live):
    topology, _held, datum = live["boundary"].routing
    return (topology, up(live["snap"]["held"]), datum)


def _recover(case, live, owner, **over):
    s = live["snap"]
    args = dict(routing=_routing(live), qx_m2_s=up(s["qx"]), qy_m2_s=up(s["qy"]), bed_context=case["bed_context"], terrain_source=case["terrain_source"], limits=case["limits"],
                batch_cells=case["batch_cells"], before_publish=None, accepted_evidence_path=live["accepted_evidence_path"], accepted_evidence_sha256=live["accepted_evidence_sha256"], **case["quota"])
    args.update(over)
    factory = args.pop("event_factory", case["event_factory"])
    bed = args.pop("bed", live["bed"])
    return fbr.recover_accepted_boundary_cuda(owner, bed, factory, **args)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# API 1 on the device
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_cuda_owner_recovery_is_bitwise_and_resident(case, live):
    s = live["snap"]
    w, j, i = up(s["W"]), up(s["J"]), up(s["I"])
    before = rh.current_owner_count()
    owner = _owner(case, live, water_m=w, wetting_m=j, cumulative_intake_m=i)
    assert owner.is_current and rh.current_owner_count() == before + 1 and owner.column.backend == "cuda"
    assert type(owner.state.water_m) is cp.ndarray and owner.state.water_m is not w and owner.matrix_history.wetting_m is not j
    assert host(owner.state.water_m).tobytes() == s["W"].tobytes() and host(owner.matrix_history.wetting_m).tobytes() == s["J"].tobytes()
    assert host(owner.matrix_history.cumulative_intake_m).tobytes() == s["I"].tobytes()
    assert host(w).tobytes() == s["W"].tobytes() and host(j).tobytes() == s["J"].tobytes() and host(i).tobytes() == s["I"].tobytes()  # the saved device arrays are never written
    w[...] = 0.0  # a later change of the caller's array cannot reach the owner (private device copy)
    assert host(owner.state.water_m).tobytes() == s["W"].tobytes()
    assert float(owner.state.t_s).hex() == float(s["t_s"]).hex()
    rec = nfs.native_recovery_record(owner)
    assert rec["kind"] == "legacy_physical_recovery" and rec["verified_checkpoint"] is False and rec["backend"] == "cuda" and rec["device_id"] == int(owner.column.device_id) and rec["generation"] == 0
    root = live["boundary"].root
    if case.get("live") is None:  # same bed, same config, no refresh in between: the recovered property context is the native initialization's, identity for identity
        assert owner.column.sha256 == root.column.sha256 and owner.matrix_op.sha256 == root.matrix_op.sha256 and owner.binding.source_witness == root.source_witness
        assert owner.depth_m.tobytes() == np.asarray(root.host_depth).tobytes()
    nfs.retire_native_owner_to_lineage(owner)


def test_cuda_owner_recovery_keeps_the_real_clock(case, live):
    owner = _owner(case, live, t_s=rh.ACCEPTED_T_S)
    assert float(owner.state.t_s).hex() == "0x1.0b8e666666664p+14" and nfs.native_recovery_record(owner)["t_s_hex"] == "0x1.0b8e666666664p+14"
    nfs.retire_native_owner_to_lineage(owner)


def _poke(a: np.ndarray, index, value) -> np.ndarray:
    out = a.copy()
    out[index] = value
    return out


def _active_porous_cell(case, live) -> int:
    active = np.asarray(case["active_mask"]).reshape(-1)
    depth = np.asarray(live["boundary"].root.host_depth)
    cells = np.flatnonzero(active & (depth > 0.0))
    if not cells.size:
        pytest.skip("no active porous column")
    return int(cells[0])


CUDA_OWNER_REFUSED = {
    "host_water": lambda c, l: dict(water_m=l["snap"]["W"]),
    "host_history": lambda c, l: dict(wetting_m=l["snap"]["J"]),
    "scalar_history": lambda c, l: dict(cumulative_intake_m=0.0),
    "water_wrong_shape": lambda c, l: dict(water_m=up(l["snap"]["W"][:-1])),
    "water_float32": lambda c, l: dict(water_m=up(l["snap"]["W"].astype(np.float32))),
    "water_negative": lambda c, l: dict(water_m=up(_poke(l["snap"]["W"], (0, _active_porous_cell(c, l)), -1.0e-9))),
    "water_nan": lambda c, l: dict(water_m=up(_poke(l["snap"]["W"], (0, _active_porous_cell(c, l)), np.nan))),
    "water_above_capacity": lambda c, l: dict(water_m=up(_poke(l["snap"]["W"], (0, _active_porous_cell(c, l)), 10.0))),
    "wetting_negative": lambda c, l: dict(wetting_m=up(_poke(l["snap"]["J"], 0, -1.0))),
    "intake_nan": lambda c, l: dict(cumulative_intake_m=up(_poke(l["snap"]["I"], -1, np.nan))),
    "clock_int": lambda c, l: dict(t_s=1),
    "device_budget_one_byte": lambda c, l: dict(memory_budget_bytes=1),
    "host_budget_one_byte": lambda c, l: dict(host_memory_budget_bytes=1),
    "device_reader_reports_nothing": lambda c, l: dict(available_bytes_fn=lambda: 0),
}


@pytest.mark.parametrize("name", sorted(CUDA_OWNER_REFUSED))
def test_cuda_owner_refusal_leaves_no_current_owner(case, live, name):
    before = rh.current_owner_count()
    with pytest.raises(REFUSALS):
        _owner(case, live, **CUDA_OWNER_REFUSED[name](case, live))
    assert rh.current_owner_count() == before


def test_cuda_bed_with_host_config_is_refused(case, live):
    cfg = rh.uniform_config(case["native_bed"], "numpy")
    s = live["snap"]
    with pytest.raises(REFUSALS):  # a device bed never meets a host owner: no implicit transfer or fallback
        nfs.initialize_native_floating_soil_from_saved_state(case["native_bed"], cfg, water_m=s["W"], wetting_m=s["J"], cumulative_intake_m=s["I"], t_s=s["t_s"], available_bytes_fn=rh.big_reader)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# API 2: the accepted boundary
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_recovered_boundary_equals_the_live_counterpart_bitwise(case, live):
    b0, s = live["boundary"], live["snap"]
    owner = _owner(case, live)
    routing = _routing(live)
    qx, qy = up(s["qx"]), up(s["qy"])
    seen = []
    lineage, boundary, ctx = _recover(case, live, owner, routing=routing, qx_m2_s=qx, qy_m2_s=qy, before_publish=lambda *p: seen.append((owner.is_current, p[0].head)))
    assert seen == [(True, None)]  # the callback saw a PROPOSAL: the owner still current, no head installed
    assert not owner.is_current and lineage.head is boundary and type(boundary) is lc.Boundary and boundary in lc._RECORDS
    lc._expect(lineage, boundary, lc.Boundary)
    assert boundary.role == "boundary" and boundary.eligible_for_interevent and boundary.seq == 0 and boundary.cursor is None and boundary.pending_forcing is None and boundary.storm_match is None
    assert float(boundary.t_s).hex() == float(s["t_s"]).hex() == float(boundary.root.water_state.t_s).hex()
    root = boundary.root
    # --- soil: W / J / I are the recovered owner's objects and bit for bit the live counterpart's
    assert root.water_state is owner.state and root.history is owner.matrix_history and root.column is owner.column and root.matrix_op is owner.matrix_op and root.pref_op is None and root.vegetation is None
    assert same(root.water_state.water_m, b0.root.water_state.water_m) and same(root.history.wetting_m, b0.root.history.wetting_m)
    assert same(root.history.cumulative_intake_m, b0.root.history.cumulative_intake_m)
    assert np.asarray(root.host_depth).tobytes() == np.asarray(b0.root.host_depth).tobytes() and same(root.depth_m, b0.root.depth_m)
    assert np.asarray(root.host_active).tobytes() == np.asarray(b0.root.host_active).tobytes() and np.asarray(root.edges_host).tobytes() == np.asarray(b0.root.edges_host).tobytes()
    # --- surface: the ponded depth and the historical face fluxes are retained (private copies of the supplied fluxes)
    assert same(boundary.surface_depth_m, b0.surface_depth_m) and same(boundary.surface_depth_m, boundary.bed.water.depth_m) and host(boundary.surface_depth_m).tobytes() == s["h"].tobytes()
    assert same(boundary.qx_m2_s, b0.qx_m2_s) and same(boundary.qy_m2_s, b0.qy_m2_s) and boundary.qx_m2_s is not qx and boundary.qy_m2_s is not qy
    # --- routing: carried by identity, the actual generation, never rebuilt
    assert boundary.routing[0] is routing[0] and boundary.routing[1] is routing[1] and boundary.routing[2] is routing[2]
    assert boundary.routing[0].generation == b0.routing[0].generation and boundary.routing[0].topology_sha256 == b0.routing[0].topology_sha256
    assert same(boundary.routing[1], b0.routing[1])
    # --- bed: the very saved bed, untouched
    assert boundary.bed is live["bed"] and root.bed is live["bed"]
    # --- ledger: a NEW epoch at the real storage, zero flux counters, nothing fabricated
    led = boundary.ledger
    assert set(led) == set(lc._LEDGER_BASE) and all(led[k] == 0.0 for k in ("rain_m3", "drainage_m3", "outlet_export_m3", "bottom_export_m3", "surface_return_m3", "bound_m3"))
    assert led["n_occurrences"] == 0 and led["n_refreshes"] == 0 and led["storage0_m3"] > 0.0
    area = float(root.column.cell_area_m2)
    stored = float(fsl.floating_storage_m3(root.column, root.water_state, **case["quota"])) + float(host(cp.sum(boundary.surface_depth_m)).item()) * area
    assert float(led["storage0_m3"]).hex() == stored.hex()
    lc._balance_check(dict(led), stored)
    # --- provenance: closed lifecycle vocabulary, explicitly a legacy-recovery epoch; no restore token
    prov = boundary.provenance
    lc._check_provenance_cuda(dict(prov), root.source_witness)
    assert prov["property_basis"] == "initial_full" and prov["backend"] == "cuda" and prov["cold_content_hash"] is None and len(prov["execution_epoch"]) == 64
    rec = fbr.recovery_record(boundary)
    assert rec["kind"] == "legacy_physical_recovery" and rec["verified_checkpoint"] is False and rec["completion_token_reconstructed"] is False and rec["prefix_accounting_reconstructed"] is False
    assert rec["epoch"]["execution_epoch"] == prov["execution_epoch"] and "legacy_physical_recovery" in rec["epoch"]["preimage"] and rec["clock"]["t_s_hex"] == float(s["t_s"]).hex()
    assert rec["routing"] == dict(carried=True, rebuilt_from_current_terrain=False, topology_sha256=str(routing[0].topology_sha256), identity_sha256=str(routing[0].identity_sha256), generation=int(routing[0].generation))
    assert rec["physics"] == dict(time_integrated_s=0.0, commit_forced=False, rerouted=False, availability_changed=False, finalised=False, dried_or_reset=False)
    assert rec["ledger"]["storage0_m3_hex"] == float(led["storage0_m3"]).hex() and rec["owner"]["kind"] == "legacy_physical_recovery"
    assert fbr.recovery_record(b0) is None and fbr.recovery_record(object()) is None
    # --- the wind context is the genuine CUDA adapter's and describes the same static case
    assert type(ctx) is whc.WindContext and ctx in whc._CONTEXTS and ctx.source_witness == root.source_witness and ctx.config_sha256 == case["config"].sha256
    c0 = live["ctx"].record()
    r1 = ctx.record()
    assert {k: r1[k] for k in r1 if k != "source_witness"} == {k: c0[k] for k in c0 if k != "source_witness"}
    if case.get("live") is None:
        assert r1 == c0 and root.column.sha256 == b0.root.column.sha256 and float(led["storage0_m3"]).hex() == float(b0.ledger["storage0_m3"]).hex()
    # --- the owner is spent: neither path may use it again, and the old dry start stays a separate, unchanged entry
    with pytest.raises(REFUSALS):
        _recover(case, live, owner)
    with pytest.raises(REFUSALS):
        whc.start_wind_boundary(owner, live["bed"], case["event_factory"], bed_context=case["bed_context"], limits=case["limits"], batch_cells=case["batch_cells"], terrain_source=case["terrain_source"],
                                **case["quota"])


def test_unchanged_lifecycle_continues_from_the_recovered_boundary(case, live):
    """The recovered boundary is an ordinary accepted head: the UNCHANGED `begin_occurrence` builds the next native occurrence on the carried topology with depth, face fluxes and soil water carried bitwise."""
    owner = _owner(case, live)
    lineage, boundary, _ctx = _recover(case, live, owner)
    occ, state = lc.begin_occurrence(lineage, boundary, case["event_factory"], batch_cells=case["batch_cells"], **case["quota"])
    assert lineage.head is occ and state.topology is boundary.routing[0] and float(state.t_s).hex() == float(boundary.t_s).hex()
    assert same(state.hydraulic.depth_m, boundary.surface_depth_m) and same(state.hydraulic.qx_m2_s, boundary.qx_m2_s) and same(state.hydraulic.qy_m2_s, boundary.qy_m2_s)
    payload = occ.vertical.current_payload(state.hydraulic.soil_water_m)
    assert same(payload.state.water_m, live["boundary"].root.water_state.water_m) and same(payload.history.wetting_m, live["boundary"].root.history.wetting_m)
    assert occ.ledger["n_occurrences"] == 1 and occ.seq == 1


def test_real_clock_and_nonzero_fluxes_are_retained(case, live):
    """The accepted wind2 clock is carried exactly; when the live counterpart has non-zero face fluxes / ponding they are non-zero after recovery too (a zero would be the dry-start reset)."""
    s = live["snap"]
    # Reconciliation 20261222: the attestation binds the GENUINE live accepted clock, so the recovered clock is asserted
    # against that clock unconditionally (no skip). The literal wind2 constant is asserted when the harness supplies it.
    live_hex = float(live["boundary"].t_s).hex()
    owner = _owner(case, live)
    _lineage, boundary, _ctx = _recover(case, live, owner)
    assert float(boundary.t_s).hex() == live_hex == float(boundary.root.water_state.t_s).hex() == float(s["t_s"]).hex()
    if live_hex == rh.ACCEPTED_T_S.hex():
        assert float(boundary.t_s).hex() == "0x1.0b8e666666664p+14"
    assert host(boundary.qx_m2_s).tobytes() == s["qx"].tobytes() and host(boundary.qy_m2_s).tobytes() == s["qy"].tobytes() and host(boundary.surface_depth_m).tobytes() == s["h"].tobytes()
    assert int(np.count_nonzero(host(boundary.qx_m2_s))) == int(np.count_nonzero(s["qx"])) and int(np.count_nonzero(host(boundary.surface_depth_m))) == int(np.count_nonzero(s["h"]))
    if case.get("live") is not None:
        assert np.any(s["h"] != 0.0), "the harness' live boundary is expected to carry ponded water"


def _other_generation_routing(live):
    topology, _held, datum = live["boundary"].routing
    return (dataclasses.replace(topology, generation=int(topology.generation) + 1), up(live["snap"]["held"]), datum)


def _tampered_held(case, live):
    topology, _held, datum = live["boundary"].routing
    held = live["snap"]["held"].copy()
    cell = np.argwhere(np.asarray(case["active_mask"]))[0]
    held[cell[0], cell[1]] += 1.0e-3
    return (topology, up(held), datum)


def _raise(*_proposal):
    raise RuntimeError("coordinator refused")


def _mutate_flux(_lineage, boundary, _ctx):
    boundary.qx_m2_s[...] += 1.0


BOUNDARY_REFUSED = {
    "routing_not_a_triple": lambda c, l: dict(routing=l["boundary"].routing[:2]),
    "routing_host_held_source": lambda c, l: dict(routing=(l["boundary"].routing[0], l["snap"]["held"], l["boundary"].routing[2])),
    "routing_datum_wrong_type": lambda c, l: dict(routing=(l["boundary"].routing[0], up(l["snap"]["held"]), object())),
    "routing_relabelled_generation": lambda c, l: dict(routing=_other_generation_routing(l), event_factory=lambda v, _t=None: c["event_factory"](v, l["boundary"].routing[0])),
    "routing_held_source_tampered": lambda c, l: dict(routing=_tampered_held(c, l)),
    "qx_host_array": lambda c, l: dict(qx_m2_s=l["snap"]["qx"]),
    "qx_wrong_shape": lambda c, l: dict(qx_m2_s=up(l["snap"]["qx"][:, :-1])),
    "qy_float32": lambda c, l: dict(qy_m2_s=up(l["snap"]["qy"].astype(np.float32))),
    "qy_nan": lambda c, l: dict(qy_m2_s=up(_poke(l["snap"]["qy"], (0, 0), np.nan))),
    "limits_missing": lambda c, l: dict(limits=None),
    "limits_too_few_cells": lambda c, l: dict(limits=dataclasses.replace(c["limits"], max_cells=1)),
    "limits_scan_bytes": lambda c, l: dict(limits=dataclasses.replace(c["limits"], max_scan_bytes=1)),
    "batch_above_limit": lambda c, l: dict(batch_cells=c["limits"].max_batch_cells + 1),
    "device_reader_missing": lambda c, l: dict(available_bytes_fn=None),
    "host_reader_missing": lambda c, l: dict(host_available_bytes_fn=None),
    "device_cap_missing": lambda c, l: dict(memory_budget_bytes=None),
    "device_reader_reports_nothing": lambda c, l: dict(available_bytes_fn=lambda: 0),
    "host_reader_reports_nothing": lambda c, l: dict(host_available_bytes_fn=lambda: 0),
    "bed_context_wrong_type": lambda c, l: dict(bed_context=object()),
    "bed_not_a_bed_state": lambda c, l: dict(bed=c["native_bed"]),
    "factory_not_native_event": lambda c, l: dict(event_factory=lambda v, t=None: object()),
    "before_publish_not_callable": lambda c, l: dict(before_publish=3),
    "before_publish_raises": lambda c, l: dict(before_publish=_raise),
    "before_publish_mutates_proposal": lambda c, l: dict(before_publish=_mutate_flux),
}


@pytest.mark.parametrize("name", sorted(BOUNDARY_REFUSED))
def test_boundary_refusal_keeps_the_truthful_owner(case, live, name):
    s = live["snap"]
    owner = _owner(case, live)
    with pytest.raises((*REFUSALS, RuntimeError)):
        _recover(case, live, owner, **BOUNDARY_REFUSED[name](case, live))
    assert owner.is_current and nfs.native_recovery_record(owner) is not None  # the owner stays the ONE truthful authority, unchanged and retryable
    assert host(owner.state.water_m).tobytes() == s["W"].tobytes() and host(owner.matrix_history.wetting_m).tobytes() == s["J"].tobytes()
    assert host(live["bed"].water.depth_m).tobytes() == s["h"].tobytes()  # the bed was not dried or changed
    lineage, boundary, _ctx = _recover(case, live, owner)  # the same owner then publishes normally
    assert lineage.head is boundary and not owner.is_current and fbr.recovery_record(boundary) is not None


def test_non_recovery_and_stale_owners_are_refused(case, live):
    if case.get("live") is not None:
        pytest.skip("the cold-owner refusal needs a bed valid at clock 0.0 (the harness bed without a live boundary)")
    q = case["quota"]
    cold = nfs.initialize_native_floating_soil(case["native_bed"], case["config"], initial_relative_saturation=0.6, batch_cells=case["batch_cells"], **q)
    with pytest.raises(REFUSALS):  # a cold-initialized owner starts through the ordinary lifecycle, never through the recovery
        _recover(case, live, cold)
    assert cold.is_current
    nfs.retire_native_owner_to_lineage(cold)
    owner = _owner(case, live)
    nfs.retire_native_owner_to_lineage(owner)
    with pytest.raises(REFUSALS):
        _recover(case, live, owner)


def test_terrain_pairing_is_enforced(case, live):
    owner = _owner(case, live)
    wrong = object() if case["terrain_source"] is None else None  # a terrain-free context refuses a source; a terrain context requires its sealed source
    with pytest.raises(REFUSALS):
        _recover(case, live, owner, terrain_source=wrong)
    assert owner.is_current
    nfs.retire_native_owner_to_lineage(owner)


def test_old_dry_start_and_context_restore_are_unchanged(case, live):
    """The historical entries keep their behaviour: the dry start still refuses a retired owner and the CUDA context restore still refuses outright."""
    with pytest.raises(wh.WindHandoffError):
        whc.restore_wind_context(live["boundary"], case["bed_context"], live["ctx"].record())
    assert "recover_accepted_boundary_cuda" not in whc.__all__ and "start_wind_boundary" in whc.__all__


def test_saved_state_seeds_require_authenticated_acceptance(case, live):
    owner = _owner(case, live)
    with pytest.raises(REFUSALS, match='evidence'):
        _recover(case, live, owner, accepted_evidence_sha256='0' * 64)
    assert owner.is_current
    lineage, boundary, _ = _recover(case, live, owner)
    assert lineage.head is boundary and not owner.is_current
