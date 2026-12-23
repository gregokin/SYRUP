"""N2 tests of the accepted-boundary checkpoint profile (`maple_syrup.floating_boundary_checkpoint_cuda`). AUTHOR-WRITTEN, NOT RUN (source-only workspace); Root executes them.

PART A (host only; needs the importable `maple_syrup` + `maple` packages, no CuPy, no device): closed vocabulary, strict manifest parsing, every metadata refusal, the no-GPU refusal, the unchanged old refusals.

PART B (real GPU; skipped with a stated reason otherwise): a LIVE accepted boundary is needed. This workspace holds no case builder (the MAPLE case compiler and the paired runner are not in it), so the live case comes
from Root's harness through ONE documented hook:

    MAPLE_SYRUP_BOUNDARY_FIXTURE="package.module:callable"

`callable(kind)` builds, on every call, a NEW, independent, deterministic live accepted boundary on the current CUDA device and returns a dict with exactly these keys:
    lineage            FloatingEventLineage whose head is a complete bare Dense CUDA Boundary
    factory            factory(vertical, carried_topology) -> PondEvent (the caller's static recipe)
    identity           JSON identity dict
    original_topology  the genuine generation-0 PondTopology
    wind_context       the live genuine CUDA WindContext
    bed_context        the original static BedContext (terrain owners resident on the device)
    closure_history    list of the native close_uphill_boundary_outlets receipts so far ([] when none)
    terrain_source     the DenseCudaSource association or None
    device_id          int
    quota              dict(available_bytes_fn, host_available_bytes_fn, reserve_bytes, host_reserve_bytes, memory_budget_bytes, host_memory_budget_bytes)
    advance            optional callable(lineage, head) -> None running the NEXT native event to its accepted boundary (deterministic); None when not offered
`kind` is "plain" or "supplied_final_closed" (a `property_mode="supplied_final"` config under the fixed exterior-face opt-in with at least one closed outlet); a harness that cannot build a kind raises
NotImplementedError and the tests of that kind are skipped with that reason.
"""
from __future__ import annotations

import copy
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from maple_syrup import floating_boundary_checkpoint_cuda as fbc
from maple_syrup import floating_event_lifecycle as lc
from maple_syrup import pond_checkpoint as pc

SRC = Path(fbc.__file__).resolve().parent
WITNESS = "a" * 64
SHA = {c: c * 64 for c in "bcdef0123456789"}
IDENT = {"case": "synthetic", "n": 1}
FAKE_SOURCE = {"maple_syrup_tree_sha256": "1" * 64, "maple_syrup_n_files": 3, "maple_package_sha256": "2" * 64, "algorithm": "test"}
FAKE_KERNEL = {"common_abi_sha256": "3" * 64, "fsl_resident_source_sha256": "4" * 64, "fmc_source_sha256": "5" * 64, "fpc_source_sha256": "6" * 64}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# PART A: host-only
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _closure_receipt(faces, gen):
    from maple_syrup import floating_boundary_outlets as fbo

    return {"policy": fbo.POLICY, "changed": bool(faces), "reason": "outlet_compatibility", "time_s_hex": (10.5).hex(), "closed_faces": [list(f) for f in faces], "generation_before": gen,
            "generation_after": gen + (1 if faces else 0), "topology_before": SHA["b"], "topology_after": SHA["c"], "source_before": SHA["d"], "source_after": SHA["e"]}


def _synthetic(tmp_path, monkeypatch, *, mutate=None, name="ckpt"):
    """A structurally valid published directory with tiny arrays (2 x 2 cells, 2 layers, 2 classes, 3 voxels). Returns `(path, sealed_manifest)`; the source pair and kernel descriptor are pinned by monkeypatch."""
    from maple_syrup import native_floating_soil as nfs

    monkeypatch.setattr(fbc, "_source_pair", lambda: dict(FAKE_SOURCE))
    monkeypatch.setattr(fbc, "_kernel", lambda: dict(FAKE_KERNEL))
    ny, nx, L, K, V = 2, 2, 2, 2, 3
    N = ny * nx
    t = 68582.25
    outlets0 = [[0, 0, -1, 0], [0, 1, -1, 0]]
    current = {"shape": [ny, nx], "dx_m_hex": (1.0).hex(), "nodata_hex": None, "outlets": [outlets0[0]], "exterior_hex": [(-1.0).hex()], "generation": 2, "identity_sha256": SHA["b"], "source_sha256": SHA["c"],
               "topology_sha256": SHA["d"], "n_closed_components": 0}
    original = {"generation": 0, "identity_sha256": SHA["e"], "source_sha256": SHA["f"], "topology_sha256": SHA["0"], "outlets": outlets0, "exterior_hex": [(-1.0).hex(), (-2.0).hex()]}
    scal = {k: (0.25).hex() for k in fbc._CFG_SCALARS}
    scal["matrix_conductivity_m_s"] = None
    meta = {
        "dims": {"ny": ny, "nx": nx, "n_cells": N, "n_layers": L, "n_classes": K, "n_voxels": V},
        "config": {"sha256": SHA["1"], "property_mode": "supplied_final", "matrix_conductivity_mode": "texture_ks", "bottom_drainage": "open", "backend": "cuda", "scalars": scal,
                   "overrides": sorted(nfs.SUPPLIED_FINAL_OVERRIDES)},
        "root": {"column_sha256": SHA["2"], "matrix_op_sha256": SHA["3"], "mask_sha256": SHA["4"], "edges_sha256": SHA["5"], "generation": 3, "source_witness": WITNESS, "layouts": fbc._native_layouts(L),
                 "op_layouts": fbc._native_op_layouts(True), "has_ks": True, "cell_area_m2_hex": (1.0).hex(), "soil_t_s_hex": t.hex(), "diffusion_mode": "constant"},
        "bed": {"holders": {"voxel_column": {"type": "VoxelColumnState", "arrays": {"mass_kg": "vox__mass_kg"}, "scalars": {}},
                            "active_layer": {"type": "ActiveLayerState", "arrays": {"mass_kg": "act__mass_kg"}, "scalars": {}},
                            "sediment_availability": {"type": "SedimentAvailabilityState", "arrays": {"available_mass_kg": "avl__available_mass_kg"}, "scalars": {"flag": {"bool": True}}},
                            "water": {"type": "WaterState", "arrays": {"depth_m": "wat__depth_m", "mobile_mass_by_cell_class_kg": "wat__mobile_mass_by_cell_class_kg"}, "scalars": {}}},
                "native": {"ledger": {"type": "SedimentLedgerState", "fields": {"pending_bed_mass_change_kg": {"array": "native_0000"}, "largest_residual_kg": 0.0}},
                           "committed_topography": {"type": "CommittedTopographyState", "fields": {"reference_elevation_m": {"array": "native_0001"}, "last_commit_time_s": t, "commit_count": 7}}},
                "commit": {"last_commit_time_s_hex": t.hex(), "commit_count": 7}, "voxel_shape": [ny, nx, V, K]},
        "routing": {"current": current, "original": original, "closure_history": [_closure_receipt([outlets0[1]], 0)], "closed_faces": [outlets0[1]]},
        "head": {"record": {"seq": 9, "t_s": t, "ledger": {"storage0_m3": 1.5}, "provenance": {"cold_anchor_witness": WITNESS}, "cursor": None}, "role": "boundary", "t_s_hex": t.hex()},
        "wind_context": {"record": {"schema": "maple_syrup.floating_wind_context.cuda.v1", "shape": [ny, nx], "n_classes": K, "descriptor_sha256": SHA["6"], "source_witness": WITNESS, "config_sha256": SHA["1"],
                                    "representation": "dense", "backend": "cuda", "device_id": 0}},
    }
    bed = {"vox__mass_kg": np.zeros((ny, nx, V, K)), "act__mass_kg": np.zeros((ny, nx, K)), "avl__available_mass_kg": np.zeros((ny, nx, K)), "wat__depth_m": np.zeros((ny, nx)),
           "wat__mobile_mass_by_cell_class_kg": np.zeros((ny, nx, K)), "native_0000": np.zeros((ny, nx, K)), "native_0001": np.zeros((ny, nx))}
    state = {}
    for key, (shape, dtype) in fbc._state_specs(meta).items():
        state[key] = np.zeros(tuple(n if n is not None else N for n in shape), dtype=np.dtype(dtype))
    if mutate is not None:
        mutate(meta, bed, state)
    root = tmp_path / name
    root.mkdir()
    np.savez(root / fbc.BED_NAME, **bed)
    np.savez(root / fbc.STATE_NAME, **state)
    tables = {fbc.BED_NAME: fbc._table_of(bed), fbc.STATE_NAME: fbc._table_of(state)}
    payload = sum(a.nbytes for a in bed.values()) + sum(a.nbytes for a in state.values())
    manifest = {"profile": fbc.PROFILE, "schema": fbc.SCHEMA, "identity": dict(IDENT), "source": dict(FAKE_SOURCE), "kernel": dict(FAKE_KERNEL),
                "runtime": {"cupy": "0.0", "cuda_runtime": 1, "device_name": "none", "compute_capability": "0"}, "array_backend": "cupy", "hydraulic_backend": "cuda", "bed_storage": "dense", **meta,
                "arrays": tables, "files": fbc._file_table(root, 1 << 30),
                "receipt": {"schema": fbc.RECEIPT_SCHEMA, "profile": fbc.PROFILE, "kind": "accepted_boundary", "n_arrays": len(bed) + len(state), "payload_bytes": payload, "admitted_device_bytes": 1,
                            "admitted_host_bytes": 1, "batch_cells": 64, "transfers": {"host_to_device_bytes": 0}, "scope": fbc.SCOPE}}
    sealed = pc._seal_manifest(manifest)
    (root / fbc.MANIFEST_NAME).write_text(pc._json_dumps(sealed), encoding="utf-8")
    return root, sealed


def _reseal(root, sealed, change):
    data = copy.deepcopy(sealed)
    change(data)
    data = pc._seal_manifest(data)
    (root / fbc.MANIFEST_NAME).write_text(pc._json_dumps(data), encoding="utf-8")
    return data


def test_module_import_never_imports_cupy():
    code = "import sys; import maple_syrup.floating_boundary_checkpoint_cuda, maple_syrup.floating_wind_handoff_cuda, maple_syrup.floating_event_lifecycle; sys.exit(1 if 'cupy' in sys.modules else 0)"
    import subprocess

    bootstrap = "import sys; sys.path[:0]=" + repr(sys.path) + "; "
    assert subprocess.run([sys.executable, "-I", "-B", "-c", bootstrap + code], check=False).returncode == 0


def test_closed_vocabulary_and_new_names_only():
    assert fbc.PROFILE == "maple-syrup-accepted-boundary-checkpoint/1-cuda" and fbc.RECEIPT_SCHEMA == "maple_syrup.accepted_boundary_checkpoint_receipt.cuda.v1"
    assert fbc.MANIFEST_KEYS == fbc.IMAGE_KEYS | {"profile", "schema", "identity", "source", "kernel", "runtime", "array_backend", "hydraulic_backend", "bed_storage", "arrays", "files", "receipt", "manifest_sha256"}
    assert fbc.RECEIPT_KEYS == {"schema", "profile", "kind", "n_arrays", "payload_bytes", "admitted_device_bytes", "admitted_host_bytes", "batch_cells", "transfers", "scope"}
    from maple_syrup import floating_checkpoint_cuda as fcc
    from maple_syrup import floating_lifecycle_checkpoint_cuda as flcc

    assert fbc.PROFILE not in (flcc.PROFILE, fcc.GPU_PROFILE, fcc.CONT_GPU_PROFILE) and fbc.MANIFEST_NAME != flcc.MANIFEST_NAME
    for name in ("AcceptedBoundaryParts", "capture_accepted_boundary_parts", "restore_accepted_boundary_lineage"):
        assert name in lc.__all__ and hasattr(lc, name)


def test_old_refusals_and_guards_are_untouched():
    """The new capability disables no old guard: the old wind-context restore still refuses with its exact string and the old profiles' supplied_final / outlet-identity refusals are still in their sources."""
    from maple_syrup import floating_wind_handoff_cuda as whc

    with pytest.raises(whc.WindHandoffError, match="combined Dense CUDA wind context restore requires separate qualification"):
        whc.restore_wind_context(object(), object(), {})
    assert "supplied_final property mode is unqualified for CUDA floating pond checkpoint save/reload" in (SRC / "floating_checkpoint_cuda.py").read_text()
    assert "the /1 and /2 held-context records represent only the texture property mode" in (SRC / "floating_held_context.py").read_text()
    text = (SRC / "floating_boundary_checkpoint_cuda.py").read_text()
    for forbidden in ("verified_restore(", "stage_restored_head(", "install_restored_head(", "VerifiedFloatingInputsCuda(", "start_wind_boundary(", "._head =", "_minting()"):
        assert forbidden not in text, forbidden  # the codec mints nothing and forges no token: only the owning lifecycle / wind factories do
    assert "floating_boundary_checkpoint_cuda" not in (SRC / "floating_lifecycle_checkpoint_cuda.py").read_text()


def test_quota_batch_and_limit_are_explicit():
    ok = dict(available_bytes_fn=lambda: 1, reserve_bytes=0, host_available_bytes_fn=lambda: 1, host_reserve_bytes=0, memory_budget_bytes=1, host_memory_budget_bytes=1)
    assert set(fbc._quota(**ok)) == set(ok)
    for bad in ({"available_bytes_fn": None}, {"host_available_bytes_fn": None}, {"memory_budget_bytes": None}, {"host_memory_budget_bytes": 0}, {"memory_budget_bytes": True}, {"reserve_bytes": -1},
                {"host_reserve_bytes": 1.0}):
        with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
            fbc._quota(**{**ok, **bad})
    for bad in (0, True, 1.0, fbc.MAX_BATCH_CELLS + 1):
        with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
            fbc._batch(bad)
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
        fbc._limit(0)


def test_closure_history_vocabulary():
    assert fbc._closure_records([]) == []
    good = [_closure_receipt([], 0), _closure_receipt([(0, 1, -1, 0)], 0), _closure_receipt([(3, 0, 0, -1)], 4)]
    assert [r["closed_faces"] for r in fbc._closure_records(good)] == [[], [[0, 1, -1, 0]], [[3, 0, 0, -1]]]
    bad_policy = dict(good[1], policy="reopen")
    bad_changed = dict(good[1], changed=False)
    bad_gen = dict(good[1], generation_after=5)
    missing = {k: v for k, v in good[1].items() if k != "source_after"}
    for bad in ("x", [1], [bad_policy], [bad_changed], [bad_gen], [missing], [good[2], good[1]]):
        with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
            fbc._closure_records(bad)


def test_scalar_and_native_reference_grammar():
    for v in (None, True, 7, -0.0, 1e-300, "x"):
        got = fbc._scalar_dec(json.loads(json.dumps(fbc._scalar_enc(v, "f"))), "f")
        assert type(got) is type(v) and (got == v) and (not isinstance(v, float) or got.hex() == v.hex())
    for bad in (float("nan"), [1], {"a": 1}):
        with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
            fbc._scalar_enc(bad, "f")
    for bad in ({"int": True}, {"float_hex": "1.0"}, {"none": False}, {"int": 1, "bool": True}, 5):
        with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
            fbc._scalar_dec(bad, "f")
    refs: list = []
    fbc._native_refs({"type": "T", "fields": {"a": {"array": "native_0000"}, "b": {"tuple": [{"array": "native_0001"}, 3]}, "c": {"dict": {"array": {"list": []}}}, "d": 1.5}}, refs)
    assert refs == ["native_0000", "native_0001"]
    for bad in ({"array": "../x"}, {"zip": []}, [1]):
        with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
            fbc._native_refs(bad, [])


def test_manifest_reads_and_is_closed(tmp_path, monkeypatch):
    root, sealed = _synthetic(tmp_path, monkeypatch)
    got = fbc.read_accepted_boundary_manifest(root, IDENT, sealed["manifest_sha256"])
    assert got == sealed and set(got) == fbc.MANIFEST_KEYS
    assert got["config"]["property_mode"] == "supplied_final" and got["routing"]["closed_faces"] == [[0, 1, -1, 0]] and got["bed"]["commit"]["commit_count"] == 7


def test_expected_digest_is_required_and_exact(tmp_path, monkeypatch):
    root, sealed = _synthetic(tmp_path, monkeypatch)
    for bad in (None, "0" * 64, sealed["manifest_sha256"].upper(), sealed["manifest_sha256"][:-1]):
        with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
            fbc.read_accepted_boundary_manifest(root, IDENT, bad)
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="identity"):
        fbc.read_accepted_boundary_manifest(root, {"case": "other"}, sealed["manifest_sha256"])


def test_modified_and_resealed_manifests_are_refused(tmp_path, monkeypatch):
    root, sealed = _synthetic(tmp_path, monkeypatch)
    seal = sealed["manifest_sha256"]
    text = (root / fbc.MANIFEST_NAME).read_text().replace('"seq":9', '"seq":8')
    (root / fbc.MANIFEST_NAME).write_text(text)
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="hash mismatch"):
        fbc.read_accepted_boundary_manifest(root, IDENT, seal)
    resealed = _reseal(root, sealed, lambda d: d["head"]["record"].__setitem__("seq", 8))
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="EXPECTED digest"):
        fbc.read_accepted_boundary_manifest(root, IDENT, seal)
    assert fbc.read_accepted_boundary_manifest(root, IDENT, resealed["manifest_sha256"])["head"]["record"]["seq"] == 8  # only the holder of the NEW digest can read a re-sealed file


def _drop(*path):
    def change(d):
        node = d
        for k in path[:-1]:
            node = node[k]
        del node[path[-1]]
    return change


def _set(value, *path):
    def change(d):
        node = d
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = value
    return change


MANIFEST_REFUSALS = [
    ("unknown top-level key", _set(1, "extra")), ("missing receipt", _drop("receipt")), ("other profile", _set("maple-syrup-floating-lifecycle-checkpoint/2-cuda", "profile")),
    ("other schema", _set("x", "schema")), ("source pair", _set("9" * 64, "source", "maple_syrup_tree_sha256")), ("maple package", _set("9" * 64, "source", "maple_package_sha256")),
    ("kernel ABI", _set("9" * 64, "kernel", "common_abi_sha256")), ("cpu backend", _set("numpy", "array_backend")), ("windowed", _set("windowed", "bed_storage")),
    ("pending recession", _set("pending_recession", "head", "role")), ("cursor", _set({"pending": None}, "head", "record", "cursor")), ("clock", _set((1.0).hex(), "head", "t_s_hex")),
    ("soil clock", _set((1.0).hex(), "root", "soil_t_s_hex")), ("provenance anchor", _set("z" * 64, "head", "record", "provenance", "cold_anchor_witness")),
    ("receipt key", _set(1, "receipt", "extra")), ("receipt schema", _set("x", "receipt", "schema")), ("receipt bytes", _set(1, "receipt", "payload_bytes")),
    ("root layouts", _set("scalar", "root", "layouts", "theta_field_capacity")), ("geometry-view mode", _set("tietjen_donor_depth", "root", "diffusion_mode")),
    ("vegetation law", _set("cell", "root", "op_layouts", "vegetation_factor")), ("ks flag", _set(False, "root", "has_ks")), ("property mode", _set("fancy", "config", "property_mode")),
    ("supplied overrides", _set(["theta_33_override"], "config", "overrides")), ("config scalar", _set(None, "config", "scalars", "theta_residual")),
    ("original generation", _set(1, "routing", "original", "generation")), ("reopened face", _set([[0, 0, -1, 0], [1, 1, 1, 0]], "routing", "current", "outlets")),
    ("exterior moved", _set([(-1.5).hex()], "routing", "current", "exterior_hex")), ("closed faces", _set([], "routing", "closed_faces")), ("closure history", _set([], "routing", "closure_history")),
    ("exterior opt-in", _set(None, "routing", "current", "exterior_hex")), ("wind device type", _set("0", "wind_context", "record", "device_id")),
    ("wind config", _set("9" * 64, "wind_context", "record", "config_sha256")), ("wind witness", _set("9" * 64, "wind_context", "record", "source_witness")),
    ("dims", _set(5, "dims", "n_cells")), ("voxel shape", _set([2, 2, 4, 2], "bed", "voxel_shape")), ("holder type", _set("Other", "bed", "holders", "water", "type")),
    ("holder array name", _set("wat__other", "bed", "holders", "water", "arrays", "depth_m")), ("commit count", _set(-1, "bed", "commit", "commit_count")),
    ("file size", _set(1, "files", fbc.BED_NAME, "size")), ("file key", _set(1, "files", "third.npz")), ("table dtype", _set("<f4", "arrays", fbc.STATE_NAME, "fl_water", "dtype")),
    ("table shape", _set([3, 4], "arrays", fbc.STATE_NAME, "fl_water", "shape")), ("table extra", _set({"dtype": "<f8", "shape": [1]}, "arrays", fbc.STATE_NAME, "extra")),
    ("table object dtype", _set("|O", "arrays", fbc.BED_NAME, "native_0000", "dtype")), ("native reference", _set({"array": "native_0009"}, "bed", "native", "ledger", "fields", "pending_bed_mass_change_kg")),
    ("runtime key", _set(1, "runtime", "extra")),
]


@pytest.mark.parametrize(("label", "change"), MANIFEST_REFUSALS, ids=[m[0] for m in MANIFEST_REFUSALS])
def test_manifest_metadata_refusals(tmp_path, monkeypatch, label, change):
    """Each tampering is RE-SEALED and read with its own new digest, so the refusal comes from the closed vocabulary itself, never merely from the seal."""
    root, sealed = _synthetic(tmp_path, monkeypatch)
    data = _reseal(root, sealed, change)
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
        fbc.read_accepted_boundary_manifest(root, IDENT, data["manifest_sha256"])


def test_directory_layout_and_bounds(tmp_path, monkeypatch):
    root, sealed = _synthetic(tmp_path, monkeypatch)
    seal = sealed["manifest_sha256"]
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="max_bytes"):
        fbc.read_accepted_boundary_manifest(root, IDENT, seal, max_bytes=64)
    (root / "stray.txt").write_text("x")
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="exactly"):
        fbc.read_accepted_boundary_manifest(root, IDENT, seal)
    (root / "stray.txt").unlink()
    link = tmp_path / "link"
    link.symlink_to(root, target_is_directory=True)
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="plain directory"):
        fbc.read_accepted_boundary_manifest(link, IDENT, seal)
    (root / fbc.MANIFEST_NAME).write_text('{"profile": 1, "profile": 2}')
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="strict JSON"):
        fbc.read_accepted_boundary_manifest(root, IDENT, seal)
    (root / fbc.MANIFEST_NAME).write_text('{"a": NaN}')
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="strict JSON"):
        fbc.read_accepted_boundary_manifest(root, IDENT, seal)


def test_archive_audits_refuse_before_expansion(tmp_path, monkeypatch):
    """The reader's archive stage on its own: a compressed member, an undeclared member, a header lying about its shape and a non-finite payload are all refused."""
    import zipfile

    root, sealed = _synthetic(tmp_path, monkeypatch)
    table = sealed["arrays"][fbc.STATE_NAME]
    good = fbc._read_arrays(root / fbc.STATE_NAME, table, 1 << 30, 0, ())
    assert set(good) == set(table) and all(good[k].dtype.str == table[k]["dtype"] and list(good[k].shape) == table[k]["shape"] for k in table)
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
        fbc._read_arrays(root / fbc.STATE_NAME, table, 16, 0, ())  # bounded uncompressed bytes from the central directory
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
        fbc._read_arrays(root / fbc.STATE_NAME, {k: v for k, v in table.items() if k != "fl_water"}, 1 << 30, 0, ())
    packed = tmp_path / "packed.npz"
    np.savez_compressed(packed, **good)
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
        fbc._read_arrays(packed, table, 1 << 30, 0, ())
    extra = tmp_path / "extra.npz"
    np.savez(extra, **good)
    with zipfile.ZipFile(extra, "a") as z:
        z.writestr("evil.txt", "x")
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
        fbc._read_arrays(extra, table, 1 << 30, 0, ())
    bad = dict(good)
    bad["fl_water"] = np.full_like(good["fl_water"], np.nan)
    nan = tmp_path / "nan.npz"
    np.savez(nan, **bad)
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="non-finite"):
        fbc._read_arrays(nan, table, 1 << 30, 0, ())


def test_no_gpu_is_a_typed_refusal_before_any_path_or_reader(tmp_path, monkeypatch):
    from maple_syrup import soil_water_remap_cuda as rc

    def no_cuda():
        raise RuntimeError("no CUDA device in this process")

    monkeypatch.setattr(rc, "require_cuda", no_cuda)
    calls = []

    def reader():
        calls.append(1)
        return 1 << 40

    q = dict(available_bytes_fn=reader, host_available_bytes_fn=reader, memory_budget_bytes=1 << 30, host_memory_budget_bytes=1 << 30)
    missing = tmp_path / "does_not_exist"
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="device gate refused"):
        fbc.load_accepted_boundary_checkpoint_cuda(missing, lambda v, t: None, IDENT, "0" * 64, original_topology=object(), bed_context=object(), terrain_source=None, expected_device_id=0, **q)
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="device gate refused"):
        fbc.accepted_boundary_load_need_bytes_cuda(missing, IDENT, "0" * 64, expected_device_id=0, **q)
    assert calls == [] and not missing.exists()  # the gate precedes every reader and the path


def test_strict_arguments_precede_the_gate(tmp_path):
    q = dict(available_bytes_fn=lambda: 1, host_available_bytes_fn=lambda: 1, memory_budget_bytes=1, host_memory_budget_bytes=1)
    kw = dict(original_topology=object(), bed_context=object(), terrain_source=None, expected_device_id=0)
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="factory"):
        fbc.load_accepted_boundary_checkpoint_cuda(tmp_path, None, IDENT, "0" * 64, **kw, **q)
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="REQUIRED"):
        fbc.load_accepted_boundary_checkpoint_cuda(tmp_path, lambda v, t: None, IDENT, None, **kw, **q)
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="expected_device_id"):
        fbc.load_accepted_boundary_checkpoint_cuda(tmp_path, lambda v, t: None, IDENT, "0" * 64, **{**kw, "expected_device_id": True}, **q)
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="budget"):
        fbc.load_accepted_boundary_checkpoint_cuda(tmp_path, lambda v, t: None, IDENT, "0" * 64, **kw, **{**q, "memory_budget_bytes": None})
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="identity"):
        fbc.load_accepted_boundary_checkpoint_cuda(tmp_path, lambda v, t: None, {1: 2}, "0" * 64, **kw, **q)


def test_save_refuses_a_head_that_is_not_a_boundary_before_any_device_work(tmp_path, monkeypatch):
    from maple_syrup import soil_water_remap_cuda as rc

    monkeypatch.setattr(rc, "require_cuda", lambda: (_ for _ in ()).throw(AssertionError("the device must not be touched")))
    q = dict(available_bytes_fn=lambda: 1 << 40, host_available_bytes_fn=lambda: 1 << 40, memory_budget_bytes=1 << 30, host_memory_budget_bytes=1 << 30)
    empty = lc.FloatingEventLineage()
    target = tmp_path / "out"
    for lineage in (empty, object()):
        with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
            fbc.save_accepted_boundary_checkpoint_cuda(target, lineage, lambda v, t: None, IDENT, original_topology=object(), wind_context=object(), closure_history=[], terrain_source=None, **q)
    assert empty.head is None and not target.exists() and list(tmp_path.iterdir()) == []
    with pytest.raises(lc.LifecycleError):
        lc.capture_accepted_boundary_parts(empty)
    with pytest.raises(lc.LifecycleError):
        lc.restore_accepted_boundary_lineage(object(), lambda v, t: None, available_bytes_fn=lambda: 1, host_available_bytes_fn=lambda: 1, memory_budget_bytes=1, host_memory_budget_bytes=1)
    with pytest.raises(lc.LifecycleError):
        lc.AcceptedBoundaryParts  # noqa: B018  (the transparent parts are a plain record ...)
        lc.Boundary("boundary", None, None, None, None, None, (), 0.0, {}, {}, 0)  # ... while a Boundary still cannot be constructed directly


def test_need_model_is_monotone_pure_arithmetic(tmp_path, monkeypatch):
    _root, sealed = _synthetic(tmp_path, monkeypatch)
    d0, h0 = fbc._need_bytes(sealed, 1000, 2000, 500, 64, 0, load=True)
    d1, h1 = fbc._need_bytes(sealed, 2000, 2000, 500, 64, 0, load=True)
    ds, hs = fbc._need_bytes(sealed, 1000, 2000, 500, 64, 0, load=False)
    assert d1 - d0 == 1000 and h1 - h0 == 3000 and ds < d0 and hs == h0 and all(type(x) is int and x > 0 for x in (d0, h0, ds, hs))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# PART B: a real device and a live accepted boundary (Root's harness hook; see the module docstring)
# ---------------------------------------------------------------------------------------------------------------------------------------------
CASE_KEYS = {"lineage", "factory", "identity", "original_topology", "wind_context", "bed_context", "closure_history", "terrain_source", "device_id", "quota", "advance"}


def _hook():
    spec = os.environ.get("MAPLE_SYRUP_BOUNDARY_FIXTURE")
    if not spec:
        pytest.skip("no live accepted-boundary harness: set MAPLE_SYRUP_BOUNDARY_FIXTURE='module:callable' (contract in this file's docstring)")
    try:
        from maple.core.backend import cuda_device_count, cupy_module
    except ImportError as exc:
        pytest.skip(f"maple backend probes unavailable: {exc}")
    if cupy_module() is None or cuda_device_count() < 1:
        pytest.skip("no CuPy / CUDA device in this process")
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def _case(kind="plain"):
    try:
        case = _hook()(kind)
    except NotImplementedError as exc:
        pytest.skip(f"the harness does not build the {kind!r} case: {exc}")
    assert set(case) == CASE_KEYS, sorted(set(case) ^ CASE_KEYS)
    return case


def _save(case, path, **over):
    kw = dict(original_topology=case["original_topology"], wind_context=case["wind_context"], closure_history=case["closure_history"], terrain_source=case["terrain_source"], **case["quota"])
    kw.update(over)
    return fbc.save_accepted_boundary_checkpoint_cuda(path, over.pop("lineage", None) or case["lineage"], case["factory"], case["identity"], **{k: v for k, v in kw.items() if k != "lineage"})


def _load(case, path, seal, **over):
    kw = dict(original_topology=case["original_topology"], bed_context=case["bed_context"], terrain_source=case["terrain_source"], expected_device_id=case["device_id"], **case["quota"])
    identity = over.pop("identity", case["identity"])
    kw.update(over)
    return fbc.load_accepted_boundary_checkpoint_cuda(path, case["factory"], identity, seal, **kw)


def _image(case, lineage, closure=None):
    return fbc.capture_accepted_boundary_image_cuda(lineage, case["factory"], original_topology=case["original_topology"], wind_context=case["wind_context"],
                                                    closure_history=case["closure_history"] if closure is None else closure, terrain_source=case["terrain_source"], **case["quota"])


def _assert_images_bitwise(a, b):
    assert a.meta == b.meta
    for x, y in ((a.bed_arrays, b.bed_arrays), (a.state_arrays, b.state_arrays)):
        assert set(x) == set(y)
        for k in x:
            assert x[k].dtype == y[k].dtype and x[k].shape == y[k].shape and x[k].tobytes() == y[k].tobytes(), k


@pytest.mark.parametrize("kind", ["plain", "supplied_final_closed"])
def test_gpu_roundtrip_is_bitwise_and_leaves_the_source_untouched(tmp_path, kind):
    case = _case(kind)
    lineage, head = case["lineage"], case["lineage"].head
    before = _image(case, lineage)
    out = _save(case, tmp_path / "ckpt")
    assert set(out) == {"path", "manifest_sha256"} and out["path"] == (tmp_path / "ckpt").resolve() and lineage.head is head  # the save never moves the head
    assert sorted(p.name for p in out["path"].iterdir()) == sorted((fbc.MANIFEST_NAME, *fbc.ARRAY_FILES)) and [p for p in tmp_path.iterdir()] == [out["path"]]  # no staging residue
    _assert_images_bitwise(before, _image(case, lineage))  # ... nor any source array or scalar
    manifest = fbc.read_accepted_boundary_manifest(out["path"], case["identity"], out["manifest_sha256"])
    assert manifest["receipt"]["schema"] == fbc.RECEIPT_SCHEMA and set(manifest["receipt"]) == fbc.RECEIPT_KEYS and {k: manifest[k] for k in fbc.IMAGE_KEYS} == before.meta
    got = _load(case, out["path"], out["manifest_sha256"])
    assert type(got) is fbc.AcceptedBoundaryRestore and got.manifest_sha256 == out["manifest_sha256"] and got.lineage is not lineage and got.lineage.head is got.head and lineage.head is head
    new = got.head
    assert type(new) is lc.Boundary and new.role == "boundary" and new.eligible_for_interevent and new.cursor is None and new.pending_forcing is None and new.storm_match is None
    assert new.seq == head.seq and float(new.t_s).hex() == float(head.t_s).hex() and new.ledger == head.ledger and new.provenance == head.provenance
    assert all(type(new.ledger[k]) is type(head.ledger[k]) for k in head.ledger)
    r0, r1 = head.root, new.root
    assert (r1.column.sha256, r1.matrix_op.sha256, r1.config.sha256, r1.generation, r1.source_witness) == (r0.column.sha256, r0.matrix_op.sha256, r0.config.sha256, r0.generation, r0.source_witness)
    assert r1.config.property_mode == r0.config.property_mode and dict(r1.column.layouts) == dict(r0.column.layouts) and r1.pref_op is None and r1.vegetation is None and r1.bed is new.bed
    assert float(r1.water_state.t_s).hex() == float(r0.water_state.t_s).hex() and r1.history.operator_sha256 == r1.matrix_op.sha256 and r1.water_state.column_sha256 == r1.column.sha256
    for name in ("host_active", "edges_host", "host_depth"):
        assert getattr(r1, name).tobytes() == getattr(r0, name).tobytes() and getattr(r1, name).dtype == getattr(r0, name).dtype
    c0, c1 = head.bed.committed_topography, new.bed.committed_topography
    assert int(c1.commit_count) == int(c0.commit_count) and float(c1.last_commit_time_s).hex() == float(c0.last_commit_time_s).hex()  # the REAL saved commit count: no forced commit, no new epoch
    assert float(new.bed.ledger.largest_residual_kg).hex() == float(head.bed.ledger.largest_residual_kg).hex()
    t0, t1 = head.routing[0], new.routing[0]
    assert (t1.topology_sha256, t1.source_sha256, t1.identity_sha256, t1.generation, t1.outlets, t1.exterior_face_elevation_m, t1.n_closed_components) == \
        (t0.topology_sha256, t0.source_sha256, t0.identity_sha256, t0.generation, t0.outlets, t0.exterior_face_elevation_m, t0.n_closed_components)
    assert t1.geometry.input_sha256 == t0.geometry.input_sha256 and new.routing[2].initial_full_m.tobytes() == case["original_topology"].source_z_full.tobytes()
    assert got.wind_context is not case["wind_context"] and got.wind_context.record() == case["wind_context"].record() and got.wind_context.bed_context is case["bed_context"]
    restored_case = {**case, "lineage": got.lineage, "wind_context": got.wind_context}
    after = _image(restored_case, got.lineage)
    _assert_images_bitwise(before, after)  # EVERY physical / root / state array and scalar, bit for bit
    again = _save(restored_case, tmp_path / "again")  # save -> load -> save: identical payload files and image sections
    m2 = fbc.read_accepted_boundary_manifest(again["path"], case["identity"], again["manifest_sha256"])
    assert m2["files"] == manifest["files"] and m2["arrays"] == manifest["arrays"] and {k: m2[k] for k in fbc.IMAGE_KEYS} == before.meta


def test_gpu_supplied_final_and_fixed_exterior_subset_are_preserved(tmp_path):
    case = _case("supplied_final_closed")
    head = case["lineage"].head
    cfg, top, org = head.root.config, head.routing[0], case["original_topology"]
    assert cfg.property_mode == "supplied_final" and top.exterior_face_elevation_m is not None and case["closure_history"] and set(top.outlets) < set(org.outlets), "the harness case must exercise both features"
    out = _save(case, tmp_path / "ckpt")
    got = _load(case, out["path"], out["manifest_sha256"])
    new_cfg, new_top = got.head.root.config, got.head.routing[0]
    assert new_cfg.sha256 == cfg.sha256 and new_cfg.property_mode == "supplied_final" and new_cfg.field_capacity_method == cfg.field_capacity_method and set(new_cfg.overrides) == set(cfg.overrides)
    for k in cfg.overrides:
        assert new_cfg.overrides[k].dtype == cfg.overrides[k].dtype and new_cfg.overrides[k].shape == cfg.overrides[k].shape and new_cfg.overrides[k].tobytes() == cfg.overrides[k].tobytes()
    assert new_top.outlets == top.outlets and set(new_top.outlets) < set(org.outlets) and new_top.generation == top.generation and new_top.identity_sha256 != org.identity_sha256
    by_org = org.exterior_elevation_by_face()
    for face, value in new_top.exterior_elevation_by_face().items():
        assert value.hex() == by_org[face].hex()  # fixed exterior per face exactly the original's
    closed = {tuple(f) for rec in case["closure_history"] for f in rec["closed_faces"]}
    assert closed == {o.as_tuple() for o in set(org.outlets) - set(new_top.outlets)}  # removed set exactly the closure-history union; nothing reopened
    # the OLD profiles keep refusing exactly this boundary
    from maple_syrup import floating_checkpoint as fc
    from maple_syrup import floating_lifecycle_checkpoint_cuda as flcc

    with pytest.raises((fc.FloatingCheckpointError, lc.LifecycleError)):
        flcc.save_floating_lifecycle_checkpoint_cuda(tmp_path / "old", got.lineage, case["factory"], case["identity"], original_topology=org, **case["quota"])
    assert not (tmp_path / "old").exists()
    # the relation is enforced, not assumed: a carried later-generation topology is never the original, and a truncated history is refused
    for bad in (dict(original_topology=top), dict(closure_history=case["closure_history"][:-1]), dict(closure_history=[])):
        with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
            _save(case, tmp_path / "bad", **bad)
        assert not (tmp_path / "bad").exists()
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
        _load(case, out["path"], out["manifest_sha256"], original_topology=top)


def test_gpu_wrong_digest_identity_overwrite_and_corruption(tmp_path):
    case = _case()
    head = case["lineage"].head
    out = _save(case, tmp_path / "ckpt")
    seal = out["manifest_sha256"]
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="already exists"):
        _save(case, out["path"])
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="EXPECTED digest"):
        _load(case, out["path"], "0" * 64)
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="identity"):
        _load(case, out["path"], seal, identity={**case["identity"], "tampered": True})
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
        _load(case, out["path"], seal, expected_device_id=case["device_id"] + 1)
    for name in fbc.ARRAY_FILES:  # one flipped payload byte per archive: refused by the file digest before any array exists
        raw = bytearray((out["path"] / name).read_bytes())
        raw[len(raw) // 2] ^= 0x01
        (out["path"] / name).write_bytes(bytes(raw))
        with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="hash/size mismatch"):
            _load(case, out["path"], seal)
        raw[len(raw) // 2] ^= 0x01
        (out["path"] / name).write_bytes(bytes(raw))
    text = (out["path"] / fbc.MANIFEST_NAME).read_text()
    sealed = json.loads(text)
    sealed["head"]["record"]["seq"] += 1
    (out["path"] / fbc.MANIFEST_NAME).write_text(pc._json_dumps(pc._seal_manifest(sealed)))
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="EXPECTED digest"):  # a re-sealed manifest: the external digest is what binds the file
        _load(case, out["path"], seal)
    (out["path"] / fbc.MANIFEST_NAME).write_text(text)
    assert _load(case, out["path"], seal).head.seq == head.seq and case["lineage"].head is head  # the untouched file still restores; no refused attempt changed anything


def test_gpu_source_kernel_runtime_and_config_binding(tmp_path, monkeypatch):
    case = _case()
    out = _save(case, tmp_path / "ckpt")
    seal = out["manifest_sha256"]
    real_source, real_kernel, real_runtime = fbc._source_pair(), fbc._kernel(), fbc._runtime
    monkeypatch.setattr(fbc, "_source_pair", lambda: {**real_source, "maple_syrup_tree_sha256": "0" * 64})
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="source pair mismatch"):
        _load(case, out["path"], seal)
    monkeypatch.setattr(fbc, "_source_pair", lambda: dict(real_source))
    monkeypatch.setattr(fbc, "_kernel", lambda: {**real_kernel, "fmc_source_sha256": "0" * 64})
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="kernel/ABI"):
        _load(case, out["path"], seal)
    monkeypatch.setattr(fbc, "_kernel", lambda: dict(real_kernel))
    monkeypatch.setattr(fbc, "_runtime", lambda cp, dev: {**real_runtime(cp, dev), "cupy": "0.0.0-other-build"})
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="runtime mismatch"):
        _load(case, out["path"], seal)
    monkeypatch.setattr(fbc, "_runtime", real_runtime)
    # a config scalar changed and the file consistently re-sealed AND re-hashed: the reproduced native config sha256 still refuses it
    data = json.loads((out["path"] / fbc.MANIFEST_NAME).read_text())
    data["config"]["scalars"]["matrix_suction_m"] = (float.fromhex(data["config"]["scalars"]["matrix_suction_m"]) * 2.0 + 1e-3).hex()
    resealed = pc._seal_manifest(data)
    (out["path"] / fbc.MANIFEST_NAME).write_text(pc._json_dumps(resealed))
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="config"):
        _load(case, out["path"], resealed["manifest_sha256"])


def test_gpu_internally_consistent_tampering_is_caught_by_native_identities(tmp_path):
    """Payload tampering that an attacker makes digest-consistent (archive rewritten, file table and manifest re-sealed, the NEW digest presented) is still refused by the reproduced native content identities."""
    case = _case()
    out = _save(case, tmp_path / "ckpt")
    root = out["path"]

    def rewrite(name, key, edit):
        with np.load(root / name, allow_pickle=False) as z:
            arrays = {k: np.array(z[k]) for k in z.files}
        edit(arrays[key])
        os.remove(root / name)
        np.savez(root / name, **arrays)
        data = json.loads((root / fbc.MANIFEST_NAME).read_text())
        data["files"] = fbc._file_table(root, 1 << 40)
        sealed = pc._seal_manifest(data)
        (root / fbc.MANIFEST_NAME).write_text(pc._json_dumps(sealed))
        return sealed["manifest_sha256"]

    def bump(a):
        flat = a.reshape(-1)
        flat[flat.size // 2] = np.nextafter(flat[flat.size // 2], np.inf)

    for name, key in ((fbc.STATE_NAME, "col_theta_field_capacity"), (fbc.STATE_NAME, "host_depth"), (fbc.STATE_NAME, "rt_source_z_full"), (fbc.STATE_NAME, "rt_held_source"), (fbc.BED_NAME, "act__mass_kg")):
        backup = {n: (root / n).read_bytes() for n in (*fbc.ARRAY_FILES, fbc.MANIFEST_NAME)}
        seal = rewrite(name, key, bump)
        with pytest.raises(fbc.AcceptedBoundaryCheckpointError):
            _load(case, root, seal)
        for n, raw in backup.items():
            (root / n).write_bytes(raw)
    assert _load(case, root, out["manifest_sha256"]).head.seq == case["lineage"].head.seq


def test_gpu_pending_and_running_heads_are_refused_without_mutation(tmp_path):
    case = _case()
    lineage, head = case["lineage"], case["lineage"].head
    occ, _state = lc.begin_occurrence(lineage, head, case["factory"], **case["quota"])
    assert lineage.head is occ
    with pytest.raises(fbc.AcceptedBoundaryCheckpointError, match="Occurrence|saveable"):
        _save(case, tmp_path / "running")
    with pytest.raises(lc.LifecycleError):
        lc.capture_accepted_boundary_parts(lineage)
    assert lineage.head is occ and list(tmp_path.iterdir()) == []


def test_gpu_restored_boundary_starts_the_next_native_occurrence(tmp_path):
    """No prefix replay: the restored head begins the NEXT native occurrence at the saved clock with the saved W/J/I/h/q and routing reference; with the harness's `advance`, the restored continuation is bit for bit the
    uninterrupted one."""
    from maple.core.backend import to_host

    a, b = _case(), _case()  # two independent, deterministic builds of the same accepted boundary
    out = _save(b, tmp_path / "ckpt")
    got = _load(b, out["path"], out["manifest_sha256"])
    restored = {**b, "lineage": got.lineage, "wind_context": got.wind_context}
    if a["advance"] is not None:
        a["advance"](a["lineage"], a["lineage"].head)  # uninterrupted
        b["advance"](got.lineage, got.head)  # restored
        assert type(a["lineage"].head) is lc.Boundary and type(got.lineage.head) is lc.Boundary
        # the closure history may have grown during the advance; both runs record the same native receipts, so the uninterrupted lineage's own routing decides the comparison history
        closed = [list(o.as_tuple()) for o in set(a["original_topology"].outlets) - set(a["lineage"].head.routing[0].outlets)]
        pytest.importorskip("maple_syrup")  # (kept explicit: the comparison below needs only this package)
        if {tuple(f) for rec in a["closure_history"] for f in rec["closed_faces"]} == {tuple(f) for f in closed}:
            _assert_images_bitwise(_image(a, a["lineage"]), _image(restored, got.lineage))
        else:
            ha, hb = a["lineage"].head, got.lineage.head
            assert ha.routing[0].topology_sha256 == hb.routing[0].topology_sha256 and float(ha.t_s).hex() == float(hb.t_s).hex() and ha.ledger == hb.ledger and ha.seq == hb.seq
            for x, y in ((ha.root.water_state.water_m, hb.root.water_state.water_m), (ha.surface_depth_m, hb.surface_depth_m), (ha.qx_m2_s, hb.qx_m2_s), (ha.qy_m2_s, hb.qy_m2_s),
                         (ha.bed.voxel_column.mass_kg, hb.bed.voxel_column.mass_kg), (ha.bed.active_layer.mass_kg, hb.bed.active_layer.mass_kg)):
                assert np.asarray(to_host(x)).tobytes() == np.asarray(to_host(y)).tobytes()
        return
    head = got.head
    occ, state = lc.begin_occurrence(got.lineage, head, b["factory"], **b["quota"])
    assert got.lineage.head is occ and float(state.t_s).hex() == float(head.t_s).hex() and state.bed is head.bed and occ.seq == head.seq + 1
    assert state.counters.n_accepted_steps == 0 and state.topology is head.routing[0] and state.datum is head.routing[2]  # cold event-local counters, the CARRIED routing reference
    assert np.asarray(to_host(state.hydraulic.qx_m2_s)).tobytes() == np.asarray(to_host(head.qx_m2_s)).tobytes()
    assert np.asarray(to_host(state.hydraulic.depth_m)).tobytes() == np.asarray(to_host(head.surface_depth_m)).tobytes()
    occ.event._check_state(state)  # the full native state validation
    audit = occ.event.audit(state)
    assert audit["water"]["closes"] and audit["sediment"]["closes"]


def test_gpu_in_memory_image_restore_matches_the_file_path(tmp_path):
    case = _case()
    image = _image(case, case["lineage"])
    got = fbc.restore_accepted_boundary_image_cuda(image, case["factory"], original_topology=case["original_topology"], bed_context=case["bed_context"], terrain_source=case["terrain_source"],
                                                   expected_device_id=case["device_id"], **case["quota"])
    assert got.manifest_sha256 is None and got.lineage.head is got.head
    _assert_images_bitwise(image, _image({**case, "lineage": got.lineage, "wind_context": got.wind_context}, got.lineage))
    tampered = fbc.AcceptedBoundaryImage(image.meta, image.bed_arrays, {**image.state_arrays, "fl_water": image.state_arrays["fl_water"] * 0.5})
    with pytest.raises(lc.LifecycleError, match="genuine accepted-boundary capture"):
        fbc.restore_accepted_boundary_image_cuda(tampered, case["factory"], original_topology=case["original_topology"], bed_context=case["bed_context"], terrain_source=case["terrain_source"],
                                                 expected_device_id=case["device_id"], **case["quota"])


def test_gpu_admission_precedes_every_transfer(tmp_path):
    from maple.core.backend import read_transfer_counters

    case = _case()
    out = _save(case, tmp_path / "ckpt")
    tiny = {**case["quota"], "host_memory_budget_bytes": 1024}
    for call in (lambda: _save({**case, "quota": tiny}, tmp_path / "small"), lambda: _load({**case, "quota": tiny}, out["path"], out["manifest_sha256"])):
        before = read_transfer_counters()
        with pytest.raises(Exception) as info:
            call()
        assert "Memory" in type(info.value).__name__ or "budget" in str(info.value)
        delta = read_transfer_counters().delta(before)
        import dataclasses

        assert all(int(getattr(delta, f.name)) == 0 for f in dataclasses.fields(delta)), "a refused admission moved bytes"
    assert not (tmp_path / "small").exists() and case["lineage"].head is not None


def test_gpu_unattested_parts_cannot_mint_completion():
    from dataclasses import replace
    import cupy as cp
    case = _case()
    _head, parts = lc.capture_accepted_boundary_parts(case['lineage'])
    for candidate in (parts, replace(parts, qx_m2_s=cp.full_like(parts.qx_m2_s, 0.125))):
        with pytest.raises(lc.LifecycleError, match='authenticated completion proof'):
            lc.restore_accepted_boundary_lineage(candidate, case['factory'], **case['quota'])
    assert case['lineage'].head is _head


def test_gpu_factory_cannot_mutate_host_topology_during_save(tmp_path):
    case = _case()
    head = case['lineage'].head
    def mutate(v, topology):
        object.__setattr__(topology, 'friction', np.array(topology.friction, copy=True) * 0.9)
        return case['factory'](v, topology)
    with pytest.raises(lc.LifecycleError, match='integrity|geometry'):
        fbc.save_accepted_boundary_checkpoint_cuda(tmp_path/'refused', case['lineage'], mutate, case['identity'],
            original_topology=case['original_topology'],wind_context=case['wind_context'],
            closure_history=case['closure_history'],terrain_source=case['terrain_source'], **case['quota'])
    assert not (tmp_path/'refused').exists() and case['lineage'].head is head


def test_gpu_factory_cannot_mutate_host_topology_during_restore(tmp_path):
    case = _case()
    saved = _save(case, tmp_path/'source')
    def mutate(v, topology):
        object.__setattr__(topology, 'friction', np.array(topology.friction, copy=True) * 0.9)
        return case['factory'](v, topology)
    with pytest.raises(lc.LifecycleError, match='integrity|geometry'):
        fbc.load_accepted_boundary_checkpoint_cuda(tmp_path/'source', mutate, case['identity'], saved['manifest_sha256'],
            original_topology=case['original_topology'],bed_context=case['bed_context'],
            terrain_source=case['terrain_source'],expected_device_id=case['device_id'], **case['quota'])


@pytest.mark.parametrize('operation', ['save', 'load'])
def test_gpu_factory_cannot_change_config_behind_cached_digest(tmp_path, operation):
    case = _case()
    saved = _save(case, tmp_path/'source') if operation == 'load' else None
    def mutate(v, topology):
        object.__setattr__(v.config, 'evaporation_factor', v.config.evaporation_factor * 0.9)
        return case['factory'](v, topology)
    with pytest.raises(lc.LifecycleError, match='integrity'):
        if operation == 'save':
            fbc.save_accepted_boundary_checkpoint_cuda(tmp_path/'refused', case['lineage'], mutate, case['identity'],
                original_topology=case['original_topology'],wind_context=case['wind_context'],
                closure_history=case['closure_history'],terrain_source=case['terrain_source'], **case['quota'])
        else:
            fbc.load_accepted_boundary_checkpoint_cuda(tmp_path/'source', mutate, case['identity'], saved['manifest_sha256'],
                original_topology=case['original_topology'],bed_context=case['bed_context'],
                terrain_source=case['terrain_source'],expected_device_id=case['device_id'], **case['quota'])
