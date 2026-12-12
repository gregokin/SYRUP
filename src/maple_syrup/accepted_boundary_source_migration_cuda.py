"""Explicit, cold migration of the one qualified shallow wind-loss source pair.

Ordinary checkpoint readers are unchanged. A hash-bound contract authenticates
the old source/accepted checkpoint and the exact numerical patch. Only private
copied staging metadata changes. Genuine normal restore and save establish the
new boundary; unchanged payloads are checked before the returned publication.
Importing this module creates no CUDA context and imports no CuPy.
"""
from __future__ import annotations

import dataclasses
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import zipfile

from maple_syrup import floating_boundary_checkpoint_cuda as bc
from maple_syrup import pond_checkpoint as pc
from maple_syrup import provenance as prov

SCHEMA = "maple_syrup.accepted_boundary_source_migration_contract.cuda.v1"
RECEIPT_SCHEMA = "maple_syrup.accepted_boundary_source_migration_receipt.cuda.v1"
PATCH_ID = "pond_transport_balance_20261211"
OLD_PACKAGE_SHA256 = "39b04d8aaa829c9f8c72394540085f7927a17f646b6a5e1f58801c5af0396726"
OLD_PROFILE = "masy.paired_shallow_wind_loss_wtw_runner.cuda.v1"
NEW_PROFILE = "masy.paired_transport_balance_wtw_runner.cuda.v1"
INPUT_SCHEMA = "masy.paired_bare_inputs.shallow_wind_loss_wtw.v1"
PURPOSE_KEY = "numerical_source_migration_purpose"
MODULE = "accepted_boundary_source_migration_cuda.py"
PATCH_FILES = {
    "floating_soil_layers.py": (
        "76215f1c9090369e75f0e2775812a0ea1f6b549df785928e1acd5be2ac9b1176",
        "b51b39419ef5454864d9085d55944962d704288b27b5f8876d2dda346e78432b"),
    "subsurface_cuda_floating.py": (
        "0092d689e84af46860d20610df59482e637dde037f764867005ecd462adc7f93",
        "139f7fcd1ce3ed7c8ae67022555d866f9312e8eac683047c72954a6cfd917ae1"),
    "pond_transport.py": (
        "a1fdb4d4dbb9f912995932b6bcafd5a505fc7dd947f94b7cca5406a91eb5fefd",
        "e3780485d9a87d7c2479f7647672ab7eab6706eb7ca450355d57a6d54ad1deb8"),
}
CONTRACT_KEYS = frozenset({"schema", "patch_id", "purpose", "old_source_root", "new_source_root",
    "old_tree", "new_tree", "old_source_pair", "new_source_pair", "old_kernel", "new_kernel",
    "source_changes", "old_directory", "old_manifest_sha256", "old_identity", "new_identity",
    "device_mapping", "expected_n_arrays"})
MAX_CONTRACT_BYTES = 16 << 20
BUFFER_BYTES = 1 << 20
DISK_RESERVE_BYTES = 64 << 20
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\Z")


class SourceMigrationError(bc.AcceptedBoundaryCheckpointError):
    """A bounded refusal; no old file or accepted physical state is changed."""


@dataclasses.dataclass(frozen=True)
class AcceptedBoundarySourceMigration:
    restored: object
    checkpoint: dict
    receipt: dict


def _need(ok, message):
    if not ok:
        raise SourceMigrationError(message)


def _keys(value, expected, name):
    _need(type(value) is dict and set(value) == set(expected), "closed " + name + " fields required")
    return value


def _sha(value):
    _need(type(value) is str and _SHA.fullmatch(value) is not None, "plain SHA-256 required")
    return value


def _canonical_path(value, *, directory=False):
    _need(type(value) is str, "canonical path string required")
    p = Path(value)
    _need(p.is_absolute() and str(p.resolve(strict=True)) == value and not p.is_symlink(), "canonical non-symlink path required")
    _need(p.is_dir() if directory else p.is_file(), "expected plain directory/file")
    return p


def _strict_json(raw):
    def pairs(rows):
        out = {}
        for key, value in rows:
            _need(key not in out, "duplicate JSON key")
            out[key] = value
        return out
    def reject(value):
        raise SourceMigrationError("nonfinite JSON: " + value)
    data = json.loads(raw, object_pairs_hook=pairs, parse_constant=reject)
    # Also reject finite-looking exponent overflow and non-string mapping keys.
    pc._strict_json_tree(data)
    return data


def _read_hashed(path, digest, cap):
    p = _canonical_path(str(path))
    _sha(digest)
    fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        _need(stat.S_ISREG(before.st_mode) and before.st_size <= cap, "bounded regular file required")
        raw = stream.read(cap + 1)
        after = os.fstat(stream.fileno())
    stamp = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    _need(stamp(before) == stamp(after) and len(raw) == before.st_size and len(raw) <= cap,
          "file changed during bounded read")
    _need(hashlib.sha256(raw).hexdigest() == digest, "external SHA differs")
    return raw


def read_source_migration_contract(path, expected_sha256):
    """Host-only strict contract read; source/physical validation is separate."""
    c = _keys(_strict_json(_read_hashed(path, expected_sha256, MAX_CONTRACT_BYTES)), CONTRACT_KEYS, "migration contract")
    _need(c["schema"] == SCHEMA and c["patch_id"] == PATCH_ID, "unknown migration contract/patch")
    _need(c["purpose"] in ("qualification", "production"), "explicit migration purpose required")
    _need(type(c["expected_n_arrays"]) is int and c["expected_n_arrays"] == 49, "this migration requires the exact 49-array profile")
    _sha(c["old_manifest_sha256"])
    mapping = _keys(c["device_mapping"], ("source_physical_uuid", "destination_physical_uuid",
        "source_logical_ordinal", "destination_logical_ordinal"), "device mapping")
    for key in ("source_physical_uuid", "destination_physical_uuid"):
        _need(type(mapping[key]) is str and _UUID.fullmatch(mapping[key]) is not None, "explicit physical device UUID required")
    for key in ("source_logical_ordinal", "destination_logical_ordinal"):
        _need(type(mapping[key]) is int and mapping[key] == 0, "same logical device 0 required")
    old, new = bc._identity(c["old_identity"]), bc._identity(c["new_identity"])
    _need(old.get("profile") == OLD_PROFILE and new.get("profile") == NEW_PROFILE,
          "only the explicitly named old/new shallow wind-loss family is supported")
    _need(old.get("input_schema") == new.get("input_schema") == INPUT_SCHEMA,
          "physical input schema must be unchanged")
    _need(old.get("wind_soil_water_policy") == new.get("wind_soil_water_policy") == "remove_net_erosion",
          "the original remove_net_erosion policy must be preserved")
    _need(set(new) == set(old) | {PURPOSE_KEY} and PURPOSE_KEY not in old and new[PURPOSE_KEY] == c["purpose"],
          "new identity must bind the exact numerical migration purpose")
    allowed = {"source_lock_sha256", "device_uuid", "profile"}
    _need(all(old[key] == new[key] for key in old if key not in allowed), "physical identity changed")
    _need(old.get("device_uuid") == mapping["source_physical_uuid"] and
          new.get("device_uuid") == mapping["destination_physical_uuid"], "identity/device mapping differs")
    _sha(old.get("source_lock_sha256")); _sha(new.get("source_lock_sha256"))
    _need(old["source_lock_sha256"] != new["source_lock_sha256"], "explicit new source lock required")
    return c


def _source_auth(c, old_source_root):
    """Authenticate both actual trees and exactly the reviewed three-file delta."""
    import maple_syrup
    old_root = _canonical_path(str(old_source_root), directory=True)
    new_root = Path(maple_syrup.__file__).resolve().parent
    _need(str(old_root) == c["old_source_root"] and str(new_root) == c["new_source_root"], "source root differs from contract")
    old = prov.source_tree_digest(old_root).as_record(include_files=True)
    new = prov.source_tree_digest(new_root).as_record(include_files=True)
    _need(old == c["old_tree"] and new == c["new_tree"], "actual source tree/census differs from contract")
    _need(old["algorithm"] == new["algorithm"] == prov.SOURCE_DIGEST_ALGORITHM and
          old["digest_sha256"] == OLD_PACKAGE_SHA256, "unsupported old source/algorithm")
    live = bc._source_pair()
    expected_old = {"maple_syrup_tree_sha256": old["digest_sha256"], "maple_syrup_n_files": old["file_count"],
        "maple_package_sha256": live["maple_package_sha256"], "algorithm": old["algorithm"]}
    expected_new = {**expected_old, "maple_syrup_tree_sha256": new["digest_sha256"], "maple_syrup_n_files": new["file_count"]}
    _need(c["old_source_pair"] == expected_old and c["new_source_pair"] == expected_new == live,
          "old/new source pair or MAPLE package differs")
    _need(bc._kernel() == c["new_kernel"], "actual new kernel descriptor differs")
    before, after = dict(old["files"]), dict(new["files"])
    delta = {key: (before.get(key), after.get(key)) for key in before.keys() | after.keys()
             if before.get(key) != after.get(key)}
    own = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    wanted = {**PATCH_FILES, MODULE: (None, own)}
    _need(delta == wanted, "source delta is not exactly the reviewed numerical patch plus migration module")
    rows = c["source_changes"]
    _need(type(rows) is list and all(type(row) is dict and set(row) == {"path", "old_sha256", "new_sha256"} for row in rows),
          "closed exact source-change roster required")
    listed = {row["path"]: (row["old_sha256"], row["new_sha256"]) for row in rows}
    _need(len(listed) == len(rows) and listed == wanted, "contract source-change roster differs")
    for key in ("provenance.py", "dependency.py", "pond_checkpoint.py", "floating_boundary_checkpoint_cuda.py"):
        _need(before.get(key) == after.get(key) and key in before, "provenance/scope/checkpoint validators must remain unchanged")


def _old_manifest(c, *, runtime=None, max_bytes):
    """Old binding validation is explicit; no ordinary loader is weakened."""
    root, _ = bc._plain_dir(c["old_directory"])
    stamps = bc._file_stamps(root)
    d = bc._read_json(root / bc.MANIFEST_NAME)
    _keys(d, bc.MANIFEST_KEYS, "old native manifest")
    _need(pc._seal_manifest(d)["manifest_sha256"] == d["manifest_sha256"] == c["old_manifest_sha256"], "old native seal differs")
    _need(d["profile"] == bc.PROFILE and d["schema"] == bc.SCHEMA and d["identity"] == c["old_identity"], "old native profile/identity differs")
    _need(d["source"] == c["old_source_pair"] and d["kernel"] == c["old_kernel"], "old native source/kernel differs from authenticated contract")
    _need((d["array_backend"], d["hydraulic_backend"], d["bed_storage"]) == ("cupy", "cuda", "dense"), "Dense CUDA only")
    rt = bc._keys(d["runtime"], bc.RUNTIME_KEYS, "old runtime")
    _need(type(rt["cupy"]) is str and type(rt["cuda_runtime"]) is int and type(rt["device_name"]) is str and
          type(rt["compute_capability"]) is str and (runtime is None or rt == runtime), "old runtime/device class differs")
    meta = bc._check_image_meta({key: d[key] for key in bc.IMAGE_KEYS})
    _migrated_head(meta["head"], c)  # authenticate the nested old source binding, too
    receipt = bc._keys(d["receipt"], bc.RECEIPT_KEYS, "old receipt")
    _need(receipt["schema"] == bc.RECEIPT_SCHEMA and receipt["profile"] == bc.PROFILE and
          receipt["kind"] == "accepted_boundary" and receipt["scope"] == bc.SCOPE and
          type(receipt["transfers"]) is dict and all(type(k) is str and type(v) is int for k, v in receipt["transfers"].items()),
          "old accepted-boundary receipt differs")
    for key in ("n_arrays", "payload_bytes", "admitted_device_bytes", "admitted_host_bytes", "batch_cells"):
        bc._nat(receipt[key], "old receipt." + key)
    files = bc._keys(d["files"], bc.ARRAY_FILES, "old files")
    tables = bc._keys(d["arrays"], bc.ARRAY_FILES, "old arrays")
    sizes = [bc._audit_table(tables[bc.BED_NAME], bc._bed_specs(meta), bc.BED_NAME, max_bytes),
             bc._audit_table(tables[bc.STATE_NAME], bc._state_specs(meta), bc.STATE_NAME, max_bytes)]
    _need(sum(sizes) <= max_bytes and receipt["payload_bytes"] == sum(sizes) and
          receipt["n_arrays"] == sum(len(row) for row in tables.values()) == c["expected_n_arrays"], "old array/payload census differs")
    for row in files.values():
        bc._keys(row, ("size", "sha256"), "old file")
        bc._nat(row["size"], "old file size"); bc._sha(row["sha256"], "old file hash")
    _need(sum(row["size"] for row in files.values()) <= max_bytes, "old archive byte bound exceeded")
    used = 0
    for name in bc.ARRAY_FILES:
        bc._keys(files[name], ("size", "sha256"), "old file")
        bc._nat(files[name]["size"], "old file size"); bc._sha(files[name]["sha256"], "old file hash")
        digest, size = pc._hash_file(root / name, max_bytes)
        _need(digest == files[name]["sha256"] and size == files[name]["size"], "old payload hash/size differs")
        headers = pc._zip_audit(root / name, max_bytes, budget_used=used)
        _need(set(headers) == {key + ".npy" for key in tables[name]}, "old native member roster differs")
        pc._npy_preflight(root / name, headers, tables[name])
        used += sum(headers.values())
    _need(bc._file_stamps(root) == stamps, "old checkpoint changed during authentication")
    return root, d, stamps


def _migrated_head(head, c):
    """Copy the accepted head and rebind only its declared kernel-code leaf.

    The original sealed head and its historical descriptor remain unchanged.
    An initial-full head without this optional binding stays without it.
    """
    _need(type(head) is dict and type(head.get("record")) is dict and
          type(head["record"].get("provenance")) is dict, "accepted head provenance must be an object")
    result = copy.deepcopy(head)
    provenance = result["record"]["provenance"]
    changes = []
    if "kernel" in provenance:
        old_json, new_json = pc._json_dumps(c["old_kernel"]), pc._json_dumps(c["new_kernel"])
        _need(pc._json_dumps(provenance["kernel"]) == old_json,
              "old lifecycle provenance kernel differs from the authenticated contract")
        provenance["kernel"] = copy.deepcopy(c["new_kernel"])
        if old_json != new_json:
            changes.append(dict(path="head.record.provenance.kernel",
                old_sha256=hashlib.sha256(old_json.encode("utf-8")).hexdigest(),
                new_sha256=hashlib.sha256(new_json.encode("utf-8")).hexdigest()))
    else:
        _need(provenance.get("property_basis") == "initial_full",
              "a refreshed lifecycle head must carry its authenticated kernel binding")
    return result, changes


def _compare_physical_metadata(old, new, c):
    """Exact physical metadata, with one explicit source-only head-leaf rebind."""
    expected_head, changes = _migrated_head(old["head"], c)
    for key in (*sorted(bc.IMAGE_KEYS), "bed_storage", "arrays", "runtime", "array_backend", "hydraulic_backend"):
        expected = expected_head if key == "head" else old[key]
        _need(pc._json_dumps(expected) == pc._json_dumps(new[key]),
              "migrated physical metadata differs: " + key)
    return changes


def verify_migrated_accepted_boundary_checkpoint(path, expected_manifest_sha256, *, contract_path,
        expected_contract_sha256, old_source_root, max_bytes=bc.DEFAULT_MAX_CHECKPOINT_BYTES):
    """HOST-ONLY exact old-to-new readback, including every .npy header and byte."""
    limit = bc._limit(max_bytes)
    c = read_source_migration_contract(contract_path, expected_contract_sha256)
    _source_auth(c, old_source_root)
    old_root, old, old_stamps = _old_manifest(c, max_bytes=limit)
    new_root, _ = bc._plain_dir(path)
    _need(new_root != old_root, "migration output must be separate")
    stamps = bc._file_stamps(new_root)
    new = bc.read_accepted_boundary_manifest(new_root, c["new_identity"], expected_manifest_sha256, max_bytes=limit)
    source_binding_changes = _compare_physical_metadata(old, new, c)
    count = _compare_payload_archives(old_root, new_root, old, new, limit, c["expected_n_arrays"])
    _need(count == new["receipt"]["n_arrays"], "new array census differs")
    _need(bc._file_stamps(old_root) == old_stamps and bc._file_stamps(new_root) == stamps, "checkpoint changed during readback")
    _source_auth(c, old_source_root)
    return dict(schema=RECEIPT_SCHEMA, patch_id=PATCH_ID, purpose=c["purpose"], verified=True,
        old_directory=str(old_root), old_manifest_sha256=c["old_manifest_sha256"],
        new_directory=str(new_root), new_manifest_sha256=expected_manifest_sha256,
        physical_arrays_byte_equal=count, physical_metadata_groups_equal=8,
        source_binding_changes=source_binding_changes,
        clocks_ledger_history_routing_fixed_base_unchanged=True, old_sources_not_rewritten=True,
        model_event_executed=False, contract_sha256=expected_contract_sha256, device_mapping=c["device_mapping"])


def _compare_payload_archives(old_root, new_root, old, new, limit, expected_count):
    """Bounded header/raw-byte comparison; no floating arithmetic or device IO."""
    _need(old["arrays"] == new["arrays"], "native array table changed")
    count = 0
    for name in bc.ARRAY_FILES:
        digest, size = pc._hash_file(new_root / name, limit)
        _need(digest == new["files"][name]["sha256"] and size == new["files"][name]["size"], "new payload hash/size differs")
        headers = pc._zip_audit(new_root / name, limit)
        pc._npy_preflight(new_root / name, headers, new["arrays"][name])
        _need(set(headers) == {key + ".npy" for key in new["arrays"][name]}, "new native member roster differs")
        with zipfile.ZipFile(old_root / name) as a, zipfile.ZipFile(new_root / name) as b:
            for key in sorted(old["arrays"][name]):
                with a.open(key + ".npy") as left, b.open(key + ".npy") as right:
                    while True:
                        x, y = left.read(BUFFER_BYTES), right.read(BUFFER_BYTES)
                        _need(x == y, "migrated array/header bytes differ: " + key)
                        if not x:
                            break
                count += 1
    _need(count == expected_count, "array census differs")
    return count


def _copy_payload(source, destination, expected, limit):
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    h, total = hashlib.sha256(), 0
    with os.fdopen(fd, "rb") as left, destination.open("xb") as right:
        _need(stat.S_ISREG(os.fstat(left.fileno()).st_mode), "plain source payload required")
        while block := left.read(BUFFER_BYTES):
            total += len(block)
            _need(total <= limit, "copy byte bound exceeded")
            h.update(block); right.write(block)
        right.flush(); os.fsync(right.fileno())
    _need(total == expected["size"] and h.hexdigest() == expected["sha256"], "payload changed during private copy")


def migrate_accepted_boundary_checkpoint_cuda(old_directory, destination, factory, *, contract_path,
        expected_contract_sha256, old_source_root, closure_history, original_topology, bed_context,
        terrain_source, expected_device_id, available_bytes_fn, host_available_bytes_fn,
        reserve_bytes=0, host_reserve_bytes=0, memory_budget_bytes, host_memory_budget_bytes,
        max_bytes=bc.DEFAULT_MAX_CHECKPOINT_BYTES, batch_cells=64):
    """New owning source migration. No event or water/sediment exchange occurs."""
    cp, dev = bc._gate(bc._nat(expected_device_id, "expected_device_id"))
    q = bc._quota(available_bytes_fn, reserve_bytes, host_available_bytes_fn, host_reserve_bytes,
                  memory_budget_bytes, host_memory_budget_bytes)
    limit, batch = bc._limit(max_bytes), bc._batch(batch_cells)
    from maple_syrup import floating_soil_layers_cuda as fcu
    fcu.admit(cp, dev, 0, 4 * MAX_CONTRACT_BYTES + 2 * BUFFER_BYTES + bc._cold_bytes(), q, "source migration metadata/authentication")
    c = read_source_migration_contract(contract_path, expected_contract_sha256)
    _need(str(Path(old_directory).resolve(strict=True)) == c["old_directory"], "old directory differs from contract")
    _need(os.environ.get("CUDA_VISIBLE_DEVICES") == c["device_mapping"]["destination_physical_uuid"], "explicit destination physical-device environment required")
    _source_auth(c, old_source_root)
    old_root, old, stamps = _old_manifest(c, runtime=bc._runtime(cp, dev), max_bytes=limit)
    bed_bytes = bc._audit_table(old["arrays"][bc.BED_NAME], bc._bed_specs(old), bc.BED_NAME, limit)
    state_bytes = bc._audit_table(old["arrays"][bc.STATE_NAME], bc._state_specs(old), bc.STATE_NAME, limit)
    d_need, h_need = bc._need_bytes(old, bed_bytes, state_bytes, len(pc._json_dumps(old)),
                                   batch, bc._cold_bytes(), load=True)
    fcu.admit(cp, dev, d_need, h_need + 4 * MAX_CONTRACT_BYTES + 2 * BUFFER_BYTES, q,
              "source migration composed cold restore/save and streamed verification")
    _need(old["wind_context"]["record"]["device_id"] == dev == 0, "same logical device 0 required")
    _need(type(closure_history) is list and
          pc._json_dumps(bc._closure_records(closure_history)) == pc._json_dumps(old["routing"]["closure_history"]),
          "authenticated closure history differs")
    target = Path(destination)
    _need(not os.path.lexists(target) and target.name not in ("", ".", ".."), "fresh native destination required")
    parent = _canonical_path(str(target.parent.resolve(strict=True)), directory=True)
    target = parent / target.name
    _need(target != old_root and old_root not in target.parents and target not in old_root.parents, "old and new paths overlap")
    receipt_path = parent / (target.name + ".source_migration.json")
    _need(not os.path.lexists(receipt_path), "fresh migration receipt required")
    disk_need = 2 * sum(row["size"] for row in old["files"].values()) + 2 * bc.MAX_MANIFEST_BYTES + DISK_RESERVE_BYTES
    _need(shutil.disk_usage(parent).free >= disk_need, "insufficient disk for bounded copied staging and native save")
    temps = Path(tempfile.mkdtemp(prefix=".source-migration-", dir=parent))
    converted, genuine = temps / "private-stage", temps / "genuine-save"
    converted.mkdir(mode=0o700)
    restored = None
    try:
        for name in bc.ARRAY_FILES:
            _copy_payload(old_root / name, converted / name, old["files"][name], limit)
        _need(bc._file_stamps(old_root) == stamps, "old files changed during staging")
        migrated_head, _ = _migrated_head(old["head"], c)
        staged = {**old, "identity": c["new_identity"], "source": c["new_source_pair"], "kernel": c["new_kernel"],
                  "head": migrated_head}
        staged = pc._seal_manifest(staged)
        with (converted / bc.MANIFEST_NAME).open("x") as stream:
            stream.write(pc._json_dumps(staged)); stream.flush(); os.fsync(stream.fileno())
        restored = bc.load_accepted_boundary_checkpoint_cuda(converted, factory, c["new_identity"], staged["manifest_sha256"],
            original_topology=original_topology, bed_context=bed_context, terrain_source=terrain_source,
            expected_device_id=dev, batch_cells=batch, max_bytes=limit, **q)
        saved = bc.save_accepted_boundary_checkpoint_cuda(genuine, restored.lineage, factory, c["new_identity"],
            original_topology=original_topology, wind_context=restored.wind_context, closure_history=closure_history,
            terrain_source=terrain_source, batch_cells=batch, max_bytes=limit, **q)
        proof = verify_migrated_accepted_boundary_checkpoint(genuine, saved["manifest_sha256"],
            contract_path=contract_path, expected_contract_sha256=expected_contract_sha256,
            old_source_root=old_source_root, max_bytes=limit)
        # The converted seal/directory is never published, returned or enveloped.
        shutil.rmtree(converted)
        _need(not converted.exists(), "private staging disposal failed")
        _need(bc._file_stamps(old_root) == stamps, "old checkpoint changed before publication")
        _source_auth(c, old_source_root)
        bc._publish_noreplace(genuine, target)
        bc._fsync_dir(parent)
        proof["new_directory"] = str(target)
        raw = (pc._json_dumps(proof) + "\n").encode()
        with receipt_path.open("xb") as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        bc._fsync_dir(parent)
        # Do not expose the private converted manifest seal in the transparent
        # restore result either; the returned head is now bound to the genuine save.
        restored = dataclasses.replace(restored, manifest_sha256=saved["manifest_sha256"])
        return AcceptedBoundarySourceMigration(restored,
            dict(path=str(target), manifest_sha256=saved["manifest_sha256"]),
            dict(path=str(receipt_path), sha256=hashlib.sha256(raw).hexdigest()))
    finally:
        # Only call-owned new staging is removed; old paths/link counts untouched.
        shutil.rmtree(temps)
