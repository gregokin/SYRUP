"""CPU source/header/control fixtures only; no CUDA or native model is run.

Tiny source trees substitute their known hashes solely in the source-policy
unit fixture. Real package eligibility and 49-array CUDA restore stay Root-owned.
"""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import numpy as np
import maple_syrup
from maple_syrup import provenance as prov

path = Path(__file__).with_name("accepted_boundary_source_migration_cuda.py")
if path.is_file():  # the reviewed author candidate, before owning-tree transfer
    spec = importlib.util.spec_from_file_location("source_migration_candidate", path)
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
else:
    from maple_syrup import accepted_boundary_source_migration_cuda as m


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def contract():
    old = dict(profile=m.OLD_PROFILE, input_schema=m.INPUT_SCHEMA, wind_soil_water_policy="remove_net_erosion",
        device_uuid="GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871", source_lock_sha256="a" * 64,
        input_manifest_sha256="b" * 64)
    new = {**old, "profile": m.NEW_PROFILE, "source_lock_sha256": "c" * 64, m.PURPOSE_KEY: "production"}
    return dict(schema=m.SCHEMA, patch_id=m.PATCH_ID, purpose="production", old_source_root="/CPU_OLD_SOURCE",
        new_source_root="/CPU_NEW_SOURCE", old_tree={}, new_tree={}, old_source_pair={}, new_source_pair={},
        old_kernel={}, new_kernel={}, source_changes=[], old_directory="/CPU_OLD_CHECKPOINT",
        old_manifest_sha256="d" * 64, old_identity=old, new_identity=new, expected_n_arrays=49,
        device_mapping=dict(source_physical_uuid=old["device_uuid"], destination_physical_uuid=new["device_uuid"],
            source_logical_ordinal=0, destination_logical_ordinal=0))


def head_with_kernel(kernel):
    return dict(role="boundary", t_s_hex=float(7200).hex(), record=dict(seq=3, t_s=7200.,
        ledger=dict(wind_erosion_loss_m3=10.368, n_occurrences=0), cursor=None,
        provenance=dict(cold_anchor_witness="e" * 64, property_basis="boundary_selected",
            execution_epoch="f" * 64, cold_content_hash=None, area_m2=1., backend="cuda", kernel=copy.deepcopy(kernel))))


class HeadSourceBindingTests(unittest.TestCase):
    def real_descriptors(self):
        from maple_syrup import floating_held_context_cuda as fhc
        new = fhc.kernel_descriptor()  # genuine pure-host rendered-source descriptor
        old = copy.deepcopy(new)
        old["fsl_resident_source_sha256"] = "a" * 64 if new["fsl_resident_source_sha256"] != "a" * 64 else "b" * 64
        return old, new

    def metadata(self, head):
        out = {key: {"fixture": key} for key in m.bc.IMAGE_KEYS}
        out.update(head=head, bed_storage="dense", arrays={}, runtime={}, array_backend="cupy", hydraulic_backend="cuda")
        return out

    def test_real_provenance_validator_refuses_old_kernel_accepts_exact_rebound_and_old_stays_unchanged(self):
        from maple_syrup import floating_event_lifecycle as lc
        from maple_syrup import floating_soil_layers_cuda as fcu
        old_kernel, new_kernel = self.real_descriptors()
        c = contract(); c.update(old_kernel=old_kernel, new_kernel=new_kernel)
        head = head_with_kernel(old_kernel); before = copy.deepcopy(head)
        with patch.object(fcu, "gate_device", side_effect=AssertionError("CPU regression must never gate a GPU")) as gate:
            with self.assertRaisesRegex(lc.LifecycleError, "kernel/ABI descriptor differs"):
                lc._check_provenance_cuda(head["record"]["provenance"], "e" * 64)
            rebound, changes = m._migrated_head(head, c)
            self.assertEqual(lc._check_provenance_cuda(rebound["record"]["provenance"], "e" * 64), rebound["record"]["provenance"])
            gate.assert_not_called()
        self.assertEqual(head, before)
        expected = copy.deepcopy(head); expected["record"]["provenance"]["kernel"] = new_kernel
        self.assertEqual(m.pc._json_dumps(rebound), m.pc._json_dumps(expected))
        h = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
        self.assertEqual(changes, [dict(path="head.record.provenance.kernel", old_sha256=h(old_kernel), new_sha256=h(new_kernel))])
        rebound["record"]["provenance"]["kernel"]["fsl_resident_source_sha256"] = "0" * 64
        self.assertEqual(head, before)
        self.assertEqual(c["new_kernel"], new_kernel)

    def test_initial_full_without_kernel_is_preserved_but_refreshed_missing_or_unbound_old_kernel_refuses(self):
        from maple_syrup import floating_event_lifecycle as lc
        old_kernel, new_kernel = self.real_descriptors()
        c = contract(); c.update(old_kernel=old_kernel, new_kernel=new_kernel)
        head = head_with_kernel(old_kernel); del head["record"]["provenance"]["kernel"]
        with self.assertRaises(m.SourceMigrationError): m._migrated_head(head, c)
        head["record"]["provenance"]["property_basis"] = "initial_full"
        rebound, changes = m._migrated_head(head, c)
        self.assertEqual(rebound, head); self.assertEqual(changes, [])
        self.assertEqual(lc._check_provenance_cuda(rebound["record"]["provenance"], "e" * 64), rebound["record"]["provenance"])
        head = head_with_kernel(new_kernel)
        with self.assertRaisesRegex(m.SourceMigrationError, "old lifecycle provenance kernel"):
            m._migrated_head(head, c)

    def test_every_other_head_and_metadata_field_stays_exact_and_wrong_rebound_kernel_refuses(self):
        old_kernel, new_kernel = self.real_descriptors()
        c = contract(); c.update(old_kernel=old_kernel, new_kernel=new_kernel)
        old = self.metadata(head_with_kernel(old_kernel)); new = copy.deepcopy(old)
        new["head"]["record"]["provenance"]["kernel"] = copy.deepcopy(new_kernel)
        self.assertEqual(len(m._compare_physical_metadata(old, new, c)), 1)
        mutations = (
            ("head", "record", "ledger", "wind_erosion_loss_m3", 0.),
            ("head", "record", "t_s", 7201.),
            ("head", "record", "seq", 4),
            ("head", "record", "provenance", "execution_epoch", "0" * 64),
            ("head", "record", "provenance", "cold_anchor_witness", "0" * 64),
            ("head", "record", "provenance", "kernel", old_kernel),
            ("head", "record", "t_s", 7200),  # JSON number type is preserved, too
            ("routing", "fixture", "changed"),
            ("root", "fixture", "changed"),
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation[:-1]):
                bad = copy.deepcopy(new); place = bad
                for key in mutation[:-2]: place = place[key]
                place[mutation[-2]] = mutation[-1]
                with self.assertRaises(m.SourceMigrationError): m._compare_physical_metadata(old, bad, c)


class ContractTests(unittest.TestCase):
    def test_valid_shape_is_metadata_only_and_exact_purpose_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "contract.json"; value = contract(); path.write_text(json.dumps(value))
            self.assertEqual(m.read_source_migration_contract(path, digest(path)), value)
            self.assertFalse("verified" in value, "a parsed contract is not source or completion authority")

    def test_external_hash_duplicate_nonfinite_identity_device_count_and_policy_refused(self):
        defects = ("sha", "duplicate", "nonfinite", "source", "purpose", "device", "count", "policy", "extra")
        for defect in defects:
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "contract.json"; c = contract()
                if defect == "source": c["new_identity"]["input_manifest_sha256"] = "e" * 64
                elif defect == "purpose": c["new_identity"][m.PURPOSE_KEY] = "qualification"
                elif defect == "device": c["device_mapping"]["destination_logical_ordinal"] = 1
                elif defect == "count": c["expected_n_arrays"] = 0
                elif defect == "policy": c["new_identity"]["wind_soil_water_policy"] = "preserve"
                elif defect == "extra": c["ignore_source"] = True
                raw = json.dumps(c)
                if defect == "duplicate": raw = raw[:-1] + ',"schema":"duplicate"}'
                if defect == "nonfinite": raw = raw.replace('"expected_n_arrays": 49', '"expected_n_arrays": 1e999')
                path.write_text(raw)
                with self.assertRaises((m.SourceMigrationError, m.pc.PondCheckpointError, ValueError)):
                    m.read_source_migration_contract(path, "0" * 64 if defect == "sha" else digest(path))

    def test_symlink_contract_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); p = root / "real.json"; p.write_text(json.dumps(contract()))
            alias = root / "alias.json"; alias.symlink_to(p)
            with self.assertRaises(m.SourceMigrationError): m.read_source_migration_contract(alias, digest(p))


class RealSourceHashTests(unittest.TestCase):
    def test_real_scoped_hashes_and_unlisted_or_changed_scope_source_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp) / "old", Path(tmp) / "new"; old.mkdir(); new.mkdir()
            stable = ("__init__.py", "provenance.py", "dependency.py", "pond_checkpoint.py", "floating_boundary_checkpoint_cuda.py")
            for name in (*stable, *m.PATCH_FILES):
                (old / name).write_text("# old source fixture " + name + "\n")
                shutil.copyfile(old / name, new / name)
            eligibility = {}
            for name in m.PATCH_FILES:
                (new / name).write_text("# repaired source fixture " + name + "\n")
                eligibility[name] = (digest(old / name), digest(new / name))
            (new / m.MODULE).write_bytes(Path(m.__file__).read_bytes())
            c = contract(); old_tree = prov.source_tree_digest(old).as_record(include_files=True)
            c.update(old_source_root=str(old), new_source_root=str(new), old_tree=old_tree,
                     new_tree=prov.source_tree_digest(new).as_record(include_files=True), new_kernel={"source": "e" * 64})
            def refresh():
                c["new_tree"] = prov.source_tree_digest(new).as_record(include_files=True)
                c["old_source_pair"] = dict(maple_syrup_tree_sha256=c["old_tree"]["digest_sha256"],
                    maple_syrup_n_files=c["old_tree"]["file_count"], maple_package_sha256="f" * 64, algorithm=prov.SOURCE_DIGEST_ALGORITHM)
                c["new_source_pair"] = {**c["old_source_pair"], "maple_syrup_tree_sha256": c["new_tree"]["digest_sha256"],
                    "maple_syrup_n_files": c["new_tree"]["file_count"]}
                c["source_changes"] = [dict(path=k, old_sha256=a, new_sha256=b) for k, (a, b) in
                    {**eligibility, m.MODULE: (None, digest(Path(m.__file__)))}.items()]
            refresh()
            with patch.object(m, "OLD_PACKAGE_SHA256", old_tree["digest_sha256"]), patch.object(m, "PATCH_FILES", eligibility), \
                 patch.object(maple_syrup, "__file__", str(new / "__init__.py")), \
                 patch.object(m.bc, "_source_pair", side_effect=lambda: c["new_source_pair"]), \
                 patch.object(m.bc, "_kernel", return_value=c["new_kernel"]):
                m._source_auth(c, old)
                # Re-sealing a changed tree does not allow an unlisted file.
                (new / "unexpected.py").write_text("# unreviewed\n"); refresh()
                with self.assertRaises(m.SourceMigrationError): m._source_auth(c, old)
                (new / "unexpected.py").unlink()
                # Even the declared source manifest cannot change hashing/scope code.
                (new / "provenance.py").write_text("# changed scope\n"); refresh()
                with self.assertRaises(m.SourceMigrationError): m._source_auth(c, old)


class ExactArchiveTests(unittest.TestCase):
    def make(self, directory, *, change=None, count=49):
        directory.mkdir()
        arrays = {name: {} for name in m.bc.ARRAY_FILES}
        for i in range(count):
            values = np.array([np.nextafter(0., 1.), -0.], dtype=np.float64)
            if change == "value" and i == count - 1: values[1] = .25
            if change == "dtype" and i == count - 1: values = values.astype(np.float32)
            if change == "fortran" and i == count - 1: values = np.asfortranarray(np.arange(4.).reshape(2, 2))
            arrays[m.bc.ARRAY_FILES[i % 2]]["fixture_" + str(i)] = values
        meta = {"arrays": {}, "files": {}}
        for name, values in arrays.items():
            np.savez(directory / name, **values)
            meta["arrays"][name] = m.bc._table_of(values)
            meta["files"][name] = {"sha256": digest(directory / name), "size": (directory / name).stat().st_size}
        return meta

    def test_all_49_headers_and_subnormal_signed_zero_bytes_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "old", Path(tmp) / "new"
            old, new = self.make(a), self.make(b)
            self.assertEqual(m._compare_payload_archives(a, b, old, new, 1 << 20, 49), 49)

    def test_resealed_wrong_value_dtype_census_and_fortran_header_refused(self):
        for change in ("value", "dtype", "count", "fortran"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                a, b = Path(tmp) / "old", Path(tmp) / "new"
                old = self.make(a, count=48 if change == "count" else 49,
                                change="fortran" if change == "fortran" else None)
                new = self.make(b, count=48 if change == "count" else 49,
                                change=None if change == "count" else change)
                with self.assertRaises((m.SourceMigrationError, m.pc.PondCheckpointError)):
                    m._compare_payload_archives(a, b, old, new, 1 << 20, 49)


class RefusalAndCleanupTests(unittest.TestCase):
    def test_ordinary_native_reader_still_refuses_other_source_before_arrays(self):
        data = {key: None for key in m.bc.MANIFEST_KEYS}
        data.update(profile=m.bc.PROFILE, schema=m.bc.SCHEMA, identity={"fixture": True},
                    source={"old_fixture": True}, kernel={})
        data = m.pc._seal_manifest(data)
        with patch.object(m.bc, "_read_json", return_value=data), \
             patch.object(m.bc, "_source_pair", return_value={"new_fixture": True}), \
             patch.object(m.bc, "_read_arrays") as arrays:
            with self.assertRaisesRegex(m.bc.AcceptedBoundaryCheckpointError, "source pair mismatch"):
                m.bc._check_manifest(Path("/CPU_FIXTURE_NOT_READ"), data["identity"],
                    data["manifest_sha256"], 1 << 20, None)
            arrays.assert_not_called()

    def test_device_gate_precedes_contract_and_payload_read(self):
        with patch.object(m.bc, "_gate", side_effect=m.SourceMigrationError("fixture wrong device")), \
             patch.object(m, "read_source_migration_contract") as reader:
            with self.assertRaises(m.SourceMigrationError):
                m.migrate_accepted_boundary_checkpoint_cuda("/CPU_OLD_NOT_READ", "/CPU_NEW_NOT_WRITTEN", Mock(),
                    contract_path="/CPU_CONTRACT_NOT_READ", expected_contract_sha256="a" * 64,
                    old_source_root="/CPU_SOURCE_NOT_READ", closure_history=[], original_topology=object(),
                    bed_context=object(), terrain_source=object(), expected_device_id=0,
                    available_bytes_fn=lambda: 1 << 30, host_available_bytes_fn=lambda: 1 << 30,
                    memory_budget_bytes=1 << 30, host_memory_budget_bytes=1 << 30)
            reader.assert_not_called()

    def test_mocked_native_factory_failure_disposes_private_stage_and_preserves_old_bytes_links(self):
        # This tests IO/control cleanup only; no native completion is asserted.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); old = root / "old"; old.mkdir(); target = root / "new.native"
            files = {}
            for name in m.bc.ARRAY_FILES:
                (old / name).write_bytes(b"CPU_SYNTHETIC_PAYLOAD_NOT_A_MODEL")
                files[name] = dict(size=(old / name).stat().st_size, sha256=digest(old / name))
            (old / m.bc.MANIFEST_NAME).write_text("{}")
            before = {name: (digest(old / name), (old / name).stat().st_nlink) for name in (m.bc.MANIFEST_NAME, *m.bc.ARRAY_FILES)}
            c = contract(); c["old_directory"] = str(old)
            c["old_kernel"], c["new_kernel"] = HeadSourceBindingTests.real_descriptors(self)
            meta = dict(files=files, arrays={name: {} for name in m.bc.ARRAY_FILES},
                        head=head_with_kernel(c["old_kernel"]),
                        wind_context={"record": {"device_id": 0}}, routing={"closure_history": []})
            fcu = ModuleType("maple_syrup.floating_soil_layers_cuda"); fcu.admit = Mock()
            quotas = dict(available_bytes_fn=lambda: 1 << 30, host_available_bytes_fn=lambda: 1 << 30,
                reserve_bytes=0, host_reserve_bytes=0, memory_budget_bytes=1 << 30, host_memory_budget_bytes=1 << 30)
            with patch.object(m.bc, "_gate", return_value=(object(), 0)), patch.object(m.bc, "_quota", return_value=quotas), \
                 patch.object(m.bc, "_cold_bytes", return_value=0), patch.object(m.bc, "_runtime", return_value={}), \
                 patch.object(m.bc, "_audit_table", return_value=1), patch.object(m.bc, "_need_bytes", return_value=(0, 0)), \
                 patch.object(m.bc, "_bed_specs", return_value={}), patch.object(m.bc, "_state_specs", return_value={}), \
                 patch.object(maple_syrup, "floating_soil_layers_cuda", fcu, create=True), \
                 patch.object(m, "read_source_migration_contract", return_value=c), patch.object(m, "_source_auth"), \
                 patch.object(m, "_old_manifest", return_value=(old, meta, m.bc._file_stamps(old))), \
                 patch.object(m.bc, "load_accepted_boundary_checkpoint_cuda", side_effect=RuntimeError("mock factory refused")) as load, \
                 patch.object(m.bc, "save_accepted_boundary_checkpoint_cuda") as save, \
                 patch.dict("os.environ", CUDA_VISIBLE_DEVICES=c["device_mapping"]["destination_physical_uuid"]):
                with self.assertRaisesRegex(RuntimeError, "mock factory refused"):
                    m.migrate_accepted_boundary_checkpoint_cuda(str(old), target, Mock(), contract_path=root / "notread.json",
                        expected_contract_sha256="a" * 64, old_source_root=root, closure_history=[], original_topology=object(),
                        bed_context=object(), terrain_source=object(), expected_device_id=0, **quotas)
                save.assert_not_called()
                seen = {}
                def mock_load(path, *_args, **_kw):
                    seen["private"] = Path(path)
                    staged = json.loads((Path(path) / m.bc.MANIFEST_NAME).read_text())
                    self.assertEqual(staged["head"]["record"]["provenance"]["kernel"], c["new_kernel"])
                    from maple_syrup import floating_event_lifecycle as lc
                    lc._check_provenance_cuda(staged["head"]["record"]["provenance"], "e" * 64)
                    seen["private_seal"] = staged["manifest_sha256"]
                    return m.bc.AcceptedBoundaryRestore(object(), object(), object(), staged["manifest_sha256"])
                def mock_save(path, *_args, **_kw):
                    path.mkdir()
                    for name in (m.bc.MANIFEST_NAME, *m.bc.ARRAY_FILES):
                        shutil.copyfile(old / name, path / name)
                    return dict(path=path, manifest_sha256="f" * 64)
                load.side_effect = mock_load; save.side_effect = mock_save
                with patch.object(m, "verify_migrated_accepted_boundary_checkpoint", return_value={"CPU_MOCK_ONLY": True}):
                    result = m.migrate_accepted_boundary_checkpoint_cuda(str(old), target, Mock(),
                        contract_path=root / "notread.json", expected_contract_sha256="a" * 64,
                        old_source_root=root, closure_history=[], original_topology=object(), bed_context=object(),
                        terrain_source=object(), expected_device_id=0, **quotas)
                self.assertFalse(seen["private"].exists())
                self.assertNotEqual(result.restored.manifest_sha256, seen["private_seal"])
                self.assertEqual(result.restored.manifest_sha256, result.checkpoint["manifest_sha256"])
                self.assertEqual(save.call_args.args[3], c["new_identity"])
                self.assertEqual(save.call_args.kwargs["closure_history"], [])
                self.assertTrue(target.is_dir())
            self.assertEqual(list(root.glob(".source-migration-*")), [])
            self.assertEqual(before, {name: (digest(old / name), (old / name).stat().st_nlink)
                                     for name in (m.bc.MANIFEST_NAME, *m.bc.ARRAY_FILES)})


if __name__ == "__main__":
    unittest.main()
