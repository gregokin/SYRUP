"""CPU source/contract tests of the separately named full-depth timing migration family.

Identities, rosters and refusals only. No CUDA context, checkpoint payload, array
or model event exists here, and synthetic source trees are explicit stand-ins: the
actual 49-array / eight-group native migration and ordinary reload are Root's.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import maple_syrup
from maple_syrup import accepted_boundary_source_migration_cuda as native

GPU1 = "GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75"
GPU0 = "GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871"
REFUSAL = native.SourceMigrationError


def old_identity():
    return dict(schema="masy.paired_restart_identity.v1", source_lock_sha256="a" * 64, device_uuid=GPU1,
        input_manifest_sha256="b" * 64, genesis_manifest_sha256="c" * 64, case_identity_sha256="d" * 64,
        prepared_case_fingerprint="e" * 64, soil_config_sha256="1" * 64, original_topology_sha256="2" * 64,
        original_identity_sha256="3" * 64, sequence_sha256="4" * 64,
        hydraulics={"class": "CPU_FIXTURE_ONLY", "theta": 0.9, "n": 1})


def new_identity(purpose="timing"):
    return {**old_identity(), "source_lock_sha256": "9" * 64, "profile": native.TIMING_NEW_PROFILE,
            native.TIMING_PURPOSE_KEY: purpose}


def contract(**changes):
    value = dict(schema=native.TIMING_SCHEMA, patch_id=native.TIMING_PATCH_ID, purpose="timing",
        old_source_root="/CPU_FIXTURE/old", new_source_root="/CPU_FIXTURE/new", old_tree={}, new_tree={},
        old_source_pair={}, new_source_pair={}, old_kernel={"k": 0}, new_kernel={"k": 1}, source_changes=[],
        old_directory="/CPU_FIXTURE/old.native", old_manifest_sha256="f" * 64, old_identity=old_identity(),
        new_identity=new_identity(), expected_n_arrays=49,
        device_mapping=dict(source_physical_uuid=GPU1, destination_physical_uuid=GPU1,
                            source_logical_ordinal=0, destination_logical_ordinal=0))
    value.update(changes)
    return value


def written(root, value, name="contract.json"):
    path = Path(root).resolve() / name
    path.write_bytes(json.dumps(value, sort_keys=True).encode())
    return str(path), hashlib.sha256(path.read_bytes()).hexdigest()


class ContractFamilyTests(unittest.TestCase):
    def test_timing_contract_reads_and_binds_profile_purpose_and_49_arrays(self):
        for purpose in native.TIMING_PURPOSES:
            with tempfile.TemporaryDirectory() as tmp:
                path, sha = written(tmp, contract(purpose=purpose, new_identity=new_identity(purpose)))
                c = native.read_full_depth_timing_migration_contract(path, sha)
            self.assertEqual(c["new_identity"]["profile"], "masy.paired_full_depth_water1_timing_runner.cuda.v1")
            self.assertEqual(c["new_identity"][native.TIMING_PURPOSE_KEY], purpose)
            self.assertEqual(set(c["new_identity"]) - set(c["old_identity"]), {"profile", native.TIMING_PURPOSE_KEY})
            self.assertEqual(c["expected_n_arrays"], 49)

    def test_the_two_families_never_read_each_other(self):
        self.assertNotEqual(native.TIMING_SCHEMA, native.SCHEMA)
        self.assertNotEqual(native.TIMING_PATCH_ID, native.PATCH_ID)
        self.assertNotEqual(native.TIMING_RECEIPT_SCHEMA, native.RECEIPT_SCHEMA)
        self.assertNotEqual(native.TIMING_PURPOSE_KEY, native.PURPOSE_KEY)
        with tempfile.TemporaryDirectory() as tmp:
            path, sha = written(tmp, contract())
            with self.assertRaises(REFUSAL):
                native.read_source_migration_contract(path, sha)          # the unchanged shallow reader
            for name, changes in (("shallow", dict(schema=native.SCHEMA, patch_id=native.PATCH_ID)),
                                  ("mixed_a", dict(schema=native.TIMING_SCHEMA, patch_id=native.PATCH_ID)),
                                  ("mixed_b", dict(schema=native.SCHEMA, patch_id=native.TIMING_PATCH_ID))):
                other, other_sha = written(tmp, contract(**changes), name + ".json")
                with self.subTest(name=name), self.assertRaises(REFUSAL):
                    native.read_full_depth_timing_migration_contract(other, other_sha)
                if name != "shallow":
                    with self.subTest(name=name, reader="shallow"), self.assertRaises(REFUSAL):
                        native.read_source_migration_contract(other, other_sha)

    def test_public_entry_points_bind_exactly_one_family_before_any_checkpoint_read(self):
        self.assertEqual((native._SHALLOW_FAMILY.patch_id, native._SHALLOW_FAMILY.receipt_schema),
                         (native.PATCH_ID, native.RECEIPT_SCHEMA))
        self.assertEqual((native._TIMING_FAMILY.patch_id, native._TIMING_FAMILY.receipt_schema),
                         (native.TIMING_PATCH_ID, native.TIMING_RECEIPT_SCHEMA))
        with tempfile.TemporaryDirectory() as tmp:
            timing, timing_sha = written(tmp, contract())
            shallow, shallow_sha = written(tmp, contract(schema=native.SCHEMA, patch_id=native.PATCH_ID), "shallow.json")
            with patch.object(native, "_old_manifest", Mock(side_effect=AssertionError("no checkpoint read"))) as manifest, \
                 patch.object(native, "_source_auth", Mock(side_effect=AssertionError("no source read"))), \
                 patch.object(native, "_timing_source_auth", Mock(side_effect=AssertionError("no source read"))):
                with self.assertRaises(REFUSAL):
                    native.verify_migrated_accepted_boundary_checkpoint(tmp, "f" * 64, contract_path=timing,
                        expected_contract_sha256=timing_sha, old_source_root=tmp)
                with self.assertRaises(REFUSAL):
                    native.verify_full_depth_timing_migrated_accepted_boundary_checkpoint(tmp, "f" * 64,
                        contract_path=shallow, expected_contract_sha256=shallow_sha, old_source_root=tmp)
            manifest.assert_not_called()

    def test_wrong_external_sha_or_unclosed_fields_refuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, sha = written(tmp, contract())
            with self.assertRaises(REFUSAL):
                native.read_full_depth_timing_migration_contract(path, "0" * 64)
            extra, extra_sha = written(tmp, {**contract(), "allow_any_source": True}, "extra.json")
            with self.assertRaises(REFUSAL):
                native.read_full_depth_timing_migration_contract(extra, extra_sha)


class IdentityRefusalTests(unittest.TestCase):
    def refused(self, **changes):
        with tempfile.TemporaryDirectory() as tmp:
            path, sha = written(tmp, contract(**changes))
            with self.assertRaises(REFUSAL):
                native.read_full_depth_timing_migration_contract(path, sha)

    def test_old_identity_must_be_the_closed_historical_full_depth_identity(self):
        for key, value in (("profile", native.OLD_PROFILE), ("input_schema", native.INPUT_SCHEMA),
                           ("sequence_schema", "masy.bare_wind_water_wind_sequence.v1"),
                           (native.PURPOSE_KEY, "production"), ("wind_soil_water_policy", "remove_net_erosion"),
                           ("soil_policy", {"bottom_drainage": "open_through_base"}), ("hydraulic_limiter", "donor")):
            with self.subTest(extra=key):
                self.refused(old_identity={**old_identity(), key: value},
                             new_identity={**new_identity(), key: value})
        for key in sorted(native.TIMING_OLD_IDENTITY_KEYS):
            old, new = old_identity(), new_identity()
            del old[key]; del new[key]
            with self.subTest(missing=key):
                self.refused(old_identity=old, new_identity=new)

    def test_new_identity_adds_only_the_named_profile_and_exact_purpose(self):
        base = new_identity()
        cases = dict(
            no_purpose={k: v for k, v in base.items() if k != native.TIMING_PURPOSE_KEY},
            no_profile={k: v for k, v in base.items() if k != "profile"},
            other_purpose={**base, native.TIMING_PURPOSE_KEY: "qualification"},
            shallow_profile={**base, "profile": native.NEW_PROFILE},
            current_profile={**base, "profile": "masy.paired_terrain_runner.current_20261203.cuda.v1"},
            shallow_purpose_key={**base, native.PURPOSE_KEY: "production"},
            soil_policy={**base, "soil_policy": {"bottom_drainage": "open_through_base"}},
            wind_policy={**base, "wind_soil_water_policy": "remove_net_erosion"},
            input_schema={**base, "input_schema": native.INPUT_SCHEMA})
        for name, identity in cases.items():
            with self.subTest(case=name):
                self.refused(new_identity=identity)
        self.refused(purpose="production", new_identity={**base, native.TIMING_PURPOSE_KEY: "production"})

    def test_every_physical_leaf_including_forcing_and_hydraulics_is_unchanged(self):
        for key in sorted(native.TIMING_OLD_IDENTITY_KEYS - {"source_lock_sha256", "device_uuid", "hydraulics", "schema"}):
            with self.subTest(changed=key):
                self.refused(new_identity={**new_identity(), key: "7" * 64})
        self.refused(new_identity={**new_identity(), "hydraulics": {"class": "CPU_FIXTURE_ONLY", "theta": 0.8, "n": 1}})
        # 1 and 1.0 compare equal in Python; they are different physical leaves here.
        self.refused(new_identity={**new_identity(), "hydraulics": {"class": "CPU_FIXTURE_ONLY", "theta": 0.9, "n": 1.0}})
        self.refused(new_identity={**new_identity(), "schema": "masy.paired_restart_identity.v2"})

    def test_source_lock_device_mapping_and_array_census_are_explicit(self):
        mapping = contract()["device_mapping"]
        self.refused(new_identity={**new_identity(), "source_lock_sha256": "a" * 64})          # no new lock
        self.refused(new_identity={**new_identity(), "device_uuid": GPU0})                     # unmapped device
        self.refused(device_mapping={**mapping, "destination_physical_uuid": GPU0})            # mapping != identity
        self.refused(device_mapping={**mapping, "destination_logical_ordinal": 1})
        self.refused(device_mapping={**mapping, "source_physical_uuid": "GPU-1"})
        self.refused(device_mapping={**mapping, "any_device": True})
        for count in (48, 50, 49.0, True):
            with self.subTest(arrays=count):
                self.refused(expected_n_arrays=count)
        self.refused(old_manifest_sha256="F" * 64)


class RosterTests(unittest.TestCase):
    def test_roster_is_the_thirteen_reviewed_files_and_never_this_module(self):
        roster = native.TIMING_PATCH_FILES
        self.assertEqual(len(roster), 13)
        self.assertNotIn(native.MODULE, roster)
        for name, (old, new) in roster.items():
            self.assertTrue(name.endswith(".py") and "/" not in name)
            self.assertRegex(new, r"\A[0-9a-f]{64}\Z")
            self.assertTrue(old is None or (len(old) == 64 and old != new))
        self.assertEqual([name for name, (old, _new) in roster.items() if old is None], ["floating_wind_water_loss.py"])
        # The three numerical repairs end at the very hashes the accepted shallow migration qualified.
        for name, (_old, new) in native.PATCH_FILES.items():
            self.assertEqual(roster[name][1], new)
        for validator in ("provenance.py", "dependency.py", "pond_checkpoint.py"):
            self.assertNotIn(validator, roster)
        self.assertEqual(native.TIMING_OLD_PACKAGE_SHA256,
                         "555ba7405e7e237bd90ef68425001701f059f10489eeaea643eccdd71a0799f8")
        self.assertNotEqual(native.TIMING_OLD_PACKAGE_SHA256, native.OLD_PACKAGE_SHA256)

    def test_roster_equals_the_supplied_source_identity_file_when_present(self):
        candidates = [os.environ.get("WATER1_TIMING_SOURCE_ROSTER")] + [
            str(parent / "timing_source_roster.json") for parent in Path(__file__).resolve().parents]
        found = next((Path(p) for p in candidates if p and Path(p).is_file()), None)
        if found is None:
            self.skipTest("timing_source_roster.json is not beside this checkout; set WATER1_TIMING_SOURCE_ROSTER")
        supplied = json.loads(found.read_text())
        self.assertEqual(supplied["old_package_sha256"], native.TIMING_OLD_PACKAGE_SHA256)
        changed = {name: tuple(pair) for name, pair in supplied["changed_source_files"].items()}
        self.assertEqual(len(changed), 14)
        self.assertIsNone(changed[native.MODULE][0])
        del changed[native.MODULE]
        self.assertEqual(changed, native.TIMING_PATCH_FILES)


class SourceAuthTests(unittest.TestCase):
    """Synthetic file censuses stand in for the two package trees; hashing is not re-tested."""

    COMMON = {"provenance.py": "1" * 64, "dependency.py": "2" * 64, "pond_checkpoint.py": "3" * 64,
              "pond_event.py": "4" * 64}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.old_root = Path(self.tmp.name).resolve()
        self.new_root = Path(maple_syrup.__file__).resolve().parent
        self.own = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
        roster = native.TIMING_PATCH_FILES
        self.old_files = {**self.COMMON, **{k: old for k, (old, _n) in roster.items() if old is not None}}
        self.new_files = {**self.COMMON, **{k: new for k, (_o, new) in roster.items()}, native.MODULE: self.own}
        self.old_digest, self.new_digest = native.TIMING_OLD_PACKAGE_SHA256, "8" * 64
        self.kernel = {"k": 1}

    def record(self, root, files, digest):
        return dict(root=str(root), algorithm=native.prov.SOURCE_DIGEST_ALGORITHM, digest_sha256=digest,
                    file_count=len(files), total_bytes=0, files=[[k, files[k]] for k in sorted(files)])

    def trees(self):
        return {self.old_root: self.record(self.old_root, self.old_files, self.old_digest),
                self.new_root: self.record(self.new_root, self.new_files, self.new_digest)}

    def contract(self):
        trees = self.trees()
        old, new = trees[self.old_root], trees[self.new_root]
        pair = lambda r: {"maple_syrup_tree_sha256": r["digest_sha256"], "maple_syrup_n_files": r["file_count"],
                          "maple_package_sha256": "9" * 64, "algorithm": r["algorithm"]}
        rows = [dict(path=k, old_sha256=o, new_sha256=n) for k, (o, n) in
                {**native.TIMING_PATCH_FILES, native.MODULE: (None, self.own)}.items()]
        return contract(old_source_root=str(self.old_root), new_source_root=str(self.new_root),
            old_tree=copy.deepcopy(old), new_tree=copy.deepcopy(new), old_source_pair=pair(old),
            new_source_pair=pair(new), new_kernel=dict(self.kernel), source_changes=rows)

    def run_auth(self, c, auth=None, kernel=None):
        trees = self.trees()
        digest = lambda root: SimpleNamespace(as_record=lambda include_files=False: copy.deepcopy(trees[Path(root)]))
        live = {"maple_syrup_tree_sha256": self.new_digest, "maple_syrup_n_files": len(self.new_files),
                "maple_package_sha256": "9" * 64, "algorithm": native.prov.SOURCE_DIGEST_ALGORITHM}
        with patch.object(native.prov, "source_tree_digest", digest), \
             patch.object(native.bc, "_source_pair", lambda: dict(live)), \
             patch.object(native.bc, "_kernel", lambda: dict(self.kernel if kernel is None else kernel)):
            return (auth or native._timing_source_auth)(c, str(self.old_root))

    def test_exact_old_package_and_fourteen_file_delta_is_accepted(self):
        self.assertIsNone(self.run_auth(self.contract()))

    def test_any_other_source_pair_or_roster_refuses(self):
        def other_old_package(self): self.old_digest = native.OLD_PACKAGE_SHA256
        def extra_changed_file(self): self.new_files["pond_event.py"] = "5" * 64
        def per_step_file_differs(self): self.new_files["pond_transport.py"] = "6" * 64
        def roster_file_not_updated(self): self.new_files["floating_pond_cuda.py"] = self.old_files["floating_pond_cuda.py"]
        def new_file_absent(self): del self.new_files["floating_wind_water_loss.py"]
        def extra_new_file(self): self.new_files["unreviewed_helper.py"] = "7" * 64
        def provenance_changed(self): self.new_files["provenance.py"] = "7" * 64
        def pond_checkpoint_changed(self): self.new_files["pond_checkpoint.py"] = "7" * 64
        def stale_module_hash(self): self.new_files[native.MODULE] = "7" * 64
        def old_tree_has_migration_module(self): self.old_files[native.MODULE] = "7" * 64
        for defect in (other_old_package, extra_changed_file, per_step_file_differs, roster_file_not_updated,
                       new_file_absent, extra_new_file, provenance_changed, pond_checkpoint_changed,
                       stale_module_hash, old_tree_has_migration_module):
            with self.subTest(defect=defect.__name__):
                self.setUp()
                defect(self)
                with self.assertRaises(REFUSAL):
                    self.run_auth(self.contract())

    def test_contract_must_state_the_same_trees_pairs_kernel_and_rows(self):
        def tree(c): c["new_tree"]["files"][0][1] = "0" * 64
        def pair(c): c["new_source_pair"]["maple_package_sha256"] = "0" * 64
        def old_pair(c): c["old_source_pair"]["maple_syrup_tree_sha256"] = native.OLD_PACKAGE_SHA256
        def rows_missing(c): c["source_changes"].pop()
        def rows_extra(c): c["source_changes"].append(dict(path="pond_event.py", old_sha256="4" * 64, new_sha256="4" * 64))
        def rows_open(c): c["source_changes"][0]["note"] = "anything"
        def root(c): c["new_source_root"] = c["old_source_root"]
        for defect in (tree, pair, old_pair, rows_missing, rows_extra, rows_open, root):
            with self.subTest(defect=defect.__name__):
                c = self.contract()
                defect(c)
                with self.assertRaises(REFUSAL):
                    self.run_auth(c)
        with self.assertRaises(REFUSAL):
            self.run_auth(self.contract(), kernel={"k": 2})

    def test_the_shallow_guard_is_unchanged_and_refuses_the_full_depth_pair(self):
        with self.assertRaises(REFUSAL):
            self.run_auth(self.contract(), auth=native._source_auth)
        # ...and the shallow branch still demands its own unchanged accepted-boundary validator.
        import inspect
        source = inspect.getsource(native._source_auth)
        self.assertIn('"floating_boundary_checkpoint_cuda.py"', source)
        self.assertIn("OLD_PACKAGE_SHA256", source)
        self.assertNotIn("TIMING", source)
        self.assertNotIn("TIMING", inspect.getsource(native.read_source_migration_contract))
        timing = inspect.getsource(native._timing_source_auth)
        self.assertIn('("provenance.py", "dependency.py", "pond_checkpoint.py")', timing)


class OldPhysicalTests(unittest.TestCase):
    RECORD = dict(schema="maple_syrup.floating_wind_context.cuda.v1", shape=[2, 2], n_classes=1,
        descriptor_sha256="a" * 64, source_witness="CPU_FIXTURE_ONLY", config_sha256="b" * 64,
        representation="dense", backend="cuda", device_id=0)

    def old(self, record=None, ledger=None, drainage="open"):
        return dict(config=dict(bottom_drainage=drainage),
                    head=dict(record=dict(ledger=dict(rain_m3=0.0) if ledger is None else ledger)),
                    wind_context=dict(record=dict(self.RECORD if record is None else record)))

    def test_original_preserve_full_depth_boundary_is_admitted(self):
        self.assertIsNone(native._timing_old_physical(self.old()))

    def test_wind_loss_policy_ledger_or_open_through_base_refuse(self):
        loss_record = {**self.RECORD, "schema": "maple_syrup.floating_wind_context.cuda.wind_net_erosion.v1",
                       "soil_water_policy": "remove_net_erosion"}
        for name, old in (("loss_context", self.old(record=loss_record, ledger=dict(wind_erosion_loss_m3=0.0))),
                          ("loss_ledger_only", self.old(ledger=dict(wind_erosion_loss_m3=0.0))),
                          ("policy_key_only", self.old(record={**self.RECORD, "soil_water_policy": "preserve"})),
                          ("open_through_base", self.old(drainage="open_through_base"))):
            with self.subTest(case=name), self.assertRaises(REFUSAL):
                native._timing_old_physical(old)

    def test_shared_proof_functions_are_reused_not_copied(self):
        import inspect
        core = inspect.getsource(native._migrate) + inspect.getsource(native._verify)
        for shared in ("_old_manifest(", "_migrated_head(", "_copy_payload(", "_compare_physical_metadata(",
                       "_compare_payload_archives(", "bc.load_accepted_boundary_checkpoint_cuda(",
                       "bc.save_accepted_boundary_checkpoint_cuda(", "bc.read_accepted_boundary_manifest("):
            self.assertIn(shared, core)
        for public in (native.migrate_accepted_boundary_checkpoint_cuda,
                       native.migrate_full_depth_timing_accepted_boundary_checkpoint_cuda):
            self.assertIn("_migrate(", inspect.getsource(public))
        self.assertIn("_SHALLOW_FAMILY", inspect.getsource(native.migrate_accepted_boundary_checkpoint_cuda))
        self.assertIn("_TIMING_FAMILY", inspect.getsource(native.migrate_full_depth_timing_accepted_boundary_checkpoint_cuda))


if __name__ == "__main__":
    unittest.main()
