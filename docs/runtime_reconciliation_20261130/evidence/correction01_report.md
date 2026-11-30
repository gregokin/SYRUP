# Correction 01 report — runtime reconciliation (uncommitted, awaiting Root review)

Runtime src: all eight files byte-identical to incoming_snapshot (cmp-checked, no `RUNTIME-DIFF`).

## 1. Root controls adopted
`root_masked_controls.py` reviewed (geometry, refusal-without-mutation, EXPORT/zero-conveyance topology, 30-step
retention and NumPy/Numba/CUDA parity checks are sound) and adopted as `tests/additional_cases/test_current_routing.py`
with a docstring and one change: the non-device case now `pytest.importorskip('numba')` (CuPy already importorskip), so only an
absent package skips; real compile/launch/physics failures fail. CPU result here: 5 passed, 2 skipped (cupy absent). Not run on GPU (per prompt).

## 2. Path portability (benchmarks/additional_cases)
- `prepare_p1.py`: `CODE_ROOT` = `Path(__file__).resolve().parents[2]`; `FIXTURE_ROOT` = env `SYRUP_FIXTURE_ROOT` or CODE_ROOT.
  `SYRUP_ROOT` kept as historical alias of FIXTURE_ROOT (data/build/capture paths). `LOCAL_RAIN_INDEX_PATCH` now from CODE_ROOT.
  New `CASE_TREES` = {CODE_ROOT/cases, FIXTURE_ROOT/cases}; write guards in p1 and the six other prepare scripts
  (abbott, companion, remo, rfid, shrubland, wise) use `*CASE_TREES` instead of the single data-root cases dir.
  `DEFAULT_REFERENCE` honours env `SYRUP_MAHLERAN_REFERENCE` (default unchanged `/home/okin/MAHLERAN`). Pins, build admission, output guards, CLI options unchanged.
- `compare_first_case.py`, `extract_native_forcing.py`, `compare_wise_index_fix.py`: live default roots now FIXTURE_ROOT convention (env, default checkout); `--root` etc. unchanged. No implementation module imported from the fixture root.
- Historical receipt paths, recipe.yaml `root:` values untouched. Only remaining `/home/okin` literal in these scripts: the MAHLERAN reference default.
- Behavioural consequence: default `SYRUP_FIXTURE_ROOT` is now the candidate, so data-dependent tests skip on a clean clone instead of silently using the original dirty tree. With `SYRUP_FIXTURE_ROOT=/home/okin/SYRUP` they run.

## 3. Test metadata
`test_current_build_policy.py`: module-wide skipif replaced by `needs_data` applied only to the five tests that read archived builds
(95-source verification, historical read-only identities, infilt guard, changed-source, CLI default prepare). Defaults/partition, unknown build,
historical-build refusal before output (API+CLI), API defaults now run without data. Added 3 pure tests (patch from CODE_ROOT; env redirects data/builds but not code;
unknown-build refusal writes nothing). `test_prepare_companion.py` delta = path/skip edits from the first run.
Deliberately archival (conditional, explicit reasons): the five tests above, `test_prepare_*` replays, all of `tests/additional_cases_frozen`
(also historical MAPLE39 cache). `portable_fixtures.md` rewritten (removed the false "no-skip" claim; documents valid flags: prepare_p1 has `--reference`, not `--mahleran-root`).

## 4. Docs
`docs/runtime_reconciliation_20261130.md` rewritten: package 181/b9cf01c1…, current pair MAPLE 9f/412/fbc504bb…, archival 39/351/af546…, Root evidence, known historical source-pin refusal
(`test_merged_digest_is_an_explicit_pin…`), no coupled/MASY qualification; task-only aggregate placeholder removed. Short dated note appended to AGENTS.md only (4 lines added, existing text intact).
I took the "9f/412/fbc" and "39/351/af546" identities from your prompt/review notes and did not recompute them.

## 5. Checks (existing MAPLE .venv, PYTHONPATH=candidate/src, CUDA_VISIBLE_DEVICES empty)
- `pytest tests/additional_cases`, no data: 35 passed, 106 skipped (all skips archival/optional-CuPy, reasons explicit).
- same with `SYRUP_FIXTURE_ROOT=/home/okin/SYRUP`: 138 passed, 3 skipped (2 CuPy, 1 spreadsheet extraction).
- `pytest tests/additional_cases_frozen` with live fixture root: 149 passed, 5 skipped (unchanged); without data root, with collection_compat: 30 passed, 151 skipped.
- py_compile of all benchmark scripts OK. Live /home/okin/SYRUP only read.
Not run: GPU, storms, broad baseline sweeps, shared-storage lane.

## Delta vs snapshot / publication list
Changed vs snapshot: the 10 benchmark scripts above, `test_current_build_policy.py`, `test_prepare_companion.py`, the frozen tests already edited in run 1 (path/skip), pyproject.toml (testpaths only, as before).
New: test_current_routing.py, docs/runtime_reconciliation_20261130.md, portable_fixtures.md; AGENTS.md appended. Full list: `evidence_filelist_c1.txt` (82 files); deltas: `evidence/c1_deltas.txt`.
Earlier `evidence_candidate_manifest.json` is superseded and is not an identity.

## Remaining limits
Archival integration tests depend on external data (392 MB inputs, builds, MAPLE39 cache); the MAHLERAN reference default remains a machine path unless overridden.
