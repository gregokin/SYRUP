# Runtime reconciliation — 2026-11-30

Reconciles previously uncommitted runtime patches and companion material with main `e6fef1c`.

## Source identity (new)
- SYRUP production package: **181 files, sha256 `b9cf01c1ca434b9a66c6bd69be8e1b118e344064a766087c4dfe884353972625`**
  (173 production files byte-identical to main; seven patched modules `case_import`, `legacy_case`, `legacy_driver`,
  `legacy_gpu_driver`, `rfid_case`, `routing`, `sediment_experiment`, plus new `masked_case.py`).
- Current-source pair for qualification: MAPLE `9f466d2c` (412-file package, sha256
  `fbc504bbcd1ec0c02e6a96089134a06187532455ef7ba5e6f146801c8313c02e`) with the package above.
- Separate ARCHIVAL pair (historical additional-case replays only): MAPLE `39bcf79e` (351-file package, sha256
  `af54626ab432670539ed71480fd884f13581dfdfcfec63d7c85053ca215adfec`). Never used as a fallback for current work.

## Behaviour and scope
Default strict routing is unchanged; masked NoData/pit/flat handling is explicit opt-in; source/terrain guards, GPU
forwarding and digest checks are intact. No physics, tolerance, infiltration, sediment or default changes. By default
the three cross-project physical tests are excluded before import and reported NOT SELECTED; explicit `cpu|device|all`
lanes require real MAPLE/MASY roots and refuse absent/wrong ones
(`docs/testing_shared_storage_qualification.md`). `patches/maple_closed_windowed_import.*` is a historical artifact
(MAPLE base 963b06ad), never applied to live MAPLE. Test/data portability: `docs/additional_mahleran_cases/portable_fixtures.md`.

## Root evidence (independent, recorded in the task directory)
Current-source core 419 passed/28 skipped (candidate = baseline); storage 258 passed/7 skipped plus one explicit
historical source-pin assertion, identical on baseline and candidate; GPU0 controls 38 passed/1 skipped; collection
lane 24 passed/3 skipped (default collection 2321); historical additional-case replay 149 passed/5 skipped.
The final adopted self-contained controls separately passed all seven tests on GPU0.
Adopted self-contained controls: `tests/additional_cases/test_current_routing.py`.

Final focused path checks: 138 passed/3 skipped with explicitly selected archival data; 35 passed/106 skipped without archival data. The latter still executes the pure routing and source/refusal controls. Final acceptance details, commands and source manifests are in [the verification record](runtime_reconciliation_20261130/verification.json).

## Known limits
- **Known historical source-pin refusal:** `tests/shared_storage_compat/test_source_lock_and_api.py::test_merged_digest_is_an_explicit_pin_and_historical_pins_are_retained` asserts the old exact **MAPLE** package `af54626a…`. With tested MAPLE `fbc504bb…`, it fails on both baseline main and this candidate. Changing SYRUP alone does not cause this assertion. The test and its pin are preserved, not bypassed.
- This is a new source identity. Immutable MASY source/runtime profiles and historical locks are NOT rebound and need
  separate qualification; no automatic MASY qualification is implied.
- No coupled-simulation, whole-catchment, large-domain or new GPU storm acceptance. Archival integration tests need
  external data and skip explicitly when it is absent.
