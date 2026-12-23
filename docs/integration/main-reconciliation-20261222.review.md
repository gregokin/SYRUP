# Independent SYRUP reconciliation review — 2026-12-23 UTC

Accepted for bounded integration into main. One introduced P1 defect was found and corrected; no
confirmed introduced code defect remains. This is not a full-suite-green, field, large-domain,
C64 physical, or complete three-model qualification.

## Reviewed scope

Candidate branch: `integration/main-reconciliation-20261222`. Baseline and pre-acceptance HEAD:
`d12ee6370950f5a643264cfee180220d598ecdda`. The accumulated staged/unstaged/untracked candidate
changes were reviewed together; they were not attributed to an unrelated live checkout.

The [ref manifest](main-reconciliation-20261222.refs.json) records 25 pending local refs (22 distinct
tips) and 19 remote-tracking refs. They reduce to four frontier commits:

| Frontier | Commit | Merge base with main |
| --- | --- | --- |
| Water/timing lineage | `b41d0719f6f275578c6d37f41d6e7de16c0202ac` | `d12ee6370950f5a643264cfee180220d598ecdda` |
| MSL source profiles | `0cc4cec81a843acaffc311e69e26dfbdddbdf64a` | `d12ee6370950f5a643264cfee180220d598ecdda` |
| Recovery attestation | `370fbdcff518be1ae146adb45466d446f1d4ba69` | `2beee2a31f7b599f4dc673d3e7d4d30f79ccd022` |
| C64 contracts | `61dcf61de14ba302148a4fb1bfdbe08ddf4df10c` | `deb60c29834a4aad0bf8cb4cfbb611fc28ebe090` |

The exact descendant diff from main supplied the water lineage. MSL contributed only its eight-file
delta over the actual shared ancestor `800b1af6…`; the recovery and C64 independent deltas were
composed separately. All 99 frontier paths were compared with their selected Git blobs. The additional
current-MAPLE profile and the documented corrections were reviewed as explicit changes to that
composition. The [changed-file list](main-reconciliation-20261222.files.json) covers the source
integration; [reconciliation details](main-reconciliation-20261222.md) explain each feature.

Final package: **204 files**, SHA-256
`c3dd07ddc8849f8781500964995233bc2daf61a5262868da5ae64bf119a63581`.
The [source manifest](main-reconciliation-20261222.source.json) contains every package file hash.
The additive current descriptor selects actual MAPLE `4b90cbaf31bf611e318fa2995bd161a97e92b6ca`,
package `273e62b5…`/470, with the genuine bundle's 49 compiled and 26 resolved fields. Historical
descriptors, defaults, checkpoint identities, migration contracts and qualification records stay intact.

## A. Confirmed code defects

**P1 — resolved: the water branch withdrew accepted Windowed bucket/donor behavior.**

Location: `src/maple_syrup/pond_event.py`, `PondEventControl.validated` (the removed blanket storage
gate, at lines 294–303 of the rejected composition). Input: an ordinary native Windowed bed, bucket
column and default local-inertial control (`limiter="donor"`), as constructed by
`tests/masy_compat/test_pond_windowed_compat.py::test_genuine_windowed_and_dense_beds_classify_and_enter_their_declared_storage`.

The governing main contract admits this existing route and refuses **Windowed + floating vertical +
donor**. Expected: construct and advance the bucket event under its existing source, storage,
publication and admission checks. Actual before correction: `PondEventControl.validated` raised
`PondEventError` solely because storage was not Dense. Root observed 138 affected reports in the
default suite; the corresponding tests passed on exact baseline main. The rejected run was deliberately
interrupted and retained as a nonpass (46 failed, 955 passed, 156 skipped, 93 errors).

Correction: remove the blanket control-level gate; retain the constructor's precise floating-vertical
refusal before `bind_shape` or mutation. Four branch/reconciliation assertions enforcing the wrong
contract were corrected; existing Windowed/checkpoint test bodies were preserved. New regressions
use real native Dense/Windowed fixtures, advance the default donor events, compare physical states,
close water/class budgets, retain the input state, and separately assert the floating refusal.
The final full CPU comparison and actual Windowed CUDA transport control pass these restored routes.

The earlier limiter-message precedence correction and the fourth C64 collection gate are documented
composition adjustments; neither changes physical equations or relaxes unsupported-route guards.

## B. Plausible but unverified risks

No additional concrete introduced defect was established. Interactions beyond the bounded tests
remain unverified: a complete vegetation-enabled wind–water schedule, large-domain scaling and
memory fit, current-MAPLE checkpoint/restart qualification, and new migration families for branch-era
saved boundaries. Source admission and a successful component check do not establish these results.

## C. Existing defects and verification limitations

The full default CPU run is **6 failed, 2,115 passed, 253 skipped, 10 subtests passed**. Baseline was
**6 failed, 2,062 passed, 253 skipped, 10 subtests passed**. All six failure IDs **and messages** match:

| Existing failure | Classification |
| --- | --- |
| `shared_storage_compat.test_source_lock_and_api::test_merged_digest_is_an_explicit_pin_and_historical_pins_are_retained` | That selector requires the historical merged `af54626…` source; the documented main lane uses native9f `fbc504…` |
| `conservative_water.test_positive_windowed_entry_commit::test_two_seams_and_old_functions_are_exact_inverses_of_base` | Existing stale source-text assertion |
| `conservative_pits.test_terminal_storage_checkpoint::test_pit_event_wet_pause_round_trips_its_policy_terminal_inventories_and_resumes_bitwise` | Existing `complete_event.py` access to absent `DryHandoff.result` |
| `phase5.test_sediment_experiment::test_outputs_snapshot_final_state_and_hydrographs` | Existing NumPy/Numba near-roundoff comparison mismatch; no tolerance changed |
| `phase6.test_checkpoint::test_complete_handoff_load_is_explicit_and_reset_cannot_replay` | Existing `DryHandoff.result` access |
| `phase7.test_benchmark_experiment::test_normal_evolving_mode_is_unchanged_and_differs_from_frozen_mode` | Existing reroute expectation for a subthreshold net displacement |

Six extreme-depth CPU tests emit an overflow warning in the unchanged
`soil_profile_texture.reference_texture_batch`: an unused negative overlap is divided by subnormal
thickness before `where` masks it. The tested output inventories remain finite and correct; warnings
were not suppressed. Negative-input hydraulic controls also emit their existing invalid-multiply
warnings while verifying refusal. These warnings are not reported as passing strict NumPy error-mode
qualification.

MAPLE's existing `case_tools.provenance.git_commit_hash` can discover the enclosing SYRUP Git
repository when the materialized package is nested below it. In the genuine current-bundle probe,
`CompiledCase.code_version` was `d12ee63` while the independently verified MAPLE source was `4b90cbaf`.
This upstream metadata-discovery defect was not patched or hidden. Consumers must use the verified
source profile's commit/package digest and bundle manifest, as required by SYRUP's source-provenance
contract; the native compiled provenance remains as emitted. The handoff records this distinction.

The four cross-project qualification modules were **NOT selected**, not counted as passes or skips.
C64 physical qualification still needs genuine source-pair/ABI/runtime/budget evidence and Root's
issued preamble. No opaque memory bound or source guard was fabricated or loosened. Historical
migration families continue refusing the larger combined source delta. The earlier interrupted
author lifecycle run is not acceptance; only one matching baseline failure was controlled there.

## D. Optional maintainability suggestions

None required for this bounded integration. Full Ruff remains nonzero: baseline 2,466 diagnostics,
candidate 2,776 (313 added, three removed). These include branch/test style and unused declarations;
all 11 undefined-name (`F821`) findings are inherited. No broad formatting or historical-source rewrite
was performed to obtain a clean lint report.

## Independent verification and exact commands

All exact argv, working directories, interpreter paths, environment versions, outcomes, source hashes
and import origins are in the committed
[verification record](main-reconciliation-20261222.verification.json). The runner and raw JUnit/logs
are preserved under `/home/okin/SYRUP/agent_handoffs/tasks/main_reconciliation_20261222/execution`.
The lane counts overlap and must not be added.

| Independent lane | Result |
| --- | --- |
| Full default CPU / genuine MAPLE9f | 2,115 passed, 253 skipped, six unchanged baseline failures |
| Affected/current MAPLE CPU, including genuine bundle admission and exchange | 524 passed, 72 skipped, 92 deselected |
| Metadata/recovery/contracts CPU | 162 passed, 82 skipped, 88 subtests passed |
| Pond alternatives/defaults/CLI CPU | 790 passed, 146 skipped |
| Vegetated handoff ownership/control with actual frozen LEAF | 10 passed; not a genuine vegetation-enabled wind simulation |
| Historical native9f file-case admission and daily action | Three passed |
| Current-MAPLE CUDA preparation/native exchange/refusal | Passed, 4×6×4 bed, three classes |
| Current-MAPLE CUDA footprint event | One passed, 25-cell native fixture |
| Native9f tiny/thin soil, shallow drainage, subnormal partitions, native wind-loss/codec CUDA | 92 passed, 510 deselected |
| Existing Windowed bucket CUDA transport preservation | One passed |
| Full Ruff | Nonzero, comparison above; no new F821 |

Actual GPU work used only freshly checked GPU0,
`GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871` (GTX 1080 Ti), with the installed CuPy environment.
Before/after source and import identities match on every final lane. No new dependency was installed.
There is no additional configured type-check command; native schema validation was exercised through
real resolve/compile/load and refusal paths. Final staged whitespace and index/source integrity checks
are recorded with publication.

All 344 original source/test/doc copies and all 51 original worktree HEADs were independently checked
unchanged. The ledger retains 232 copies already on main, nine adopted via frontiers, ten superseded
by frontiers and 93 superseded drafts. Original sources, locks, cases and running jobs were preserved.

Confirmed defects: **P1: one found and resolved; zero remaining introduced defects at any severity**.
Full CPU is not green for the six existing reasons above; gated C64, full coupled/restart, field and
large-domain claims remain unverified. No MAHLERAN source was inspected or modified.
