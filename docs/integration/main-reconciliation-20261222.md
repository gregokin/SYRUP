# SYRUP main reconciliation for MASY/MSL — 2026-12-22 (current-source addendum 2026-12-23)

Status: **accepted for bounded main integration after independent review.** Package: 204 files,
`c3dd07ddc8849f8781500964995233bc2daf61a5262868da5ae64bf119a63581`.
The [independent review](main-reconciliation-20261222.review.md),
[source manifest](main-reconciliation-20261222.source.json) and
[exact verification record](main-reconciliation-20261222.verification.json) define the accepted scope.
The full CPU suite retains six baseline failures; component CUDA checks are bounded, with no C64
physical, whole-heap memory-fit, field or complete coupled/restart qualification. MASY/MSL consumption guidance is in
[masy_msl_handoff_20261222.md](masy_msl_handoff_20261222.md). The machine-readable dirty-copy ledger
is [main-reconciliation-20261222.dirty_ledger.json](main-reconciliation-20261222.dirty_ledger.json).

## 1. Baseline and inputs

| Item | Identity | Ancestry vs main d12ee63 (behind / ahead) |
| --- | --- | --- |
| Accepted main (baseline, merge target) | `d12ee6370950f5a643264cfee180220d598ecdda` (pond hydraulic alternatives, YAML runner, **donor default**) | — |
| Water lineage frontier | `b41d0719f6f275578c6d37f41d6e7de16c0202ac` (91 files) | merge base **d12ee63**: 0 / 19 (`14e3c3e` is a merge whose second parent is d12ee63) |
| MSL profiles frontier | `0cc4cec81a843acaffc311e69e26dfbdddbdf64a` (merge of `800b1af` and `f33c8ac`) | merge base **d12ee63**: 0 / 16 |
| Recovery attestation frontier | `370fbdcff518be1ae146adb45466d446f1d4ba69` (child of `0ebbb9a`) | merge base `2beee2a`: 1 / 10 |
| C64 qualification frontier | `61dcf61de14ba302148a4fb1bfdbe08ddf4df10c` (base `deb60c2`) | merge base `deb60c2`: 56 / 4 |
| Dirty worktree copies | 344 immutable copies from 14 worktrees (ledger above) | — |

The 25 pending local refs (22 distinct tips) and 19 remote-tracking refs reduce to these four tips.
Their complete identities are in the [ref manifest](main-reconciliation-20261222.refs.json).

## 2. How the composition was built (working files only)

1. `water_lineage.patch` is byte-identical to `git diff d12ee63 b41d071` (a descendant diff, since d12ee63
   is an ancestor). It applied cleanly; afterwards every tracked file it touches equalled the b41d071
   blob. Hunks in d12ee63-owned files (`experimental_cuda/hydrology/numba.py`, `floating_pond.py`,
   `pond_event.py`, `pond_experiment.py`, `pond_hydraulics.py`, `tests/pond_event/test_pond_event_state.py`)
   were reviewed: additive opt-ins (footprint export faces, floating donor host bound,
   `hydraulic_from_parameters`, terrain identity in the control digest) that keep main's donor default and
   explicit `"off"`. The lineage ALSO added a control-level gate in `PondEventControl.validated` refusing
   every non-Dense bed with the donor limiter; that was a regression against accepted main (it blocked the
   supported Windowed bucket-column route) and was removed on 2026-12-23 (section 4, item 5). The first-pass
   review here missed it.
2. MSL: only the merge's contribution over the water side, `git diff 800b1af 0cc4cec` (8 files), was
   applied on top of the newer lineage. It is byte-identical to Root's
   `integration_inputs/msl_profiles_only.patch` (minimal delta from the actual common ancestor).
3. `recovery_attestation.patch` applied, plus one correction (section 4).
4. `c64_qualification.patch` applied cleanly; no main commit after `deb60c2` touches its files.

The implementation handoff left refs, index and history unchanged. Root's independent composition check (99 frontier paths) found
that only `floating_pond.py` and the corrected recovery test differed from the selected frontier blobs
at the first handoff. The current-source addendum (section 5) adds further intentional differences:
`native_case_profile.py`, `native_dense_profile.py`, `native_dense_cuda_profile.py`,
`dense_cuda_source.py`, `floating_wind_handoff_cuda.py` (one-line terrain-pairing allowlist entry), the
new `native_maple_terrain_20261222.py`, and tests/docs listed in the Claude reports.

## 3. Integrated features (all opt-in unless stated)

| Feature (commit) | Public entry points | Default behavior |
| --- | --- | --- |
| Current-MAPLE 1dca CPU source profile and vegetated wind handoff (`900ff99`) | `native_case_profile.verify_source_profile(..., profile=CURRENT_PROFILE_NAME)`, `native_dense_profile.prepare_native_dense_case`, `floating_wind_handoff_vegetated.{start_wind_boundary,stage_wind_handoff,adopt_wind_handoff}` | historical 9f default unchanged; WH1 still refuses vegetated parents |
| Dense CUDA external-wind handoff (`56dbdc2`) | `floating_wind_handoff_cuda.{start_wind_boundary,stage_wind_handoff,adopt_wind_handoff,restore_wind_context(_cuda),check_wind_context_cuda}` | NumPy handoff unchanged |
| Terrain profiles and supplied soil (`20dadad`) | `native_maple_terrain_20261123/20261203` descriptors; floating `property_mode="supplied_final"` | named opt-in profiles only; historical held/H0/continued/lifecycle formats refuse supplied_final, while the bare Dense CUDA accepted-boundary codec preserves it with all three final maps (see the handoff) |
| Uphill outlet closure for hybrid test (`241c14f`) | `floating_boundary_outlets.close_uphill_boundary_outlets` | explicit call only; scientific boundary law still open ([follow-up](../subsurface_hydrology/masy_boundary_followup_20261124.md)) |
| Footprint export faces (`4cb9573`) | `build_pond_topology(..., exterior_face_elevation_m=)`, `build_local_inertial_geometry(..., open_face_exterior_elevation_m=)` | `None`: historical ring-only geometry and digest |
| Recovery of saved layered-water boundaries (`476d35f`, `0ebbb9a`, `370fbdc`) | `native_floating_soil.initialize_native_floating_soil_from_saved_state`, `floating_boundary_recovery_cuda.recover_accepted_boundary_cuda(..., accepted_evidence_path=, accepted_evidence_sha256=)`, `floating_boundary_checkpoint_cuda.{save,load}_accepted_boundary_checkpoint_cuda` | saved seeds alone never authorize a Boundary |
| Donor admission for the original-pair water2 restart (`b1df925`) | `tests/masy_donor_compat` contracts | — |
| Shallow-base gravity drainage (`bc5db45`) | floating `bottom_drainage="open_through_base"` | never a default |
| Thin-capacity numerics (`8e6fc88`, `d705bf8`) | floating column admission | represented zero capacity admits only exactly zero water; no cutoff or clipping |
| Wind-erosion soil-water loss (`800b1af`) | Dense CUDA handoff `soil_water_policy="remove_net_erosion"` | `"preserve"` (NumPy handoff refuses the opt-in) |
| Accepted-boundary source migrations (`13a0d37`, `0476123`, `b41d071`) | `accepted_boundary_source_migration_cuda.migrate_(full_depth_timing_)accepted_boundary_checkpoint_cuda`, `verify_*` | cold, exact-delta contracts; see limits |
| Subnormal pond-sediment partitions (`534060c`) | inside `pond_transport` | normal owners keep their original arithmetic |
| MSL manual / block-activation descriptors (`f33c8ac`, `0cc4cec`) | profiles `native_maple_terrain_20261205_*`, `native_maple_terrain_20261210_*` | explicit opt-in, never a fallback |
| C64 device-water qualification (`53b9385`…`61dcf61`) | `windowed_shared_bed_device.{DeviceWaterC64QualificationBudget,WindowedDeviceWaterC64Context,reserve_c64_qualification_device_water_oracle_frontier,produce_c64_qualification_device_water_phase,complete_c64_qualification_device_event,commit_c64_qualification_device_entry}` | old Small producer/entry refuse C64; source-only, physically unexecuted |
| **Current accepted MAPLE 4b90cbaf terrain profile (this reconciliation, section 5)** | profiles `native_maple_terrain_20261222_case_latitude_{cpu,cuda}_v1`, Dense `native_maple_terrain_20261222_dense_{cpu,cuda}_v1`, CUDA source `native_terrain_20261222_dense_cuda` | explicit opt-in, never a default or fallback |

Main's accepted features are retained unchanged: donor default, YAML CLI and parameter files, method 5,
implicit pressure, damping, SR33, JORN presets, Phase 2/2.5, runtime reconciliation.

## 4. Composition corrections

1. **`floating_pond.FloatingPondVertical.bind_shape` refusal order.** Main's unknown-limiter refusal
   now runs before the lineage's stricter type refusal; both precede any admission/publication.
   Restores three published main tests in `tests/pond_donor_limiter`. Message precedence only.
2. **C64 collection gate.** The C64 device module is a fourth `device`-lane gated module in the root
   `conftest.py` with Root fixture `device_water_c64_qualification_budget` (default collection had
   errored on its MASY import). Gating is not acceptance.
3. **Recovery attestation clock test.** 370fbdc's clock `skip` was replaced by an unconditional
   assertion against the genuine live accepted clock the attestation binds; the wind2 literal is checked
   when the harness supplies it. Attestation code unchanged; CUDA test not run here.
5. **Windowed/donor regression (Root-confirmed P1, corrected 2026-12-23).** The lineage's blanket
   control-level refusal (`PondEventControl.validated`: any non-Dense `bed_storage` with a non-`off` limiter)
   withdrew accepted main behavior: ordinary native Windowed bucket-column events with the donor default
   refused before construction (Root's interrupted default-lane run: 46 failed, 93 errors, see
   `agent_handoffs/verification/confirmed_windowed_donor_regression.json`). The gate is removed; main's
   control behavior is restored exactly. The only unqualified combination, Windowed + floating vertical +
   donor, remains refused by `PondEvent.__init__` before `bind_shape`/mutation (unchanged since main).
   Four branch/reconciliation test expectations that encoded the blanket gate were corrected
   (`tests/masy_donor_compat/test_admission.py` two tests, `tests/pond_event/test_pond_event_state.py`, the
   composition regression); no existing Windowed/checkpoint test body was changed, and no fixture or caller
   was switched to `limiter="off"`. New `tests/main_reconciliation_20261222/test_reconciliation_20261222_windowed_donor.py`
   constructs and advances a genuine Windowed bucket event with the donor default (closing water and
   sediment budgets, matching Dense) and asserts the floating refusal with nothing bound.
4. **Regressions** in `tests/main_reconciliation_20261222/` (now 20 CPU tests): donor default/off, Windowed
   controls admit the donor default, Windowed bucket donor event and Windowed floating donor refusal, bind_shape order, unchanged historical pins and no retagging, one-to-one
   terrain dispatch (now including 20261222) cross-checked against the CUDA registry, native9f default,
   only the current profile reads the resolved fixed-base record, C64 gate/refusal, lineage opt-ins.

## 5. Current accepted MAPLE 4b90cbaf: additive `native_maple_terrain_20261222` profile

**Evidence used (genuine, supplied by Root):** `agent_handoffs/integration_inputs/current_maple_bundle.json`
and `agent_handoffs/verification/current_maple_*`: export/materialize/verify/check-runtime of the
committed Git-archive selection (src/maple + pyproject) of MAPLE `4b90cbaf31bf611e318fa2995bd161a97e92b6ca`;
reference bundle `eb5779e933a7656b3aae49ba68b66fa18d22d7a22b956ab65e0c233f1ba4f187`, manifest SHA-256
`8d37bd03f253fd1e166b7b58f99097d9f7c15ec69ede9dbc00aa32f925740a84`, package
`273e62b5b8e84d2df158d4ca42bc12e7841d739a56865894b86d5cc447ce21cf`/470 files, project `10bc4868…`,
archive `41e2376a…`, pyproject `8779c55d…`, existing distribution metadata (validator-confirmed match),
49 `CompiledCase` and 26 `ResolvedCasePackage` fields. The descriptor
`src/maple_syrup/native_maple_terrain_20261222.py` was generated mechanically from that receipt
(`agent_handoffs/reconciliation_work/gen_descriptor_20261222.py`); no hash was typed by hand or reused.

**Dispatch wired:** `native_case_profile` (`CURRENT_TERRAIN_PROFILE_NAME` / `CURRENT_TERRAIN_CUDA_PROFILE_NAME`,
`_profile_pins`, `_TERRAIN_PROFILES`), `native_dense_profile` (`CURRENT_TERRAIN_PROFILE_NAME` =
`native_maple_terrain_20261222_dense_cpu_v1`), `native_dense_cuda_profile` (→
`native_maple_terrain_20261222_dense_cuda_v1` with `dense_cuda_source.PROFILE_NATIVE_TERRAIN_20261222`),
`dense_cuda_source._REGISTRY` (literal package digest), and the terrain-pairing allowlist of
`floating_wind_handoff_cuda._terrain_source_profile`. All owning dispatch sites for these explicit profiles were checked. Unrelated historical digest
tables, the native9f default, C64 contracts, checkpoint/kernel identities and migration contracts remain
unchanged.

**`ResolvedCasePackage.fixed_base_admission` (new native field).** In the genuine source
(`maple/core/parameters/fixed_base.py::fixed_base_admission_record`, `maple/experiment/schema.py`) it is a
derived JSON-safe record: `None` without a base, otherwise the admitted base `route` (`raster_base`,
`flat_plane`, `ramp_along_nonperiodic_axes_only`, `periodic_ramp_aerodynamic_detrending`) plus the
geometry it was validated against; "nothing downstream reads it as an input". It is distinct from
`CompiledCase.fixed_base_admission` (the compile memory-admission record), which SYRUP does not
reinterpret. `native_case_profile._check_resolved_fixed_base_admission` (current profiles only) requires
the record to be consistent with the resolved base and geometry and admits only
`raster_base`/`flat_plane`/`ramp_along_nonperiodic_axes_only`. The 2026-12-22
`periodic_ramp_aerodynamic_detrending` route is MAPLE's planar periodic-ramp WIND support (aerodynamic
detrending, periodic wrap) and is refused for SYRUP hydrology before any compile. The compile resolver's
record must equal the early-gate record. All existing checks remain: imported-elevation requirement,
refused import kinds, terrain native validators, compile/load comparison, YAML/raster source pins,
recheck, bare vegetation (LEAF owns plants), no authored water (SYRUP owns water), validation before
any native compile. Single-file terrain cases stay refused (package route only).

**What it admits:** a three-file package (+ optional slope.yaml) with `topography.base: imported` and
`import.elevation` (raster under `source/`), optional `domain` footprint, optional raster/flat-plane/
nonperiodic-ramp fixed base, native creep/avalanche/bounded growth; Dense CPU preparation; layered-soil
setup through `layered_case.prepare_layered_case`; Dense CUDA planning, preparation and source association.
Root verified actual current-source CUDA preparation/native exchange and a short footprint pond event
with closing water/class budgets; see the independent review for the exact fixtures.

**What it does not admit or qualify:** generated (flat/random/uniform) terrain without imported elevation
(refused before compile; the guard was not removed); the planar periodic ramp; general large-domain
memory fit, field validity, complete coupled/restart, source-migration or C64 physical qualification.
Old checkpoints are not rebound.

## 6. Dirty-worktree reconciliation

All 344 copies passed SHA-256 and git-blob integrity checks (Root independently confirmed all 344 are
unchanged against the originals). Ledger totals: `already_in_main` 232, `adopted_via_frontier` 9,
`superseded_by_frontier` 10, `superseded_unique_draft` 93 (pond drafts → d12ee63; October Dense/Windowed
drafts → `2c60c73`/`b4ee14e`; Phase 2.5 drafts → `bb28af6`/`86da29e`). No copy carried a missing fix; no
reference/cache/private/scratch copies were present. The current-source addendum touches no ledger path
except `native_case_profile.py`, `native_dense_profile.py`, `native_dense_cuda_profile.py`,
`dense_cuda_source.py`, `floating_wind_handoff_cuda.py`, whose dirty copies are MASY current-triplet states
already classified `superseded_by_frontier` (their content predates both 0cc4cec and these additive entries).

## 7. Independent verification

Root froze the final source and independently ran the documented CPU lane on a real exact-main
baseline and on the candidate, with the genuine native9f dependency. Baseline: 2062 passed, 253 skipped,
six failed. Final: **2115 passed, 253 skipped, six failed**, with identical failure IDs and messages.
The 53 added default-suite tests pass; this is not a full-suite-green result.

Additional independent checks:

| Lane | Result |
| --- | --- |
| Current-MAPLE affected CPU / real bundle admission, exchange and soil setup | 524 passed, 72 skipped, 92 deselected |
| Metadata/recovery/contracts CPU | 162 passed, 82 skipped, 88 subtests passed |
| Pond controls/defaults/CLI CPU | 790 passed, 146 skipped |
| Vegetated ownership/handoff controls with real frozen LEAF | 10 passed |
| Historical native9f admission/daily controls | Three passed |
| Current-MAPLE GPU0 preparation/native exchange/refusal | Passed on a 4×6×4, three-class case |
| Current-MAPLE footprint GPU0 pond event | One passed |
| Native9f tiny/thin/shallow/subnormal/wind-loss/codec GPU0 | 92 passed, 510 deselected |
| Ordinary Windowed bucket GPU0 preservation | One passed |

All final before/after source and import identities match. The exact commands, environments and
outcomes are in [the verification record](main-reconciliation-20261222.verification.json); the
[independent review](main-reconciliation-20261222.review.md) separates confirmed defects, inherited
failures, warnings and unverified scopes. Counts overlap and must not be added.

The rejected initial CPU composition run was interrupted after detecting the P1 Windowed/donor
regression (46 failed, 955 passed, 156 skipped, 93 errors). It is not acceptance. Earlier author
checks and their reports are retained in the durable audit, including the interrupted long lifecycle
run with source_unchanged:false; only one matching baseline lifecycle failure was controlled there.
All original sources and jobs were preserved.

## 8. Limits and risks

- New combined source identity. Historical locks, manifests, capsules, qualification records and
  checkpoints are unchanged and are not rebound to it.
- Migration families authenticate an exact reviewed old→new SYRUP tree delta; on the combined tree they
  refuse by design. Branch-era accepted-boundary checkpoints need a newly reviewed contract family.
- The gated C64 physical selectors and legacy saved-case recovery CUDA lane were not selected.
  The native9f wind-loss/accepted-boundary mechanics passed bounded actual CUDA checks; this does not
  qualify every historical saved case, current-MAPLE wind restart or C64 memory fit. C64 fixed
  coefficients were not independently re-derived, and no opaque bound or preamble was invented.
- Full Ruff remains nonzero: 2466 baseline vs 2776 final diagnostics (313 added, three removed);
  all 11 F821 findings are inherited. No broad formatting rewrite was used to make lint appear green.
- The evolving crop-edge boundary law remains an open scientific follow-up; communicating-pond completion
  and general wetting-history recovery remain open as on main.
