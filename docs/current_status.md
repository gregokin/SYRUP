# MAPLE–SYRUP current status — 2026-12-23 UTC

*MAPLE–SYRUP: Sediment Yield, Runoff, and Underground Plumbing.* This is the short authoritative status page. It summarizes implementation, defaults and qualification limits. Section 00 records the current reconciliation. Earlier dated sections and their source-specific qualification records retain their historical identities; no old receipt, pin or study datum is rebound.

## 00. Main reconciliation for MASY/MSL — 2026-12-23 UTC

* Pond donor contract is main's, unchanged: the donor default applies to Dense and native Windowed **bucket-column** events; only native Windowed + **floating vertical** + donor is refused (at event construction, before any binding). A lineage control-level gate that refused every Windowed donor event was a regression and has been removed (2026-12-23).

* The water/timing lineage (current-terrain/CUDA/vegetated wind interfaces, footprint outlets, accepted-boundary recovery and migration, shallow-base drainage, thin/zero-capacity numerics, opt-in wind-erosion water loss, subnormal pond partitions), the MSL manual/block-activation source descriptors, the recovery-attestation correction and the C64 device-water contracts are composed on main. Main's donor default, YAML runner and every earlier accepted feature are retained. Record: [integration/main-reconciliation-20261222.md](integration/main-reconciliation-20261222.md); MASY/MSL consumption: [integration/masy_msl_handoff_20261222.md](integration/masy_msl_handoff_20261222.md).
* Accepted package: **204 files, `c3dd07dd…`**, a new source identity ([source manifest](integration/main-reconciliation-20261222.source.json)). Current MAPLE `4b90cbaf` (`273e62b5…`/470) has an explicit imported-elevation profile `native_maple_terrain_20261222_case_latitude_{cpu,cuda}_v1` and Dense preparation. Generated terrain and the new periodic planar wind route remain refused for SYRUP hydrology. Historical pins and checkpoints are not rebound.
* Independent full default CPU: **2,115 passed, 253 skipped, the same six failures as baseline main**. Affected CPU suites and 94 selected CUDA tests plus a current-source preparation/exchange control passed. Current-source GPU checks cover bounded Dense preparation and a short footprint event; native9f checks cover tiny/subnormal numerics, drainage, native wind-loss/accepted-boundary codec mechanics and Windowed preservation. See the [independent review](integration/main-reconciliation-20261222.review.md) and [exact verification record](integration/main-reconciliation-20261222.verification.json). No full-suite-green, C64 physical, field, large-domain memory-fit or complete coupled/restart acceptance is implied.

## 0. Pond options publication — 2026-12-03 (supersedes the older Pond-limiter wording)

* The donor limiter is the **default** of the local-inertial Pond control (explicit `"off"` remains; the explicit method resolves an omitted limiter to `off`; Method 5 and implicit pressure keep their own positivity (Method 5 has no limiter, friction or weight option; implicit pressure has single-valued limiter and friction options and no weight); damping weight default 1.0). Native Windowed + floating + donor is refused with an explicit-off message. See [pond_hydraulics_options.md](pond_hydraulics_options.md).
* `maple-syrup-pond --config run.yaml` runs the real `PondEvent` (local-inertial/damped, Method 5, implicit pressure; numpy/numba/cuda selection) on a verified Plot 1-schema case with the bucket column and Dense bed. Floating/layered soil and Windowed storage stay Python-API features (documented interface gap).
* Identity of this publication: SYRUP package 189 files `32ffbdb3…` (corrected source; the predecessor delivery was `e43440dc…`), MAPLE `fbc504bb…/412`, integration parent (BASE) `2beee2a3…`; the package digest is the exact code identity and the publication is the Git commit that contains this documentation. Independently verified by Root on the corrected source: `tests/pond_cli` on the CPU 68 passed, 1 skipped; `tests/pond_cli_cuda` on physical GPU0 3 passed; the native four-face donor control passed on CPU and GPU. This is bounded evidence, not a full-suite-green claim. Public results of the options: [pond_comparison_results.md](pond_comparison_results.md). Details, honest non-passes and not-run items: [pond_publication_qualification.md](pond_publication_qualification.md).
* The section 1 identity table below is the 2026-11-30 record and is **historical** for the Pond work.

## 1. Source identity

| Item | Value |
|---|---|
| Documented main | `96df0cfb63bf13794d5d06608a4ffe6a5b52bd3b` |
| Production SYRUP package | **181 files**, SHA-256 `b9cf01c1ca434b9a66c6bd69be8e1b118e344064a766087c4dfe884353972625` ([runtime reconciliation](runtime_reconciliation_20261130.md)) |
| Paired current MAPLE | `9f466d2c…`, 412-file package `fbc504bbcd1ec0c02e6a96089134a06187532455ef7ba5e6f146801c8313c02e` |
| Archival MAPLE (historical additional-case replays only) | `39bcf79e…`, 351 files `af54626ab432670539ed71480fd884f13581dfdfcfec63d7c85053ca215adfec`; never a fallback for current work |
| Lineage of the production package | 180 files `37d89f23…` (Phase 2.5, main `b9a86ebd…`) → 180 files `4e38a472…` (SR33 default, main merge `b5ef7954…`) → 181 files `b9cf01c1…` (runtime reconciliation) |

The runtime reconciliation is a **new source identity**. It reconciled earlier opt-in runtime patches (masked NoData/pit/flat handling, RFID/legacy wrappers, routing) onto main with no physics, default, tolerance, infiltration or sediment change. It is **not** a newly accepted whole coupled system. Immutable MASY/runtime source profiles, locks, receipts and checkpoints made against older packages keep their own identities and need separate requalification; nothing here rebinds them.

## 2. What is implemented

| Phase | Native component | Published scope |
|---|---|---|
| 0 | Shared weather and potential evapotranspiration (Hargreaves, air Tmin/Tmax, date, latitude) | bounded component |
| 1 | Layered soil water, evaporation, LEAF withdrawals and growth on a dated calendar (fixed bed) | bounded small-fixture qualification (historical release C1) |
| 1.5 | Daily small-rain recharge with native-storm fallback | bounded native Python API (historical source N15) |
| 2 | Evolving floating soil profile on the actual MAPLE bed, texture-derived properties, persistent water and wetting history, physical restart | bounded native Python API |
| 2.5 | LEAF vegetation cover and roots in the splash, infiltration and evaporation laws; vegetated closed-parent checkpoint | bounded native Python API |
| 3 | Observed shallow-profile studies at JORN and MOAB (§4) | studies and sensitivities, **not** independent validation |

The surface, subsurface and vegetation native APIs have NumPy, Numba and CUDA paths with explicit restart scopes (physical checkpoints are separate from every-N diagnostic frames). "Bounded" means small fixtures and component tests; see each phase's qualification page.

Ownership is unchanged: **MASY** schedules (temporary name; it coordinates events, adapters and combined restart), **SYRUP** is the single authoritative water inventory and owns routing, splash and sediment transport laws, **LEAF** supplies plant demand and withdrawal requests and growth, **MAPLE** owns the bed and wind. Wind, rain and interevent intervals never overlap. Evaporation, transpiration and growth run only in interevent intervals (never during wind, rain or recession) and are never caught up. Roots have no compensation or plasticity; withdrawals compete by proportional depth/cell sharing against one authoritative water inventory.

**MASY rain–wind–rain exercise.** MASY is currently testing a rain–wind–rain case. The user regards that as a sufficient *present* coupling exercise. This is recorded as status only: it is not a passed acceptance, and it is not a request for another coupled campaign.

## 3. Present scientific defaults (native texture-derived mode)

- **Field capacity** is the final density-adjusted Saxton–Rawls (2006) 33 kPa content θ₃₃ (neutral output `theta_field_capacity`). The Tietjen 6 kPa rule exists only as the explicit, warned, deprecated option `field_capacity_method="tietjen_6kpa_deprecated"`. An explicitly measured or prescribed field capacity remains authoritative; field capacity is **not** globally set to 10 %. See [SR33 design](subsurface_hydrology/sr33_default/design.md) and [qualification](subsurface_hydrology/sr33_default/qualification.md).
- **Conductivity** is unchanged: the Tietjen/EcoHyD K stays the default. The Saxton–Rawls unsaturated Kᵤ is an unadopted comparison. Gravity above field capacity is the bucket cascade and is not limited by Kᵤ.
- **Distinct quantities:** saturated conductivity Ks, suction, residual and saturation content, field capacity, the evaporation stress threshold and the exchange coefficient *d* are separate inputs. *d* is **dimensionless**; *E* multiplies potential soil-evaporation demand before moisture stress and water-supply limiting; the evaporation-stress normalization scale is specified independently and is not necessarily the wilting point or field capacity.
- **JORN case-level default (not a global default).** `cases/subsurface_validation/jorn_defaults.json`: three 10 cm layers, field capacity 0.10 in all layers, stress 0.30255, E = 1, *d* = 0.0010239461376024856, harmonic 1× SR33 Ks-derived interface K. It is the user's case-level choice for future JORN runs: not a new calibration, not a global default and not a MOAB default ([note](subsurface_hydrology/jorn_defaults.md)). The higher JORN stress worsens the pooled MOAB dry-window fit, so no universality is claimed. The deep-layer model/sensor wetting discrepancy at the January 2024 storm is deferred by the user; no investigation, data removal or refit followed.

## 4. Phase 3 progress (beyond planning, still not validation)

The Phase 3 plan has been followed by dry-window calibration and by 160-day JORN rain sensitivity comparisons ([plan](subsurface_hydrology/phase3_validation_plan.md), [dry-down experiments](subsurface_hydrology/observed_drydown/README.md), [stress calibration](subsurface_hydrology/evaporation_stress_calibration/report.md), [joint d and stress](subsurface_hydrology/joint_d_stress_calibration/report.md), [160-day JORN](subsurface_hydrology/jorn_160_day/qualification.md), [SR33 160-day](subsurface_hydrology/jorn_sr33_160day/qualification.md), [dry-period stress comparison](subsurface_hydrology/jorn_dry_stress/qualification.md)). Every dry-window fit used all available windows, so each is a mechanism diagnostic. **None is independent field validation**, none infers a physical diffusivity, and the 160-day comparisons are sensitivities of the native column, not recalibrations. The original fits used a historical hydraulic setup. The user retained the fitted exchange coefficient for the later SR33 comparisons; this is a conditional parameter choice, not an obligation to refit or an independently validated physical coefficient.

## 5. Small closed-pond completion case

The historical local-inertial result is documented in the methods manual (Section 17): the original communicating 3×5 closed basin failed to certify quiet within the recorded test windows; a one-wet-cell variant passed. That passing fixture did not fix the communicating case. The separately qualified implicit-pressure option now completes the four original Dense pond controls at 159.75, 279.75, 169.75 and 125 seconds with the original gates, on the earlier 188-file source. This is a bounded alternative-solver result, not universal completion or Windowed qualification. See [the comparison summary](pond_comparison_results.md), Section 17.5, and the [historical follow-up](subsurface_hydrology/pond_completion_followup.md).

## 6. Open items

1. General repeated-storm Green–Ampt drying recovery (history is retained; only controlled explicit resets exist).
2. The communicating closed-pond completion case (above).
3. Independent held-out field validation.
4. Measured current CPU/GPU, storage and end-to-end scale; older timing pages are historical measurements, not current ones.
5. The remaining surface legacy irregular-mask walk discrepancy (handled by a separate fork).
6. Bin-count optimization (deferred).
7. A more thorough PET treatment (optional, future).

Resolved physics choices (floating profile, surface-following layers, wet interevent substeps, SR33 field capacity, Tietjen K) are not reopened here.

## 7. Documentation edition

The main methods manual has a separately versioned **current-methods edition** (2026-11-30), built by `docs/manuals/build_current_methods.py`; the CLI guide, the 2026-11-14 companion ZIP and its build/qualification records are the historical 14 November edition. See [docs/manuals/README.md](manuals/README.md).
