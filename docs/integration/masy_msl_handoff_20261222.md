# MASY/MSL handoff — SYRUP main reconciliation 2026-12-22 (current-source addendum 2026-12-23)

This note tells MASY/MSL what to consume from the reconciled SYRUP main. Exact composition and
evidence: [main-reconciliation-20261222.md](main-reconciliation-20261222.md) and the
[independent review](main-reconciliation-20261222.review.md). Pin the published source commit
**and** the package digest below. The [publication record](main-reconciliation-20261222.publication.json) supplies the source commit;
branch names are not source identities.

## What to pin

| Component | Pin |
| --- | --- |
| SYRUP | source commit `2b6ae4e7665a17bdf0af259133c9deed75bcd1af` plus package `c3dd07ddc8849f8781500964995233bc2daf61a5262868da5ae64bf119a63581` / 204 files ([manifest](main-reconciliation-20261222.source.json)) |
| MAPLE for historical SYRUP paths | native9f `9f466d2…`, package `fbc504bb…`/412 (default profile, unchanged) |
| MAPLE for MSL terrain profiles | exactly one descriptor below, each with its genuine materialized bundle |
| **MAPLE current accepted `4b90cbaf`** | profile `native_maple_terrain_20261222_*` with Root's genuine bundle `eb5779e9…` (below) |

Source profiles (explicit `profile=` argument; never a default or fallback; package route only):

| Profile family | MAPLE commit | Package digest | Dense CPU / CUDA names |
| --- | --- | --- | --- |
| `native_maple_terrain_20261123_case_latitude_{cpu,cuda}_v1` | c4b9343 | `f4e4dc69…` | `native_maple_terrain_20261123_dense_{cpu,cuda}_v1` |
| `native_maple_terrain_20261203_case_latitude_{cpu,cuda}_v1` | cac231e | `a73ff6e6…` | `…20261203_dense_{cpu,cuda}_v1` |
| `native_maple_terrain_20261205_case_latitude_{cpu,cuda}_v1` (manual reduced parameters) | 19b6836 | `89034bcb…` | `…20261205_dense_{cpu,cuda}_v1` |
| `native_maple_terrain_20261210_case_latitude_{cpu,cuda}_v1` (block activation + passive water) | 2ff2477 | `24f9beb1…` | `…20261210_dense_{cpu,cuda}_v1` |
| **`native_maple_terrain_20261222_case_latitude_{cpu,cuda}_v1` (accepted current MAPLE)** | `4b90cbaf31bf611e318fa2995bd161a97e92b6ca` | `273e62b5b8e84d2df158d4ca42bc12e7841d739a56865894b86d5cc447ce21cf` (470 files) | `native_maple_terrain_20261222_dense_{cpu,cuda}_v1`; CUDA source `native_terrain_20261222_dense_cuda` |

The verified reference artifact is bundle `eb5779e933a7656b3aae49ba68b66fa18d22d7a22b956ab65e0c233f1ba4f187`
(manifest `8d37bd03…`). Bundle id is informational; the descriptor's archive, project, package,
pyproject and distribution-content pins are the admission gates. Import in a fresh interpreter whose PYTHONPATH is
`<bundle>/editable:<bundle>/source/src:<syrup>/src` (Root used
`MAPLE_SYRUP_EXPECTED_MAPLE_ROOT=<bundle>/source`). `verify_source_profile` refuses any other MAPLE origin,
any process-imported module not byte-identical to the bundle, and every historical profile on this bundle.

The reference bundle is preserved at
`/home/okin/SYRUP/agent_handoffs/tasks/main_reconciliation_20261222/dependencies/maple_4b90cbaf_bundle`.
Its native materialization is
`/home/okin/SYRUP/agent_handoffs/tasks/main_reconciliation_20261222/dependencies/maple-materialized/eb5779e933a7656b3aae49ba68b66fa18d22d7a22b956ab65e0c233f1ba4f187`.
The materialization's metadata binds this exact path; use the native delivery tool to materialize
the bundle at another location.

Use `NativeSourceProfile.maple_commit`, `package_digest` and the verified bundle manifest for MAPLE
identity. The native compiler's best-effort `CompiledCase.code_version` can discover the enclosing
SYRUP Git checkout when a materialized MAPLE package lives beneath it (observed: `d12ee63` while the
verified MAPLE package is `4b90cbaf`). This is an existing MAPLE provenance-discovery limitation;
that field is not an admission pin. The compiled provenance is preserved as emitted by MAPLE.

## Pinned runtime checkout

Use the clean detached checkout
`/home/okin/SYRUP/agent_handoffs/tasks/main_reconciliation_20261222/accepted_checkout`
at source commit `2b6ae4e7665a17bdf0af259133c9deed75bcd1af`. This exact checkout passed a fresh source-profile
verify/recheck against the permanent MAPLE bundle above. The later ancestry/publication commits on
main have the same package bytes. Original `/home/okin/SYRUP` remains pinned for existing jobs.

For a new process, put `<runtime checkout>/src`, `<bundle target>/editable` and
`<bundle target>/source/src` on `PYTHONPATH`, and call the explicit 20261222 profile with
`expected_syrup_digest="c3dd07ddc8849f8781500964995233bc2daf61a5262868da5ae64bf119a63581"`.
Do not change source modules inside an already running interpreter.

## What the current (20261222) profile can consume

- A three-file package (`case.yaml`, `model.yaml`, `wind.yaml`, optional `slope.yaml`) with
  `topography.base: imported` and `import.elevation` (raster under the case's `source/`). Optional:
  `domain` footprint; a fixed base whose native `ResolvedCasePackage.fixed_base_admission.route` is
  `raster_base`, `flat_plane` or `ramp_along_nonperiodic_axes_only`; native creep/avalanche/bounded growth.
- Bare initial vegetation (LEAF applies plants through its runtime); no authored water (SYRUP owns all
  water); no imported sediment/vegetation/forcing; no initial mobile seed or prescribed shear.
- `admit_package_case` → `native_dense_profile.prepare_native_dense_case` (Dense NumPy, one bed authority)
  → `layered_case.prepare_layered_case` (soil owner from the actual MAPLE texture). Verified on a small
  authored 4×6 case: native resolve→compile→load, Dense preparation, a real MAPLE pickup/face-crossing/
  deposit exchange conserving class mass within `reservoir_bound_kg` with no water change and no input
  mutation, and layered-soil setup.
- CUDA: `native_dense_cuda_profile.plan_native_dense_cuda` then `prepare_native_dense_cuda_case` on a
  CUDA-profile admission. Root verified actual 4×6×4, three-class preparation, cold recheck, terrain
  pairing, native pickup/deposit conservation and atomic negative-demand refusal on GPU0. A separate
  25-cell current-source footprint pond event closes both budgets. These are bounded component checks.

## What it refuses or leaves unqualified

- **Refused before compile:** generated terrain without imported elevation (flat/uniform/random/planar
  surfaces are not rasterized or relabelled); the planar periodic ramp
  (`periodic_ramp_aerodynamic_detrending`, MAPLE's 2026-12-22 aerodynamic-detrending WIND support); a
  native fixed-base record inconsistent with the resolved base/geometry; single-file terrain cases.
- Native validation failures are never bypassed (they surface as `native resolve/compile/load refused`).
- **Unqualified:** general GPU memory fit, coupled wind–water–plant runs, restart and
  checkpoint persistence for this source, migrations, C64, scientific validity. The current MAPLE planar
  work is native wind support and does not qualify SYRUP hydrology on fixed bases.

## APIs to call (all profiles)

- Admission: `native_case_profile.verify_source_profile(bundle, profile=..., expected_syrup_digest=...)`,
  then `admit_package_case` (terrain profiles; `load_admitted_case(..., route="package")` re-admits compiled
  output), then `native_dense_profile.prepare_native_dense_case` or the `native_dense_cuda_profile` path.
- Pond hydraulics: `pond_experiment.hydraulic_from_parameters({"kind": ..., ...})` returns the typed
  control and `{"effective", "physical"}`; bind `physical` into the MASY restart identity. Local-inertial
  default is the **donor limiter** on both Dense and native Windowed **bucket-column** events (accepted main
  behavior, restored on 2026-12-23 after Root's P1 finding); `limiter: "off"` reproduces the historical operator.
  Only native Windowed + **floating vertical** + donor is refused, by `PondEvent` construction before `bind_shape`
  or any owner mutation (use `limiter: "off"` there).
- Wind boundaries: Dense CUDA `floating_wind_handoff_cuda.start_wind_boundary` → `stage_wind_handoff` →
  `adopt_wind_handoff`; vegetated `floating_wind_handoff_vegetated` with the same shape; optional
  `soil_water_policy="remove_net_erosion"` (Dense CUDA only; default `"preserve"`).
- Irregular footprints: `pond_network.build_pond_topology(..., exterior_face_elevation_m={face: z})`
  (direct dry splash refused with footprint faces).
- Shallow fixed base: floating `bottom_drainage="open_through_base"` (explicit).
- Hybrid-test outlet closure: `floating_boundary_outlets.close_uphill_boundary_outlets` (test rule, not a
  scientific boundary law).
- Accepted-boundary persistence (CUDA): `floating_boundary_checkpoint_cuda.{save,load}_accepted_boundary_checkpoint_cuda`
  (profile `maple-syrup-accepted-boundary-checkpoint/1-cuda`); legacy recovery
  `floating_boundary_recovery_cuda.recover_accepted_boundary_cuda(..., accepted_evidence_path=, accepted_evidence_sha256=)`
  with a coordinator-issued attestation (`legacy_boundary_evidence_cuda.SCHEMA`).

## Restart implications

- Checkpoints, run locks and kernel identities written by branch-era SYRUP sources (b41d071, 0cc4cec,
  370fbdc, 61dcf61) or under older MAPLE sources stay bound to those sources; combined main does not load
  them as its own, and the 20261222 descriptor rebinds nothing.
- `accepted_boundary_source_migration_cuda` (shallow wind-loss and full-depth timing families)
  authenticates an exact reviewed old→new tree delta and refuses on combined main; moving a branch-era
  boundary onto main needs a newly reviewed contract family.
- Within combined main the wind context binds `soil_water_policy` (mismatch refused). Historical
  held/H0/continued/lifecycle persistence retains its `supplied_final` refusal, and the ordinary pond
  checkpoint keeps its terrain refusal. The separate bare Dense CUDA accepted-boundary codec supports
  `supplied_final` with its three complete final maps; terrain restore additionally requires the
  original resident static owners and their explicit source association. These are separate formats
  and capabilities. No combined soil/plant/wind restart is qualified on the 20261222 source.
- No double rain/E/T/drain/export on restart and no implicit wetting-history reset (existing lifecycle
  contracts, unchanged).

## Remaining limits

- Exact independent results and commands are in
  [the verification record](main-reconciliation-20261222.verification.json). Full default CPU has
  2,115 passes and the same six failures as baseline main; it is not a full-suite-green result.
- Native9f component CUDA checks passed 92 tiny/thin/shallow/subnormal/wind-loss tests, including
  actual native zero-wind finalization and accepted-boundary loss/restore/no-replay mechanics, plus
  the ordinary Windowed preservation control. These do not qualify current-MAPLE wind restart.
- No large-domain memory-fit, field or complete coupled-transport acceptance follows.
- C64 device water stays source-only until Root issues `device_water_c64_qualification_budget` and runs
  the gated device lane.
- The crop-edge (evolving outlet) boundary law is still an open scientific choice.
