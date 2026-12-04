# Pond options publication — qualification and source manifest (2026-12-03)

Compact public record; the machine-readable twin is [pond_publication_qualification.json](pond_publication_qualification.json). Status: **corrected source independently verified by Root (CPU and one physical GPU) within the bounded scope below; this is not a full-suite-green claim.** The publication is identified by the Git commit that contains this documentation; the identities below are the exact code identity, so no document carries its own commit hash.

## Identity

| Item | Value |
|---|---|
| Integration parent (BASE) | `2beee2a31f7b599f4dc673d3e7d4d30f79ccd022`, the commit the work was integrated onto |
| Production package `src/maple_syrup` (exact code identity) | **189 files**, SHA-256 `32ffbdb3ee52ecf59e4bc2df86efa27cef51fb6cba48c7204b3e76687212d68b` ([manifest](pond_publication_source_manifest.json)) |
| Paired MAPLE | 412 files `fbc504bbcd1ec0c02e6a96089134a06187532455ef7ba5e6f146801c8313c02e` (frozen, unchanged) |
| Author tests-only tree | 864 files `a997feb41a2f9a70f7485c0e77b5c8910b404628dc2015e816730cddd2b12451` (declared scope: `tests/` only) |
| Root review tests tree | 866 files `78b399db81f86c090c7e0a766d8fa978560c98c217616c2250c15978b4dd2f91` (declared scope: the tests **plus** Root's `conftest.py` and `pyproject.toml`; a different scope from the author's tree, not a mismatch) |
| Predecessor delivery package | 189 files `e43440dca39e0e9954c46fa0d6a36c58a8c78d057523315eecd7682891ebe95c` (predecessor evidence only) |
| Inherited candidate | 188 files `47b8b5a735cbebebad481bcb2cb9b51cacc4aebd0d2c69fa2e24a36ddcba573b` (candidate c4; its own CPU/GPU evidence is in `agent_handoffs/tasks/pond_gpu_layered_20261203/Final_report.md`) |

The 189-file package is the inherited 188 files plus `pond_experiment.py` and the default-donor and correction edits to `experimental_hydrology.py`, `layered_case.py`, `layered_case_cuda.py`, `experimental_experiment.py`, `pond_event.py` (Windowed-refusal text). Inherited copy: 77 files (14 src, 51 tests, 4 benchmarks, 8 docs), each hashed in `agent_handoffs/tasks/pond_publication_20261203/inherited_copy_manifest.json`, with the eight files edited afterwards listed there.

## Independent Root verification of the corrected source (`32ffbdb3…/189`)

All runs used the frozen, read-only review capsule `c1-review-32ffbdb3ee52` with the actual MAPLE `fbc504bb…/412` and Root's tests tree `78b399db…/866`; the pins were identical before and after every run (`changed: false`).

| Run | Scope | Result |
|---|---|---|
| `C1_cli_cpu` | `tests/pond_cli` on the CPU (`.venv`, no GPU visible) | **68 passed, 1 skipped** in 206.17 s |
| `C1_cli_gpu` | `tests/pond_cli_cuda` on physical GPU0 (GTX 1080 Ti, checked free first), `.venv-cupy` | **3 passed** in 87.79 s |
| `C1_schemes_donor_cpu` | `tests/phase2_floating_pond_schemes tests/pond_donor_limiter` on CPU | **148 passed, 3 skipped** in 181.93 s |
| `C1_native_donor_cpu`, `C1_native_donor_gpu` | the native active four-face donor control (`native_active_donor_v3.py`): limiter **off rejects** the step, **donor** passes (minimum depth 3.5e-24 m, one limited cell, limited volume 0.001475 m³), with sediment, layered soil and a continuation to 0.25 s, parent arrays unchanged | **PASS** on both CPU and GPU (return code 0) |

What the GPU CLI tests compare: for each of Method 5, implicit pressure and local inertia, the same short fixture on `numpy` and `cuda`, **all six final arrays** (depth, face fluxes where the solver has them, mobile mass by cell and class, active-layer class mass, soil water) per field at the existing contracts (hydraulics and bed exchange 1e-9/1e-12, soil 2e-12/1e-14), plus the native water and class audits on both backends. The separate native four-face control verifies the GPU, layered, donor, sediment and continuation path; the CLI itself covers the verified Plot 1 case with the bucket column and Dense bed only.

The author's own CPU run of the same tree on the corrected source was `tests/pond_cli`, `tests/pond_cli_cuda` and the experimental-CLI test: **74 passed, 5 skipped** (3 GPU tests skipped without a release, 2 pre-existing). That is a different selection from Root's 68 passed, 1 skipped on `tests/pond_cli` alone; the two are reported separately, and the author ran no GPU.

## Predecessor evidence (source `e43440dc…/189`)

Root independently ran, on the predecessor source: `R1_cli_cpu` **40 passed** (124.10 s), `R1_schemes_cpu` **112 passed** (136.81 s, the floating-pond scheme suite, so that suite **was** re-run by Root), `R1_donor_cpu` **22 passed** (15.19 s). The author's predecessor run was `tests/pond_cli` 40 passed (112 s). This is predecessor evidence and is not proof of the corrected source.

## What was corrected after the predecessor (correction 1)

Protected output paths (nothing created inside the case, recipe, MAHLERAN input or the imported SYRUP/MAPLE trees); source digests recorded before preparation compared after preparation and at the end (a change or unreadable source is a failure with a truthful `FAILED.json`, exit 4); a canonical physical checkpoint identity (an omitted and a spelled-out default are one identity); an optional `rainfall` section; positive `finalize` and `retain_water` completion tested on a dry genuine case with the original gates; `complete`/`final`/`last_accepted` checkpoints that restart from their actual clock; richer final diagnostic arrays. The native `ExperimentalControl` requires `max_retries >= 1`; 0 is refused and was not widened (a correct reading of the native validator, recorded in the Root errata).

## Scope of the publication

1. The donor limiter is the default of the local-inertial Pond control; explicit `"off"` stays available; the explicit method resolves an omitted limiter to `off`; Method 5 and implicit pressure keep their own positivity; damping weight default 1.0; native Windowed + floating + donor refused with an explicit-off message.
2. `maple-syrup-pond --config run.yaml` — every hydraulic option through a strict YAML file, running the real `PondEvent` (see [pond_hydraulics_options.md](pond_hydraulics_options.md)).
3. Public scientific results of the options: [pond_comparison_results.md](pond_comparison_results.md). Historical feature pages stay as dated history.

## Honest non-passes, interruptions and limits (preserved)

* The full inherited suites were **not** run green here. In the author's first sweep `phase2_floating_event_lifecycle` had 9 failures (a windowed-fixture cause with the new default was corrected; the confirming re-run was interrupted and is not recorded as passing), `phase2_pond_retained_completion` has 2 known source-identity setup failures, and `hydraulic_candidates` had one CLI assertion that expected the old default (fixed). The ten known stale CPU failures and two known GPU thin-lake failures are inherited and unchanged.
* Root's CPU/GPU evidence above covers the named selections only; it is not a claim about the complete test tree.
* GPU evidence is limited to one physical GPU (GTX 1080 Ti), the CLI tests above and the native four-face control; no large-domain GPU performance claim.
* The CLI covers a verified Plot 1-schema case, bucket column, Dense bed. Floating/layered soil, Windowed storage and other case families (RFID, Chastre-schema, ordinary MAPLE cases) are not offered through the file format.
* No new infiltration, soil, plant or sediment physics; no change to friction, CFL, tolerances, completion or kernels.

The actual installed `maple-syrup-pond` console entry point also passed `--check` and a native two-second run from an isolated package installation with the same production digest, default donor and closed water/class audits. This used the existing MAPLE environment without replacing its packages. Root independently verified the rebuilt Word documents: **131 static checks passed**; no paginated Office rendering is claimed.
