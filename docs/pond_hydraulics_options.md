# Pond hydraulic options and the parameter-file CLI — 2026-12-03

*MAPLE–SYRUP: Sediment Yield, Runoff, and Underground Plumbing.* This page is the current reference for the three Pond surface-water options, their defaults, the supported backend/vertical/storage combinations, and `maple-syrup-pond --config run.yaml`. Dated feature pages (`pond_donor_limiter/`, `pond_momentum_damping/`, `pond_method5/`, `pond_implicit_pressure/`, `splash_and_overflow/`, `pond_windowed/`) keep their original text as **history**; where one says "default off" or "uncommitted" for the limiter, this page and [the publication qualification](pond_publication_qualification.md) govern. Scientific results of the options: [pond_comparison_results.md](pond_comparison_results.md).

## 1. What changed in the default

| Item | Before | Now |
|---|---|---|
| `HydraulicControl().limiter` (local-inertial Pond) | `"off"` | **`"donor"`** (positivity-preserving donor limiter) |
| Explicit method (`experimental_hydrology` "explicit") | limiter off | **unchanged: an omitted limiter resolves to `"off"`**; an explicit `"donor"` on the explicit method is refused |
| Q-centred momentum weight | 1.0 | **unchanged, 1.0** (damping is opt-in, 0.7–1.0) |
| Method 5 | own positivity | **unchanged**: no limiter, friction or weight option exists |
| Implicit pressure | own positivity | **unchanged**: limiter and friction have one allowed value each (`"off"`, `implicit_quadratic`), no weight option |

The default is *method-aware*: the omitted-limiter sentinel is a string equal to `"donor"` (so the resolved value appears everywhere — config digests, repr, kernels, checkpoint identities, memory estimates), but the explicit method detects it and resolves it to `"off"`. A default `HydraulicControl()` and `HydraulicControl(limiter="donor")` are equal and have the same digest; `HydraulicControl(limiter="off")` is a distinct, recorded identity (historical operator). No friction, CFL, tolerance, completion or kernel changed.

**Unsupported combinations are refused, never silently switched.** Native **Windowed** bed storage with a **floating/layered vertical** and the donor limiter is not qualified (Dense bed only; CPU numpy/numba and CUDA backends as qualified). `PondEvent` raises a typed `PondEventError` that names the explicit alternative `HydraulicControl(limiter="off")` (YAML: `solver.limiter: "off"`). Native Windowed *without* the limiter is untouched.

## 2. Option reference

### 2.1 Local inertial (`solver.kind: local_inertial`)

| Key | Default | Range / values | Notes |
|---|---|---|---|
| `cfl_max` | 0.5 | (0, 0.5] | gravity-wave stability bound |
| `limiter` | **`donor`** | `donor`, `"off"` | **quote `"off"`** — an unquoted `off` is a YAML boolean and is refused, never mapped silently |
| `friction_treatment` | `implicit_quadratic` (Pond default) | `lagged`, `implicit_quadratic` | implicit quadratic Darcy–Weisbach at the new flux |
| `momentum_weight` | 1.0 | 0.7 … 1.0 | q-centred weight of the old-time momentum (de Almeida et al., 2012). 1.0 is the plain control; below 1.0 selects `DampedHydraulicControl` |

### 2.2 Method 5 (`solver.kind: method5`) — MAHLERAN directed D4 step

| Key | Default | Notes |
|---|---|---|
| `courant_max` | **1.0** | MAHLERAN-style step bound |
| `bisection_iterations` | **40** | root solve |
| `root_tolerance_m` | **1e-11** m | root solve |

No `cfl_max`, `limiter`, `friction_treatment` or `momentum_weight` exists for this surface; giving one is a typed configuration error (not ignored).

### 2.3 Implicit pressure (`solver.kind: implicit_pressure`)

| Key | Default | Notes |
|---|---|---|
| `cfl_max` | 0.5 | (0, 0.5] |
| `max_sweeps` | 256 | red/black nonlinear sweeps, 1…4096 |
| `max_scalar_iterations` | 96 | 1…256 |
| `friction_treatment` | `implicit_quadratic` (only value) | `lagged` refused |
| `limiter` | `"off"` (only value) | `donor` refused: a post-solve limiter would invalidate the solved equations |

The volume-law idea follows Casulli (2009); the red/black coordinate algorithm is a distinct implementation (see `pond_implicit_pressure/`).

### 2.4 Positivity by method

* local inertial: positivity by step rejection or, by default, the **donor limiter**;
* Method 5 and implicit pressure: **their own positivity treatment**; a donor limiter is not an option (implicit pressure accepts only `"off"`, Method 5 has no limiter key).

## 3. Support matrix (what is actually qualified)

| | numpy | numba | cuda |
|---|---|---|---|
| local inertial, bucket column, Dense | CLI-tested here | CLI-tested here | candidate GPU runs plus Root's independent GPU0 run of the CLI tests on the corrected source (3 passed) and of the native four-face donor control |
| local inertial, floating/layered, Dense | Python API | Python API | Python API (candidate GPU runs) |
| local inertial + donor, floating, **Windowed** | **refused** (use `"off"`) | **refused** | **refused** |
| Method 5 / implicit pressure, bucket, Dense | CLI-tested here | CLI-tested here | candidate GPU runs plus Root's independent GPU0 CLI tests on the corrected source (3 passed: each solver compared per field against the CPU) |
| Method 5 / implicit pressure, floating, Dense | Python API | Python API | Python API |
| Method 5 / implicit pressure, Windowed | refused | refused | refused |

"CLI-tested here" means short real CPU subprocess runs (the author's, and Root's independent `tests/pond_cli` run: 68 passed, 1 skipped). The publication author ran **no GPU**; the GPU entries rest on Root's independent run on one physical GPU0 (GTX 1080 Ti) of the corrected source and on the earlier candidate qualification. The CUDA CLI tests (`tests/pond_cli_cuda/`) are skipped unless `POND_CLI_GPU_RELEASE=1` is set; Root's run passed 3 of 3. They compare CPU and GPU final depth, face fluxes, mobile mass, active-layer class mass and soil water per field (all six final arrays) at the existing contracts (hydraulics and bed exchange 1e-9/1e-12, soil 2e-12/1e-14) and are not widened.

## 4. `maple-syrup-pond --config run.yaml`

```bash
maple-syrup-pond --config cases/pond_cli_examples/local_inertial_donor_default.yaml --check   # validate only
maple-syrup-pond --config cases/pond_cli_examples/local_inertial_donor_default.yaml            # run
python -m maple_syrup.pond_experiment --config run.yaml                                         # equivalent without installation
```

The command runs the actual `PondEvent` (selected typed solver) on a **verified MAPLE case** produced by `maple-syrup-plot1-import`, with that case's own bucket column parameters, rainfall, sediment physics and evolving MAPLE bed, through the existing mechanisms (`verify_plot1_case`, `prepare_verified_sediment_case`, `build_pond_topology`, `PondEvent`, `pond_checkpoint`). The ring/outlet geometry is the case's own `legacy_full_elevation_m` and legacy outlet faces. It is **not** the MAHLERAN legacy replay and **not** the directed-solver event/windowed runners. Requires the existing MAPLE environment and `pyyaml` (declared dependency); the installed script is `maple-syrup-pond` (declared in `pyproject.toml`).

### 4.1 File format (`schema: maple_syrup.pond_run/1`)

```yaml
schema: maple_syrup.pond_run/1
case: {kind: verified_plot1, dir: ../case, avalanching: disabled}   # avalanching: disabled is REQUIRED (Pond needs it off; the override is recorded)
solver: {kind: local_inertial, limiter: donor, momentum_weight: 0.9}  # see §2
backend: numpy                       # numpy | numba | cuda; never downgraded
time: {max_dt_s: 0.5, min_dt_s: 0.0009765625, max_retries: 10, max_steps: 10000000}   # max_steps = accepted steps of the WHOLE run
transport: {phase_bins: 32, sediment_courant_max: 0.5, max_transport_substeps: 1024, splash_implementation: array, shear_slope: friction, stream_power_slope: friction, froude_reference: 0.5}
splash: {inverse_distance_per_m: [..one value per grain class..]}    # optional, no default
rainfall: {kind: case}                # DEFAULT: the case's own forcing. Or {kind: constant, start_s: 0, end_s: 3600, intensity_mm_per_h: 0.0} (zero = dry) or {kind: legacy_file, path: storm.rain}
event:
  end_s: 120.0                       # horizon; default = the case storm length
  completion: {mode: none | finalize | retain_water, max_end_s: 6000, hold_s: 60, max_depth_change_m: ..., max_unit_discharge_m2_s: ..., outlet_discharge_m3_s: ..., mobile_per_cell_class_kg: ..., deposit_mobile_at_flow_end: false, max_depth_m: ..., surface_volume_m3: ..., max_rounds: 16}
checkpoint: {dir: ck, every_s: 60, keep_last: 2}      # optional; resume: path/to/checkpoint
output: {dir: out, report_every_s: 60, max_report_rows: 100000, final_arrays: false}
```

All keys except `schema`, `case`, `solver`, `output` are optional. Paths resolve against the directory of the file. Every other key is refused by name. `rainfall` selects the forcing through the actual `rainfall.constant_rainfall` / `parse_legacy_rainfall_file` (intensity in mm/h, zero allowed, `end_s > start_s`, relative paths, the actual forcing hash bound into the checkpoint identity); the default `case` keeps the case's own schedule. `time.max_retries` and `time.max_steps` are integers >= 1 (the native `ExperimentalControl` range; 0 is refused there and not widened here).

### 4.2 Validation (before any case read, device touch or output)

Safe YAML only (no tags, one document, at most 1 MiB, regular file, symlink refused); duplicate keys, unknown keys (including keys that belong to another solver), wrong types, booleans used as numbers, non-finite numbers and out-of-range values are `PondRunConfigError` (exit 2). The typed `PondEventControl` and completion policy are validated at parse time. `output.dir` must not exist; neither it nor `checkpoint.dir` may lie inside the case, the MAHLERAN input, the recipe, or the imported SYRUP or MAPLE source trees (checked against the actual imported roots before anything is created); `checkpoint.dir` must be new; `cuda` without CuPy and a device is a refusal (`no fallback`). `--check` prints the effective options without reading the case.

### 4.3 Honest completion

`event.completion.mode`:

| mode | meaning | status written |
|---|---|---|
| `none` (default) | run to `event.end_s` only | `horizon_only`, `genuine_completion: false` |
| `finalize` | rain off, continuous quiet hold, terminal settlement, **explicit dry reset** with accounting (`PondEvent.finalize`) | `complete` only if the handoff exists and the water and sediment audits close |
| `retain_water` | continuous-soil completion (`settle_retaining_water`, repeated while it requires recession) | `complete` only if the retained handoff is complete |

`event.completion.max_end_s` may not precede the horizon (refused before any output); equal to the horizon, the command never evolves at an equal time: a genuinely ready state is settled, otherwise the run is `incomplete`. Any resource stop (`time.max_steps` for the whole run, retries, `min_dt_s`, `max_end_s`, no quiet hold) is `incomplete` with the stop reason, the last accepted state/clock is kept and reported, and the exit code is 3. A horizon is never called a completion. The SYRUP and MAPLE source digests recorded before preparation are compared with those read after preparation and again at the end: a change, or an unreadable source tree, is a **failure** (`failed_source_changed` / `failed_source_unreadable`, truthful `FAILED.json`, exit 4), never a success.

### 4.4 Outputs and restart

`summary.json` (raw config hash, effective options, event control repr, source identities, bound case identity, step budget, final water/sediment audits, completion record, source stability), `report.csv` (bounded rows; truncation recorded), `config.yaml` (byte copy of the validated file), optional `final_arrays.npz` (depth, soil water, qx/qy where the solver has them, mobile mass by cell and class, active-layer class mass), and `FAILED.json` on failure. Checkpoints use the existing `pond_checkpoint` codec: periodic `ckpt_NNNNNN` (cadence independent of the report window; only checkpoints this run wrote are rotated), `horizon` (the accepted state at the horizon), `complete` (finalize, the dry handoff), `final` (retain_water, the retained wet state) and `last_accepted` (any incomplete run: the latest accepted state, which may lie beyond the horizon; restart continues from that clock). `checkpoint.resume` loads one into a freshly built identical event. The checkpoint **identity** is the bound case identity (hashes of the verified case artifacts), the actual forcing, both source digests and the canonical typed physical values with every default filled in (so an omitted and a spelled-out default are the same identity); the raw file hash, declaration origin, output path and horizon are provenance only, so a new output directory or an extended horizon is legitimate while a changed case, solver option or source is refused by the actual codec. There is no generic converter and no source rebinding.

### 4.5 Declared interface gap

The vertical is the case's **bucket** column and the bed is **Dense**. The floating/layered soil vertical and native Windowed storage are available through the Python API but are **not expressible** in this file (they need a native layered case plus a floating configuration this format does not carry). Case kinds other than a verified Plot 1-schema import (RFID/Chastre-schema cases, ordinary non-imported MAPLE cases) are not offered. The existing water-only `python -m maple_syrup.experimental_experiment` CLI resolves the donor default for local inertia and `off` for explicit but gets no `--config` bridge (its option set is different and the new command is the supported route).

## 5. Verification record of this publication

See [pond_publication_qualification.md](pond_publication_qualification.md) (predecessor delivery and correction 1 are recorded separately). In short: parser/default/refusal/identity/rainfall/protected-path tests, real CPU subprocess CLI runs of every solver on the verified Plot 1 case, bitwise default-donor = explicit-donor = hand-assembled native event, positive `finalize` and `retain_water` completion on a dry genuine case with the original quiet gates, final/last-accepted checkpoints with restart from their actual clock, restart across spelled-out defaults, source-stability failure controls and bounded-file controls. The GPU tests (per-field existing contracts) were not run by the author; Root ran them independently on GPU0 (3 passed).

## 6. References

* de Almeida, G. A. M., Bates, P., Freer, J. E., Souvignet, M. (2012). Improving the stability of a simple formulation of the shallow water equations for 2-D flood modeling. *Water Resources Research* 48, W05528. https://doi.org/10.1029/2011WR011570 (q-centred momentum; Section 3.3).
* Casulli, V. (2009). A high-resolution wetting and drying algorithm for free-surface hydrodynamics. *Int. J. Numer. Meth. Fluids* 60, 391–408. https://doi.org/10.1002/fld.1896 (volume law behind the implicit-pressure option; SYRUP's nonlinear red/black solve is a distinct implementation).
* MAHLERAN v1.2.3 (the legacy reference model in `/home/okin/MAHLERAN`; cite its primary publications as recorded in the project documents) — the legacy Fortran water-erosion model and the origin of the method-5 directed D4 step, the splash/wet-detachment laws and the Plot 1 case. Corrected-source Plot 1 comparison: `outputs/method5_fortran_20261203/RESULTS.md` (peak discharge −0.027 %, cumulative export −0.388 %, hydrology only; sediment physics differ and are labelled). The focused MASY donor diagnostic: [`cases/masy_water2_donor_limiter/`](../cases/masy_water2_donor_limiter/README.md).

The scientific equivalence of any option with its cited source is **not** claimed; each is a documented SYRUP adaptation with its own bounded qualification.
