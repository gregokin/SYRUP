# MAPLE-SYRUP Pond parameter-file guide

*Sediment Yield, Runoff, and Underground Plumbing — practical guide to `maple-syrup-pond`, edition 2026-12-03.*

## 1. What this command does

`maple-syrup-pond --config run.yaml` runs the native **Pond event** from one YAML parameter file. It builds the actual `PondEvent` (rainfall, infiltration, local-inertial or directed surface water, MAHLERAN-derived wet detachment and optional splash, multi-face sediment transport, the evolving MAPLE bed) on a **verified MAPLE case** made by `maple-syrup-plot1-import`.

It is a separate command. It is not the MAHLERAN legacy replay (`maple-syrup-legacy`), not the directed-solver event and windowed runners, and not the scheduled water and LEAF commands.

**What it covers.** A verified Plot 1-schema case, the case's own bucket soil column, the Dense MAPLE bed, three hydraulic options, CPU and GPU selection, checkpoints and an honest completion record.

**What it does not cover yet.** The floating/layered soil vertical, native Windowed bed storage and other case families (RFID, Chastre-schema, ordinary non-imported MAPLE cases) are Python-API features. The file format cannot express them, and the command never fakes layers.

## 2. Before you start

- Use the existing MAPLE environment (`.venv` for CPU, `.venv-cupy` for GPU). `pyyaml` is a declared dependency and is already present there.
- Have a verified case directory. A run refuses a case whose bound MAPLE source differs from the MAPLE actually imported, and any change of the SYRUP or MAPLE source during the run is a failure.
- Choose a **new** output directory. An existing one is refused (no overwrite).
- GPU runs need CuPy and a free CUDA device. Select the device with `CUDA_VISIBLE_DEVICES` as for every GPU job. There is no fallback to the CPU.

Check a file without running anything:

```bash
maple-syrup-pond --config run.yaml --check
```

`--check` validates the file, prints the effective options and the raw file hash, reads no case and creates nothing.

## 3. Quick start

```yaml
schema: maple_syrup.pond_run/1
case:
  kind: verified_plot1
  dir: ../case                 # relative paths resolve against THIS file
  avalanching: disabled        # required, see section 4
solver:
  kind: local_inertial         # donor limiter is the default
backend: numpy
time: {max_dt_s: 0.5}
event:
  end_s: 120.0
output:
  dir: out_first_run
  report_every_s: 30
```

```bash
maple-syrup-pond --config run.yaml
```

Nine runnable examples are in `cases/pond_cli_examples/`: every solver, CPU and GPU selection, donor default and off, damping, and a completion run with checkpoints.

## 4. The file, section by section

All keys except `schema`, `case`, `solver` and `output` are optional. Unknown keys are refused by name.

| Section | Keys | Meaning |
|---|---|---|
| `schema` | `maple_syrup.pond_run/1` | must match exactly |
| `case` | `kind` (`verified_plot1`), `dir`, `avalanching: disabled`, optional `mahleran_root` | the Pond event requires MAPLE avalanching off. The case's declared spec is overridden for the run and the override is recorded |
| `solver` | `kind` and its options (section 5) | the hydraulic option |
| `backend` | `numpy`, `numba`, `cuda` | never downgraded |
| `time` | `max_dt_s`, `min_dt_s`, `max_retries`, `max_steps` | `max_steps` bounds the accepted steps of the **whole run**, not one reporting window |
| `transport` | `phase_bins`, `sediment_courant_max`, `max_transport_substeps`, `splash_implementation`, `shear_slope`, `stream_power_slope`, `froude_reference` | sediment transport numerics, with the Pond defaults |
| `splash` | `inverse_distance_per_m: [...]` | one value per grain class. There is no default, and splash is off when absent |
| `rainfall` | `kind: case` (default) \| `constant` (`start_s`, `end_s`, `intensity_mm_per_h`, zero allowed) \| `legacy_file` (`path`) | the forcing, through the actual rainfall constructors. A dry constant forcing (intensity 0) gives a small genuine completion test |
| `event` | `end_s`, `completion` | horizon (default is the case storm length) and completion (section 6) |
| `checkpoint` | `dir`, `every_s`, `keep_last`, `resume` | restart (section 7) |
| `output` | `dir`, `report_every_s`, `max_report_rows`, `final_arrays` | results (section 8) |

**YAML pitfall.** An unquoted `off` is a YAML boolean. Write `limiter: "off"` in quotes. A boolean there is refused with a message, never converted silently.

## 5. Choosing the hydraulics

### 5.1 Local inertial (default)

```yaml
solver:
  kind: local_inertial
  # cfl_max: 0.5                  # (0, 0.5]
  # limiter: donor                # DEFAULT; or "off" (historical operator)
  # friction_treatment: implicit_quadratic   # or lagged
  # momentum_weight: 1.0          # 0.7 to 1.0; below 1.0 = q-centred damping
```

- The **donor limiter is the default** and keeps depths positive by limiting each donor cell's outflow to its available water. The number of limited cells and the removed volume are reported by the native step.
- `limiter: "off"` selects the historical operator, which secures positivity by rejecting a step and retrying with a smaller one.
- Damping (`momentum_weight` from 0.7 to 1.0) is optional and off at 1.0.

### 5.2 Method 5 (MAHLERAN directed D4)

```yaml
solver:
  kind: method5
  # courant_max, bisection_iterations, root_tolerance_m
```

It has its own positivity treatment. The defaults are `courant_max: 1.0`, `bisection_iterations: 40` and `root_tolerance_m: 1e-11` (metres). Giving `limiter`, `cfl_max`, `friction_treatment` or `momentum_weight` is an error.

### 5.3 Implicit pressure

```yaml
solver:
  kind: implicit_pressure
  # cfl_max: 0.5
  # max_sweeps: 256
  # max_scalar_iterations: 96
```

`limiter` and `friction_treatment` exist but each has one allowed value (`"off"` and `implicit_quadratic`); `limiter: donor` and `friction_treatment: lagged` are refused. There is no weight option.

### 5.4 Which backends were checked

The author ran short **CPU** subprocess runs (NumPy for every solver, Numba for the damped local-inertial example) and no GPU. Root independently ran the command tests on the CPU (68 passed, 1 skipped) and on one physical GPU (3 passed: each solver compared per field with the CPU at the existing contracts), on the corrected source. GPU selection was also qualified earlier on the 188-file candidate source. These are bounded, short-horizon controls on one GPU (GTX 1080 Ti), not a performance claim.

## 6. Completion: what "done" means

```yaml
event:
  end_s: 5400
  completion:
    mode: finalize          # none | finalize | retain_water
    max_end_s: 20000
    hold_s: 60
```

| Mode | What happens | Status written |
|---|---|---|
| `none` | run to `end_s` only | `horizon_only`. This is **not** a completion |
| `finalize` | wait for rain off and a continuous quiet hold, settle mobile sediment, then apply the explicit dry reset | `complete` only if the water and sediment audits close |
| `retain_water` | continuous-soil completion without a dry reset | `complete` only if the retained handoff is complete |

A resource or time stop (step budget, retry limit, minimum step, `max_end_s`, no quiet hold) gives `incomplete` with the reason and the last accepted state. A horizon is never reported as a completion.

**Exit codes.** 0 = requested outcome reached (`complete` or `horizon_only`), 1 = a native run failure, 2 = configuration or setup refused (nothing was run), 3 = incomplete, 4 = the SYRUP or MAPLE source changed during the run.

## 7. Checkpoints and restart

```yaml
checkpoint:
  dir: ck
  every_s: 60
  keep_last: 2
```

The run writes new checkpoint directories `ckpt_000001`, `ckpt_000002`, … (cadence independent of the report window; only checkpoints this run wrote are rotated), a `horizon` checkpoint at the horizon and, after a completion attempt, a distinct final checkpoint: `complete` (the dry handoff of `finalize`), `final` (the retained wet state of `retain_water`) or `last_accepted` (any incomplete run: the latest accepted state, which may lie beyond the horizon).

To continue, build a new file with a **new** output directory and a later `end_s`, and set `checkpoint: {resume: ck/horizon}` (or `ck/final`, `ck/last_accepted`; the run continues from that checkpoint's own clock, reported as `resumed_t_s`).

The restart identity binds the verified case artifacts, the actual rainfall, both source digests and the canonical typed values of every option with defaults filled in (an omitted and a spelled-out default are the same identity). A different case, solver option or source is refused by the checkpoint codec. The raw file hash, the output path and the horizon are provenance only.

## 8. Reading the results

| File | Content |
|---|---|
| `summary.json` | raw config hash, effective options, event control, source identities, step budget, final water and sediment audits, completion record, source stability |
| `report.csv` | one row per reporting step (time, rain, intake, export, mobile load, closure flags). Truncation is recorded |
| `config.yaml` | byte copy of the file that was run |
| `final_arrays.npz` | final depth, soil water, face fluxes (where the solver has them), mobile mass by cell and class and active-layer class mass, if `output.final_arrays: true` |
| `FAILED.json` | written on any failure, with the error |

Check `water.closes` and `sediment.closes` in the final audit. A `genuine_completion: true` means a completed handoff **and** closed audits.

## 9. Troubleshooting

| Message or symptom | Cause and fix |
|---|---|
| `limiter ... got the boolean False` | quote it: `limiter: "off"` |
| `unknown key(s) ['limiter']` under `method5` | that key belongs to another solver |
| `output.dir ... already exists` | choose a new directory |
| `no fallback` for `cuda` | no CuPy or CUDA device is visible. Fix the device and do not expect a CPU run |
| donor limiter refused with a floating vertical on Windowed storage | use the Python API with `HydraulicControl(limiter="off")`. The file format cannot express that case |
| `checkpoint ... identity differs` | an input or option changed. Restart only from an identical configuration |
| status `incomplete` | read `completion.reason` and `stop_reason`. Raise `max_end_s` or `time.max_steps`, or inspect the quiet gates |
| exit code 4 | the SYRUP or MAPLE source changed (or could not be read) while the run was executing, including during preparation. Do not use the result. `FAILED.json` holds the truthful receipt |
| `max_end_s ... below the horizon` | the completion bound may not precede the horizon (equal is allowed) |
| output refused `inside the ... source tree` | `output.dir` and `checkpoint.dir` may not lie in the case, MAHLERAN input, recipe or the imported SYRUP/MAPLE source |

## 10. Verification status of this edition

The author verified the command on the **CPU only**: parser, default and refusal tests, real subprocess runs of every solver on the verified Plot 1 case, the default donor run equal bit for bit to an explicit donor run and to a hand-assembled native event, resume from a checkpoint equal bit for bit to the uninterrupted run, positive `finalize` and `retain_water` completions on a dry genuine case with the original quiet gates (zero-intensity constant rainfall, large safe time step), final checkpoints restarted from their actual clock, restart across spelled-out defaults, and the failure controls (run-wide step budget, source change during preparation and at the end, unreadable source, protected output paths, oversize or symlink file). These are short horizons, not storm-scale evidence, and a completion after a real storm was not run. **Independent Root verification of the corrected source:** `tests/pond_cli` on the CPU, 68 passed and 1 skipped; `tests/pond_cli_cuda` on one physical GPU, 3 passed; and a native active four-face donor control (limiter off rejects, donor passes, with sediment, layered soil and a continuation) on both CPU and GPU, which covers the layered and GPU path that the command itself does not express. This is bounded evidence and not a full-suite-green claim. The scientific results of the three options are summarized in `docs/pond_comparison_results.md`. The full option reference, the support matrix and the citations are in `docs/pond_hydraulics_options.md`, and the identity and non-pass record is in `docs/pond_publication_qualification.md`.
