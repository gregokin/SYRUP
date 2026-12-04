# Pond parameter-file examples

Runnable `maple-syrup-pond` files (see [docs/pond_hydraulics_options.md](../../docs/pond_hydraulics_options.md) and the guide `docs/manuals/SYRUP_Pond_Parameter_File_Guide.docx`). Each points `case.dir` at a **locally produced, verified Plot 1-schema case** (`../../outputs/pond_donor_limiter_20261201/case` here; replace it with your own `maple-syrup-plot1-import` output) and writes to a new `outputs/pond_cli_examples_runs/<name>` directory.

| File | Shows |
|---|---|
| `local_inertial_donor_default.yaml` | local inertia, donor limiter by default, weight 1.0 |
| `local_inertial_donor_off.yaml` | explicit `"off"` (quoted) |
| `local_inertial_damped_numba.yaml` | damping weight 0.9, Numba backend |
| `method5_numpy.yaml` | Method 5 |
| `implicit_pressure_numpy.yaml` | implicit pressure |
| `local_inertial_cuda.yaml`, `method5_cuda.yaml`, `implicit_pressure_cuda.yaml` | GPU selection (no CPU fallback; the CLI GPU tests were run independently by Root on one GPU, see the qualification page) |
| `local_inertial_complete_finalize_checkpoint.yaml` | `finalize` completion with periodic and final checkpoints |

Validate any of them without running: `maple-syrup-pond --config <file> --check`.
