# Pond literal MAHLERAN method-5 hydraulics (opt-in)

> **Current status (2026-12-03).** Method 5 is selectable through `solver.kind: method5` of the parameter-file CLI and keeps its own positivity treatment (no limiter, friction or weight option). The CUDA path was qualified in the later layered/GPU candidate (evidence in its final report); the "CPU only / not committed" wording below is the earlier task status. The text below is the dated record of the original task and is kept as **history**; read [docs/pond_hydraulics_options.md](../pond_hydraulics_options.md) and [docs/pond_publication_qualification.md](../pond_publication_qualification.md) for the present options, defaults, support matrix and the `maple-syrup-pond --config run.yaml` command. Nothing below was re-run for the new default or the final source unless the qualification page says so.

`PondEventControl(hydraulic=Method5HydraulicControl(...))` replaces ONLY the Pond's local-inertial hydraulic step by the literal
MAHLERAN method-5 directed D4 step (accepted `storm.coupled_step` = `infiltration.column_step` + `routing.route_step`, "array"
for backend `numpy`, compiled for `numba`). Column, multi-face characteristic transport, native MAPLE bed, net-elevation gate,
quiet/settlement completion and the checkpoint codec are the unchanged Pond ones. Source: `src/maple_syrup/pond_method5.py`
(module docstring is the authoritative contract).

* Graph: legacy D4 of the HELD topology (`source_z_full`); export only across DECLARED outlets; sinks/flats/undeclared exterior
  drops/friction < 0.1/nodata refused; direction cross-checked against `pond_bed.steepest_d4_descent`.
* State: the cell discharge q (>= 0) sits on the cell's unique D4 out-face of `hyd_qx/qy` with Pond signs (+east/+north); exact
  bijection, no new field or codec schema; validated against `k h^1.5` within the route root tolerance.
* Three face quantities, never conflated: trapezoidal VOLUME `dx dt (q_old+q_new)/2` (`face_volume_m3`, ledger/export/sediment
  weights); `used_flux_m2_s` = END q_new paired with the bisection `face_flow_depth_m` (wet laws get `k sqrt(h_flow)`, not
  `qbar/h_end`); stored state = q_new. `Method5Step` adds `q_old_face_m2_s` and `mean_flux_m2_s`.
* Refresh: only on an actual geometry rebuild, `Method5PondSolver.rebase_state` re-derives q = k_new h^1.5 on the new graph and
  re-places it (depth, soil, time untouched; same rule as the accepted method-5 sediment event). Never on forced accounting.
  Rebinding the same held geometry carries the original state object and q exactly; checkpoint loading validates the carried values, never repairs them.
* Refused before owner mutation: CUDA, windowed bed, floating vertical, caller graph, bad options. Donor limiter/friction
  treatment/momentum weight do not exist for this control (describe() reports `None`).
* Not claimed: momentum, backwater, ponding/spill/closed lakes, GPU, windowed storage or floating-soil integration.

Tests: `tests/pond_method5` (30 focused tests). Use the source-bound task recipes and existing MAPLE `.venv`; a mutable live MAPLE checkout is not the qualified dependency.

## Experimental evidence

Claude's independent source review found no production correctness defect. A complete synthetic Plot1 CPU/Dense/bucket storm, with 60.96 mm/h for one hour, evolving actual MAPLE bed, 32 sediment bins and splash off, passed native completion, water/class conservation and checkpoint continuation checks. It completed at 12,951 s with three genuine net-elevation reroutes. This bounded result does not qualify all terrains or configurations, a new Fortran benchmark, GPU, Windowed storage, floating soil or coupled MASY use.

The complete local-inertial 0.99 reference and implicit-pressure comparison have separate source-bound results under `agent_handoffs/tasks/pond_method5_20261202/`. The result analysis is under independent review; no default or main adoption is implied. Exact tested native packages are SYRUP `3f9e3b46089f38f8c4def36b40e63275419cc6525ae3cdf1b99038906f3b56c6` (184 files) and frozen MAPLE `fbc504bbcd1ec0c02e6a96089134a06187532455ef7ba5e6f146801c8313c02e` (412 files). The six-file production delta excludes changes to sediment, infiltration, routing-core and checkpoint-codec equations.
