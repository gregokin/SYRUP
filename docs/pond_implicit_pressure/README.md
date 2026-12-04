# Experimental implicit-pressure Pond hydraulics

> **Current status (2026-12-03).** Implicit pressure is selectable through `solver.kind: implicit_pressure` of the parameter-file CLI (limiter `off` and `implicit_quadratic` friction only). CUDA and layered (floating) support were added and qualified in the later candidate; "experimental / CPU" wording below is the earlier task status. The text below is the dated record of the original task and is kept as **history**; read [docs/pond_hydraulics_options.md](../pond_hydraulics_options.md) and [docs/pond_publication_qualification.md](../pond_publication_qualification.md) for the present options, defaults, support matrix and the `maple-syrup-pond --config run.yaml` command. Nothing below was re-run for the new default or the final source unless the qualification page says so.

This candidate retains local-inertial momentum and new-flux quadratic Darcy–Weisbach friction, but couples the next water level and flux implicitly. It supports bidirectional water-level-driven flow, filling depressions and spilling over their lips. It is distinct from the directed MAHLERAN Method 5 option and from the accepted 0.99 momentum-centred solver. Defaults are unchanged.

Select explicitly in the native API:

```python
from maple_syrup.pond_implicit_pressure import ImplicitPressureHydraulicControl
from maple_syrup.pond_event import PondEventControl
control = PondEventControl(
    backend="numba",
    hydraulic=ImplicitPressureHydraulicControl(),
)
```

`backend="numpy"` is the small-case reference. The CPU Numba kernel performs the same bounded red/black coordinate calculations without Python loops in the production nonlinear solve. CUDA, Windowed storage and the floating-soil vertical are explicitly refused for this initial option. This is not GPU qualification or resolution of all floating-soil pond-completion cases. There is no new production CLI default.

## Equations and numerical treatment

The existing column update supplies depth `hc`. Internal face flow depth is frozen from that post-column state. The unknown is a pressure increment `delta`; physical depth is `V=max(hc+delta,0)`. A negative argument is a numerical dry-node pressure multiplier, never negative inventory. At every active cell the same shared face flux must satisfy `V-hc+(dt/dx) div(q)=0`. Normal-flow outlet discharge is evaluated at the new physical depth. This backward pressure treatment and frozen internal depth are explicit first-order temporal choices; wetting and wave damping require timestep sensitivity checks.

Each internal face retains old momentum and solves `q + alpha |q| q = N`, with Darcy friction `alpha=dt f/(8 H²)` and new-pressure numerator. Stable square-root arithmetic evaluates this quadratic without forming inverse powers of a tiny depth. Red/black coordinate sweeps solve each cell's monotone pressure equation using bracketed Newton updates; all cells of a colour are independent on the D4 grid. Iteration caps are numerical controls, not completion criteria. Failed convergence rejects the step from the unchanged parent state. No global convergence theorem is claimed.

The volume-law idea follows [Casulli (2009)](https://doi.org/10.1002/fld.1896); [Brugnano and Casulli (2008)](https://doi.org/10.1137/070681867) concerns related fixed piecewise-linear systems. Their finite-termination theorem does not cover this nonlinear quadratic-friction implementation. The red/black coordinate algorithm here is a distinct implementation.

Every accepted state passes the existing hydraulic local bound (`32 epsilon` times each cell's storage/flux scale) and global water balance. The solved physical volume is nonnegative; a negative continuity result is not clipped. The pressure numerator uses an algebraically factored difference to preserve exact zero-flow roots at dry constraints; its rearrangement is separately checked at the same FP64 coefficient against the pre-cancellation momentum terms. No flux cutoff, minimum water depth, residual inequality, or relaxed balance is used. Checkpointed state contains only physical depth, soil water and signed face momentum, not a second water store or persistent pressure history.

The original gravity-wave CFL bound remains enforced, including the larger of post-column and solved outlet face depths. `max_sweeps=256` bounds full red/black passes; `max_scalar_iterations=96` bounds a cell's safeguarded root solve; `cfl_max=0.5` retains the current cap. Exceeding a bound rejects, never implies completion. Friction is fixed to `implicit_quadratic`; a donor limiter is refused because applying it after the solve would invalidate the certified equations (the existing donor method is conservative in its own right).

Pressure increments do not remove every absolute-elevation precision limit. Face geometry still forms `z + hc`, and a film below the floating-point resolution of that absolute elevation can be invisible to face flow. Its water remains stored and conserved. This limitation is shared with the existing explicit scheme; the preliminary C1 design's broader claim to avoid that cancellation was not implemented. Stored face fluxes may include signed zero; same-backend restart preserves it, while byte identity across different schemes or backends is not claimed.

The same accepted face volumes feed water accounting and characteristic sediment advection. Wet detachment uses stage-consistent face velocity, with frozen internal flow depth and the new depth at outlets. MAPLE remains the sole bed authority. Terrain rebuilds still require the actual net-elevation threshold; momentum carries across a rebuild as in the original local-inertial solver. Restart validates existing physical arrays under the exact new source/options identity; old runs are never rebound.

## Qualification status

Claude's independent source review found no production correctness defect. It independently checked analytic two-cell solutions, long-double wet/dry references, 1500-step water accounting, thin films, failure rollback and timestep consistency, and reran all 55 focused tests for the two new options. The complete synthetic Plot1 CPU/Dense/bucket storm with 60.96 mm/h for one hour, 32 sediment bins, evolving actual MAPLE bed and splash off passed native completion, water/class conservation and strict checkpoint continuation at 11,541 s. Exact native packages are SYRUP `3f9e3b46089f38f8c4def36b40e63275419cc6525ae3cdf1b99038906f3b56c6` (184 files) and frozen MAPLE `fbc504bbcd1ec0c02e6a96089134a06187532455ef7ba5e6f146801c8313c02e` (412 files).

The result analysis is under independent review. The recorded long storm has aggregate rejection counts, not a per-reason history or a count of dry pressure-multiplier cells. Stage probes demonstrate CFL refusals, but they do not prove that every storm rejection had that cause or establish how often dry multipliers occurred. Add that telemetry in a separately qualified future driver; preserve the original records. The new strict restart-diagnostic driver is a separate version and does not retroactively change the long-run driver or its receipts.

No floating-soil, GPU, new Windowed, large-domain, field or coupled MASY qualification is claimed. The original floating-soil communicating-pond completion case remains unqualified for this option. Defaults and main are unchanged. Read the task's exact-source receipts, source review and final analysis review before using these experimental results; historical accepted results remain immutable.
