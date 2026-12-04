# Opt-in q-centred momentum damping (experiment, not adopted)

> **Current status (2026-12-03).** Damping remains opt-in with default weight 1.0 (0.7–1.0 selectable, including through the parameter file); the donor limiter default now applies to the damped control as well, so historical off-limiter damping identities require `limiter="off"` explicitly. "Experimental / uncommitted" below describes the earlier task status. The text below is the dated record of the original task and is kept as **history**; read [docs/pond_hydraulics_options.md](../pond_hydraulics_options.md) and [docs/pond_publication_qualification.md](../pond_publication_qualification.md) for the present options, defaults, support matrix and the `maple-syrup-pond --config run.yaml` command. Nothing below was re-run for the new default or the final source unless the qualification page says so.

Status: EXPERIMENTAL candidate on `experiment/pond-momentum-damping-20261201`, uncommitted, awaiting independent review. Native defaults unchanged.

## What it is
`DampedHydraulicControl(..., momentum_weight=theta)` / `damped_control(theta, ...)` (theta in [0.7, 1], real, finite, bool refused) replaces the OLD face momentum in the
pressure/inertia numerator of the local-inertial face update by the q-centred three-face weighting of de Almeida et al. (2012, WRR 48 W05528):

    q_bar = theta q_i + ((1 - theta)/2) (q_{i-1} + q_{i+1})          (same component, same axis; old accepted arrays only)
    q'    = friction_update( q_bar - g h_f dt d(eta)/dx )

The existing Darcy-Weisbach friction is unchanged (the lagged form keeps the face's own |q_old| in the denominator; the implicit-quadratic pond default acts on the
numerator). Source comment citation: de Almeida et al. (2012), Section 3.3 (q-centred); no equation number is cited.

**Evidence for the weights/placement (independent of the author, whose own Wiley retrieval returned 403 and who did not read the equations):** Root's review
(`root_primary_formula_review.md`) read the 2012 paper's accessible Section 3.3 discussion (q-centred old-time momentum from both neighbouring interfaces; theta = 1
recovers the original scheme) and the official Deltares Wflow local-inertial documentation, whose complete overland formula has `theta Q_i + (1-theta)/2 (Q_left + Q_right)`
in the numerator and the same face's own |Q_i| in the friction denominator; the 2013 paper (Section 2) gives theta 0.7..1 as practical values and theta = 1 adds no artificial
diffusion. Not claimed: visual inspection of the paper's equation images, identity with Wflow's Manning friction, limiter or boundary stencils, or generic accuracy.
**SYRUP adaptations (not from the paper):** the repository's Darcy-Weisbach friction, and the own-q reflection at non-interior neighbours below.

Boundary rule (our choice, justified): a neighbour face that is not an interior (type 1) face - closed/inactive wall, normal-flow outlet, or off the array - contributes
the face's OWN q. No momentum crosses a barrier or is imported from the outlet boundary law; a uniform field stays uniform to rounding at walls; a dry interior
neighbour (q = 0) contributes zero. Only type-1 faces are altered: outlet faces and closed faces are exactly as before. No smoothing of depth/soil/bed/sediment/new q.

theta == 1 never enters the stencil (NumPy: no call; Numba: `centred` False branch; CUDA: the original kernels are launched, the damped path has two NEW kernels).

## Identity / restart
The plain `HydraulicControl` keeps its three dataclass fields (`momentum_weight` is a non-field class attribute = 1.0), so every historical repr, event `config_sha256`,
checkpoint `options_sha256` and operator identity is unchanged (verified: default pond recession bytes identical to the base source). A damped control is a distinct subclass
with theta in repr and canonical digest; `damped_control(1.0)` returns the plain control. Restart with a different theta (or damped vs undamped) is refused by the existing
checkpoint binding. No frozen codec was edited. `layered_storm._control_values` and `PondHydraulics.describe`/router `describe` carry theta (undamped tuple unchanged).
The explicit kinematic method refuses non-default damping.

## Evidence
See `author_report.md` and `correction01_author_report.md` (task root), `lake_summary_table.md` (ORIGINAL author runs; its `bed_change_max_abs_m` is the HELD hydraulic source change, not the actual MAPLE bed), `corrected_reporting_runs.md` (new runs with native-surface receipts) and `pond_momentum_damping_oscillation.png` here. The layered-storm binding validates theta strictly and refuses a different/invalid theta before accepted-state change. GPU kernels were NOT run (no hardware receipt).

## correction02 additions
- **Strict admission (identity hole closed).** `control_momentum_weight` is the single admission path (base/damped `validated`, `damped_control`, NumPy core, Numba/CUDA seals, pond/layered bindings). A control whose class records `momentum_weight` as a dataclass field is range-checked; any other control must carry no instance override and inherit exactly the float constant 1.0 defined on `HydraulicControl` itself. An `object.__setattr__` forgery, a class-attribute override on `HydraulicControl` or a non-field subclass is refused before numerical work (previously such a control changed q while repr and canonical digests stayed undamped). `damped_control(1.0)` cannot hide a class override (its `validated()` refuses). Normal controls, default repr/digest and theta=1 bytes are unchanged.
- **Source versions.** e7517b47 (original author runs) -> 7aa9fd91 (correction01: guard + comments) -> **548b39cd** (correction02: admission helper in `experimental_hydrology.py`, `pond_hydraulics.describe`). Old runs represent the earlier versions; see `claude_runs/c2_source_manifest.json`.
- **theta = 0.99 sensitivity (same algorithm, not a calibration or default).** See `correction02_author_report.md`: default-60 s-hold lake completes (437 s after settlement, NumPy == Numba), still shows a decaying waveform before completing; the small spill differs from undamped by only ~0.1-0.3 % in exported water/peak/deposit.
