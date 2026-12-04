# CPU donor limiter and genuine long-storm rerouting

Root verification and independent Claude results review complete. This is an opt-in candidate, not adoption into main. Default limiter remains off.

The candidate enables the existing donor positivity limiter in the native Pond event. When proposed outflow exceeds a donor cell’s available water, all outgoing faces share a reduction factor. The same limited face flux drives momentum, continuity, water export and sediment transport; water depths are not clipped. Gravity-wave CFL rejection remains enabled. The native kernels/equations are unchanged by this admission patch.

Programmatic selection (historical bucket Pond, qualified CPU scope):

```python
from maple_syrup.experimental_hydrology import damped_control
from maple_syrup.pond_event import PondEventControl
control = PondEventControl(
    backend="numba",
    hydraulic=damped_control(0.99, limiter="donor", friction_treatment="implicit_quadratic"),
)
```

No new CLI/default is introduced. Source-locked cases need explicit qualification of this new source; do not rebind old locks. Floating/layered Pond plus donor is refused before owner mutation because that path’s memory admission currently assumes limiter off. GPU/windowed long-storm compatibility is not established here.

## Test setup and actual result

Plot1 imported through genuine MAPLE: 60 × 20 cells, 0.5 m spacing, 300 m², six grain classes, finite Dense voxel/active-layer bed, historical bucket infiltration. Direct splash, evaporation, transpiration and growth were off; rain-assisted wet detachment and conservative 32-bin sediment transport were on. Both controls evolve actual sediment inventory. “Held”/raw “frozen” means hydraulic geometry held; it does not freeze MAPLE sediment exchange.

Synthetic stress forcing held the supplied Plot1 peak, 60.96 mm/h, for one hour (60.96 mm; 18.288 m³). This is not an observed event, a matched Fortran benchmark or the separate doubled-duration storm. Momentum weight was 0.99 in both runs.

| Result | Evolving hydraulic geometry | Held hydraulic geometry |
|---|---:|---:|
| Genuine completion time, s | 11540 | 11748 |
| Native hydraulic rebuilds | 2 | 0 |
| Total runoff, m³ | 5.70883003805821 | 5.708618851879982 |
| Total sediment export, kg | 2.9622096935992217 | 2.9537546308535094 |
| Final surface water, m³ | 0 | 0 |
| Final mobile sediment, kg | 0 | 0 |
| Observed limiter-active reporting windows (suffix only, lower bound) | 73 | 49 |

The evolving run rebuilt at 1592 s and 2858.25 s. Respective net displacements were 0.750114222 and 0.750024074 mm against the unchanged 0.75 mm threshold. The second displacement is measured against the first rebuilt reference, not the initial surface. Generation and native refreshed commit logs agree; only the held-geometry control’s routing source remained byte-identical. The first build involved both deposition and erosion threshold crossings; its maximum-absolute-displacement cell was depositional, not the exclusive cause.

Refreshing geometry increased total runoff by 0.211186 L (0.0036994%) and sediment export by 8.45506 g (0.286248%). These are same-forcing geometry-control differences, not estimates of limiter error or damping error. Final bed changes relative to the original surface reached 1.83053 mm (evolving) and 1.81993 mm (held). The held-routing-reference displacement, running maximum gate counter and final initial-relative bed change are different quantities.

Both runs satisfied the unchanged 60 s quiet window and native discharge/depth/mobile gates, then completed through native settlement; no water reset, forced finish or raised stopping threshold was used. Root original-builder checkpoint reloads passed water and class conservation. Manual final water residuals were approximately 9.2e-12 m³; maximum class residuals were 2.62e-10 and 2.33e-10 kg, below native bounds. All inventories were nonnegative.

## Continuation, controls and limits

The original peak processes were externally interrupted (signal origin unknown); they are preserved as incomplete. These two completed trajectories are explicit native continuations from sealed checkpoints at 1592 s (evolving, generation 1) and 600 s (held, generation 0), with unchanged source/options/forcing. The first rebuild is restored, not counted again. One-second prefix histories were lost and were not reconstructed. Whole-event native cumulative ledgers remain valid; plotted histories, integrals and observed peaks are explicitly suffix-only. Common rates use matching positive intervals; no extrapolation is used. External original-builder five-step field-walk controls matched, and all 44 comparable archived minute observations matched exactly (14 evolving and 30 held); this is bounded same-source restart evidence, not general codec/MASY acceptance.

Four separate doubled-duration Plot1 storms (54 min, 19.304 mm) all completed at 5691 s. They did not cross the rerouting threshold (maximum gate about 0.51549 mm). Direct weight1 versus0.99 totals differed by −2.1844 mL runoff and +4.0615 mg sediment; these provide a damping/positivity control, not rerouting proof.

Independent engineering checks include 417 CPU tests (40 GPU skips), off-default bytewise controls, 38 recovery tests/native short controls, and 77 suffix-reporting tests. These are distinct suites/experiments, not a summed unique test count. Physics sources: SYRUP181 files SHA94928f01b6c9e44fdae8f94a296c52c517cad1315daeba03dd611f9bea53a6f3; genuine MAPLE412 files SHAfbc504bbcd1ec0c02e6a96089134a06187532455ef7ba5e6f146801c8313c02e. Base main2beee2a31f7b599f4dc673d3e7d4d30f79ccd022; full source/forcing/harness manifests and raw results are in agent_handoffs/tasks/pond_donor_limiter_20261201/.

Final figures/tables: outputs/pond_donor_limiter_20261201/comparison_peak_resumed_r3/. Root receipts: root_recovery_final_native_audits.json, root_recovery_final_checks.json, root_final_preservation.json. Loop wall times (7102/8253 s) and ~555/556 MiB peak RSS are resumed-process shared-host observations, exclude lost-prefix work, and are not whole-event performance benchmarks. No GPU, floating-profile, large-domain, Fortran, field validation, MASY integration or default-adoption claim is made. Changes remain uncommitted.
