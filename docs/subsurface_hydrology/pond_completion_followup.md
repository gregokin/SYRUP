# Small communicating-pond completion follow-up

Current description, 2026-11-30. This page explains recorded test evidence; it reports no new run, physics change or confirmed coding defect. Sources: [SR33 qualification](sr33_default/qualification.md), [methods Section 17](../manuals/model_structure_and_physics.md) and the genuine fixture in `tests/phase2_floating_checkpoint/test_terminal.py`. The archived correction02 diagnostics and Root follow-up notes are retained under `agent_handoffs/tasks/sr33_default_20261120/`.

## What the test does

The local-inertial pond solver is tested on a 3×5 closed basin. Three central cells communicate through water, with an initial water surface at 0.135 m over beds at 0.12, 0.10 and 0.12 m; the dry rim is 0.14 m. The centre holds 0.1 kg (100 g) of mobile sediment. Rain, evaporation, transpiration and growth are off during the recession.

After flow becomes quiet, explicitly enabled terminal settlement deposits the remaining sediment through the actual MAPLE bed. That change can disturb the accepted bed/soil/water equilibrium. The event must genuinely re-establish quiet before its handoff is complete. Standing water is allowed in a genuinely resting pond. Reaching a time limit does not establish completion.

## Two distinct symptoms

1. **First quiet, moderately less than saturation.** At initial relative saturation 0.999999, the communicating case is not quiet at 60 s under SR33. Recorded maximum unit discharge is about 2.234e-9 m²/s, above the 1e-10 m²/s gate. Settlement is refused without changing accepted state. This remains a named negative test.
2. **Quiet after sediment settlement.** An archived diagnostic started machine-near saturation so the first quiet/settlement could occur. After settlement, connected cells retained small exchanges, with unit discharge around 1e-7 m²/s and surface-depth oscillations around ±5e-7 m (half a micrometre). They did not damp within the recorded 4800 s (80 minute) continuation. This is finite-window evidence, not proof they can never decay.

A slowly refilling pore deficit was observed after deposition. Its reported approximately 3.2% versus 0.8% baseline was relative to saturation storage; it does not mean that 3.2% of water disappeared. The diagnostics do not establish whether the persistent motion is caused by infiltration forcing, hydraulic relaxation, their interaction or another implementation detail. No conservation defect has been established.

## Why a passing pond fixture exists

The completion/checkpoint fixture was changed to one enclosed wet cell by raising its two neighbours to 0.14 m, with initial relative saturation `nextafter(1, 0)`. Its first quiet occurs around 3 s, and its post-settlement recession re-certifies quiet around 125 s within a 600 s test window. This isolates terminal-settlement and restart mechanics; it does not fix or qualify the original three-cell hydrodynamics.

Both unit-fixture variants explicitly use a 1 s hold and terminal deposition. The general `PondCompletionPolicy` defaults are a 60 s hold, maximum unit discharge 1e-10 m²/s, cumulative depth change 1e-8 m, and `deposit_mobile_at_flow_end=False`. The fixture correction did not relax these numerical flow/depth gates or conservation checks. A separate rainy second-deposit test has an explicitly labelled looser test policy and is not evidence for the default gate.

For precise identification, the first-refusal case uses `communicating=True, saturation=0.999999`. The post-settlement case uses `communicating=True, saturation=float(np.nextafter(1.0, 0.0))`, followed by actual first quiet, settlement and second recession. Do not assume a bare call to the historical `diag*.py` scripts still selects their original geometry: the builder default was subsequently changed to the isolated fixture.

## Remaining investigation

A bounded follow-up should separate continuing infiltration from surface relaxation, check timestep sensitivity and inspect lake-at-rest behavior following the genuine bed/property change. That would establish whether an algorithm correction or a physical completion-policy decision is appropriate. No damping, water deletion or relaxed completion/conservation threshold is adopted by this documentation.

MASY's ongoing rain–wind–rain case remains the sufficient present coupling exercise. This local pond record does not report a failure or successful qualification of that separate run.
