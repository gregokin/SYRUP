# Opt-in donor limiter in the Pond event (experiment, not adopted)

> **Current status (2026-12-03).** The donor limiter is now the **default of the local-inertial Pond control** (explicit `"off"` stays available, the explicit method resolves an omitted limiter to `off`, Method 5 / implicit pressure keep their own positivity, native Windowed + floating + donor is refused with an explicit-off message). Statements below that the default is `"off"` or that the feature is "not adopted" describe the earlier experiment only. The text below is the dated record of the original task and is kept as **history**; read [docs/pond_hydraulics_options.md](../pond_hydraulics_options.md) and [docs/pond_publication_qualification.md](../pond_publication_qualification.md) for the present options, defaults, support matrix and the `maple-syrup-pond --config run.yaml` command. Nothing below was re-run for the new default or the final source unless the qualification page says so.

`PondEventControl(hydraulic=HydraulicControl(limiter="donor", ...))` (also `damped_control(theta, limiter="donor")`) now reaches the EXISTING validated donor limiter of the
local-inertial solvers (NumPy/Numba/CUDA kernels unchanged). Default stays `"off"`; all off identities/records/arithmetic are unchanged (byte-identical to parent 548b39cd, see
author_report.md). Production edits: `pond_hydraulics.py` and `pond_event.py` only (two refusals lifted, a floating-vertical+donor refusal added before any owner mutation, and, for donor
on the NumPy namespace only, `limited_cells` / `limited_volume_m3` added to the per-step record metrics; no state/checkpoint field).

Semantics (existing): after rain/infiltration each cell's outgoing face volume is compared with its water; if larger ALL its outgoing faces are scaled by one factor (with the native
roundoff safety); the limited flux is the new face momentum, both cells' continuity, the ledger face volume, the outlet export and the sediment transport flux. No depth is clipped and no
water is created or removed; the removed OUTFLOW (`limited_volume_m3`) is a transfer that did not happen. Gravity-wave CFL and all rejections stay in force (a donor-passing positivity does
not waive the CFL). Bucket-infiltration Pond only: the floating vertical (memory admission modelled with limiter off) refuses donor; windowed/GPU paths are not qualified here.
Last-record-per-window limiter observations are a LOWER bound of activations.
