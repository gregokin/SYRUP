# Explicit drainage through a shallow fixed base

The user selected `bottom_drainage="open_through_base"` on 2026-12-07 for an
exploratory bare-sand experiment initially holding 5 cm of sediment over a
mechanically nonerodible relief-following base. This floating-column option is
separate from the historical impermeable-base profile and is never a default.

| Boundary | When the native gravity cascade can export water |
| --- | --- |
| `closed` | Never |
| `open` | Only when actual sediment depth exceeds the nominal modeled soil depth |
| `open_through_base` | Wherever actual sediment depth is strictly positive |

The new option reuses the existing gravity cascade, without another drainage
law or rate coefficient. Water above the actual thickness-scaled field capacity
can leave within one positive-time soil update. Saturation is not required.
Water at or below field capacity is retained. Positive partial layers use their
actual native capacity; absent layers hold exactly zero water. Nominal layers
and their soil properties are not extended into nonexistent sediment.

The existing cascade carries drainage across any zero-thickness lower slots to
its final export term. The nominal interface percolation rows can therefore
record this same basal water passing through zero-storage slots. These are
accounting entries, not additional porous material, additional losses or
simulated travel time. Only the native bottom export is an external loss.

Fully exposed base (`D == 0`) retains the existing zero-capacity, zero-infiltration
behavior. Surface water remains available for ponding and runoff. No direct
surface leakage, permeability parameter or groundwater return is introduced.
Any strictly positive cover keeps the covered-base drainage policy; there is no
epsilon that converts thin material to bare base. This covered/bare distinction
is an explicitly selected experimental assumption.

After a geometry change, native staged reconciliation applies the same
boundary to the new actual cover. With remaining cover it can export water
above the new field capacity. With complete exposure it returns the displaced
water to the surface. Existing native staging/adoption and exactly-once receipts
remain authoritative; no second wrapper debit or water reset is permitted.

The boundary string participates in native configuration and column identities.
Held contexts and physical checkpoints reconstruct the same explicit mode.
Historical source locks and checkpoints are not migrated or rebound. Native
NumPy, compiled Numba and CUDA paths use the same gravity body with the selected
per-cell lower-boundary flag; direct matrix infiltration is unchanged.

The underlying common fixed-depth `subsurface.soil_layers` API does not acquire
this floating-only option. The existing `open` and `closed` meanings and default
parameter fingerprints remain unchanged; compiled-source provenance changes
normally with the new source.

Qualification is source- and backend-specific. The MASY task
`shallow_basal_drainage_20261207` retains exact source review, executed controls,
restart checks and limits. This option alone establishes neither field validity
nor a complete coupled experiment.
