# Wise: controlled correction of the native rainfall index

The 2026-10-28 follow-up rebuilds MAHLERAN v1.2.3 with exactly one source-byte
change: `r2(i, 2)` becomes `r2(i, j)` in `src/Subroutines_Water/infilt.for:71`.
The rainfall test now refers to the current cell. In the original code it
refers to column 2 of the row, which is outside the active mask in rows
containing 87 active Wise cells. SYRUP already uses local rainfall; its
runtime code and saved CPU run were not changed.

The user subsequently confirmed the correction directly with MAHLERAN's
author. All future native runs must use `r2(i, j)`. At the user's request,
affected original raw results and superseded mixed plots have been deleted;
only compact historical summaries remain to document the controlled effect.
See [the deletion record and seven-case audit](reference_cleanup.json).

All models use the same approved Wise mask (1,185 active cells), valid
terrain, modern P1 coefficients, grain fractions, rainfall and 5,400-second
window. Elevation and routing are fixed. Vegetation, ET and direct dry-cell
splash are off; rain-assisted wet detachment remains on. The SYRUP comparison
is the **legacy fixed-composition, unlimited-supply CPU/Numba replay**.

## Controlled execution

GCC Fortran 13.3.0 (`13.3.0-6ubuntu2~24.04.1`) was restored by hash-verified
package extraction under `/tmp`, without changing system packages. Three
95-source builds used the original compiler version and flags, including
`-O2 -fcheck=all -fbacktrace`. An unchanged control and corrected ledger and
hydrology-capture variants each completed 5,400 seconds with unchanged
inputs, prepared sources and reference tree.

The unchanged control reproduces all 14 selected original numerical output
files and the full sediment ledger **byte for byte**. The parameter-file
timestamp differs. Corrected ledger/capture runs likewise produce identical
selected numerical outputs. Only `infilt.for` differs from each parent
source build. All 16 run inputs, including XML, are identical across runs.

## Results

| Quantity over the saved window | Original Fortran | Corrected Fortran | SYRUP CPU |
| --- | ---: | ---: | ---: |
| Runoff, CN face export (m³) | 0.380509826 | 0.296175072 | 0.295997279 |
| Sediment, CN face export (kg) | 1.551975431 | 1.224624779 | 1.224619219 |
| Final soil-water storage (m³) | 25.881550304 | 26.165586287 | 26.165368906 |
| Final surface-water storage (m³) | 1.139020392 | 0.939176532 | 0.938644418 |
| Cumulative drainage (m³) | 0.014439938 | 0.014579283 | 0.014579226 |
| Cumulative pickup (kg) | 1291.490563483 | 1295.221473231 | 1295.222044496 |

CPU runoff is 0.06003% below corrected Fortran, and CN sediment export is
0.0004540% below it. The one-byte correction removes 99.7896% of the original
absolute runoff gap and 99.9983% of the original absolute sediment-export
gap. Whole-series water and sediment correlations improve to 0.9999997613
and 0.9999999998, respectively.

The maximum final soil-water map difference falls from 14.5525 mm to
0.002225 mm. The southern dry band disappears. At the native peak-outlet
time of 721 seconds, the depth-map L1 difference is 1.6424e-7 (relative),
with maximum absolute difference 4.5318e-8 m. The one-second mean export
hydrograph peaks at interval end 722 seconds; this is a different sampling
definition from the instantaneous peak at 721 seconds.

## Remaining differences and scope

The existing 1% investigation flags remain for outside-active deposition
(0.654092484 kg native versus 0.569093872 kg CPU), the artificial clipping
source (2.557845554 versus 2.528467506 kg), and the net-erosion map total.
These have not been waived or attributed by this experiment. In the legacy
formulation, outside deposition is a separate source-walk diagnostic: it
is **not** another active-pool sink to add to CN export (see
`src/maple_syrup/legacy_transport.py:56-59`).

The plotted rates sum all eight native exit faces, including lower side
edges; they do not represent one downstream gauge. Surface and mobile
storage at the window end are retained. This is not a new finite-bed,
evolving-terrain, GPU, restart, complete-event or wind–water qualification.
Abbott has not been rerun with the correction. No tolerances or SYRUP
physics changed. Original results and their flags remain historical.

Raw corrected builds/runs and the independently guarded CPU comparison:
`outputs/additional_mahleran_cases/wise_local_rain_index_fix/`.
Current [hydrograph/sedigraph](../../outputs/additional_mahleran_cases/wise_local_rain_index_fix/corrected_cpu_v2/wise_corrected_hydrograph_sedigraph.png),
[soil-water maps](../../outputs/additional_mahleran_cases/wise_local_rain_index_fix/corrected_cpu_v2/wise_corrected_soil_water.png)
and [CSV](../../outputs/additional_mahleran_cases/wise_local_rain_index_fix/corrected_cpu_v2/wise_corrected_boundary_export.csv)
contain corrected reference and CPU data only.
Exact source identities and verification:
`agent_handoffs/tasks/wise_corrected_fortran_comparison_20261028/`.
CPU archive outputs have fresh hashes but no original immutable output-pin
receipt; the comparison does not invent one.
