# Abbott corrected-reference rerun — 2026-10-28

Both fresh whole-program Fortran runs (sediment-ledger and hydrology-capture builds) completed through 5400 s with the author-confirmed `r2(i,j)` correction. All 14 selected numerical outputs are byte-identical between these builds. All 95 build sources, executable identities, execution inputs/outputs and prepared inputs were rehashed; all 15 case inputs plus XML are byte-identical to the retained original Abbott companions. The original MAHLERAN tree, invalidated receipts and saved SYRUP simulations were preserved.

The saved SYRUP CPU/Numba and GPU legacy replays use the same applied rainfall, checked pointwise against the new Fortran capture. Fresh strict CPU/GPU comparisons pass the existing bounds; no GPU/model replay was launched.

| Quantity | Corrected Fortran | SYRUP CPU legacy | Difference (SYRUP − Fortran) |
| --- | ---: | ---: | ---: |
| CN sediment export (kg) | 3.58298175876 | 3.58298028129 | -0.00004124% |
| CN water export (m³) | 0.744306309478 | 0.744025372484 | -0.037745% |
| Total pickup (kg) | 578.499075138 | 578.499081795 | +0.00000115% |

GPU sediment export equals the CPU total at the shown precision; GPU water differs from CPU by about 1e-16 m³. None of the existing 1% observational flags triggers. The maximum final retained-soil-water difference is 0.0011644 mm; this state is not cumulative infiltration intake. End-of-step outlet discharge peaks at 1681 s in corrected Fortran and saved SYRUP CPU/GPU; timestep-integrated CN water export peaks at 1682 s. The 1681 s depth-map maximum difference is 6.75e-10 m. Remaining small recession differences have not been fitted away or assigned a new cause.

The corrected rerun strongly supports the confirmed Fortran indexing error as the main cause of the earlier Abbott runoff/sediment discrepancy. No fresh uncorrected Abbott control was run; that comparison relies on retained compact records because bug-affected raw outputs were deleted at the user’s request. All future native runs require corrected sources; deleted bug-affected outputs were not recreated.

[Hydrograph and sedigraph](../../outputs/additional_mahleran_cases/abbott_local_rain_index_fix/abbott_corrected_hydrograph_sedigraph.png) · [CSV](../../outputs/additional_mahleran_cases/abbott_local_rain_index_fix/abbott_corrected_boundary_export.csv) · [exact source identities and observations](abbott_index_correction.json). Curves use timestep-integrated CN boundary export divided by 1 s, summed over all outlets; endpoint sampled discharge is a separate quantity.

The legacy replay has fixed composition, unlimited supply and a recorded artificial clipping source. The actual finite MAPLE-bed32-bin runs export 6.688328772 kg, **86.67% above corrected Fortran**. Their saved output hashes and export arrays were rechecked; existing native conservation/backend results stand, but reference reproduction remains unaccepted. Composition/supply and transport discretization change together, so this difference has not been attributed to one mechanism. This is not new evolving-bed, storm-completion, restart or wind–water qualification.

CPU legacy outputs have no original output-pin receipt; they remain explicitly **UNBOUND**, with fresh hashes recorded. GPU output pins are verified. The new analysis does not rebind historical outputs or rerun them.

# Plot 1–4 cross-check

Their actual masks give zero rainfall-branch changes under the index correction; the retained Fortran runs remain usable. All native input/output receipts, 14-file ledger/capture agreement, replay input/output pins and CPU/GPU comparisons were rechecked read-only. The original CPU-output binding limitation applies here too.

| Case | Fortran sediment (kg) | SYRUP legacy sediment (kg) | Sediment difference | Runoff difference | Finite MAPLE32-bin export difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plot 1 | 0.009011305081 | 0.009004525625 | -0.07523% | -0.37776% | +49.68% |
| Plot 2 | 0.853860903 | 0.8536575481 | -0.02382% | -0.04615% | +27.62% |
| Plot 3 | 0.04218196164 | 0.04216704756 | -0.03536% | -0.27968% | -22.36% |
| Plot 4 | 4.472054222e-09 | 4.421552182e-09 | -1.12928% | -0.74251% | -99.93% |

Plot 1–3 have no existing investigation flags. Plot 4 retains outside-deposition/clipping/net-erosion and late-hydraulic flags: sediment export differs by 1.12928% but only 5.05e-11 kg in absolute terms; final depth/discharge map L1 differences are 1.82%/2.24%. These flags are not dismissed because flux is small. Legacy agreement must not be read as finite-bed agreement. See [four-plot observations](plots_1_to_4_legacy.json) and [finite-bed records](finite_bed_qualification.json).

All percentages in these tables use signed `(SYRUP − Fortran)/Fortran`; the unchanged comparison helper may use a symmetric maximum denominator for other diagnostics. No model physics, tolerances, source guards or environments changed. No commit/push.
