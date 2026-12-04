# Pond hydraulic options: public scientific-results summary (2026-12-03)

Two **distinct** comparisons are summarized. They use different forcing, different references and different sources and must not be combined. No raw arrays are included; the full records are archived with the original task receipts. These are experimental CPU comparisons on one terrain (Plot 1, 60 × 20 active cells at 0.5 m); neither is a field validation.

## A. Method 5 against the corrected MAHLERAN Fortran (supplied Plot 1 storm)

Forcing: the **supplied 5400 s Plot 1 storm** (60.96 mm/h peak, rain ends at 1620 s). Reference: the corrected-source MAHLERAN v1.2.3 executable (the author-confirmed `r2(i, j)` fix). Fixed terrain and routing; splash, vegetation, evapotranspiration and growth off. Hydrology-only controls use the same native Method 5 solver and bucket with 1 s steps.

| 5400 s | Corrected Fortran | SYRUP, native clock | SYRUP, Fortran-clock matched |
|---|---:|---:|---:|
| Rain applied (m³) | 2.896870 | 2.895600 | 2.896870 |
| Cumulative runoff export (m³) | 0.165074 | 0.164433 (−0.388 %) | 0.164450 (**−0.378 %**) |
| Peak 1 s mean discharge (m³/s) | 1.15092e-4 at 1335 s | 1.15062e-4 at 1334 s (−0.027 %) | 1.15070e-4 at 1335 s (**−0.019 %**) |
| Final soil water (m³) | 25.218317 | 25.216855 | 25.218108 |

The captured Fortran applies its first rain record twice and runs one second late; the matched control removes that clock difference. It explains only about 2.6 % of the export deficit, so the remaining −0.38 % is a Method 5/bucket-versus-Fortran difference that was not isolated. Water and rain/intake closure of the controls is at the 5e-14 m³ level.

**Sediment (different models, no equivalence claim).** The coupled SYRUP run (32-bin characteristic transport on the finite MAPLE bed) exported **13.760 g**; the Fortran legacy transport (fixed composition, unlimited supply) exported **9.011 g**. These are different transport models, and the rain-clock difference does not explain the ratio of about 1.53.

Limits: one storm, one reused corrected executable, no GPU, no field accuracy ranking. The Fortran rain-off recession-water surplus is a documented reference limitation that was not investigated.

## B. Local inertia, Method 5 and implicit pressure on a synthetic long storm (not the Fortran comparison)

Forcing: a **synthetic constant 60.96 mm/h for one hour** (18.288 m³ over 300 m²) on the same terrain with the finite MAPLE bed, six grain classes, historical bucket infiltration, 32 bins, splash off, all original completion gates retained. The reference is the fresh local-inertial control with q-centred weight 0.99. This was done on the earlier 184-file candidate source; no Fortran is involved.

| Option | Water exported (m³) | Sediment exported (kg) | Genuine completion (s) |
|---|---:|---:|---:|
| Local inertia, weight 0.99 | 5.708830 | 2.962210 | 11,540 |
| Method 5 | 5.716471 | 4.870472 | 12,951 |
| Implicit pressure | 5.708830 | 2.962849 | 11,541 |

* **Implicit pressure against the 0.99 control:** sediment export **+0.02159 %** (0.64 g), water export difference 0.363 mL, largest completed-bed difference 4.85 µm. Totals, end beds and 60 s means are close, but one-second pulses are not identical (largest one-second sediment-export difference 26.6 % of the reference one-second peak).
* **Method 5 against the 0.99 control:** sediment export **+64.42 %** (water +0.134 %). Directed Method 5 requires a strictly draining D4 graph and refuses pits and flats, so it has no general filling, bidirectional or overflow behaviour. It is a different hydraulic algorithm and sediment-exchange pattern, not a calibrated alternative to the Fortran.
* **Damping weight.** A weight of 1.0 against 0.99 changed sediment export by only **+0.03067 %** in the supporting controls. This does not support a causal explanation of the Method 5 difference, and no inference about damping is drawn from these runs.
* Timing from single, unreplicated, overlapping runs is not a performance benchmark.

## C. Closed communicating-pond controls

On the earlier 188-file qualified source, the implicit-pressure option completed the **four original Dense communicating-pond controls** at 159.75, 279.75, 169.75 and 125 s with the original quiet gates. This is a bounded result for those controls: it is not a universal completion claim, and Windowed storage is not supported. The default local-inertial limitation recorded on 2026-11-30 (Section 17 of the methods manual) remains the historical record for that default.

## Scope

Experimental options, native Dense beds, the historical bucket and one synthetic storm for B. Not covered: large domains, new Fortran benchmarks, field accuracy, coupled MASY/LEAF, Windowed storage, or any climate or vegetation physics change. See [pond_hydraulics_options.md](pond_hydraulics_options.md) and [pond_publication_qualification.md](pond_publication_qualification.md).
