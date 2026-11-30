# Shrubland Big Plot standardized companion

Status 2026-11-06: corrected native MAHLERAN ledger, repeat and capture runs and SYRUP CPU/Numba and GPU legacy
runs completed for all 3000 seconds. CPU/GPU agreement passes the existing bounds. Native sediment-export
agreement remains flagged; this case is not fully qualified against MAHLERAN. The separate finite-bed check is
tracked in the task evidence. No commit or push.

## User-selected scope

This is the user's selection (`shrubland_user_selection.json`): "Run this standardized comparison". It is **not** an
observed-hyetograph reproduction, a field-calibration reproduction or an original model-configuration reproduction. No
original DAT exists. `shrubland_bigplot_0_5m.dat` is an XYZ topographic survey and is never decoded.

- **Terrain:** the supplied native 1 m `shrubland_bigplot_1_0m.asc`, staged with CRLF→LF only and every token verbatim,
  raw NoData −9999 included. The file grid is 35 × 18, with header origin (−0.1952, −0.1952). The native computed interior
  is 33 × 16 = 528 cells. The `cutsinks` variant is not selected: compared with the selected DEM it changes 29 valid heights, turns
  14 valid heights into NoData and adds none (audit `cutsinks_valid_heights_changed` / `_removed` / `_added`, with
  coordinates). There is no padding,
  extrapolation, smoothing, rotation or sink carving.
- **Shared rain mask (both models):**
  - the supplied 1 m rainmask has 506 rain-active interior cells;
  - exactly the two rain-active cells with no pavement value, north-first 1-based (31, 2) and (33, 4), are set to −9999;
  - this leaves **504 active / 24 inactive interior cells, 504 m²**;
  - the full field (630 m²) is not the computed area;
  - the two excluded cells keep valid DEM heights. As native `rmask < 0` cells they become export receivers in both
    models.
- **Pavement:** from the supplied 1 m map.
  - The NoData marker −999 becomes −9999, matching the DEM.
  - Active and ring values are unchanged.
  - Every inactive interior cell is −9999. In the supplied data those cells were already −999, so no valid value is
    removed; the exact changes are recorded.
  - Native v1.2.3 pavement rescaling of the grain fractions applies in both models.
- **Storm:** a declared rectangle of 97 mm/h over (0, 1200] s, then 0 to 3000 s. That is 32.33 mm of rain.
  - Source: the E2 mean intensity and duration reported by Scoging, Parsons & Abrahams (1992), in *Overland Flow*
    (`shrubland_forcing_evidence.json`).
  - The 3000 s window (1200 s rain plus 1800 s recession) is an explicit common benchmark duration, not a flow-complete
    claim.
  - dt is 1 s.
  - Root captures the native applied forcing and uses it for SYRUP.
- **Grains:** a uniform six-class composition from `grain_size data.xls`.
  - Each class fraction is the mean over the three samples of the incremental fractions of the cumulative-percentage
    rows: <0.0625, <0.25, <0.5, <2 and <12 mm, plus the final row at 100.
  - That gives [0.13666666666666666, 0.32333333333333336, 0.1733333333333333, 0.15333333333333335, 0.1733333333333333,
    0.04].
  - The recomputation must equal the sheet's own stored `ave` column within 1e‑15.
  - The transcription comes from Root's task-local pinned-xlrd extraction. The preparer itself has no spreadsheet parser.
  - The XLS SHA-256 is verified against the manifest.
  - Inactive interior cells are −9999 in every grain map.
- **Standardized maps and coefficients:**
  - vegetation is all 0 (replacing the supplied map, as for Wise);
  - surface type is all 1;
  - θsat is Plot1's uniform token, −9999 on inactive interior cells;
  - every coefficient is the Plot1 XML value, exactly as for REMO;
  - the raw ksat / ksat_cor maps (units uncertain) are not adopted;
  - the final-infiltration and initial-moisture XML references are emptied (both inactive);
  - fixed elevation and method‑5 routing, event runtype, no direct dry splash, wet detachment retained.

## Masked policy (existing, unchanged)

The recipe declares the existing Wise policy, `rainfall_scaling_nodata_inactive_missing_terrain`:

- nodata −9999;
- 504 active / 24 inactive cells;
- `first_active_cell_values_bed_only` / `minimum_active_elevation_bed_only` placeholders;
- routing `allow_masked_nodata`, `allow_pit_storage` and `allow_flat_storage` all true.

The raw DEM, with its NoData, remains the routing and source authority. Only the existing bed-only MAPLE placeholders are
used.

## Boundary semantics to note

The supplied rainmask is **1 on the north ring and on the east and west ring for rows 1–29**. Only rmask < 0 cells are
native export receivers: the southern taper ring and the inactive interior. Ring cells with rmask 1 are not receivers.

- **SYRUP:** `build_routing_graph` refuses any active cell whose D4 receiver is neither active nor export.
- **Native:** such water would be lost.

The actual importer, routing test and native-network audit accept 504 active cells, 16 outlets, zero pits and
zero flats, with no ring-receiver refusal. Active masks, aspects, outlets and slopes match the native capture
exactly. The refusal guard remains enabled.

## Interfaces

```
python benchmarks/additional_cases/prepare_shrubland.py --output <NEW dir> [--build ledger_local_rain|capture_local_rain]
python benchmarks/additional_cases/prepare_shrubland.py --audit-only
python benchmarks/additional_cases/prepare_shrubland.py --check <prepared dir>
python benchmarks/phase7/run_mahleran.py --prepared <dir> --build <corrected build dir> --output <NEW run dir>
```

The preparer follows the same contract as REMO:

- only the corrected builds are admitted, with the 95 copied sources hash-checked;
- the tree is staged, then renamed into a new directory; an existing output, or one that overlaps a protected tree, is
  refused;
- the manifest carries the runner fields, every input record and all assumptions;
- `--check` covers the whole `Input/` (which the runner's inventory ignores) and re-derives everything from the raw
  snapshot.

Focused tests: **17 passed**, in a combined run with the 41 REMO tests (**58 passed in 4.76 seconds**), using the
existing MAPLE `.venv` and the recorded immutable MAPLE39 runtime. The first run found two audit-only mistakes
(sink-cut changes and the XML edit count); Claude corrected them and Codex independently reran the checks.

## Executed comparison

The corrected ledger, repeat and capture executables produce identical bytes for all 14 selected stock numeric
outputs. Both reference and SYRUP use the same terrain, selected mask and effective property maps. The generated
rain file specifies 97 mm/h for 1200 s, nominally 32.333333 mm; the captured native applied depth is
32.360276743769646 mm. Both SYRUP backends use the captured native sequence
at every step, not the nominal interval integral.

The default legacy CPU/GPU pair passes the existing comparison bounds. Against Fortran, integrated water export
is 0.0217103% lower and total pickup differs by less than 0.000005%. At the native peak, 1201 s, maximum depth
difference is 4.1553e-9 m. Sediment export is **19.9042622 kg in SYRUP versus 18.8072094 kg in Fortran**, or
**5.83315% higher relative to Fortran**. The existing comparison's symmetric normalization reports 5.51165%
(`abs(S-F)/max(abs(S),abs(F))`); these are two normalizations of the same 1.09705 kg discrepancy.

The default CPU/GPU pair agrees within the backend bounds. The explicit CPU-only
post-infiltration/legacy-source-order/deposition-erasure run retains essentially the same sediment discrepancy,
so the gap is not a backend divergence and is not resolved by those ordering options.
Outside-active deposition, clipping-source and net-erosion-map flags also remain. No tolerances, transport laws,
default settings or valid elevations were changed to improve the comparison. Legacy replay has fixed composition,
unlimited supply and an artificial clipping source; it is not conservative actual-bed transport.

Raw runs and reports: `outputs/additional_mahleran_cases/new_20261106/Shrubland_Big_Plot/`, including
`comparison_default.json`, `comparison_variants.json`, `backend_default.json`, and `boundary_exports.png` / `.csv`.
Exact commands, source identities, independent spreadsheet/mask audits, test logs and Claude reports are under
`agent_handoffs/tasks/mahleran_new_cases_20261106/`. The CPU legacy archive schema lacks native output pins;
the read-only comparison records fresh hashes and reports that limitation rather than silently adding pins.

Follow-up: isolate the sediment-transport discrepancy on this unchanged matched surface before calling the case
qualified. Its approximate storm and borrowed Plot1 parameters also prevent a field-validation claim, regardless
of agreement between model implementations.

Claude's read-only investigation identified a deposition-walk difference. Codex independently checked the stored
native capture and the actual SYRUP network: active masks, active-cell aspects, outlets and slopes match exactly.
Seven inactive interior cells nevertheless retain nonzero native aspects; five of their native aspect chains lead
back to active cells. SYRUP's walk successor is `STOP_INACTIVE` for every one of those cells. For example, native
north-first cells (31,2) → (32,2) → (32,3) → active (32,4) form one such chain.

Native `flow_distrib.for:94` follows aspects without testing the rain mask; `topog_attrib.for:190` clears inactive
slopes but retains aspects. SYRUP `legacy_native.py:191` stops the deposition walk at inactive cells. This is a
confirmed difference in the legacy **deposition-allocation walk**, not evidence that water crosses those boundaries.
Its contribution to the 1.09705 kg export difference remains unquantified; a guarded diagnostic is needed before
attributing the full gap or adopting any compatibility change. Conservative finite-bed boundary physics is separate.

## Separate conservative finite-bed comparison

Both CPU/Numba and GPU completed the same 3000-second frozen-geometry window with the existing explicit 32-bin
characteristic transport and actual MAPLE inventory. Water and per-class sediment closure pass their native
bounds; CPU/GPU fields pass the existing comparison, with the derived bed-change diagnostic admitted under the
established MAPLE additive summation bound. Its raw strict comparison is retained, rather than rewritten.

Both export 43.5125688 kg and retain 39.0582800 kg of mobile sediment. Export is 131.361% higher than native
MAHLERAN's 18.8072094 kg; this finite-bed transport is therefore **not qualified as a native reproduction**.
Recorded availability shortfalls are approximately 16.736 kg in total; holdings shortfall is zero. The mass
accounting remains closed and no load is silently removed. These results do not accept the transport-distance
approximation, exact sediment timing, complete event drainage or wind handoff.

The finite event-loop timers, including first-step compilation, were 88.569 s CPU and 435.237 s GPU.
The full result and all comparison bounds are in `finite_backend_comparison.json` and each
`finite_*/frozen_bed_summary.json`; no performance scaling conclusion follows from this small domain.
