# REMO standardized matched companion

Status 2026-11-06: 41 focused tests passed. Corrected Fortran ledger, repeat and capture runs and matching
SYRUP CPU/Numba and GPU legacy runs completed for all 3000 seconds. Both supported CPU/GPU configuration pairs
pass the existing backend bounds. The finite-bed qualification is tracked separately in the task evidence;
legacy agreement does not qualify conservative transport. No commit or push.

## Scope

A **standardized matched Fortran/SYRUP scenario** of the supplied REMO terrain, rainfall, rainfall mask, pavement and
zero vegetation, using the already audited Plot1 (Laurap1, v1.2.3) modern-XML hydrology / friction / sediment
coefficients — the routine companion pattern (`prepare_companion.py`, `prepare_abbott.py`, `prepare_wise.py`).

It is **not** a reproduction of the original REMO `ncf_input.dat` calibration (a pre-1.01.4 format with no reader;
its numeric rows are inventoried, never migrated), and **not** a field validation. Fixed elevation and routing
(`update_topography n`, method 5), dt 1 s, event runtype (no ET / interstorm / vegetation dynamics), no direct dry
splash (inherited corrected build), rain-assisted wet detachment retained. The window is 3000 s, which is the rain
record span and DAT row 24. The run ends when the rain record ends, so it makes **no flow-complete claim**.

## Sources

* Raw snapshot `cases/mahleran_inputs/snapshots/ddb77c229453/source/REMO` (upstream commit
  `ddb77c22945357c7978b6d9710c1676cbd2159bc`, tree `e8f2d48c…`, 1728 files / 205529849 bytes; archive sha256
  `956e833b…`). The preparer checks the manifest's identity fields and **every one of the 360 REMO files**:
  membership, size, SHA-256 and git blob SHA-1, with no extra, missing or symlinked entry allowed. The 12 originals it
  uses are pinned separately in `RAW_INPUTS`.
* Manifest SHA256: `267ea48c4512b9b6e3bc568a5c605a057f83167cced3c08924ebcfc1645cb720`, independently verified
  along with every archived file and the compressed archive. The preparer requires this exact pin.
* Previously pinned archive (`cases/mahleran_inputs/source`, commit `e280cbd`): only Plot1 `thetasat39.asc` (the
  standardized theta_sat) and Abbott's `ncf_input V1_01` and commented `mahleran_input.dat` (audit evidence only).
* Pinned Plot1 root `mahleran_input.xml` in the MAHLERAN reference (`P1.ROOT_XML_SHA256`).

## Conversion (both models read the same files)

The IDRISI pairs `topo`, `arm`, `pave`, `veget` and `infil` (`.doc` ASCII metadata plus `.img` ASCII, one value per
record) are all checked **before anything is written**:

* data type real, file type ascii, plane / m, unit dist. 1;
* 22 rows × 11 columns at 0.5 m;
* exactly 242 plain numeric tokens, one per record;
* the DOC min/max agrees with the data to half a unit of the printed last decimal;
* all five DOCs give identical geometry.

They are then written as ESRI ASCII: six header records, then 22 records of 11 tokens. The `.img` tokens are kept
**verbatim** in their north-first row-major order: no smoothing, rotation, filling, resampling or reprinting. A
round-trip check proves the token identity.

**Frame interpretation (explicit).** The DOC extents (X −0.5…4.5, Y −0.5…10.0) span (n−1)×0.5 m rather than n×0.5 m
(5.5 × 11.0 m), so they are cell-centre extents. That puts the source lower-left corner at (−0.75, −0.75) m. The
written header uses a translated local frame with its lower-left corner at (0, 0), a pure +0.75 m translation that is
recorded in the manifest `grid`. Neither model uses absolute coordinates. The declared 0.5 m cells are kept. A DOC
whose span does not fit this pattern is refused.

The value checks match the audited facts:

* the DEM is valid on all 242 cells;
* `arm` is exactly 1 on all 180 interior cells and −9999 on the 62 ring cells. These are the native `rmask < 0`
  export receivers, and the header nodata is −9999;
* `pave` and `veget` are 0 everywhere;
* `infil` is positive. It is referenced only and inactive.

Rainfall `pluieap16h13.dat` gets CRLF→LF, has the trailing blank removed from its start record and gains a final
newline (`PC.normalize_rain`). Every token is otherwise unchanged. The event starts at 16:13:43.00 and has thirty 60 s
interval-ending positive intensities, then one 1200 s zero recession ending at 17:03:43.00: 3000 s in total and
9.4922 mm of depth.

## Grain composition: an explicit assumption

REMO supplies no grain maps. `ncf_input.dat` row 32 is `0.05 0.75 0.20 0. 0. 0.` (sum 1).

* **Supporting evidence:** REMO rows 1–31 line up row for row with Abbott's `ncf_input V1_01`, whose commented v1.01.4
  DAT gives those rows their meanings (Abbott DAT line = ncf row + 3). REMO row 32 sits where Abbott holds the six phi
  map names. REMO rows 33–39 then match Abbott's `ps_init_sd` (6 values), Cs (3), alpha (3) and spa/spb/spc/hs (6 each)
  by token count, and row 33 is all zeros.
* **Why this is not proof:** REMO rows 17/18 are numeric where Abbott names moisture maps, so the two formats differ,
  and no reader exists for this format.

So `--grain-fractions` takes **six required values**: each in [0, 1], summing to 1 within 1e‑12, with zeros allowed and
nothing renormalized. Both models get them as six uniform maps. The manifest records the values as a **benchmark
assumption**, together with whether they equal the row‑32 candidate. No other missing material property is chosen.

## Standardized assumptions (openly borrowed)

* **Coefficients:** every coefficient comes from the Plot1 root XML: infiltration model/type, deterministic final
  infiltration, suction, drainage, θ0, soil thickness, constant friction type 1, raindrop a/b/c/d/max, density, active
  layer sensitivity, KE model, D4, routing/sediment methods, dt, event runtype and `update_topography n`.
* **θsat:** Plot1 `thetasat39.asc`'s single token `0.389999985694885` on every cell (derived map).
* **Surface type:** one type, a derived all‑1 map.
* **Initial‑moisture map:** none. The XML reference is emptied, and the map is inactive in the Plot1 configuration.
* **Bed:** the Plot1 recipe's MAPLE bed assumptions.

The REMO DAT values are **not represented**. These include inf_type 4 with the `infil` map, ksave 0.0022867…, the
θ rows 17/18, soil thickness 0.5, friction ffave 4 and the raindrop rows. They are all listed in `dat_audit`.

## Effective XML edits (anything else refused)

The Plot1 root XML gets these edits:

* POSIX folders (`./Input/REMO/`, `./Output/`);
* deterministic final‑infiltration distribution;
* `dem`, `rainfall_data`, `rainfall-scaling_map`, `pavement_map`, `vegetation-cover_map` and `final_infiltration_map`
  point to the converted files;
* `initial_soil-moisture_map` becomes `""`;
* `saturated_soil-moisture_map` and `surface-type_map` point to the derived maps;
* `phi_1..6` point to the uniform maps;
* `stormlength` changes from 5400.0 to 3000.0.

That is 19 edits, each checked element by element.

## Interfaces

```
python benchmarks/additional_cases/prepare_remo.py --grain-fractions 0.05 0.75 0.20 0 0 0 \
    --output <NEW dir> [--build ledger_local_rain|capture_local_rain]
python benchmarks/additional_cases/prepare_remo.py --grain-fractions ... --audit-only
python benchmarks/additional_cases/prepare_remo.py --check <prepared dir>
python benchmarks/phase7/run_mahleran.py --prepared <dir> --build <corrected build dir> --output <NEW run dir>
python -m maple_syrup.case_import --recipe cases/remo_companion/recipe.yaml --mahleran-root <dir> --output-dir <NEW>
```

**Builds.** Only the corrected `ledger_local_rain` / `capture_local_rain` builds are admitted (`P1.verify_current_build`).
A historical build is refused before any output exists. The tree copies that build's 95 sources unchanged and
hash‑checks them.

**Output.** The preparer stages the tree, then renames it into a new directory and refuses an existing one. The
manifest binds:

* the runner fields (`reference_root`, `original_sha256`, `prepared_sha256`);
* every staged input;
* the effective XML and its edits;
* the raw origins and transformations;
* the grid interpretation and the composition;
* all assumptions and the build record;
* the preparer hashes.

**Check mode.** `--check` re-verifies all of that, including the corrected build and the whole `Input/` file set,
which the runner copies wholesale. It also **re-derives every staged byte and input record** from the pinned raw
snapshot using the recorded parameters.

## Testing

`/home/okin/MAPLE/.venv/bin/python -m pytest tests/additional_cases/test_prepare_remo.py -q -p no:cacheprovider`:
**41 passed in 4.68 seconds**, using the recorded immutable MAPLE39 runtime environment.

## Executed comparison and limits

The ledger/repeat/capture builds produce identical bytes for all 14 selected stock numeric outputs.
The exact native applied rainfall is captured, not inferred from switching conventions: 9.50012062001042 mm.
SYRUP uses that captured per-step forcing. The rain-file interval integral reported above is a separate quantity;
it is not substituted for the native applied sequence.
The strict existing routing accepts all 180 interior cells, with no pit/flat policy required. The actual MAPLE
import accepts the three zero-fraction classes; their native and SYRUP sediment ledger entries remain exactly zero.

Against Fortran, default SYRUP total pickup differs by 0.0000180%, sediment export by 0.0000212%, and integrated
water export by 0.09399%. The native peak is at 1257 s; the additional CPU/GPU post-infiltration runs include this
snapshot, with maximum depth difference 1.081e-10 m. The selected native-order CPU diagnostic gives essentially
the same sediment totals here; CUDA explicitly refuses legacy source order and deposition erasure, so no such
GPU run is claimed. Defaults are unchanged.

Final depth/discharge/velocity maps retain their observational flags. Their L1 differences are approximately
0.284%, 0.501% and 0.183%; the flags are triggered by zero-versus-positive cells. Six final native depths are at
most 3.726e-12 m where SYRUP is zero. Across all cells, maximum depth difference is 3.604e-6 m. These results do
not establish exact recession identity or complete drainage, and no model arithmetic or tolerances were changed.

Fortran ledger process time was 1.269 s, including native I/O. Default SYRUP CPU loop time was 1.177 s and GPU
3.820 s; their in-process total timers were 8.846 s and 6.637 s respectively, including their different setup and
compilation costs. These are single-run observations on a tiny domain, not a scaling benchmark. They must not
be presented as equivalent timer scopes.

Raw results: `outputs/additional_mahleran_cases/new_20261106/REMO/`, including `comparison_variants.json`,
both `backend_*.json` reports, and `boundary_exports.png` / `.csv`. Commands, source identities, raw logs,
independent audits and Claude review are in `agent_handoffs/tasks/mahleran_new_cases_20261106/`.
CPU legacy archives lack native output pins; the comparison reports that limitation honestly and records fresh
hashes. It does not retrofit pins into historical receipt schemas or claim field/coupled-model acceptance.

The legacy calculation includes an artificial clipping source of 0.000569756 kg, versus 0.000117608 kg exported.
Its agreement with native MAHLERAN therefore does not demonstrate physical sediment conservation.

## Separate conservative finite-bed check

The existing frozen-geometry finite-bed runner also completed 3000 s on CPU/Numba and GPU, with the explicit
32-bin characteristic scheme. Actual MAPLE pickup, deposition, availability and retained mobile storage evolve;
hydraulic elevation and routing remain fixed. Water and per-class sediment closure pass their native bounds.
Every non-derived CPU/GPU field passes the existing comparison tolerances; the derived bed-change field passes
MAPLE's additive summation bound, while its raw strict comparison remains recorded as a failure. This is tolerance
agreement, not bitwise equality or a rounding-only proof for the entire evolved state.

A separate read-only audit reproduces the 14 initial column-total differences (maximum 1.421e-14 kg) by summing
the actual bound input arrays with NumPy and CuPy. The primitive voxel and active-layer arrays survive the device
transfer bitwise unchanged, and each backend's reduction exactly matches its recorded initial column totals.

This conservative transport does **not** reproduce the legacy mobile-sediment evolution: export is
0.000108388 kg, 7.840% below Fortran; final mobile sediment is 0.272541 kg versus native 0.000626820 kg.
No availability shortfall occurs. These differences are retained as a transport-method follow-up, not calibrated
away or accepted as native reproduction. The window ends with water and mobile sediment still present.
Finite event-loop timers, including first-step compilation, were 36.394 s on CPU and approximately 420 s on GPU;
see the exact performance records rather than comparing these directly with warmed legacy-loop times.
