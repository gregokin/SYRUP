# Footprint export faces (opt-in `exterior_face_elevation_m`)

Status: authored source-only on the isolated SYRUP baseline `3215539d` (main `96df0cf` + MASY terrain integration
`241c14f`). **Nothing here was executed by its author** (no shell); CPU and CUDA runs, and qualification of the full
95319-cell footprint, belong to the root. Tests: `tests/test_footprint_outlets.py`.

## What it is

An explicit opt-in that lets water and sediment leave an **irregular** footprint through D4 faces from an ACTIVE donor
cell to outside the footprint: the bbox exterior **or** an inactive (excluded) neighbouring cell. Each such face carries
one fixed exterior elevation supplied by the caller. Without the opt-in every array, digest, refusal and code path is the
historical one (rectangular ring outlets only; an outlet into the interior is refused).

No hydraulic, detachment, transport or deposition law is added or changed:

| quantity | law used |
| --- | --- |
| water outflow | the existing type-2 normal-flow face, `q = k_b h_donor^(3/2)`, `k_b = sqrt(8 g S_b / f)` |
| bed drop | `S_b = (z_donor - z_exterior) / dx`, with `z_exterior` the explicit face value |
| sediment export | the existing pond transport split and export request at the donor; native MAPLE deposit/export |
| bed | the actual MAPLE bed; no elevation (physical, ring or excluded) is modified, no cell is activated |

Units: elevations m, `dx` m, drop m/m, unit discharge m2/s, volumes m3, mass kg. Row 0 = south; x faces `(ny, nx+1)`
positive east, y faces `(ny+1, nx)` positive north.

## Representation

`PondTopology.exterior_face_elevation_m` (new field, LAST, default `None`): a tuple of finite floats aligned to the
sorted `PondTopology.outlets`. `build_pond_topology(..., exterior_face_elevation_m=...)` accepts a mapping
`{(row, col, d_row, d_col) | OutletFace: elevation_m}` covering exactly the outlets, or a tuple/list aligned to the
sorted outlets. Under the opt-in **every** outlet has an explicit value (bbox-exterior faces too); the ring or excluded
cell behind a face is never read, so its stored value may be nodata.

- Refused: an active-to-active face, a non-positive or non-finite drop, a non-finite / bool / non-numeric value, the
  nodata value, a missing or undeclared face, a misaligned sequence. No minimum slope is invented.
- Distinct faces bordering the same excluded cell may hold different values; nothing is written into `source_z_full`.
- Bound into `identity_sha256` (exact hex values), the geometry digest (`LocalInertialGeometry.input_sha256`, new LAST
  field `open_face_exterior_elevation_m`) and therefore `topology_sha256`. `dataclasses.replace` with a misaligned
  outlet/value pair raises.
- Retained unchanged by `update_pond_topology`, the event's refresh rebuild, the boundary closure and the checkpoint
  rebuilds. A refresh that would make a face uphill is still refused (no reversal, no reopening).

## Where it acts

- `experimental_hydrology.build_local_inertial_geometry(..., open_face_exterior_elevation_m=...)`: type-2 face, outward
  sign from the donor, `k_b` from the explicit drop.
- Lateral continuity (`local_inertial_surface_core`, Numba `local_kernel`, CUDA `maple_syrup_li_cell`): an excluded cell
  exchanges no water, so the volume through an export face is the step's export and the excluded cell stays at its
  depth. The NumPy reference takes this branch only under the opt-in. The two compiled kernels apply the active-only
  selection unconditionally; in the historical case every face of an inactive cell is closed with flux exactly 0, so
  their results are unchanged, but their **source text changed** (the reported `experimental_source_sha256` /
  Numba `module_sha256` provenance values differ from the baseline).
- `pond_bed.steepest_d4_descent(..., exterior_face_elevation_m=...)`: the topographic drop across an export face uses
  the face value.
- `pond_transport`: `face_network_from_pond_topology` enables the footprint rules when the topology carries the field
  (`face_network_from_geometry(..., footprint_outlets=True)` otherwise). Only the active donor owns the face
  (`open_dir`, `outlet_dir`, `outlet_cell_flat`); the excluded cell owns nothing and receives nothing.
- Audits, opt-in only, no tolerance changed: `PondLedger.closure` and `pond_event.composite_mobile_balance(active=...)`
  evaluate the face divergence on active cells. An excluded cell is still required to be unchanged (water) and to
  satisfy `dM = P - Dep` with all terms zero (sediment).
- `PondEvent`: direct dry splash (`splash=`) is **refused** at construction with footprint faces; wet rain-assisted
  detachment is unaffected.
- `floating_boundary_outlets.close_uphill_boundary_outlets`: each face is compared with its own fixed value; survivors
  keep exactly their values; nothing reopens. New `max_cells=` (default `None` = 16384 unchanged; plain int up to
  `MAX_CELLS_CEILING = 131072`) only raises the admitted bbox cell count; the byte preflights are unchanged.
- Checkpoints (`pond_checkpoint._rebuild_topology`, `floating_continued_checkpoint.origin_topology`,
  `layered_checkpoint._check_topology`): the rebuild takes the values from the caller's reference topology and the saved
  identity / topology digests are compared, so a file cannot be rebound to other values; a mismatch is a refusal.

## Scientific assumption (supplied by the caller)

The exterior elevations represent a local downhill continuation of the terrain at the footprint edge. They are fixed,
must be identical for both experiments of a pair, and are the caller's responsibility; this code only validates
positivity/finiteness. The boundary is free normal outflow: no backwater, no stage control, no inflow. A declared face
that becomes uphill is closed at a water-event boundary and never reopens automatically.

## Remaining limitations

1. Not executed, not qualified: CPU, Numba and CUDA runs, and the 95319-cell / 65982-active footprint, are open.
2. Whether native MAPLE accepts an export request at a donor cell that is not on the bbox edge was not inspected (MAPLE
   source is outside this task); the first coupled run will show it.
3. Checkpoint files do not store the exterior values as an array; they are bound by digest and must be supplied again by
   the same reference topology. A restart after an outlet closure remains unqualified, as before.
4. The closure receipt keeps its 64 KiB cap, which admits on the order of a few thousand closed faces per boundary; a
   larger simultaneous closure is refused rather than truncated.
5. `layered_case` / forcing / config construction do not yet produce the opt-in (root's task).
6. Direct dry splash is unsupported with footprint faces. The donor limiter remains outside the pond scope.
7. The explicit kinematic-wave method and the legacy `RoutingGraph` routes are untouched and do not know this opt-in.

## Root verification, 2026-11-30

The implementation author used source-only tools. Codex then independently inspected the owning APIs and ran actual checks. CPU regression and new outlet checks: 66 passed, six device-only skips before the additional native-event test. A further native MAPLE/SYRUP PondEvent test ran five seconds of synthetic rainfall and exported both water and sediment through a face bordering an inactive interior cell; both native budgets closed and excluded bed/water inventories stayed zero.

Actual NumPy/Numba/CUDA correspondence and the same complete native CUDA event: four tests passed, no skips, on one GTX1080Ti (GPU0), CuPy14.2.0, CUDA runtime12090/driver13000. The immutable runtime package digest was c9b234b776d6a25749d054fdab9bdbd1b1b3aafaae2f5c0ec0672998f04f34e4. The worker exited0 and was reaped. MASY keeps exact commands, source hashes and raw local evidence under agent_handoffs/tasks/paired_wind_water_runs_20261130.

A separate cold full-case admission verified 95319 bounding cells,65982 active cells,106 voxel levels and one class; all30 regional-plane fields were bitwise identical to the original frozen plane. This establishes interface checks and case compatibility. The full paired scenarios and combined persisted restart remain separate qualification scopes. No scientific validation is claimed.
