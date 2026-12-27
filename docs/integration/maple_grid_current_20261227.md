# MAPLE reduced-grid current source contract — 2026-12-27

This additive contract consumes committed MAPLE
`47c1c5029baf4cf991388edc1e770a6e9d7dfbfb`, package
`a2ff9e0fa4a9ed417b36c0ccaa41af8f067e6898ed79ab3f89cb20e536ef95cf`
(472 source files). The genuine exported/materialized bundle and metadata are
recorded in `native_maple_terrain_20261227`. No environment is installed or
modified. Distribution metadata is reused only after an identical pyproject
and genuine prior materialization check.

Select `native_case_profile.GRID_TERRAIN_PROFILE_NAME` explicitly, verify its
bundle, then use the existing native case admission and Dense CPU preparation
APIs. Historical names, defaults and source pins retain their original meaning.
No unknown source digest is accepted. The new CUDA source name only verifies
source identity; Dense CUDA preparation still refuses it. GPU/windowed execution
and existing checkpoint migration require separate qualification.

MAPLE's upstream update integrates the cell-average packet current for reduced
rectangular grids and proven filled rectangular footprints, including offset
embeddings. It corrects grid dependence of face-flux accounting. Pickup,
deposition, export and conservation laws are unchanged; irregular footprints
retain native traversal accounting. No wrapper grid factor, new parameter,
threshold policy or coefficient refit is introduced. See MAPLE's
`docs/development/reduced-grid-default-20261227.md` for its owning qualification
and limitations; equilibrium capacity does not establish evolving-terrain or
heterogeneity resolution independence.

The existing file-case loader still requires explicitly imported elevation and
bare initialization, and refuses the periodic-ramp aerodynamic-detrending route
for hydrology. Native MAPLE wind previews may succeed for cases that this loader
cannot admit. No generated terrain is silently rasterized, plant removed or
boundary changed. Latitude remains bound to the authored MAPLE case.

The new genuine-bundle CPU tests cover cold verification/recheck, historical
source refusal, native resolve/compile/load, exact fields, fixed-base refusal,
conservative native bed exchange, source-raster tamper detection, layered setup
and CUDA-preparation refusal. This is bounded source/CPU interface qualification,
not production, full scheduler, growing-plant or GPU acceptance.
