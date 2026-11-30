# Portable fixtures for the additional-case tests

## Code root vs data root
- **CODE_ROOT**: the checkout containing the running script (derived from its own path). Code, the tracked
  `benchmarks/additional_cases/patches/mahleran_local_rain_index.patch`, and the case recipes always come from here.
  SYRUP and benchmark implementation modules are never imported from the fixture root. The historical replay suite explicitly loads its genuine, pinned MAPLE dependency from the declared cache below.
- **FIXTURE_ROOT**: external, read-only data/artifact tree, env `SYRUP_FIXTURE_ROOT` (default: CODE_ROOT).
  `prepare_p1.SYRUP_ROOT` is a historical alias of it. It supplies upstream MAHLERAN inputs, pinned Fortran builds,
  captures and the relative input pins of historical receipts. The preparation scripts refuse outputs overlapping
  the reference, upstream, build, source tree, or EITHER `CODE_ROOT/cases` or `FIXTURE_ROOT/cases`.
- `SYRUP_MAHLERAN_REFERENCE` (default `/home/okin/MAHLERAN`) sets the default external MAHLERAN reference tree.
  Valid CLI flags: `prepare_p1.py --reference`, `--upstream-root`, `--manifest`, `--output`, `--build`; the other
  prepare scripts have the same options (`prepare_remo/shrubland` use `--snapshot-manifest`);
  `extract_native_forcing.py --root`. `--mahleran-root` belongs only to `python -m maple_syrup.case_import`/`run_frozen_bed.py`.
- `recipe.yaml` `root:` values and absolute paths in historical receipts are immutable historical records.

## Which tests need data
Pure controls run with no data and do not skip (except optional Numba/CuPy, skipped with an explicit reason):
`tests/additional_cases/test_current_routing.py` (strict refusal, native zero-outlet, 30-step NumPy/Numba/CUDA
equivalence; needs no MAPLE39 cache), the source/policy/refusal controls of `test_current_build_policy.py`
(defaults, build-name partition, unknown/historical-build refusal before any output, code-root/data-root separation),
and the unit/refusal controls in `tests/collection_compat`. Three additional collection-harness checks require explicitly selected genuine MAPLE/MASY helper trees; they skip when those opt-ins are absent.

Deliberately archival (conditional, explicit missing-data reason, never faked): the corrected-build 95-source
verification, `test_prepare_*` replays of P1–P4/REMO/shrubland/Abbott/Wise/RFID preparation, and everything in
`tests/additional_cases_frozen` (which also forces the historical MAPLE39/351 content cache and skips when a
different `maple` is already imported — run it in its own pytest process).

    SYRUP_FIXTURE_ROOT=/path/to/tree pytest tests/additional_cases
    SYRUP_FIXTURE_ROOT=/path/to/tree pytest tests/additional_cases_frozen

Tree layout needed: `cases/mahleran_inputs/source{,_manifest.json}`, `outputs/additional_mahleran_cases/`,
`outputs/phase7*/` builds, `outputs/dependencies/content_cache/37a1bc69…/`. Raw inputs (~392 MB), binaries and
historical source snapshots are not in Git; the pinned primary input manifest is committed at `cases/mahleran_inputs/source_manifest.json`. Retrieve its exact input revision from [MAHLERAN_inputs](https://github.com/john-wainwright/MAHLERAN_inputs), verify the manifest, and consult the case-specific receipts for supplements from [MAHLERAN v1.2.3](https://github.com/john-wainwright/Mahleran_v1.2.3). Instrumented builds, other source images and completed captures remain explicitly external requirements; this is not a one-command recreation of those historical campaigns.
