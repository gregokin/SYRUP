# External MAHLERAN inputs for companion validation

Only the original pinned primary input manifest is stored here; raw inputs, source images, instrumented binaries and generated results remain external.

The manifest describes https://github.com/john-wainwright/MAHLERAN_inputs at commit `e280cbd05ba37e4830e38bfea32d17b20b3e377c`, with SHA-256 `80f84d97078cba4cb0b6ca146e398555d497b5ff7d3f3ae52d8ded83d94a908e`. Preserve that exact file for historical preparation. Later input revisions require separate manifests and qualification; this file is not a catalogue of every subsequent download.

See [portable fixture setup](../../docs/additional_mahleran_cases/portable_fixtures.md) for paths, retrieval references, source checks and archival prerequisites. `SYRUP_FIXTURE_ROOT` selects the external artifact tree without importing SYRUP code from it. Downloaded input files and generated artifacts in this directory are ignored by Git. The native reference code must carry the author-confirmed `r2(i,j)` correction for every new Fortran run.
