# Independent verification evidence

`../verification.json` and `../production_source_manifest.json` are authoritative for this reconciled release. Recorded baseline failures are explicit historical source-pin refusals, not new accepted behavior.

Stdout/stderr captures are lossless gzip archives; `log_archive_manifest.json` records both original uncompressed SHA-256 and archive SHA-256. Decompress with any gzip reader. This preserves original whitespace exactly while reducing Git storage. Source-before/after records accompany each run.

The initial author report is deliberately omitted here because it described an earlier path-resolution state and a superseded aggregate hash. Its original is retained unchanged in the local task archive. The correction report records the final author changes; Codex's independent test records and exact package digest determine acceptance. The final Claude review reads only Root's documentation/metadata and does not replace Root's independent implementation review.

No archived test replay is acceptance of a new storm, complete coupled simulation or immutable MASY runtime profile. Missing source snapshots and genuine helper-tree opt-ins remain explicit limitations.
