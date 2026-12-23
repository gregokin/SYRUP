# Conserving represented subnormal pond-sediment partitions

The numerical repair dated 2026-12-11 addresses independent FP64 products in the
multi-face pond transport operator. For example, splitting the smallest positive
FP64 mass in half with two independently rounded products produces two zeros;
splitting three such quanta can produce two two-quantum pieces. The original
relative conservation bound becomes represented zero at those scales, and the
operator correctly refuses the resulting nonzero imbalance.

The operator now closes a defective partition before consuming its parts. It
acts only when the packet is positive and subnormal and its initial owner-cell
`M + P` is below the smallest normal FP64 value, including either sign of zero.
Source decay, initial phase expansion and four-direction splitting use the source
owner; arrival decay uses the receiving owner's initial `M + P`, even when the
source owner is normal. Normal owners retain their original arithmetic because
the existing relative bound covers their tiny tail-product roundings. A split
that already conserves its represented mass is never rewritten.

A positive subnormal FP64 bit pattern is the exact integer count of minimum
positive FP64 quanta. Binary deposition/survival partitions retain the smaller
existing rounded part and assign its exact complement to the larger part;
equal rounded parts retain deposition. Explicit settling uses its existing
separate ledger. Invalid products are not repaired.

Phase bins and all four E/N/W/S directions form joint partitions. Cumulative
weights in their existing order are divided by their own final cumulative sum
first, then multiplied by the packet's exact integer count and rounded half-even.
Differences of adjacent rounded prefixes are the nonnegative parts. Equal prefixes
at zero weights remain equal, so closed faces and zero-weight phase bins receive
zero. The normalized endpoint is exactly one without assigning a remainder to an
arbitrary last bin or face. The rule is deterministic numerical rounding of the
existing fractions, with every represented quantum retained.

This changes no physical sediment law, water-volume weights, parameter,
availability, timestep, settling rule, conservation tolerance or downstream
composite balance. It uses no physical mass threshold, snap, clip or deletion.
The scope is the multi-face pond operator; the separate single-receiver operator
retains its historical arithmetic and source identity.

NumPy processes bounded tiles. CuPy uses three lazy, device-bound numerical
kernels on existing fresh output buffers, with explicit element strides and
`fmad=false`, precise division/sqrt and `ftz=false`. They allocate no additional
device array and require no device-to-host query of physical values. Kernel
source and options are part of the normal immutable native package manifest.
The additional kernels still require genuine device qualification and runtime
performance checks; CPU tests alone do not establish CUDA acceptance.

The focused tests include the historical failure at every repair point, joint
four-direction outlet/closed support, 33 quanta across 64 equal bins, signed zero,
invalid-input refusal, many-step pickup/settling and phase reentry, and a
byte-identical historical source oracle for ordinary and already-closed controls.
Actual native bed transactions test pickup, deposition/export, phase reconciliation
and the unchanged composite balance with synthetic subnormal mass. Selected
CUDA tests require a real device and refuse unavailable-backend skips. Root's
separate source-locked GPU, short-run, restart/migration and saved-failure replay
checks establish the scope of any coupled-run acceptance.

The new migration profile names `pond_transport_balance_20261211` explicitly and
allows exactly the original two tiny-soil numerical files plus the reviewed
pond-transport file, while retaining the original authenticated old-source
prefix, old profile, 49-array payload proof and kernel-leaf binding checks.
Ordinary checkpoint readers and all historical locked packages remain unchanged.
