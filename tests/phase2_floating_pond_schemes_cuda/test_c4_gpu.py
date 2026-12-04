"""Correction 4 own-bed canonical-depth control on the REAL device (both typed schemes): after actual exchange and the actual default 0.00075 m reroute the payload depth is BITWISE the canonical depth read by
`floating_pond_cuda.dense_canonical_depth` from the device state's own native bed (all cells). Cross-backend D bytes are NOT compared here (the evolving beds legitimately differ within the existing numerical
contract; the observed CPU/GPU D difference is recorded by test_c2_gpu.py). SYRUP_RELEASE_GPU=1 on a free GPU0 only."""
from __future__ import annotations

import pytest
from fpond_builders import ph
from gbuild import assert_payload_depth_is_the_own_bed_canonical_depth, layered, needs_gpu

pytestmark = needs_gpu


@pytest.mark.parametrize("scheme", ["implicit", "method5"])
def test_gpu_payload_depth_is_the_own_native_bed_canonical_depth_after_exchange_and_default_reroute(scheme):
    z = ph.plane(ny=3, nx=4, drop=0.02, base=0.20)
    ev, st, bed, ctx, vert, _o = layered(scheme, backend="cuda", surface=z, depth=0.004, rain_mm_h=600.0, end_s=400.0, max_dt_s=0.2, splash=True, saturation=0.5)
    assert float(ctx.topographic_commit_spec.pending_elevation_trigger_m) == 0.00075
    assert assert_payload_depth_is_the_own_bed_canonical_depth(ev, st, vert, "cuda") == 0.0
    st = ev.evolve(st, 30.0).state
    assert vert.stats.touched_columns > 0 and st.topology.generation == 0
    assert assert_payload_depth_is_the_own_bed_canonical_depth(ev, st, vert, "cuda") == 0.0
    st = ev.evolve(st, 120.0).state
    assert st.counters.n_refreshes >= 1 and st.topology.generation >= 1
    assert assert_payload_depth_is_the_own_bed_canonical_depth(ev, st, vert, "cuda") == 0.0
    a = ev.audit(st)
    assert a["water"]["closes"] and a["sediment"]["closes"]
