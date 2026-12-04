"""Correction 4 own-bed canonical-depth control, CPU (NumPy and Numba owners): both typed schemes, actual native exchange and the actual default 0.00075 m reroute; the payload depth must be bitwise the canonical depth
read by `native_floating_soil.read_canonical_depth` from THAT state's own native bed (all cells, untouched included). Not a payload-vs-payload comparison."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from fpond_builders import ph

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2_floating_pond_schemes_cuda"))
from gbuild import assert_payload_depth_is_the_own_bed_canonical_depth, layered, own_bed_canonical_depth  # noqa: E402


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("scheme", ["implicit", "method5"])
def test_payload_depth_is_the_own_native_bed_canonical_depth_after_exchange_and_default_reroute(scheme, backend):
    if backend == "numba":
        pytest.importorskip("numba")
    z = ph.plane(ny=3, nx=4, drop=0.02, base=0.20)  # well separated: no near-tie cell
    ev, st, bed, ctx, vert, _o = layered(scheme, backend=backend, surface=z, depth=0.004, rain_mm_h=600.0, end_s=400.0, max_dt_s=0.2, splash=True, saturation=0.5)
    assert float(ctx.topographic_commit_spec.pending_elevation_trigger_m) == 0.00075  # MAPLE's default trigger, no override
    d0 = assert_payload_depth_is_the_own_bed_canonical_depth(ev, st, vert, backend)  # the initial state (reader vs the owner's cold depth)
    st = ev.evolve(st, 30.0).state
    assert vert.stats.touched_columns > 0 and st.topology.generation == 0
    assert_payload_depth_is_the_own_bed_canonical_depth(ev, st, vert, backend)  # after actual pickup/deposition, before any reroute
    st = ev.evolve(st, 120.0).state
    assert st.counters.n_refreshes >= 1 and st.topology.generation >= 1  # a REAL net reroute at the default trigger
    diff = assert_payload_depth_is_the_own_bed_canonical_depth(ev, st, vert, backend)
    a = ev.audit(st)
    assert a["water"]["closes"] and a["sediment"]["closes"]
    assert d0 == 0.0 and diff == 0.0
    # the independent reader sees a bed that really changed (the check is not vacuous)
    assert float(np.abs(own_bed_canonical_depth(ev, st, vert, backend)).sum()) > 0.0 and float(np.asarray(st.sediment.pickup_cell).sum()) > 0.0
