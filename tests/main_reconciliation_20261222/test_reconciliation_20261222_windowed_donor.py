"""Correction of the confirmed Windowed/donor reconciliation regression (Root P1, 2026-12-23).

Accepted main d12ee63 admits the local-inertial donor DEFAULT on native Windowed bucket-column pond events; the only
unqualified combination is native Windowed + floating vertical + donor, refused in `PondEvent.__init__` before
`bind_shape`. These tests use the established genuine fixtures: `tests/pond_windowed/windowed_helpers.pair` (actual
MAPLE Dense deep bed and its native resident-window counterpart over the same terrain/forcing) and
`tests/phase2_floating_pond_schemes/sbuild.make` (genuine floating vertical). CPU only.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from maple_syrup import floating_pond as fp
from maple_syrup.pond_event import PondEvent, PondEventError


def test_windowed_bucket_event_with_the_donor_default_constructs_advances_and_closes(tmp_path):
    from pond_helpers import backend_namespace, host
    from windowed_helpers import assert_physical_match, heavy_mobile, pair

    cpu = backend_namespace("numpy")
    d_ev, d0, w_ev, w0 = pair(cpu, tmp_path, mobile=heavy_mobile())
    # the fixtures pass NO hydraulic control: both events carry main's user-selected donor default
    assert w_ev.control.bed_storage == "windowed" and w_ev.control.hydraulic.limiter == "donor"
    assert d_ev.control.bed_storage == "dense" and d_ev.control.hydraulic.limiter == "donor"
    w_bed0 = [np.array(host(a), copy=True) for a in (w0.bed.voxel_column.window_kg, w0.bed.active_layer.mass_kg)]
    d = d_ev.evolve(d0, 2.0).state
    w = w_ev.evolve(w0, 2.0).state
    assert w.t_s == d.t_s == 2.0
    assert_physical_match(d, w)  # Windowed donor reproduces the Dense donor physics through deep columns
    audit = w_ev.audit(w)
    assert audit["water"]["closes"] and audit["sediment"]["closes"], audit
    assert d_ev.audit(d)["water"]["closes"] and d_ev.audit(d)["sediment"]["closes"]
    assert host(w.sediment.wet_actual).sum() > 0.0  # real wet exchange happened
    for before, after in zip(w_bed0, (w0.bed.voxel_column.window_kg, w0.bed.active_layer.mass_kg)):
        np.testing.assert_array_equal(before, host(after))  # the input state is never mutated


def test_windowed_floating_donor_is_still_refused_before_bind_shape():
    from sbuild import CONTROLS, make

    ev, _st, _bed, ctx, _vert, owner = make("local_inertial")
    v2 = fp.FloatingPondVertical(owner, available_bytes_fn=lambda: 1 << 40)
    ctl = replace(ev.control, hydraulic=CONTROLS["donor"](), bed_storage="windowed")
    assert ctl.validated().bed_storage == "windowed"  # the control alone is admitted (no floating context)
    with pytest.raises(PondEventError, match="native Windowed storage \\+ floating vertical \\+ donor limiter is refused"):
        PondEvent(ctx, None, ev.sediment, ev.schedule, ev._initial_topology, control=ctl, floating_vertical=v2)
    assert v2.shape is None and not v2.__dict__.get("_bound_kinds") and v2.surface_kind is None  # nothing bound/published
