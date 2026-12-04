"""Correction 1 / item 2: ATOMIC shape + hydraulic-kind memory binding of the floating vertical."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from sbuild import CONTROLS, make

from maple_syrup import floating_pond as fp
from maple_syrup import native_floating_soil as nfs
from maple_syrup.pond_event import PondEvent

SHAPE = (3, 4)


def need_for(vert, kind_bytes):
    return vert.retained_bytes + 3 * vert.payload_bytes + vert.stage_step_bytes + kind_bytes + vert.reserve_bytes


def published(vert):
    return (vert.shape, vert.surface_kind, vert.surface_step_bytes, vert.step_bytes, dict(vert.__dict__.get("_bound_kinds", {})))


def event_with(ev, vert, scheme):
    ctl = replace(ev.control, hydraulic=CONTROLS[scheme]())
    return PondEvent(ev.context, None, ev.sediment, ev.schedule, ev._initial_topology, control=ctl, policy=ev.policy, splash=ev.splash, floating_vertical=vert)


def test_same_kind_repeat_is_a_noop_and_does_not_read():
    ev, st, *_r, vert, _o = make("implicit")
    reads = []
    real = vert.available_bytes_fn
    vert.available_bytes_fn = lambda: reads.append(1) or real()
    before = published(vert)
    vert.bind_shape(SHAPE, CONTROLS["implicit"]())
    event_with(ev, vert, "implicit")
    assert published(vert) == before and reads == []


def test_default_then_implicit_then_method5_publish_the_conservative_model_in_order():
    ev, st, bed, ctx, vert, owner = make("local_inertial")
    router = vert.surface_step_bytes
    assert vert.surface_kind is None and set(vert._bound_kinds) == {"router"}
    event_with(ev, vert, "implicit")
    imp = fp.estimate_alt_surface_bytes("implicit", SHAPE)["peak_bytes"]
    assert vert.surface_kind == "implicit" and vert.surface_step_bytes == max(router, imp)
    assert vert.step_bytes == vert.stage_step_bytes + vert.surface_step_bytes + vert.reserve_bytes
    event_with(ev, vert, "method5")
    m5 = fp.estimate_alt_surface_bytes("method5", SHAPE)["peak_bytes"]
    assert vert.surface_kind == "method5" and vert.surface_step_bytes == max(router, imp, m5) and set(vert._bound_kinds) == {"router", "implicit", "method5"}
    event_with(ev, vert, "implicit")  # a kind seen before: no shrink, no change
    assert vert.surface_step_bytes == max(router, imp, m5)


def test_default_event_arithmetic_and_digest_are_unaffected_by_a_later_kind_bind():
    ev0, st0, *_r = make("local_inertial", saturation=0.5, depth=0.001)
    ev1, st1, *_r1, vert1, _o1 = make("local_inertial", saturation=0.5, depth=0.001)
    event_with(ev1, vert1, "implicit")
    a = ev0.step(st0, 100.0 / 3.6e6, 0.2).state.hydraulic
    b = ev1.step(st1, 100.0 / 3.6e6, 0.2).state.hydraulic
    assert ev0.config_sha256 == ev1.config_sha256 and repr(ev0.control) == repr(ev1.control)
    for x, y in ((a.depth_m, b.depth_m), (a.soil_water_m, b.soil_water_m), (a.qx_m2_s, b.qx_m2_s), (a.qy_m2_s, b.qy_m2_s)):
        assert np.array_equal(x, y)


@pytest.mark.parametrize("first,second", [("local_inertial", "implicit"), ("implicit", "method5")])
def test_insufficient_memory_refuses_atomically_then_the_retry_succeeds(first, second):
    ev, st, bed, ctx, vert, owner = make(first, saturation=0.5, depth=0.001)
    w0 = vert.current_water(st.hydraulic.soil_water_m)
    before = published(vert)
    kind_bytes = fp.estimate_alt_surface_bytes(second, SHAPE)["peak_bytes"]
    need = need_for(vert, max([kind_bytes, *vert._bound_kinds.values()]))
    vert.available_bytes_fn = lambda: need - 1  # one byte short
    with pytest.raises(nfs.NativeFloatingMemoryError):
        event_with(ev, vert, second)
    assert published(vert) == before  # no premature kind, shape or byte publication
    assert np.array_equal(w0, vert.current_water(st.hydraulic.soil_water_m)) and owner.is_current  # the current inventory/owner is untouched
    vert.available_bytes_fn = lambda: need  # exact need: the retry now admits
    event_with(ev, vert, second)
    assert vert.surface_step_bytes >= kind_bytes and vert.surface_kind == (None if second == "local_inertial" else second)


def test_a_different_shape_is_refused_without_publishing():
    ev, st, *_r, vert, _o = make("implicit")
    before = published(vert)
    with pytest.raises(fp.FloatingPondError):
        vert.bind_shape((4, 3), CONTROLS["implicit"]())
    assert published(vert) == before
