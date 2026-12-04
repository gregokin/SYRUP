"""Final integration gates (CPU): the donor limiter with a floating vertical is Dense-only (native Windowed + floating + donor is refused BEFORE `bind_shape`, nothing published), typed experimental surfaces + donor stay
refused, native Windowed WITHOUT the limiter is unchanged, and an unknown limiter name is refused atomically by the binding."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2_floating_pond_schemes"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2_floating_pond"))
from sbuild import CONTROLS, make  # noqa: E402

from maple_syrup import floating_pond as fp  # noqa: E402
from maple_syrup.pond_event import PondEvent, PondEventError  # noqa: E402


def fresh_vertical(owner):
    return fp.FloatingPondVertical(owner, available_bytes_fn=lambda: 1 << 40)


def test_windowed_floating_donor_is_refused_before_bind_shape_and_nothing_is_published():
    ev, st, bed, ctx, vert, owner = make("local_inertial")
    v2 = fresh_vertical(owner)
    ctl = replace(ev.control, hydraulic=CONTROLS["donor"](), bed_storage="windowed")
    with pytest.raises(PondEventError, match="Dense bed only|Dense bed"):
        PondEvent(ctx, None, ev.sediment, ev.schedule, ev._initial_topology, control=ctl, floating_vertical=v2)
    assert v2.shape is None and not v2.__dict__.get("_bound_kinds")  # refused BEFORE bind_shape: no shape, no kind published


def test_typed_surfaces_cannot_carry_the_donor_limiter():
    """Implicit pressure refuses a limiter in its own validation (typed error); the Method-5 control has no limiter field at all. The event gate's explicit refusal covers any other expression of the pair."""
    from maple_syrup.pond_implicit_pressure import ImplicitPressureError, ImplicitPressureHydraulicControl
    from maple_syrup.pond_method5 import Method5HydraulicControl

    with pytest.raises(ImplicitPressureError, match="donor limiter"):
        ImplicitPressureHydraulicControl(limiter="donor").validated()
    with pytest.raises(TypeError):
        replace(Method5HydraulicControl(), limiter="donor")


def test_unknown_limiter_name_is_refused_by_the_binding_atomically():
    ev, st, bed, ctx, vert, owner = make("local_inertial")
    v2 = fresh_vertical(owner)
    with pytest.raises(fp.FloatingPondError, match="limiter"):
        v2.bind_shape((3, 4), type("C", (), {"limiter": "bogus"})())
    assert v2.shape is None


def test_donor_binding_label_and_limiter_off_bound_unchanged():
    ev_off, *_a, vert_off, _o = make("local_inertial")
    ev_dn, *_b, vert_dn, _o2 = make("donor")
    assert set(vert_off._bound_kinds) == {"router"} and set(vert_dn._bound_kinds) == {"router:donor"}
    assert vert_dn.surface_step_bytes >= vert_off.surface_step_bytes  # the donor bound is never below the historical off bound
