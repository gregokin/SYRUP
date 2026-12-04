"""Layered-storm control binding (correction01): the operator identity keeps the undamped tuple, carries theta only when damped, and a different or
invalid theta on the router is refused BEFORE any accepted-state change (strict `control_momentum_weight`, no float() coercion)."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
from momentum_helpers import damped, plain

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase15_recharge"))
import storm_cases as sc  # noqa: E402

from maple_syrup import layered_storm as lst  # noqa: E402


def case(control):
    return sc.storm_of(sc.plane(3, 4), sc.east_outlets(3, 4), control=control)


def test_operator_identity_undamped_tuple_unchanged_and_theta_only_when_damped():
    # EXPLICIT limiter="off": the historical operator identities/tuples of the qualified layered workflow are reproduced by naming the explicit-off choice (the default limiter is now donor)
    cp = case(plain("lagged", limiter="off"))
    assert cp.op._control_values == (0.5, "off", "lagged")  # historical 3-tuple
    assert case(plain("lagged")).op._control_values == (0.5, "donor", "lagged")  # the default is the donor limiter and a DIFFERENT operator identity
    assert case(plain("lagged")).op.sha256 != cp.op.sha256
    c9, c8 = case(damped(0.9, "lagged", limiter="off")), case(damped(0.8, "lagged", limiter="off"))
    assert c9.op._control_values == (0.5, "off", "lagged", 0.9)
    assert len({cp.op.sha256, c9.op.sha256, c8.op.sha256}) == 3


@pytest.mark.parametrize("bad", [damped(0.8, "lagged"), plain("lagged"),
                                 dataclasses.replace(damped(0.9, "lagged"), momentum_weight=True),
                                 dataclasses.replace(damped(0.9, "lagged"), momentum_weight="0.9"),
                                 dataclasses.replace(damped(0.9, "lagged"), momentum_weight=float("nan")),
                                 dataclasses.replace(damped(0.9, "lagged"), momentum_weight=0.2)])
def test_changed_or_invalid_theta_is_refused_before_the_accepted_state_changes(bad):
    cs = case(damped(0.9, "lagged"))
    st = sc.initial(cs, depth=0.002)
    before = sc.state_digests(st)
    object.__setattr__(cs.router, "control", bad)  # the router's public control replaced after the operator was sealed
    with pytest.raises(lst.LayeredStormError):
        lst.layered_step(cs.op, st, sc.rain_of(cs, 50.0), 0.05)
    assert sc.state_digests(st) == before


def test_invalid_theta_cannot_build_a_router_or_seal_an_operator():
    from maple_syrup.surface_routing import ExperimentalHydrologyError

    for bad in (True, "0.9", float("inf")):  # the router constructor refuses first; the operator's own strict helper is the second barrier
        with pytest.raises((lst.LayeredStormError, ExperimentalHydrologyError)):
            case(dataclasses.replace(damped(0.9, "lagged"), momentum_weight=bad))
    router_ok = case(damped(0.9, "lagged")).router
    bad_ctl = dataclasses.replace(damped(0.9, "lagged"), momentum_weight=True)
    with pytest.raises(lst.LayeredStormError, match="momentum_weight"):
        lst._control_values(bad_ctl)  # the narrow binding itself is strict (no float(True) -> 1.0 coercion)
    assert router_ok.control.momentum_weight == 0.9
