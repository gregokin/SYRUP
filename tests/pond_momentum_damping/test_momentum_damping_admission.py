"""Strict single admission path for the momentum weight (correction02): a control that does not RECORD momentum_weight as a dataclass field
can never carry non-default damping (instance forgery, class-attribute override, non-field subclass), because repr/eq/canonical digests would
still be those of the undamped control. Refused before any numerical work; normal controls unchanged."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from momentum_helpers import damped, plain, random_case

from maple_syrup import experimental_hydrology as eh
from maple_syrup import pond_checkpoint as pc
from maple_syrup.experimental_hydrology import (
    DampedHydraulicControl,
    ExperimentalHydrologyError,
    HydraulicControl,
    control_momentum_weight,
    damped_control,
    local_inertial_surface_core,
)
from maple_syrup.pond_event import PondEventControl
from maple_syrup.surface_routing import build_surface_router


def forged_instance(value=0.9):
    c = HydraulicControl(friction_treatment="implicit_quadratic")
    object.__setattr__(c, "momentum_weight", value)
    return c


@pytest.mark.parametrize("value", [0.9, 0.7, True, "0.9", float("nan"), 1.0])
def test_instance_forgery_on_a_plain_control_is_refused_everywhere(value):
    bad = forged_instance(value)  # even an instance 1.0 is unrecorded state: refused
    with pytest.raises(ExperimentalHydrologyError):
        control_momentum_weight(bad)
    with pytest.raises(ExperimentalHydrologyError):
        bad.validated()
    graph, geo, z, h, qx, qy = random_case(13)
    h0, qx0, qy0 = h.copy(), qx.copy(), qy.copy()
    with pytest.raises(ExperimentalHydrologyError):
        local_inertial_surface_core(geo, bad, h, qx, qy, 0.04, 0.04, check_depth=True)
    assert np.array_equal(h, h0) and np.array_equal(qx, qx0) and np.array_equal(qy, qy0)
    for backend in ("numpy", "numba"):
        if backend == "numba":
            pytest.importorskip("numba")
        with pytest.raises(ExperimentalHydrologyError):
            build_surface_router("local_inertial", graph, backend=backend, geometry=geo, control=bad)
    with pytest.raises(ExperimentalHydrologyError):
        PondEventControl(hydraulic=bad).validated()  # cannot become a pond event under the undamped identity


def test_forged_plain_cannot_reach_a_native_event_under_the_undamped_identity():
    import damp_builders as db

    ev0, _st0, _v = db.lake(theta=None)
    with pytest.raises(ExperimentalHydrologyError):
        db.lake(control=forged_instance(0.9))  # the real PondEvent constructor validates the control: refused before any event/state exists
    assert ev0.config_sha256 == db.lake(theta=1.0)[0].config_sha256  # the genuine undamped identity is unchanged
    assert repr(PondEventControl(hydraulic=plain())) == repr(PondEventControl(hydraulic=HydraulicControl(friction_treatment="implicit_quadratic")))


def test_non_field_subclass_with_class_attribute_override_is_refused():
    class Sneaky(HydraulicControl):  # not a dataclass field -> invisible to repr/digest
        momentum_weight = 0.9

    @dataclasses.dataclass(frozen=True)
    class SneakyDC(HydraulicControl):  # dataclass subclass, but the weight is an unannotated class attribute (still no field)
        momentum_weight = 0.8

    for cls in (Sneaky, SneakyDC):
        c = cls(friction_treatment="implicit_quadratic")
        with pytest.raises(ExperimentalHydrologyError):
            control_momentum_weight(c)
        with pytest.raises(ExperimentalHydrologyError):
            c.validated()


def test_base_class_constant_override_cannot_be_hidden_by_the_factory_or_plain_controls(monkeypatch):
    for bad in (0.9, True, "1.0", 1):  # int 1 is also not the recorded float constant
        with monkeypatch.context() as m:
            m.setattr(HydraulicControl, "momentum_weight", bad)
            with pytest.raises(ExperimentalHydrologyError):
                plain().validated()
            with pytest.raises(ExperimentalHydrologyError):
                damped_control(1.0)  # the explicit factory-1 default cannot hide the class override
            with pytest.raises(ExperimentalHydrologyError):
                control_momentum_weight(HydraulicControl())
    assert control_momentum_weight(plain()) == 1.0 and type(damped_control(1.0)) is HydraulicControl  # restored, no global leak
    assert HydraulicControl.__dict__["momentum_weight"] == 1.0 and type(HydraulicControl.__dict__["momentum_weight"]) is float


def test_override_on_the_damped_class_itself_follows_its_recorded_field_only():
    c = damped(0.9)
    assert control_momentum_weight(c) == 0.9
    for bad in (True, "0.9", float("nan"), float("inf"), 0.2, 1.5):
        forged = dataclasses.replace(c, momentum_weight=bad)  # recorded field: validated by the same admission
        with pytest.raises(ExperimentalHydrologyError):
            control_momentum_weight(forged)
        with pytest.raises(ExperimentalHydrologyError):
            forged.validated()


def test_genuine_subclass_of_damped_records_the_weight_and_normal_controls_stay_distinct():
    @dataclasses.dataclass(frozen=True)
    class Genuine(DampedHydraulicControl):
        pass

    g = Genuine(friction_treatment="implicit_quadratic", momentum_weight=0.8)
    assert control_momentum_weight(g) == 0.8 and g.validated() is g
    digests = {pc._digest_of(c) for c in (plain(), damped(0.99), damped(0.9), damped(0.8), damped(0.7), g)}
    assert len(digests) == 6
    assert repr(plain(limiter="off")) == "HydraulicControl(cfl_max=0.5, limiter='off', friction_treatment='implicit_quadratic')"  # historical repr of the explicit-off control untouched
    assert repr(plain()) == "HydraulicControl(cfl_max=0.5, limiter='donor', friction_treatment='implicit_quadratic')"  # the default is the donor limiter


def test_numba_and_event_seals_use_the_same_admission():
    pytest.importorskip("numba")
    graph, geo, z, h, qx, qy = random_case(13)
    router = build_surface_router("local_inertial", graph, backend="numba", geometry=geo, control=plain())
    object.__setattr__(router, "control", forged_instance(0.9))  # replaced after sealing: refused before the compiled call
    with pytest.raises(ExperimentalHydrologyError):
        router.step(eh.SurfaceState(0.0, h, qx, qy), 0.04)
