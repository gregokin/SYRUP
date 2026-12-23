"""Donor-limiter opt-in admission of the original MASY pond route (run-specific compatibility backport).

NOT RUN BY ITS AUTHOR (file-only tools; execution was forbidden). Codex runs it and records the results.

Covered here
  * the historical defaults are explicitly limiter "off";
  * a VALIDATED `HydraulicControl(limiter="donor")` is admitted by the Dense `PondEventControl`, the Dense `PondEvent` and
    `build_pond_hydraulics`; Windowed + FLOATING VERTICAL + donor is a typed refusal before anything is bound or read
    (reconciliation 20261222: the Windowed bucket-column donor route is accepted main behavior and is not refused);
  * `FloatingPondVertical.bind_shape(shape, hydraulic)`: historical off numbers, the donor requirement from the native
    estimator of the ACTUAL backend with the off bound as a floor, donor-after-off re-admission, no shrink, the separate
    CUDA host bound, and the atomic refusal / retry order (nothing published before a successful admission);
  * one tiny GENUINE cap + continuation on the existing actual-MAPLE plane (`tests/pond_event/pond_helpers.py`).

The bed, topology, sediment parameters and event are the existing genuine fixtures of `tests/pond_event`. The `bind_shape`
tests use a METADATA-ONLY vertical (`_metadata_vertical`): `bind_shape` is pure byte arithmetic over the vertical's byte
attributes and its reader, so the object carries only those attributes -- no owner, no water, no payload, and it is never
stepped (no physics is mocked or fabricated). The CUDA bind tests replace only the two-pool reader call
(`floating_pond_cuda.admit`) with a recorder so the composed device/host REQUIREMENT can be checked without a device; the
actual GPU admission and saved-state verification are Codex's.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pond_event"))

from pond_helpers import (  # noqa: E402
    arrays_of,
    assert_unchanged,
    east_outlets,
    host,
    make_bed,
    make_topology,
    plane,
    wet_plane,
)

from maple_syrup import native_floating_soil as nfs  # noqa: E402
from maple_syrup.experimental_hydrology import (  # noqa: E402
    ExperimentalHydrologyError,
    HydraulicControl,
    HydraulicStepRejected,
)
from maple_syrup.floating_pond import FloatingPondError, FloatingPondVertical  # noqa: E402
from maple_syrup.pond_event import PondEvent, PondEventControl, PondEventError  # noqa: E402
from maple_syrup.pond_hydraulics import PondHydraulicsError, build_pond_hydraulics  # noqa: E402
from maple_syrup.surface_routing import (  # noqa: E402
    STEP_OBJECT_BYTES,
    SURFACE_PACKET_BYTES,
    estimate_surface_memory,
)

SHAPE = (3, 4)
DONOR = HydraulicControl(limiter="donor", friction_treatment="implicit_quadratic")  # the control of the named restart experiment
OFF = HydraulicControl(limiter="off", friction_treatment="implicit_quadratic")
DONOR_KEYS = {"limited_cells", "limited_volume_m3"}


@pytest.fixture
def cpu():
    from types import SimpleNamespace

    return SimpleNamespace(name="numpy", hydraulics="numpy", xp=np)


class Reader:
    """A real callable available-bytes reader with a settable reading and a call counter."""

    def __init__(self, value: int):
        self.value, self.calls = int(value), 0

    def __call__(self) -> int:
        self.calls += 1
        return self.value


def _metadata_vertical(backend: str = "numpy", reader: Reader | None = None) -> FloatingPondVertical:
    """METADATA-ONLY vertical (module docstring): exactly the attributes `bind_shape` / `_read_and_admit` read, as the
    constructors leave them before a bind (`shape` None, `surface_step_bytes` 0, `step_bytes` = stage + reserve)."""
    v = object.__new__(FloatingPondVertical)
    v.backend = backend
    v.xp = np
    v.n_cells = SHAPE[0] * SHAPE[1]
    v.shape = None
    v.available_bytes_fn = reader if reader is not None else Reader(10**12)
    v.retained_bytes, v.payload_bytes, v.stage_step_bytes = 1000, 100, 2000
    v.reserve_bytes = 0 if backend == "cuda" else 7
    v.surface_step_bytes = 0
    v.step_bytes = v.stage_step_bytes + v.reserve_bytes
    if backend == "cuda":
        from maple_syrup import floating_pond_cuda as fpc_

        v.host_op_bytes = fpc_.HOST_OP_BYTES
    return v


def _base(v: FloatingPondVertical) -> int:
    return v.retained_bytes + 3 * v.payload_bytes + v.stage_step_bytes + v.reserve_bytes


def _off_bytes() -> int:
    return int(estimate_surface_memory("local_inertial", SHAPE, backend="numpy", limiter="off", reserve_bytes=0).step_allocation_bytes)


def _donor_bytes(backend: str) -> int:
    est = estimate_surface_memory("local_inertial", SHAPE, backend=backend, limiter="donor", reserve_bytes=0)
    return max(_off_bytes(), int(est.step_allocation_bytes))


def _published(v: FloatingPondVertical) -> tuple:
    return (v.shape, v.surface_step_bytes, v.step_bytes, v._donor_bound, v.surface_host_bytes, "_donor_bound" in vars(v), "surface_host_bytes" in vars(v))


# --- controls: defaults, Dense admission, Windowed refusal ---------------------------------------------------------------
def test_current_defaults_are_donor_and_explicit_off_is_preserved():
    assert HydraulicControl().limiter == "donor"
    assert PondEventControl().hydraulic.limiter == "donor"
    assert PondEventControl().validated().hydraulic.limiter == "donor"
    assert PondEventControl(hydraulic=OFF).validated().hydraulic.limiter == "off"
    assert PondEventControl().bed_storage == "dense"


def test_dense_and_windowed_donor_controls_are_admitted():
    # Reconciliation 20261222 (accepted main contract): the control carries no floating-column context, so the donor
    # default is admitted for Dense AND native Windowed bucket-column events; only Windowed + floating vertical + donor is
    # refused, by the event constructor (see the next test).
    ctl = PondEventControl(hydraulic=DONOR).validated()
    assert ctl.hydraulic.limiter == "donor" and ctl.bed_storage == "dense"
    assert PondEventControl(bed_storage="windowed", hydraulic=OFF).validated().bed_storage == "windowed"
    assert PondEventControl(bed_storage="windowed", hydraulic=DONOR).validated().hydraulic.limiter == "donor"
    assert PondEventControl(bed_storage="windowed", deep_publication="boundary", deep_publication_high_water_records=4,
                            hydraulic=DONOR).validated().bed_storage == "windowed"
    # an unknown limiter keeps the solver control's own typed refusal; an unknown storage keeps its own refusal
    with pytest.raises(ExperimentalHydrologyError, match="limiter"):
        PondEventControl(hydraulic=HydraulicControl(limiter="clip")).validated()
    with pytest.raises(PondEventError, match="bed_storage must be one of"):
        PondEventControl(bed_storage="sparse", hydraulic=DONOR).validated()


def test_windowed_floating_donor_event_is_refused_before_the_vertical_is_bound_or_read():
    """Only the floating-vertical Windowed donor route is refused (constructor gate, before `bind_shape`). The Windowed
    bucket-column donor route is accepted main behavior (genuine fixture regression in tests/main_reconciliation_20261222)."""
    from maple_syrup.rainfall import constant_rainfall
    from maple_syrup.sediment_physics import plot1_sediment_parameters

    bed, ctx = make_bed(plane(), depth=0.003)
    topo = make_topology(bed, east_outlets(*SHAPE), drop=0.02)
    reader = Reader(10**12)
    v = _metadata_vertical(reader=reader)
    before = _published(v)
    with pytest.raises(PondEventError, match="Dense bed only"):
        PondEvent(ctx, None, plot1_sediment_parameters(xp=np), constant_rainfall(0.0, 1.0, 0.0), topo,
                  control=PondEventControl(bed_storage="windowed", hydraulic=DONOR), floating_vertical=v)
    assert _published(v) == before and reader.calls == 0  # refused before any binding, admission or reading


def test_pond_event_passes_its_actual_hydraulic_control_to_bind_shape():
    """A grid already bound with limiter off: only the DONOR control makes `bind_shape` read again, so the refusal below
    can come only from the event constructor handing over its actual control (an off control would return early)."""
    from maple_syrup.rainfall import constant_rainfall
    from maple_syrup.sediment_physics import plot1_sediment_parameters

    bed, ctx = make_bed(plane(), depth=0.003)
    topo = make_topology(bed, east_outlets(*SHAPE), drop=0.02)
    reader = Reader(10**12)
    v = _metadata_vertical(reader=reader)
    v.bind_shape(SHAPE, OFF)
    off_state = _published(v)
    reader.value = 0
    with pytest.raises(nfs.NativeFloatingMemoryError):
        PondEvent(ctx, None, plot1_sediment_parameters(xp=np), constant_rainfall(0.0, 1.0, 0.0), topo,
                  control=PondEventControl(hydraulic=DONOR), floating_vertical=v)
    assert reader.calls == 2 and _published(v) == off_state


def test_build_pond_hydraulics_admits_validated_donor_and_refuses_an_unknown_limiter(cpu):
    event, _state = wet_plane(cpu)
    topo = event._initial_topology
    pond = build_pond_hydraulics(topo, event.column, control=DONOR)
    assert pond.control.limiter == "donor" and pond.control.friction_treatment == "implicit_quadratic"
    assert pond.describe()["solver"]["control"]["limiter"] == "donor"
    assert build_pond_hydraulics(topo, event.column).control.limiter == "donor"  # current native default
    assert build_pond_hydraulics(topo, event.column, control=OFF).control.limiter == "off"
    with pytest.raises(PondHydraulicsError, match="limiter"):
        build_pond_hydraulics(topo, event.column, control=HydraulicControl(limiter="clip"))


# --- Dense PondEvent: donor metrics only for explicit donor ---------------------------------------------------------------
def test_dense_donor_event_steps_and_reports_donor_activity_only_when_selected(cpu):
    off_event, off_state = wet_plane(cpu, control=PondEventControl(hydraulic=OFF))
    donor_event, donor_state = wet_plane(cpu, control=PondEventControl(hydraulic=DONOR))
    assert donor_event._check_state(donor_state).pond.control.limiter == "donor"
    assert off_event._check_state(off_state).pond.control.limiter == "off"
    assert donor_event.config_sha256 != off_event.config_sha256  # the limiter is part of the configuration identity
    rate = 100.0 / 3.6e6
    off = off_event.step(off_state, rate, 0.05)
    donor = donor_event.step(donor_state, rate, 0.05)
    assert not DONOR_KEYS & set(off.record.metrics)  # limiter off: the historical metrics, key for key
    assert DONOR_KEYS <= set(donor.record.metrics)
    assert set(donor.record.metrics) - DONOR_KEYS == set(off.record.metrics)
    m = donor.record.metrics
    assert type(m["limited_cells"]) is int and type(m["limited_volume_m3"]) is float
    assert m["limited_cells"] >= 0 and m["limited_volume_m3"] >= 0.0
    audit = donor_event.audit(donor.state)
    assert audit["water"]["closes"], audit["water"]
    assert audit["sediment"]["closes"], audit["sediment"]
    if m["limited_cells"] == 0:  # an inactive limiter is the off scheme bit for bit
        np.testing.assert_array_equal(host(donor.state.hydraulic.depth_m), host(off.state.hydraulic.depth_m))
        np.testing.assert_array_equal(host(donor.state.hydraulic.qx_m2_s), host(off.state.hydraulic.qx_m2_s))


def test_genuine_donor_cap_then_continuation_on_the_native_plane(cpu):
    """Thin film (1e-4 m) at rest on the 0.04 plane, the ORIGINAL lagged friction (frictionless impulsive first flux
    `q = g h S dt`), one 2 s step: gravity-wave CFL `dt sqrt(2 g h) / dx` ~ 0.18 <= 0.5, but an upstream cell (no inflow)
    would lose `g h S dt^2 dx` ~ 7.8e-5 m3 of its 2.5e-5 m3. Limiter off: a rejection that leaves the state untouched.
    Donor: the existing router caps the outflow; the event then CONTINUES from that accepted state. Nothing is mocked:
    acceptance, closure and completion state are whatever the genuine routers and the native MAPLE bed produce."""
    film = dict(depth=1.0e-4, rain_mm_h=0.0)
    off_event, off_state = wet_plane(cpu, control=PondEventControl(hydraulic=HydraulicControl(limiter="off")), **film)
    before = arrays_of(off_state)
    with pytest.raises(HydraulicStepRejected):
        off_event.step(off_state, 0.0, 2.0)
    assert_unchanged(before, off_state)
    assert off_state.counters.n_accepted_steps == 0

    event, state = wet_plane(cpu, control=PondEventControl(hydraulic=HydraulicControl(limiter="donor")), **film)
    before = arrays_of(state)
    capped = event.step(state, 0.0, 2.0)
    assert_unchanged(before, state)  # the accepted step is pure
    m = capped.record.metrics
    assert m["limited_cells"] >= 1 and m["limited_volume_m3"] > 0.0
    assert float(host(capped.state.hydraulic.depth_m).min()) >= 0.0  # capped by the flux, never clipped below zero
    audit = event.audit(capped.state)
    assert audit["water"]["closes"], audit["water"]
    assert audit["sediment"]["closes"], audit["sediment"]

    cont = event.step(capped.state, 0.0, 0.25)  # continuation from the capped accepted state
    assert cont.state.counters.n_accepted_steps == 2 and cont.state.t_s == pytest.approx(2.25)
    assert DONOR_KEYS <= set(cont.record.metrics)
    assert float(host(cont.state.hydraulic.depth_m).min()) >= 0.0
    audit = event.audit(cont.state)
    assert audit["water"]["closes"], audit["water"]
    assert audit["sediment"]["closes"], audit["sediment"]
    assert cont.state.status == "wet"  # no completion is claimed by this test


# --- FloatingPondVertical.bind_shape: numbers, order, atomic retry ------------------------------------------------------
@pytest.mark.parametrize("hydraulic", [None, HydraulicControl(limiter="off"), OFF])
def test_bind_off_reads_and_publishes_exactly_the_historical_bound(hydraulic):
    reader = Reader(0)
    v = _metadata_vertical(reader=reader)
    need = _base(v) + _off_bytes()
    reader.value = need  # exactly enough: `need > available` is the refusal
    if hydraulic is None:
        v.bind_shape(SHAPE)  # the historical one-argument call
    else:
        v.bind_shape(SHAPE, hydraulic)
    assert reader.calls == 1
    assert v.shape == SHAPE and v.surface_step_bytes == _off_bytes()
    assert v.step_bytes == v.stage_step_bytes + _off_bytes() + v.reserve_bytes
    assert v._donor_bound is False and v.surface_host_bytes == 0
    assert "_donor_bound" not in vars(v) and "surface_host_bytes" not in vars(v)  # no new instance field with limiter off
    v.bind_shape(SHAPE, hydraulic)  # a bound grid with limiter off re-reads nothing (historical)
    assert reader.calls == 1
    with pytest.raises(FloatingPondError, match="another grid"):
        v.bind_shape((4, 3), hydraulic)


@pytest.mark.parametrize("hydraulic", [None, DONOR])
def test_a_refused_first_bind_publishes_nothing_and_the_same_call_can_be_retried(hydraulic):
    reader = Reader(0)
    v = _metadata_vertical(reader=reader)
    surface = _off_bytes() if hydraulic is None else _donor_bytes("numpy")
    need = _base(v) + surface
    before = _published(v)
    reader.value = need - 1
    with pytest.raises(nfs.NativeFloatingMemoryError, match="nothing was allocated"):
        v.bind_shape(SHAPE, hydraulic)
    assert reader.calls == 1 and _published(v) == before and v.shape is None
    reader.value = need
    v.bind_shape(SHAPE, hydraulic)  # the ordinary retry of the SAME call
    assert reader.calls == 2 and v.shape == SHAPE and v.surface_step_bytes == surface
    assert v.step_bytes == v.stage_step_bytes + surface + v.reserve_bytes
    assert v._donor_bound is (hydraulic is not None)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_donor_after_off_reads_the_donor_requirement_and_off_after_donor_never_shrinks(backend):
    reader = Reader(10**12)
    v = _metadata_vertical(backend=backend, reader=reader)
    v.bind_shape(SHAPE, OFF)
    off_state = _published(v)
    assert reader.calls == 1 and v._donor_bound is False
    donor_surface = _donor_bytes(backend)
    assert donor_surface >= _off_bytes()  # the historical off bound is a floor
    # a refused donor bind on the off-bound grid: READ (no early return under the off reservation), nothing published
    reader.value = _base(v) + donor_surface - 1
    with pytest.raises(nfs.NativeFloatingMemoryError):
        v.bind_shape(SHAPE, DONOR)
    assert reader.calls == 2 and _published(v) == off_state
    v.bind_shape(SHAPE, OFF)  # the off binding is still valid and still re-reads nothing
    assert reader.calls == 2 and _published(v) == off_state
    reader.value = _base(v) + donor_surface
    v.bind_shape(SHAPE, DONOR)  # retry
    assert reader.calls == 3 and v._donor_bound is True
    assert v.surface_step_bytes == donor_surface and v.step_bytes == v.stage_step_bytes + donor_surface + v.reserve_bytes
    donor_state = _published(v)
    reader.value = 0  # nothing below may read again
    v.bind_shape(SHAPE, DONOR)
    v.bind_shape(SHAPE, OFF)
    v.bind_shape(SHAPE)
    assert reader.calls == 3 and _published(v) == donor_state  # off after donor: no shrink, no re-read


def test_donor_bind_never_publishes_less_than_an_earlier_reservation():
    v = _metadata_vertical()
    v.bind_shape(SHAPE, OFF)
    v.surface_step_bytes = _donor_bytes("numpy") + 4096  # an earlier, larger published reservation
    v.step_bytes = v.stage_step_bytes + v.surface_step_bytes + v.reserve_bytes
    v.bind_shape(SHAPE, DONOR)
    assert v.surface_step_bytes == _donor_bytes("numpy") + 4096


def test_bind_refuses_a_foreign_control_or_limiter_before_reading():
    reader = Reader(10**12)
    v = _metadata_vertical(reader=reader)
    before = _published(v)
    with pytest.raises(FloatingPondError, match="HydraulicControl"):
        v.bind_shape(SHAPE, "donor")
    with pytest.raises(FloatingPondError, match="limiter"):
        v.bind_shape(SHAPE, HydraulicControl(limiter="clip"))
    assert reader.calls == 0 and _published(v) == before


def test_cuda_donor_bind_admits_a_separate_host_bound_and_is_atomic(monkeypatch):
    """Requirement composition only (no device): `floating_pond_cuda.admit` -- the existing composed two-pool helper -- is
    replaced by a recorder. Off: the historical call (host None = `host_op_bytes`). Donor: device bound from the native CUDA
    estimate with the off floor, host = `host_op_bytes` + the estimator's packet/object constants; a host-pool refusal
    publishes nothing and the retry succeeds."""
    from maple_syrup import floating_pond_cuda as fpc_
    from maple_syrup.floating_soil_layers import FloatingMemoryError

    calls: list[tuple] = []
    refuse = {"on": False}

    def recorder(vertical, device_bytes, what, host_bytes=None):
        calls.append((int(device_bytes), host_bytes))
        if refuse["on"]:
            raise FloatingMemoryError(f"{what}: host side refused; nothing was allocated")

    monkeypatch.setattr(fpc_, "admit", recorder)
    v = _metadata_vertical(backend="cuda")
    v.bind_shape(SHAPE, OFF)
    assert calls == [(_base(v) + _off_bytes(), None)]  # limiter off: the historical device need and the default host side
    off_state = _published(v)
    assert v.surface_host_bytes == 0 and v._donor_bound is False

    host_extra = SURFACE_PACKET_BYTES + STEP_OBJECT_BYTES
    expected = (_base(v) + _donor_bytes("cuda"), fpc_.HOST_OP_BYTES + host_extra)
    refuse["on"] = True
    with pytest.raises(FloatingMemoryError):
        v.bind_shape(SHAPE, DONOR)
    assert calls[-1] == expected and len(calls) == 2 and _published(v) == off_state  # read, refused, nothing published
    refuse["on"] = False
    v.bind_shape(SHAPE, DONOR)
    assert calls[-1] == expected and len(calls) == 3
    assert v._donor_bound is True and v.surface_host_bytes == host_extra and v.surface_step_bytes == _donor_bytes("cuda")
    v.bind_shape(SHAPE, OFF)
    v.bind_shape(SHAPE, DONOR)
    assert len(calls) == 3  # nothing re-read, nothing shrunk
    v._admit_step()
    assert calls[-1] == (v.step_bytes, fpc_.HOST_OP_BYTES + host_extra)
    refuse["on"] = True
    before = _published(v)
    with pytest.raises(FloatingMemoryError):
        v._admit_step()
    assert _published(v) == before  # warm refusal keeps the accepted binding


def test_cpu_vertical_refuses_a_separate_host_bound():
    v = _metadata_vertical()
    with pytest.raises(FloatingPondError, match="cuda backend"):
        v._read_and_admit(1, "probe", 1)
