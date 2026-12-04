"""Stage A: the two experimental surface algorithms (implicit pressure, method 5) composed with the native layered/floating vertical on the CPU (NumPy/Numba owners, Dense actual MAPLE bed)."""
from __future__ import annotations


import numpy as np
import pytest
from fpond_builders import ph
from sbuild import CONTROLS, RAIN, host_state_bytes, make, run

from maple_syrup import floating_pond as fp
from maple_syrup.experimental_hydrology import HydraulicControl
from maple_syrup.pond_event import PondEvent, PondEventControl, PondEventError

SCHEMES = ["implicit", "method5"]
BACKENDS = ["numpy", "numba"]


@pytest.fixture(params=BACKENDS)
def backend(request):
    if request.param == "numba":
        pytest.importorskip("numba")
    return request.param


def volumes(ev, st, vert):
    area = ev.context.geometry.dx_m * ev.context.geometry.dy_m
    wl = st.water
    return {"surface": float(st.hydraulic.depth_m.sum()) * area, "soil": float(vert.current_water(st.hydraulic.soil_water_m).sum()) * area, "rain": float(wl.rain.sum()) * area,
            "drain": float(wl.drain.sum()) * area, "intake": float(wl.intake.sum()) * area, "sat_return": float(wl.sat_return.sum()) * area, "export": float(np.sum(wl.export))}


@pytest.mark.parametrize("scheme", SCHEMES)
def test_layered_intake_bottom_drainage_and_closure(scheme, backend):
    ev, st, *_r, vert, _o = make(scheme, backend=backend, saturation=0.95, depth=0.001, bottom="open")
    v0 = volumes(ev, st, vert)
    st = run(ev, st, 40)
    v1 = volumes(ev, st, vert)
    assert v1["intake"] > 0.0 and v1["soil"] != v0["soil"]
    assert v1["drain"] > 0.0, "the open layered bottom must export through the ONE gravity stage"
    resid = (v1["surface"] - v0["surface"]) + (v1["soil"] - v0["soil"]) + v1["export"] + v1["drain"] - (v1["rain"] - v0["rain"])
    assert abs(resid) < 1e-11, resid
    audit = ev.audit(st)
    assert audit["water"]["closes"] and audit["sediment"]["closes"]
    assert np.array_equal(st.hydraulic.soil_water_m.reshape(-1), vert.current_water(st.hydraulic.soil_water_m).sum(axis=0))  # derived sum only


@pytest.mark.parametrize("scheme", SCHEMES)
def test_vertical_stage_is_the_same_as_the_local_inertial_one(scheme):
    """The first step's vertical result depends only on the accepted pool and rain: it must be bit-identical for all three surface algorithms (one vertical stage, no second update)."""
    ref = make("local_inertial", saturation=0.6, depth=0.001)
    alt = make(scheme, saturation=0.6, depth=0.001)
    a = ref[0].step(ref[1], RAIN, 0.2)
    b = alt[0].step(alt[1], RAIN, 0.2)
    assert np.array_equal(a.state.hydraulic.soil_water_m, b.state.hydraulic.soil_water_m)
    assert np.array_equal(ref[4].current_water(a.state.hydraulic.soil_water_m), alt[4].current_water(b.state.hydraulic.soil_water_m))
    for name in ("intake", "sat_return", "drain", "rain"):  # the cumulative water ledger after exactly one step = the step's own column fluxes
        assert np.array_equal(getattr(a.state.water, name), getattr(b.state.water, name)), name


@pytest.mark.parametrize("scheme", SCHEMES)
def test_dry_and_wet_cells_recession_then_rain(scheme):
    """Wet cells recede (rain 0) then rain again: water conserved, no negative depth. Masked domains are in `test_masked.py` (the Stage A claim that masks are unsupported was wrong: its fixture put water on
    inactive cells, which is correctly refused)."""
    ev, st, *_r, vert, _o = make(scheme, surface=ph.plane(), saturation=0.5, depth=0.001)
    st = run(ev, st, 8, rate=0.0)
    assert (st.hydraulic.depth_m >= 0.0).all() and ev.audit(st)["water"]["closes"]
    st = run(ev, st, 8)
    assert (st.hydraulic.depth_m >= 0.0).all() and ev.audit(st)["water"]["closes"]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_rejected_trial_leaves_everything_unchanged(scheme):
    from maple_syrup.experimental_hydrology import HydraulicStepRejected

    ev, st, *_r, vert, _o = make(scheme, saturation=0.5, depth=0.003, rain_mm_h=300.0)
    st = run(ev, st, 3, rate=300.0 / 3.6e6)
    before = host_state_bytes(ev, st, vert)
    n_reg, steps = len(vert._registry), vert.stats.steps
    with pytest.raises(HydraulicStepRejected):
        ev.step(st, 300.0 / 3.6e6, 50.0)  # an absurd dt: CFL / Courant rejection of the SURFACE algorithm after the vertical stage ran
    assert host_state_bytes(ev, st, vert) == before and vert.stats.steps == steps
    assert len(vert._registry) == n_reg  # nothing registered by the rejected trial: the accepted owner is the same payload
    again = ev.step(st, 300.0 / 3.6e6, 0.2)  # the SAME state still steps
    assert again.state.t_s > st.t_s


@pytest.mark.parametrize("scheme", SCHEMES)
def test_native_finite_bed_exchange_conserves_sediment(scheme, backend):
    ev, st, bed, ctx, vert, _o = make(scheme, backend=backend, splash=True, depth=0.004, saturation=0.5)
    st = run(ev, st, 15)
    assert vert.stats.after_exchange_calls > 0 and vert.stats.touched_columns > 0
    audit = ev.audit(st)
    assert audit["sediment"]["closes"] and audit["water"]["closes"]
    assert float(np.asarray(st.sediment.pickup_cell).sum()) > 0.0


@pytest.mark.parametrize("scheme", SCHEMES)
def test_wet_interevent_day_uses_the_scheme_without_et_growth_during_rain(scheme):
    ev, st, *_r, vert, _o = make(scheme, saturation=0.5, depth=0.002)
    st = run(ev, st, 6)
    rt = ev._check_state(st)
    solver = rt.pond.solver
    assert solver.kind == scheme
    # during rain/recession E/T are exactly zero: the floating budget of the ordinary step has no evaporation term
    rain0 = float(st.water.rain.sum())
    out = ev.step(st, 0.0, 0.2)
    assert float(out.state.water.rain.sum()) == rain0
    assert not hasattr(solver, "last_day")  # only an accepted interevent fragment leaves a day record


@pytest.mark.parametrize("scheme", SCHEMES)
def test_scheme_and_vertical_identity_are_strict(scheme):
    ev, *_r = make(scheme)
    ev_li, *_ = make("local_inertial")
    assert ev.config_sha256 != ev_li.config_sha256
    other = "method5" if scheme == "implicit" else "implicit"
    assert ev.config_sha256 != make(other)[0].config_sha256
    assert "implicit" in repr(CONTROLS["implicit"]()).lower() or "method5" in repr(CONTROLS["method5"]()).lower()


@pytest.mark.parametrize("scheme", SCHEMES)
def test_unsupported_combinations_are_refused_not_downgraded(scheme):
    with pytest.raises(PondEventError):
        PondEventControl(hydraulic=CONTROLS[scheme](), bed_storage="windowed").validated()
    with pytest.raises(PondEventError):
        PondEventControl(backend="cuda", hydraulic=CONTROLS[scheme](), bed_storage="windowed").validated()
    PondEventControl(backend="cuda", hydraulic=CONTROLS[scheme]()).validated()  # Stage B: the CUDA control is valid (served by the CUDA solver on a device)
    ev, st, bed, ctx, vert, owner = make(scheme)
    # a CUDA control with a CPU (numpy) vertical is refused at construction: backends are never mixed or downgraded
    from dataclasses import replace as _replace
    with pytest.raises(PondEventError, match="share one backend"):
        PondEvent(ctx, None, ev.sediment, ev.schedule, ev._initial_topology, control=_replace(ev.control, backend="cuda"), floating_vertical=vert)
    # final integration: the opt-in donor limiter with a floating vertical is now ADMITTED on the Dense bed (CPU numpy/numba and CUDA, see tests/pond_donor_limiter); native Windowed + donor stays refused
    # (`pond_donor_limiter/test_final_gates.py`) and the typed surfaces cannot carry it
    donor_ev = PondEvent(ctx, None, ev.sediment, ev.schedule, ev._initial_topology, control=PondEventControl(hydraulic=HydraulicControl(friction_treatment="implicit_quadratic", limiter="donor")), floating_vertical=vert)
    assert donor_ev is not None and "router:donor" in vert._bound_kinds


def test_method5_refuses_actual_ponds_and_flats():
    flat = np.full((3, 4), 0.2)
    with pytest.raises(Exception) as err:
        make("method5", surface=flat)[0]._check_state(make("method5", surface=flat)[1])
    assert any(w in str(err.value).lower() for w in ("flat", "sink", "unsupported terrain"))
    z = ph.basin() - 0.08
    with pytest.raises(Exception) as err:
        ev, st, *_ = make("method5", surface=z, closed=True, depth=np.maximum(0.135 - z, 0.0), bottom="closed")
        ev._check_state(st)
    assert any(w in str(err.value).lower() for w in ("flat", "sink", "unsupported", "outlet", "descent"))


def test_numba_matches_numpy_for_both_schemes():
    pytest.importorskip("numba")
    for scheme in SCHEMES:
        a = make(scheme, backend="numpy", splash=True, depth=0.003)
        b = make(scheme, backend="numba", splash=True, depth=0.003)
        sa, sb = run(a[0], a[1], 6), run(b[0], b[1], 6)
        np.testing.assert_allclose(sa.hydraulic.depth_m, sb.hydraulic.depth_m, rtol=0, atol=1e-11)
        np.testing.assert_allclose(a[4].current_water(sa.hydraulic.soil_water_m), b[4].current_water(sb.hydraulic.soil_water_m), rtol=0, atol=1e-11)
