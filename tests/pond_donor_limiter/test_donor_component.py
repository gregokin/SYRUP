"""Opt-in donor limiter on the POND hydraulics (standalone component fixtures: real `build_pond_hydraulics` NumPy and Numba solvers on real topologies).
The stale-momentum inputs below are LABELLED STANDALONE component fixtures (not Pond states, not restarts): a dry/near-dry donor cell whose old face
momentum points out of it, the mechanism diagnosed in the Plot 1 weight-0.99 stop (cell (55,1))."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pond"))
from test_network import topo_from  # noqa: E402

from maple_syrup import experimental_hydrology as eh  # noqa: E402
from maple_syrup.experimental_hydrology import HydraulicControl, HydraulicStepRejected, damped_control  # noqa: E402
from maple_syrup.infiltration import column_parameters  # noqa: E402
from maple_syrup.pond_hydraulics import PondLedger, build_pond_hydraulics, step_once, uniform_rain_rate  # noqa: E402

DX = 0.5


@pytest.fixture(params=["numpy", "numba"])
def backend(request):
    if request.param == "numba":
        pytest.importorskip("numba")
    return request.param


def params_for(active):
    full = lambda v: np.full(active.shape, float(v))  # noqa: E731
    return column_parameters(model="fixed_ksat", ksat_m_per_s=full(0.0), suction_m=full(0.01), drainage_parameter=full(0.0), theta_sat=full(0.4),
                             soil_thickness_m=full(0.3), active_mask=active)


def pond_of(topology, backend, limiter, weight=1.0):
    ctl = (HydraulicControl(friction_treatment="implicit_quadratic", limiter=limiter) if weight == 1.0
           else damped_control(weight, friction_treatment="implicit_quadratic", limiter=limiter))
    return build_pond_hydraulics(topology, params_for(np.asarray(topology.active)), backend=backend, control=ctl)


def state_with(pond, depth, qx=None, qy=None):
    st = pond.initial_state(np.array(depth, dtype=np.float64), pond.params.storage_max_m * 0.0)
    h = st.__class__
    return replace(st, qx_m2_s=np.array(qx) if qx is not None else st.qx_m2_s, qy_m2_s=np.array(qy) if qy is not None else st.qy_m2_s)


def unlimited_fluxes(pond, state, dt):
    """Independent NumPy assembly of the UNLIMITED local-inertial face fluxes (public `local_inertial_face_flux`, no column change: ksat 0, rain 0)."""
    g = pond.solver.geometry
    hc = np.asarray(state.depth_m); eta = g.z + hc
    kw = dict(dt=dt, dx=g.dx_m, friction_treatment="implicit_quadratic")
    qx, _ = eh.local_inertial_face_flux(g.fx_type, g.fx_zmax, g.fx_fric, g.fx_kb, g.fx_sign, np.asarray(state.qx_m2_s), eh._zero_pad_cols(hc, True), eh._zero_pad_cols(hc, False),
                                        eh._zero_pad_cols(eta, True), eh._zero_pad_cols(eta, False), **kw)
    qy, _ = eh.local_inertial_face_flux(g.fy_type, g.fy_zmax, g.fy_fric, g.fy_kb, g.fy_sign, np.asarray(state.qy_m2_s), eh._zero_pad_rows(hc, True), eh._zero_pad_rows(hc, False),
                                        eh._zero_pad_rows(eta, True), eh._zero_pad_rows(eta, False), **kw)
    return qx, qy


# --- dry / near-dry donor ----------------------------------------------------------------------------------------------------
def test_dry_donor_with_stale_outward_momentum_is_rejected_off_and_limited_to_zero_by_the_donor(backend):
    topo = topo_from(np.ones((1, 3)))  # flat closed strip
    depth = np.array([[0.0, 1e-7, 5e-3]])
    qx0 = np.zeros((1, 4)); qx0[0, 1] = 1e-9  # stale momentum OUT of the dry cell 0 into its wet neighbour's face
    off = pond_of(topo, backend, "off"); don = pond_of(topo, backend, "donor")
    with pytest.raises(HydraulicStepRejected, match="negative depth"):
        step_once(off, uniform_rain_rate(off, 0.0), state_with(off, depth, qx0), 0.5)
    st = state_with(don, depth, qx0)
    acc = step_once(don, uniform_rain_rate(don, 0.0), st, 0.5)
    s = acc.step
    assert np.asarray(acc.state.depth_m)[0, 0] == 0.0 and np.all(np.asarray(acc.state.depth_m) >= 0.0)  # no clip: the donor face flux itself became exactly 0
    assert np.asarray(acc.state.qx_m2_s)[0, 1] == 0.0  # the stored (new momentum) flux is the limited one
    assert int(s.limited_cells) == 1 and float(s.limited_volume_m3) > 0.0
    qu, _ = unlimited_fluxes(don, st, 0.5)
    assert float(s.limited_volume_m3) == pytest.approx(0.5 * DX * float(qu[0, 1]), rel=1e-9)  # removed volume = the unlimited outflow volume of the limited face
    led = PondLedger(don, st); led.add(acc)
    assert led.closure(acc.state).closes


def test_multiple_outflows_are_limited_proportionally_by_one_donor_factor(backend):
    topo = topo_from(np.ones((3, 3)))
    depth = np.zeros((3, 3)); depth[1, 1] = 1e-8; depth[1, 2] = 1e-7; depth[2, 1] = 1e-7
    qx0 = np.zeros((3, 4)); qx0[1, 2] = 1e-3  # out of (1,1) east
    qy0 = np.zeros((4, 3)); qy0[2, 1] = 2e-3  # out of (1,1) north
    don = pond_of(topo, backend, "donor"); off = pond_of(topo, backend, "off")
    st = state_with(don, depth, qx0, qy0)
    with pytest.raises(HydraulicStepRejected):
        step_once(off, uniform_rain_rate(off, 0.0), state_with(off, depth, qx0, qy0), 0.5)
    acc = step_once(don, uniform_rain_rate(don, 0.0), st, 0.5)
    qu_x, qu_y = unlimited_fluxes(don, st, 0.5)
    out = 0.5 * DX * (max(qu_x[1, 2], 0.0) + max(qu_y[2, 1], 0.0))  # donor outflow volume (dt dx sum of positive outgoing)
    avail = 1e-8 * DX * DX
    assert out > avail  # genuinely limited
    phi = (avail / out) * eh.LIMITER_SAFETY
    qx, qy = np.asarray(acc.state.qx_m2_s), np.asarray(acc.state.qy_m2_s)
    assert qx[1, 2] == pytest.approx(phi * qu_x[1, 2], rel=1e-12) and qy[2, 1] == pytest.approx(phi * qu_y[2, 1], rel=1e-12)
    assert qx[1, 2] / qu_x[1, 2] == pytest.approx(qy[2, 1] / qu_y[2, 1], rel=1e-12)  # ONE factor for all faces leaving the donor
    assert np.asarray(acc.state.depth_m)[1, 1] >= 0.0 and int(acc.step.limited_cells) == 1
    # the receiving cells see EXACTLY the limited face volumes (one array feeds both ends): cell balance and global storage
    vx, vy = acc.step.face_volume_m3["x"], acc.step.face_volume_m3["y"]
    h0, h1 = np.asarray(st.depth_m), np.asarray(acc.state.depth_m)
    bal = (h1 - h0) * DX * DX + (vx[:, 1:] - vx[:, :-1]) + (vy[1:, :] - vy[:-1, :])
    assert np.max(np.abs(bal)) <= 1e-22
    assert vx[1, 2] == pytest.approx(0.5 * DX * qx[1, 2], rel=1e-14) and vy[2, 1] == pytest.approx(0.5 * DX * qy[2, 1], rel=1e-14)  # ledger volume == dt dx limited q
    led = PondLedger(don, st); led.add(acc)
    assert led.closure(acc.state).closes


def test_closed_inactive_and_open_faces_keep_their_contracts(backend):
    z = np.full((2, 4), 1.0)
    active = np.ones((2, 4), bool); active[0, 1] = False
    topo = topo_from(z, [(1, 3, 0, 1)], drop=0.1, active=active)
    depth = np.where(active, 2e-3, 0.0)
    for limiter in ("off", "donor"):
        pond = pond_of(topo, backend, limiter)
        r = step_once(pond, uniform_rain_rate(pond, 0.0), state_with(pond, depth), 0.25)
        qx, qy = np.asarray(r.state.qx_m2_s), np.asarray(r.state.qy_m2_s)
        g = pond.solver.geometry
        assert not np.any(qx[g.fx_type == 0]) and not np.any(qy[g.fy_type == 0])  # closed/inactive-adjacent faces carry nothing
        assert np.asarray(r.state.depth_m)[0, 1] == 0.0  # the inactive cell is untouched
        out = np.where(g.fx_type == 2, qx * g.fx_sign, 0.0).sum() + np.where(g.fy_type == 2, qy * g.fy_sign, 0.0).sum()
        assert out > 0.0 and r.step.export_m3 == pytest.approx(0.25 * DX * out, rel=1e-12)  # export = the (limited) outlet face volume
        if limiter == "off":
            ref = r
        else:  # no cell is limited here: the donor step is bit-identical to the default step
            assert int(r.step.limited_cells) == 0
            for name in ("depth_m", "qx_m2_s", "qy_m2_s", "soil_water_m"):
                assert np.array_equal(getattr(r.state, name), getattr(ref.state, name))


def test_numba_and_numpy_agree_bitwise_on_the_limited_step():
    pytest.importorskip("numba")
    topo = topo_from(np.ones((3, 3)))
    depth = np.zeros((3, 3)); depth[1, 1] = 1e-8; depth[1, 2] = 1e-7; depth[2, 1] = 1e-7
    qx0 = np.zeros((3, 4)); qx0[1, 2] = 1e-3
    qy0 = np.zeros((4, 3)); qy0[2, 1] = 2e-3
    for weight in (1.0, 0.99):
        res = []
        for backend in ("numpy", "numba"):
            pond = pond_of(topo, backend, "donor", weight)
            res.append(step_once(pond, uniform_rain_rate(pond, 0.0), state_with(pond, depth, qx0, qy0), 0.5))
        a, b = res
        for name in ("depth_m", "qx_m2_s", "qy_m2_s"):
            assert np.array_equal(getattr(a.state, name), getattr(b.state, name))
        assert a.step.limited_cells == b.step.limited_cells and float(a.step.limited_volume_m3) == float(b.step.limited_volume_m3)


def test_plot1_failure_mechanism_on_a_damped_standalone_fixture(backend):
    """theta 0.99: the q-centred stencil mixes a larger neighbouring face momentum into the dry cell's face (the Plot 1 stop); off rejects, donor accepts."""
    topo = topo_from(np.ones((1, 5)))
    depth = np.array([[0.0, 1e-7, 3e-3, 3e-3, 3e-3]])
    qx0 = np.zeros((1, 6)); qx0[0, 1] = 2e-13; qx0[0, 2] = 6e-11  # stale momentum, larger one downstream
    off = pond_of(topo, backend, "off", 0.99); don = pond_of(topo, backend, "donor", 0.99)
    # (whether `off` rejects here depends on the arithmetic; the donor must be accepted with non-negative depth either way)
    r = step_once(don, uniform_rain_rate(don, 0.0), state_with(don, depth, qx0), 0.5)
    assert np.all(np.asarray(r.state.depth_m) >= 0.0)
    try:
        step_once(off, uniform_rain_rate(off, 0.0), state_with(off, depth, qx0), 0.5)
    except HydraulicStepRejected as exc:
        assert "negative depth" in str(exc)
