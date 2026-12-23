"""Thin-slab capacity tolerance of the FLOATING porous column (2026-12-08).

Rule under test (`floating_soil_layers._validate_values` and the CUDA `maple_syrup_floating_prepare` kernel): a porous slab needs a finite nonnegative represented saturation capacity `sat = theta_sat * h`; the relative tolerance is the exact product
`tol = coef * sat`; a tolerance that underflows to exactly 0 is accepted as zero (strict represented capacity). A capacity that rounds to zero admits exactly zero water. Nothing is floored, snapped or clamped.

Every number here is SYNTHETIC and ILLUSTRATIVE (h = 1e-310 m, theta_sat = 0.45). These tests do not reproduce, and make no claim about, the seven cells flagged in the 5 cm fixed-bed run: the failing mass candidate of that run was not retained.

AUTHOR-WRITTEN, NOT EXECUTED by the author (source-only task). The Numba and CUDA cases skip when the backend is unavailable; the CUDA cases need CuPy and a device.
"""

from __future__ import annotations

import numpy as np
import pytest

from maple_syrup import floating_soil_layers as fl
from maple_syrup import subsurface as ss
from maple_syrup.conservation import volume_roundoff_bound_m3

TR, TF, TS, STRESS = 0.05, 0.25, 0.45, 0.20
TINY = 1e-310  # subnormal positive cover [m]: sat = 4.5e-311 is representable, coef * sat is not
EDGES = {1: np.array([0.0, 0.05]), 2: np.array([0.0, 0.05, 0.10])}
COEF = volume_roundoff_bound_m3(ss.LAYER_OPERATION_TERMS, 1.0)
SAT_TINY = TS * TINY
BOTTOMS = ("open", "closed", "open_through_base")
DIFFUSIVITIES = (0.0, 1.0e-6)
# cell 0: deeper than the profile; cell 1: partial normal cover; cell 2: subnormal cover; cell 3: fully exposed base
DEPTH = np.array([0.2, 0.03, TINY, 0.0])
I_FULL, I_PART, I_TINY, I_ROCK = 0, 1, 2, 3
BIG = lambda: 1 << 40  # noqa: E731 - host available-bytes reader of the CPU backends (the CUDA cases use the real device reader)


# ---- backend plumbing ----------------------------------------------------------------------------------------------------------------------------------
def _cupy():
    try:
        from maple_syrup import floating_soil_layers_cuda as fcu

        return fcu._rc().require_cuda()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"CUDA backend unavailable ({type(exc).__name__}: {exc})")


def _need(backend: str) -> None:
    if backend == "numba":
        pytest.importorskip("numba")
    elif backend == "cuda":
        _cupy()


def _ns(backend: str, a: np.ndarray):
    a = np.ascontiguousarray(a)
    return _cupy().asarray(a) if backend == "cuda" else a


def _host(a) -> np.ndarray:
    return np.asarray(a.get() if hasattr(a, "get") else a)


def _q(backend: str) -> dict:
    return {} if backend == "cuda" else {"available_bytes_fn": BIG}


def _column(backend: str, n_layers: int, bottom: str, diffusivity: float, depth: np.ndarray = DEPTH):
    depth = np.ascontiguousarray(depth, dtype=np.float64)
    return fl.prepare_floating_column(EDGES[n_layers].copy(), theta_residual=TR, theta_field_capacity=TF, theta_saturation=TS, diffusivity_m2_s=diffusivity, theta_evaporation_stress=STRESS,
                                      bottom_drainage=bottom, soil_depth_m=_ns(backend, depth), active_mask=_ns(backend, np.ones(depth.shape[0], dtype=np.bool_)), cell_area_m2=1.0, backend=backend, **_q(backend))


def _view(backend: str, parent, depth: np.ndarray):
    return fl.floating_geometry_view(parent, _ns(backend, np.ascontiguousarray(depth, dtype=np.float64)), **_q(backend))


def _water(n_layers: int, top_row, n_cells: int = 4) -> np.ndarray:
    w = np.zeros((n_layers, n_cells))
    w[0] = top_row
    return w


def _step(backend: str, column, state, added: np.ndarray):
    n = column.n_cells
    return fl.floating_step(column, state, 60.0, added_water_m=_ns(backend, added), potential_evaporation_m_s=_ns(backend, np.zeros(n)), **_q(backend))


# ---- 1. the arithmetic premise (pure IEEE-754; no model code) ---------------------------------------------------------------------------------------------
def test_premise_tiny_capacity_is_representable_but_its_relative_tolerance_underflows():
    assert 0.0 < SAT_TINY < np.finfo(np.float64).tiny  # a subnormal, positive, representable capacity
    tol = COEF * SAT_TINY
    assert tol == 0.0  # the exact product underflows to zero ...
    assert not (SAT_TINY + tol > SAT_TINY)  # ... so the former "resolvable" condition could not hold


def test_premise_normal_capacity_keeps_a_positive_resolvable_tolerance():
    for h in (1e-300, 1e-200, 1e-12, 1e-6, 0.03, 0.05, 1.0, 50.0):
        for theta in (0.05, TS, 1.0):
            sat = theta * h
            tol = COEF * sat
            assert tol > 0.0 and sat + tol > sat  # old and new predicates agree: nothing changes for representable arithmetic


def test_premise_only_an_exactly_zero_tolerance_is_newly_admitted():
    """Over subnormal capacities (integer multiples of the smallest subnormal) a NON-zero product is always resolvable, so the new predicate differs from the old one exactly where `tol == 0`."""
    unit = np.nextafter(0.0, 1.0)
    for k in (1, 2, 3, 9, 1 << 10, 1 << 30, (1 << 46) - 1, 1 << 46, (1 << 46) + 1, 1 << 47, (1 << 48) + 5, 1 << 50, (1 << 52) - 1):
        sat = k * unit
        tol = COEF * sat
        assert np.isfinite(sat) and sat > 0.0 and tol >= 0.0
        assert (tol == 0.0) or (sat + tol > sat)
        assert (tol == 0.0) != (sat + tol > sat)


# ---- 2. preparation: normal / tiny / zero actual capacity; legacy and opt-in lower boundaries; zero and non-zero constant diffusion --------------------------
@pytest.mark.parametrize("backend", ["numpy", "numba", "cuda"])
@pytest.mark.parametrize("n_layers", [1, 2])
@pytest.mark.parametrize("bottom", BOTTOMS)
@pytest.mark.parametrize("diffusivity", DIFFUSIVITIES)
def test_prepare_accepts_normal_tiny_and_rock_cells_and_keeps_the_boundary_flags(backend, n_layers, bottom, diffusivity):
    _need(backend)
    col = _column(backend, n_layers, bottom, diffusivity)
    assert col.bottom_drainage == bottom and col.n_cells == 4
    flags = _host(col._maps["bottom_open"]).astype(bool)
    expected = {"open": [True, False, False, False], "closed": [False] * 4, "open_through_base": [True, True, True, False]}[bottom]
    assert flags.tolist() == expected  # "open": D > H only; "open_through_base": any positive cover (the subnormal cover included), exposed base closed
    assert np.array_equal(_host(col._maps["soil_depth"]), DEPTH)  # the depth is stored bit for bit: nothing snapped to 0 or to a floor


@pytest.mark.parametrize("backend", ["numpy", "numba", "cuda"])
@pytest.mark.parametrize("bottom", BOTTOMS)
def test_prepare_keeps_underflowed_capacity_and_admits_exactly_zero_water(backend, bottom):
    _need(backend)
    h = float(np.nextafter(0.0, 1.0))  # the smallest positive cover: theta_sat * h rounds to exactly 0
    assert h > 0.0 and TS * h == 0.0
    col = _column(backend, 2, bottom, 0.0, np.array([0.2, 0.03, h, 0.0]))
    assert _host(col._maps["soil_depth"])[I_TINY] == h
    zero = _water(2, [0.0, 0.0, 0.0, 0.0])
    for state_factory in (fl.floating_initial_state, fl.floating_continued_state):
        state = state_factory(col, _ns(backend, zero))
        assert _host(state.water_m)[0, I_TINY] == 0.0
        positive = zero.copy()
        positive[0, I_TINY] = h
        with pytest.raises(fl.FloatingSoilError):
            state_factory(col, _ns(backend, positive))


@pytest.mark.parametrize("backend", ["numpy", "cuda"])
def test_geometry_view_accepts_the_tiny_cover(backend):
    """The CUDA view runs the resident prepare kernel on the new depth (the path that raised FL_BAD_DERIVED); the NumPy view never ran the derived check and is unchanged."""
    _need(backend)
    parent = _column(backend, 2, "open_through_base", 0.0, np.array([0.2, 0.03, 0.03, 0.03]))
    view = _view(backend, parent, DEPTH)
    assert np.array_equal(_host(view._maps["soil_depth"]), DEPTH)
    assert _host(view._maps["bottom_open"]).astype(bool).tolist() == [True, True, True, False]


def test_cuda_geometry_view_admits_exactly_zero_water_at_rounded_zero_capacity():
    _need("cuda")
    parent = _column("cuda", 2, "open_through_base", 0.0, np.array([0.2, 0.03, 0.03, 0.03]))
    view = _view("cuda", parent, np.array([0.2, 0.03, float(np.nextafter(0.0, 1.0)), 0.0]))
    zero = np.zeros((2, 4))
    fl.floating_initial_state(view, _ns("cuda", zero))
    positive = zero.copy()
    positive[0, I_TINY] = float(np.nextafter(0.0, 1.0))
    with pytest.raises(fl.FloatingSoilError):
        fl.floating_continued_state(view, _ns("cuda", positive))


def test_rendered_cuda_source_carries_the_same_predicate_as_numpy():
    """Host-only text check (no device): the capacity guard is kept, the zero-tolerance alternative is present, and the former unconditional resolvability test is gone."""
    from maple_syrup import subsurface_cuda_floating as cf

    src = cf.render_resident_source()
    assert "isfinite(sat_m) && sat_m >= 0.0 && isfinite(tol) && (tol == 0.0 || (sat_m + tol) > sat_m)" in src
    assert "isfinite(tol) && (sat_m + tol) > sat_m)" not in src
    assert "const double tol = coef * sat_m;" in src  # the tolerance is still the exact product: no epsilon or floor
    assert "else if (!(wl <= sat + coef * sat)) f |= FL_ST_CAP;" in src  # the continued-state capacity check is unchanged


# ---- 3. states: the unchanged `W <= sat + tol` check; a zero tolerance is the strict represented capacity ---------------------------------------------------
@pytest.mark.parametrize("backend", ["numpy", "numba", "cuda"])
@pytest.mark.parametrize("n_layers", [1, 2])
def test_tiny_cell_state_capacity_is_strict(backend, n_layers):
    _need(backend)
    col = _column(backend, n_layers, "closed", 0.0)
    above = float(np.nextafter(SAT_TINY, 1.0))  # ONE subnormal step above the represented capacity
    fl.floating_continued_state(col, _ns(backend, _water(n_layers, [0.0, 0.0, SAT_TINY, 0.0])))  # exactly full is legal for a continued state
    with pytest.raises(fl.FloatingSoilError):
        fl.floating_continued_state(col, _ns(backend, _water(n_layers, [0.0, 0.0, above, 0.0])))
    with pytest.raises(fl.FloatingSoilError):
        fl.floating_continued_state(col, _ns(backend, _water(n_layers, [0.0, 0.0, 1.0e-3, 0.0])))  # ordinary water far above the tiny capacity
    fl.floating_initial_state(col, _ns(backend, _water(n_layers, [0.0, 0.0, 2.0e-311, 0.0])))  # strictly unsaturated
    with pytest.raises(fl.FloatingSoilError):
        fl.floating_initial_state(col, _ns(backend, _water(n_layers, [0.0, 0.0, SAT_TINY, 0.0])))  # the initial state stays strictly below saturation


@pytest.mark.parametrize("backend", ["numpy", "numba", "cuda"])
def test_normal_cell_state_capacity_keeps_its_relative_tolerance(backend):
    _need(backend)
    col = _column(backend, 2, "closed", 0.0)
    sat = TS * 0.03
    tol = COEF * sat
    assert tol > 0.0
    fl.floating_continued_state(col, _ns(backend, _water(2, [0.0, sat + tol, 0.0, 0.0])))
    with pytest.raises(fl.FloatingSoilError):
        fl.floating_continued_state(col, _ns(backend, _water(2, [0.0, float(np.nextafter(sat + tol, 1.0)), 0.0, 0.0])))
    with pytest.raises(fl.FloatingSoilError):
        fl.floating_continued_state(col, _ns(backend, _water(2, [0.0, 0.0, 0.0, 1.0e-6])))  # a rock slot must hold exactly 0


# ---- 4. the step on a tiny cover -----------------------------------------------------------------------------------------------------------------------------
def _step_cases():
    """All supported backends must accept inert tiny/rock interfaces, including zero diffusion."""
    out = []
    for backend in ("numpy", "numba", "cuda"):
        for n_layers in ((2,) if backend == "cuda" else (1, 2)):
            for diffusivity in DIFFUSIVITIES:
                out.append((backend, n_layers, diffusivity))
    return out


def _check_step(col, w_in: np.ndarray, res, bottom: str) -> np.ndarray:
    w_out = _host(res.state.water_m)
    assert np.all(np.isfinite(w_out)) and np.all(w_out >= 0.0)
    assert 0.0 <= w_out[0, I_TINY] <= SAT_TINY  # the strict represented capacity
    assert np.all(w_out[:, I_ROCK] == 0.0)
    assert abs(res.budget.residual_m3) <= res.budget.bound_m3
    return w_out


@pytest.mark.parametrize("backend,n_layers,diffusivity", _step_cases())
@pytest.mark.parametrize("bottom", BOTTOMS)
def test_step_holds_water_below_field_capacity_in_the_tiny_cell(backend, n_layers, diffusivity, bottom):
    _need(backend)
    col = _column(backend, n_layers, bottom, diffusivity)
    w_in = _water(n_layers, [0.2 * 0.05, 0.2 * 0.03, 2.0e-311, 0.0])  # theta 0.2 < field capacity everywhere: nothing has a reason to move in the tiny cell
    res = _step(backend, col, fl.floating_initial_state(col, _ns(backend, w_in)), np.zeros((n_layers, 4)))
    w_out = _check_step(col, w_in, res, bottom)
    assert w_out[0, I_TINY] == w_in[0, I_TINY]  # held bit for bit: no snapping of the subnormal inventory
    assert _host(res.drainage_m)[I_TINY] == 0.0 and _host(res.surface_return_m)[I_TINY] == 0.0 and _host(res.evaporation_m)[I_TINY] == 0.0


@pytest.mark.parametrize("backend,n_layers,diffusivity", _step_cases())
@pytest.mark.parametrize("bottom", BOTTOMS)
def test_step_drains_the_excess_above_field_capacity_only_through_an_open_base(backend, n_layers, diffusivity, bottom):
    _need(backend)
    col = _column(backend, n_layers, bottom, diffusivity)
    w_in = _water(n_layers, [0.2 * 0.05, 0.2 * 0.03, 4.0e-311, 0.0])  # tiny cell: theta 0.4, between field capacity (2.5e-311 m) and saturation (4.5e-311 m)
    res = _step(backend, col, fl.floating_initial_state(col, _ns(backend, w_in)), np.zeros((n_layers, 4)))
    w_out = _check_step(col, w_in, res, bottom)
    drained = _host(res.drainage_m)[I_TINY]
    if bottom == "open_through_base":  # the unchanged cascade exports exactly the excess above the ACTUAL field capacity (subnormal arithmetic is exact)
        assert drained > 0.0 and w_out[0, I_TINY] == TF * TINY
    else:  # "closed", and "open" below the profile depth (D <= H is closed rock): nothing leaves
        assert drained == 0.0 and w_out[0, I_TINY] == w_in[0, I_TINY]
    assert w_out[0, I_TINY] + drained == w_in[0, I_TINY]  # every unit of the subnormal inventory is accounted for, exactly


@pytest.mark.parametrize("backend,n_layers,diffusivity", _step_cases())
@pytest.mark.parametrize("bottom", BOTTOMS)
def test_step_returns_added_water_the_tiny_cell_cannot_hold(backend, n_layers, diffusivity, bottom):
    _need(backend)
    col = _column(backend, n_layers, bottom, diffusivity)
    w_in = _water(n_layers, [0.2 * 0.05, 0.2 * 0.03, 2.0e-311, 0.0])
    added = _water(n_layers, [0.0, 0.0, 1.0e-3, 0.0])  # ordinary rain depth onto a cover that can hold 4.5e-311 m
    res = _step(backend, col, fl.floating_initial_state(col, _ns(backend, w_in)), added)
    _check_step(col, w_in, res, bottom)
    out = _host(res.surface_return_m)[I_TINY] + _host(res.drainage_m)[I_TINY]
    assert out == pytest.approx(1.0e-3, rel=1e-12)  # the water above the represented capacity is returned/exported, never stored and never deleted beyond FP64 roundoff


@pytest.mark.parametrize("bottom", BOTTOMS)
def test_numpy_reference_two_layer_zero_diffusivity_step_has_exactly_zero_exchange(bottom):
    """A rock interface cannot exchange water even when the other layer's inverse overflows."""
    col = _column("numpy", 2, bottom, 0.0)
    w_in = _water(2, [0.2 * 0.05, 0.2 * 0.03, 2.0e-311, 0.0])
    state = fl.floating_initial_state(col, w_in)
    res = _step("numpy", col, state, np.zeros((2, 4)))
    _check_step(col, w_in, res, bottom)
    assert np.all(res.diffusion_m == 0.0)


@pytest.mark.parametrize("backend", ["numba", "cuda"])
@pytest.mark.parametrize("n_layers,diffusivity", [(1, 0.0), (1, 1.0e-6), (2, 0.0), (2, 1.0e-6)])
@pytest.mark.parametrize("bottom", BOTTOMS)
def test_compiled_step_matches_the_numpy_reference(backend, n_layers, diffusivity, bottom):
    if backend == "cuda" and n_layers == 1:
        pytest.skip("the CUDA cases use the production two-layer shape")
    _need(backend)
    w_in = _water(n_layers, [0.3 * 0.05, 0.3 * 0.03, 4.0e-311, 0.0])
    outs = []
    for b in ("numpy", backend):
        col = _column(b, n_layers, bottom, diffusivity)
        res = _step(b, col, fl.floating_initial_state(col, _ns(b, w_in)), np.zeros((n_layers, 4)))
        outs.append((_host(res.state.water_m), _host(res.drainage_m), _host(res.surface_return_m)))
    for ref, got in zip(outs[0], outs[1]):
        assert np.allclose(got, ref, rtol=2e-12, atol=1e-14)  # the declared backend agreement bound
        assert got[..., I_TINY].tolist() == ref[..., I_TINY].tolist()  # the tiny cell (no exchange, exact subnormal arithmetic) bit for bit


# ---- 5. zero-time reconciliation onto a tiny cover (the stage that was blocked) -----------------------------------------------------------------------------
OLD_DEPTH = np.array([0.2, 0.03, 0.03, 0.03])
W_OLD_TOP = [0.2 * 0.05, 0.2 * 0.03, 0.3 * 0.03, 0.3 * 0.03]


@pytest.mark.parametrize("backend", ["numpy", "numba", "cuda"])
@pytest.mark.parametrize("n_layers", [1, 2])
@pytest.mark.parametrize("bottom", BOTTOMS)
@pytest.mark.parametrize("diffusivity", DIFFUSIVITIES)
def test_reconcile_moves_the_inventory_of_a_cell_that_became_tiny(backend, n_layers, bottom, diffusivity):
    if backend == "cuda" and n_layers == 1:
        pytest.skip("the CUDA cases use the production two-layer shape")
    _need(backend)
    old = _column(backend, n_layers, bottom, diffusivity, OLD_DEPTH)
    new = _column(backend, n_layers, bottom, diffusivity, DEPTH)  # cell 2 -> subnormal cover, cell 3 -> fully exposed base
    w_old = _water(n_layers, W_OLD_TOP)
    cand = fl.reconcile_floating(old, fl.floating_initial_state(old, _ns(backend, w_old)), new, **_q(backend))
    w_new, surf, exp_ = _host(cand.state.water_m), _host(cand.surface_return_m), _host(cand.bottom_export_m)
    r = cand.receipt
    assert abs(r.residual_m3) <= r.bound_m3
    assert np.all(np.isfinite(w_new)) and np.all(w_new >= 0.0)
    assert 0.0 <= w_new[0, I_TINY] <= SAT_TINY and np.all(w_new[1:, I_TINY] == 0.0)
    assert np.all(w_new[:, I_ROCK] == 0.0)
    moved = w_old[0, I_TINY]
    if bottom == "open_through_base":  # positive cover: the excess above the NEW field capacity is exported once through the base
        assert exp_[I_TINY] == pytest.approx(moved, rel=1e-12) and surf[I_TINY] == 0.0
    else:  # closed flag: the excess above the NEW saturation returns to the surface
        assert surf[I_TINY] == pytest.approx(moved, rel=1e-12) and exp_[I_TINY] == 0.0
    assert surf[I_ROCK] == w_old[0, I_ROCK] and exp_[I_ROCK] == 0.0  # a fully exposed cell has the closed flag in every mode
    assert w_new[0, I_FULL] == w_old[0, I_FULL]  # an unchanged cell below field capacity is untouched


@pytest.mark.parametrize("backend", ["numpy", "cuda"])
@pytest.mark.parametrize("bottom", BOTTOMS)
def test_selected_reconcile_onto_a_tiny_geometry_view(backend, bottom):
    """The shape of the blocked production call: a geometry VIEW of the same prepared root whose selected column became tiny."""
    _need(backend)
    old = _column(backend, 2, bottom, 0.0, OLD_DEPTH)
    new = _view(backend, old, np.array([0.2, 0.03, TINY, 0.03]))
    w_old = _water(2, W_OLD_TOP)
    mask = np.array([False, False, True, False])
    cand = fl.reconcile_floating_selected(old, fl.floating_initial_state(old, _ns(backend, w_old)), new, _ns(backend, mask), **_q(backend))
    w_new, surf, exp_ = _host(cand.state.water_m), _host(cand.surface_return_m), _host(cand.bottom_export_m)
    r = cand.receipt
    assert r.n_selected == 1 and abs(r.residual_m3) <= r.bound_m3
    assert np.array_equal(w_new[:, ~mask], w_old[:, ~mask])  # every unselected cell bit for bit
    assert np.all(surf[~mask] == 0.0) and np.all(exp_[~mask] == 0.0)
    assert 0.0 <= w_new[0, I_TINY] <= SAT_TINY and w_new[1, I_TINY] == 0.0
    assert surf[I_TINY] + exp_[I_TINY] == pytest.approx(w_old[0, I_TINY], rel=1e-12)
    assert (exp_[I_TINY] > 0.0) == (bottom == "open_through_base")


@pytest.mark.parametrize("backend", ["numpy", "numba", "cuda"])
def test_reconcile_refuses_an_old_state_above_its_own_tiny_capacity(backend):
    """The parent must be valid for ITS owner: a state object that claims more water than the old tiny capacity cannot even be constructed, so reconciliation never sees it."""
    _need(backend)
    old = _column(backend, 2, "closed", 0.0)
    with pytest.raises(fl.FloatingSoilError):
        fl.floating_continued_state(old, _ns(backend, _water(2, [0.0, 0.0, float(np.nextafter(SAT_TINY, 1.0)), 0.0])))
