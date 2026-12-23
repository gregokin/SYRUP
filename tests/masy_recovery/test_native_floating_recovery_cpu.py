"""N1 CPU tests of `native_floating_soil.initialize_native_floating_soil_from_saved_state` (numpy and numba owners) on an ACTUAL native MAPLE bed. Authored without execution; Root runs them.

The seed W is REAL native water: the inventory of a genuine cold-initialized owner on the same bed, made spatially variable (factors in [0.5, 1]; one active porous slot raised to EXACT saturation capacity, which the
initial-state policy refuses and an accepted continued state allows). J / I are authored spatially variable positive finite vectors. No backend or physical law is mocked.
"""
from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest

import recovery_harness as rh

nfs = pytest.importorskip("maple_syrup.native_floating_soil")
from maple_syrup import floating_matrix_infiltration as fm  # noqa: E402
from maple_syrup import floating_pond as fp  # noqa: E402
from maple_syrup import floating_soil_layers as fsl  # noqa: E402
from maple_syrup import subsurface as ss  # noqa: E402

REFUSALS = (ss.SubsurfaceError, ss.SubsurfaceMemoryError)
T_S = rh.ACCEPTED_T_S


@pytest.fixture(scope="module")
def native():
    return rh.native_cpu_bed()


@pytest.fixture(scope="module", params=["numpy", "numba"])
def seed(request, native):
    """`(native_bed, config, cold_owner, W, J, I)`: the genuine cold owner stays CURRENT for the whole module (the recovery never touches another owner)."""
    backend = request.param
    if backend == "numba":
        pytest.importorskip("numba")
    nb = native[0]
    cfg = rh.uniform_config(nb, backend)
    cold = nfs.initialize_native_floating_soil(nb, cfg, initial_relative_saturation=0.6, available_bytes_fn=rh.big_reader)
    n = cold.column.n_cells
    factor, wetting, intake = rh.spatial_factors(n)
    water = np.ascontiguousarray(np.asarray(cold.state.water_m) * factor[None, :])
    active = np.asarray(cold.column._maps["active"])
    h0 = fsl.porous_thickness(cold.column, 0)
    full = np.flatnonzero(active & (h0 > 0.0))
    if full.size:  # EXACT capacity of one active porous slot (the validator's own expression `theta_sat * h`): legal for an accepted state only
        water[0, full[0]] = rh.THETA_SAT * h0[full[0]]
    return nb, cfg, cold, water, wetting, intake


def _recover(seed, **kw):
    nb, cfg, _cold, water, wetting, intake = seed
    args = dict(water_m=water, wetting_m=wetting, cumulative_intake_m=intake, t_s=T_S, available_bytes_fn=rh.big_reader)
    args.update(kw)
    return nfs.initialize_native_floating_soil_from_saved_state(nb, cfg, **args)


def test_recovered_owner_is_genuine_current_and_bitwise(seed):
    _nb, cfg, cold, water, wetting, intake = seed
    w0, j0, i0 = rh.bits(water), rh.bits(wetting), rh.bits(intake)
    before = rh.current_owner_count()
    owner = _recover(seed)
    assert type(owner) is nfs.NativeFloatingSoil and owner in nfs._MINTED_INSTANCES and owner.is_current
    assert owner.config is cfg and cold.is_current  # another owner is never touched
    assert rh.current_owner_count() == before + 1  # exactly ONE new current authority: the temporary cold owner is retired
    assert rh.bits(owner.state.water_m) == w0 and rh.bits(owner.matrix_history.wetting_m) == j0 and rh.bits(owner.matrix_history.cumulative_intake_m) == i0
    assert float(owner.state.t_s).hex() == T_S.hex() == "0x1.0b8e666666664p+14"
    assert (rh.bits(water), rh.bits(wetting), rh.bits(intake)) == (w0, j0, i0)  # the saved arrays are never written
    assert not np.shares_memory(owner.state.water_m, water) and not np.shares_memory(owner.matrix_history.wetting_m, wetting)
    assert not np.shares_memory(owner.matrix_history.cumulative_intake_m, intake)
    assert owner.state.column_sha256 == owner.column.sha256 and owner.matrix_history.operator_sha256 == owner.matrix_op.sha256
    assert type(owner.state) is fsl.FloatingSoilState and type(owner.matrix_history) is fm.FloatingMatrixHistory
    assert float(fsl.floating_storage_m3(owner.column, owner.state)) > 0.0


def test_later_change_of_saved_arrays_does_not_reach_the_owner(seed):
    _nb, _cfg, _cold, water, wetting, intake = seed
    w, j, i = water.copy(), wetting.copy(), intake.copy()
    owner = _recover(seed, water_m=w, wetting_m=j, cumulative_intake_m=i)
    w[:] = 0.0
    j[:] = 7.0
    i[:] = 9.0
    assert rh.bits(owner.state.water_m) == rh.bits(water) and rh.bits(owner.matrix_history.wetting_m) == rh.bits(wetting)
    assert rh.bits(owner.matrix_history.cumulative_intake_m) == rh.bits(intake)
    assert not owner.matrix_history.wetting_m.flags.writeable and not owner.matrix_history.cumulative_intake_m.flags.writeable


def test_property_context_is_the_native_initialization(seed):
    """Same bed, same config: the recovered property context must be bit for bit what the unchanged cold initialization derives (witness, canonical D, FC/SAT maps, Ks, column and operator identity)."""
    _nb, _cfg, cold, _w, _j, _i = seed
    owner = _recover(seed)
    assert owner.binding.source_witness == cold.binding.source_witness
    assert owner.column.sha256 == cold.column.sha256 and owner.matrix_op.sha256 == cold.matrix_op.sha256
    assert rh.bits(owner.depth_m) == rh.bits(cold.depth_m) and not owner.depth_m.flags.writeable
    assert (owner.ks_m_s is None) == (cold.ks_m_s is None)
    if cold.ks_m_s is not None:
        assert rh.bits(owner.ks_m_s) == rh.bits(cold.ks_m_s)
    for name in ("theta_field_capacity", "theta_saturation", "soil_depth", "active", "edges"):
        assert rh.bits(owner.column._maps[name]) == rh.bits(cold.column._maps[name])
    assert fm.verify_operator_identity(owner.matrix_op)


def test_recovery_is_a_new_context_epoch_not_a_checkpoint(seed):
    _nb, cfg, cold, _w, _j, _i = seed
    a, b = _recover(seed), _recover(seed)
    for owner in (a, b):
        assert owner.generation == 0 and owner.receipts == () and dict(owner.totals) == {"refreshes": 0, "cells_refreshed": 0, "surface_return_m3": 0.0, "bottom_export_m3": 0.0}
        rec = nfs.native_recovery_record(owner)
        assert rec["schema"] == nfs.RECOVERY_SCHEMA and rec["kind"] == nfs.RECOVERY_KIND == "legacy_physical_recovery"
        assert rec["verified_checkpoint"] is False and rec["context_epoch"] == "new" and rec["generation"] == 0
        assert rec["t_s_hex"] == T_S.hex() and rec["config_sha256"] == cfg.sha256 and rec["source_witness"] == owner.binding.source_witness
        assert rec["column_sha256"] == owner.column.sha256 and rec["backend"] == cfg.backend and rec["device_id"] is None and rec["lineage"] == owner.binding.lineage
        with pytest.raises(TypeError):
            rec["verified_checkpoint"] = True  # sealed
    assert len({a.binding.lineage, b.binding.lineage, cold.binding.lineage}) == 3 and a.binding.token != b.binding.token
    assert a._authority is not b._authority and a._authority is not cold._authority
    assert nfs.native_recovery_record(cold) is None and nfs.native_recovery_record(object()) is None


def test_capability_guards_and_old_initializer_are_intact(seed):
    nb, cfg, _cold, _w, _j, _i = seed
    owner = _recover(seed)
    with pytest.raises(nfs.NativeFloatingError):
        copy.copy(owner)
    with pytest.raises(nfs.NativeFloatingError):
        copy.deepcopy(owner)
    with pytest.raises(nfs.NativeFloatingError):
        dataclasses.replace(owner, state=owner.state)  # no direct construction / replacement of a minted owner
    assert nfs.native_recovery_record(owner) is not None
    with pytest.raises(nfs.NativeFloatingError):  # the cold initializer keeps its strictly unsaturated policy
        nfs.initialize_native_floating_soil(nb, cfg, initial_relative_saturation=1.0, available_bytes_fn=rh.big_reader)


def test_recovered_owner_runs_the_native_refresh_transaction(seed):
    """A genuine CURRENT owner: the unchanged staged refresh proves the bed against its witness (zero dirty), and adoption carries W/J/I bit for bit; the successor is no longer labelled a recovery."""
    nb, _cfg, _cold, water, wetting, intake = seed
    owner = _recover(seed)
    cand = nfs.stage_native_refresh(owner, nb, nb, mode="properties", available_bytes_fn=rh.big_reader)
    assert cand.n_dirty == 0 and cand.reconciled is False and cand.receipt is None
    new = nfs.adopt_native_refresh(owner, cand)
    assert new.is_current and not owner.is_current and new.generation == 1
    assert rh.bits(new.state.water_m) == rh.bits(water) and float(new.state.t_s).hex() == T_S.hex()
    assert rh.bits(new.matrix_history.wetting_m) == rh.bits(wetting) and rh.bits(new.matrix_history.cumulative_intake_m) == rh.bits(intake)
    assert nfs.native_recovery_record(new) is None
    with pytest.raises(nfs.NativeStaleError):
        nfs.stage_native_refresh(owner, nb, nb, available_bytes_fn=rh.big_reader)


def test_recovered_owner_feeds_the_floating_vertical(seed):
    owner = _recover(seed)
    vert = fp.FloatingPondVertical(owner, available_bytes_fn=rh.big_reader)
    held = vert.held_template()
    assert held.source_witness == owner.binding.source_witness and held.generation == 0 and held.column is owner.column
    assert vert._initial.state is owner.state and vert._initial.history is owner.matrix_history
    nfs.retire_native_owner_to_lineage(owner)  # the ordinary public release still applies
    assert not owner.is_current


def _over_capacity(seed):
    _nb, _cfg, cold, water, _j, _i = seed
    active = np.asarray(cold.column._maps["active"])
    h0 = fsl.porous_thickness(cold.column, 0)
    cells = np.flatnonzero(active & (h0 > 0.0))
    if not cells.size:
        pytest.skip("the case has no active porous layer-0 slot")
    bad = water.copy()
    bad[0, cells[-1]] = 1.5 * rh.THETA_SAT * h0[cells[-1]]
    return bad


def _rock_water(seed):
    _nb, _cfg, cold, water, _j, _i = seed
    active = np.asarray(cold.column._maps["active"])
    last = cold.column.n_layers - 1
    cells = np.flatnonzero(active & (fsl.porous_thickness(cold.column, last) == 0.0))
    if not cells.size:
        pytest.skip("every active column of this case is deeper than the profile: no rock slot exists")
    bad = water.copy()
    bad[last, cells[0]] = 1.0e-6
    return bad


def _changed(base, fn):
    out = base.copy()
    fn(out)
    return out


REFUSED = {
    "water_wrong_shape": lambda s: dict(water_m=np.ascontiguousarray(s[3][:, :-1])),
    "water_one_layer_short": lambda s: dict(water_m=np.ascontiguousarray(s[3][:-1])),
    "water_float32": lambda s: dict(water_m=s[3].astype(np.float32)),
    "water_fortran_order": lambda s: dict(water_m=np.asfortranarray(s[3])),
    "water_list": lambda s: dict(water_m=s[3].tolist()),
    "water_negative": lambda s: dict(water_m=_changed(s[3], lambda a: a.__setitem__((0, 0), -1.0e-9))),
    "water_nan": lambda s: dict(water_m=_changed(s[3], lambda a: a.__setitem__((0, 0), np.nan))),
    "water_inf": lambda s: dict(water_m=_changed(s[3], lambda a: a.__setitem__((0, 0), np.inf))),
    "water_above_capacity": lambda s: dict(water_m=_over_capacity(s)),
    "water_in_rock_slot": lambda s: dict(water_m=_rock_water(s)),
    "wetting_scalar": lambda s: dict(wetting_m=1.0e-3),
    "wetting_wrong_shape": lambda s: dict(wetting_m=np.ascontiguousarray(s[4][:-1])),
    "wetting_strided": lambda s: dict(wetting_m=np.repeat(s[4], 2)[::2]),
    "wetting_negative": lambda s: dict(wetting_m=_changed(s[4], lambda a: a.__setitem__(0, -1.0e-12))),
    "wetting_nan": lambda s: dict(wetting_m=_changed(s[4], lambda a: a.__setitem__(0, np.nan))),
    "intake_scalar": lambda s: dict(cumulative_intake_m=0.0),
    "intake_int_dtype": lambda s: dict(cumulative_intake_m=np.zeros(s[5].shape, dtype=np.int64)),
    "intake_negative": lambda s: dict(cumulative_intake_m=_changed(s[5], lambda a: a.__setitem__(-1, -1.0))),
    "intake_inf": lambda s: dict(cumulative_intake_m=_changed(s[5], lambda a: a.__setitem__(-1, np.inf))),
    "clock_int": lambda s: dict(t_s=68578),
    "clock_bool": lambda s: dict(t_s=True),
    "clock_negative": lambda s: dict(t_s=-1.0),
    "clock_nan": lambda s: dict(t_s=float("nan")),
    "clock_string": lambda s: dict(t_s="0x1.0b8e666666664p+14"),
    "budget_one_byte": lambda s: dict(memory_budget_bytes=1),
    "reader_reports_nothing": lambda s: dict(available_bytes_fn=lambda: 0),
    "reader_returns_bool": lambda s: dict(available_bytes_fn=lambda: True),
    "host_budget_on_cpu": lambda s: dict(host_memory_budget_bytes=1 << 30),
    "host_reader_on_cpu": lambda s: dict(host_available_bytes_fn=rh.big_reader),
    "batch_cells_zero": lambda s: dict(batch_cells=0),
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_refusal_leaves_no_owner_and_no_changed_input(seed, case):
    _nb, _cfg, cold, water, wetting, intake = seed
    kw = REFUSED[case](seed)
    saved = (rh.bits(water), rh.bits(wetting), rh.bits(intake), rh.bits(cold.state.water_m))
    before = rh.current_owner_count()
    with pytest.raises(REFUSALS):
        _recover(seed, **kw)
    assert rh.current_owner_count() == before  # neither the temporary cold owner nor a recovered owner survives as a current authority
    assert (rh.bits(water), rh.bits(wetting), rh.bits(intake), rh.bits(cold.state.water_m)) == saved and cold.is_current
    assert _recover(seed).is_current  # a refusal is retryable


def test_foreign_bed_and_config_are_refused(seed, native):
    nb, cfg, _cold, water, wetting, intake = seed
    before = rh.current_owner_count()
    with pytest.raises(REFUSALS):
        nfs.initialize_native_floating_soil_from_saved_state(native[1], cfg, water_m=water, wetting_m=wetting, cumulative_intake_m=intake, t_s=T_S, available_bytes_fn=rh.big_reader)  # a BedState is not a NativeBed
    with pytest.raises(REFUSALS):
        nfs.initialize_native_floating_soil_from_saved_state(nb, object(), water_m=water, wetting_m=wetting, cumulative_intake_m=intake, t_s=T_S, available_bytes_fn=rh.big_reader)
    assert rh.current_owner_count() == before


def test_late_refusal_after_the_cold_initialization_retires_it(seed):
    """The history validator runs AFTER the unchanged cold initialization built its temporary owner: a refused J must still leave no current authority (the temporary owner is retired on the refusal path too)."""
    nb, cfg, _cold, water, wetting, intake = seed
    calls = []

    def reader():
        calls.append(1)
        return rh.BIG

    bad = wetting.copy()
    bad[bad.size // 2] = -1.0
    before = rh.current_owner_count()
    with pytest.raises(REFUSALS):
        nfs.initialize_native_floating_soil_from_saved_state(nb, cfg, water_m=water, wetting_m=bad, cumulative_intake_m=intake, t_s=T_S, available_bytes_fn=reader)
    assert len(calls) >= 2  # the composed admission and the cold initialization's own admission both ran: the refusal came after the cold owner existed
    assert rh.current_owner_count() == before
