"""Representable FP64 pond partitions; all inputs are small, synthetic engineering cases.

The historical oracle is the byte-identical published 0476123 pond_transport.py, used only by tests.
It proves ordinary arithmetic parity; it is never a product/runtime dependency.
"""
from __future__ import annotations

from dataclasses import fields, replace
import hashlib
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
import pytest

from maple_syrup import pond_transport as pt
from maple_syrup.pond_event import composite_mobile_balance
from maple_syrup.sediment_transport import TransportError

U = float(np.nextafter(0.0, 1.0))
TINY = float(np.finfo(np.float64).tiny)


def _reference():
    path = Path(__file__).with_name("reference_pond_transport_0476123.py")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "a1fdb4d4dbb9f912995932b6bcafd5a505fc7dd947f94b7cca5406a91eb5fefd"
    name = "_pond_transport_0476123_reference"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _backend(backend):
    if backend == "numpy":
        return np
    # A selected CUDA qualification must genuinely run; missing CuPy/driver is an error, never a skip.
    import cupy as cp
    assert cp.cuda.runtime.getDeviceCount() > 0
    return cp


def _host(x):
    return x if isinstance(x, (np.ndarray, np.generic)) else x.get()


def _mass(units):
    return np.asarray(units, dtype=np.uint64).view(np.float64)


def _case(module=pt, xp=np, *, kind="decay", mass=U, nb=1):
    shape = (2, 2) if kind == "faces" else ((1, 1) if kind == "phase" else ((1, 3) if kind == "arrival" else (1, 2)))
    ny, nx = shape
    net = module.face_network(np.ones(shape, bool), 1.0, xp=xp)
    M = np.zeros((*shape, 1)); M[0, 0, 0] = mass
    P = np.zeros_like(M)
    phase = module.empty_phase_state(shape, 1, nb, 1.0, xp=xp)
    F, X = _host(phase.fraction).copy(), _host(phase.position_m).copy()
    vx, vy = np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx))
    rate = np.zeros_like(M)
    if kind == "phase":
        F[0, 0, 0] = 1.0 / nb
        X[0, 0, 0] = np.arange(nb) / nb
    else:
        vx[0, 1] = 1.0
        if kind == "faces":
            vy[1, 0] = 1.0
            X[0, 0, 0, 0] = 0.75
        elif kind == "arrival":
            vx[0, 2] = 1.0  # receiver needs genuine outflow, otherwise its effective v is zero
            X[0, 0, 0, 0] = 0.875
            rate[0, 1, 0] = math.log(2.0) / 0.125
        else:
            rate.fill(math.log(2.0) / 0.25)
    phase = replace(phase, fraction=xp.asarray(F), position_m=xp.asarray(X))
    return net, [xp.asarray(a) for a in (M, P, np.ones_like(M), rate,
                                       np.zeros_like(M, bool), vx, vy)], phase


def _run(module=pt, xp=np, **kwargs):
    net, (M, P, V, R, S, vx, vy), phase = _case(module, xp, **kwargs)
    return module.pond_transport_step(net, M, phase, P, V, R, S, vx, vy, 0.25), (M, P)


def _assert_exact(out, M, P):
    t = out.transport
    T, before = _host(t.mobile_after_transfer_kg), _host(M + P)
    divergence = _host(t.internal_transfer_in_kg - t.internal_transfer_out_kg)
    assert np.array_equal((T - before) - divergence, np.zeros_like(T))
    assert float(_host(t.max_cell_balance_residual_kg)) == 0.0
    wet = dict(x_net=t.x_face_net_kg, y_net=t.y_face_net_kg,
               x_gross=t.x_face_gross_kg, y_gross=t.y_face_gross_kg,
               mobile_before=M, before=M + P, mobile_after_transfer=t.mobile_after_transfer_kg,
               internal_in=t.internal_transfer_in_kg, internal_out=t.internal_transfer_out_kg,
               n_substeps=t.n_substeps, n_bins=out.n_bins)
    xp = out.phase_after.xp
    zero = xp.zeros_like(M)
    bal = composite_mobile_balance(xp, mobile_old=M, mobile_new=out.mobile_remaining_kg,
                                   pick_wet=P, pick_splash=zero, dep_wet=t.deposition_request_kg,
                                   dep_splash=zero, wet=wet)
    assert not _host(bal["residual"]).any()
    assert (_host(bal["excess"]) <= 0.0).all()


@pytest.mark.parametrize("kind", ["decay", "arrival", "faces", "phase"])
@pytest.mark.parametrize("units", [1, 2, 3, 10, 33])
def test_public_operator_and_unmodified_composite_close_exactly(kind, units):
    out, (M, P) = _run(kind=kind, mass=float(_mass(units)), nb=2 if kind == "phase" else 1)
    _assert_exact(out, M, P)
    assert out.mobile_remaining_kg.sum() + out.transport.deposition_request_kg.sum() + out.transport.export_request_kg.sum() == M.sum()


@pytest.mark.parametrize("kind", ["decay", "arrival", "faces", "phase"])
def test_historical_operator_reproduces_the_actual_error_message(kind):
    with pytest.raises(TransportError, match="per-cell mobile balance T - \\(M \\+ P\\) = in - out"):
        _run(_reference(), kind=kind, mass=U, nb=2 if kind == "phase" else 1)


def test_33_quanta_in_64_bins_is_not_repaired_with_a_negative_largest_bin():
    out, (M, P) = _run(kind="phase", mass=float(_mass(33)), nb=64)
    _assert_exact(out, M, P)
    assert not (out.phase_after.fraction < 0.0).any()
    assert np.count_nonzero(out.phase_after.fraction) == 33


def test_phase_cdf_never_activates_a_zero_weight_including_trailing_bins():
    total = _mass([1, 3, 33, (1 << 52) - 1]).reshape(4, 1)
    F = np.broadcast_to(np.array([0.0, 0.5, 0.0, 0.5, 0.0]), (4, 1, 5)).copy()
    parts = total[..., None] * F
    pt._repair_phase_parts(np, total, F, parts, total)
    assert np.array_equal(parts.sum(-1), total)
    assert not parts[:, :, [0, 2, 4]].any()


@pytest.mark.parametrize("weights", [[0.25] * 4, [0.5, 0.0, 0.5, 0.0], [0.0, 0.0, 1.0, 0.0]])
@pytest.mark.parametrize("units", [1, 2, 3, 5, 33, (1 << 52) - 1])
def test_joint_four_direction_split_respects_interior_outlet_and_zero_support(weights, units):
    total = _mass([units]).reshape(1, 1, 1)
    wi = np.array([weights], dtype=np.float64)
    we = np.zeros_like(wi)
    we[:, 2], wi[:, 2] = wi[:, 2].copy(), 0.0  # one actual outlet direction
    results = []
    for d in range(4):
        a, z = total * wi[:, d, None, None], total * we[:, d, None, None]
        pt._repair_direction_parts(np, total, wi, we, d, a, z, total[..., 0])
        results.append((a + z).item())
        assert not a.any() if d == 2 else not z.any()
        if weights[d] == 0.0:
            assert results[-1] == 0.0
    assert np.asarray(results).sum() == total.item()


def test_normal_owner_subnormal_tails_remain_byte_identical_but_empty_receiver_is_repaired():
    total = _mass([1, 3]).reshape(2, 1, 1)
    owner = np.array([[1.0], [0.0]])
    left, right = total * 0.5, total * 0.5
    before = (left.copy(), right.copy())
    pt._repair_binary_parts(np, total, left, right, owner)
    assert left[0].tobytes() == before[0][0].tobytes()
    assert right[0].tobytes() == before[1][0].tobytes()
    assert left[1].item() + right[1].item() == total[1].item()
    # R3 must use the receiving owner, not the normal source at row zero.
    left, right = total * 0.5, total * 0.5
    pt._repair_binary_parts(np, total, left, right, owner, receiver=np.array([1, 0], np.int64))
    assert (left[0] + right[0]).item() == total[0].item()
    assert left[1].tobytes() == before[0][1].tobytes()
    assert right[1].tobytes() == before[1][1].tobytes()


def test_binary_settling_and_legacy_correct_splits_are_byte_identical():
    total = _mass([1, 2, 3, 4]).reshape(2, 1, 2)
    owner = total.sum(-1)
    left, right = total * 0.5, total * 0.5
    left[0] = right[0] = 0.0
    initial = left.copy(), right.copy()
    pt._repair_binary_parts(np, total, left, right, owner, settled=np.array([[True], [False]]))
    assert left[0].tobytes() == initial[0][0].tobytes()
    assert right[0].tobytes() == initial[1][0].tobytes()
    assert left[1, :, 1].tobytes() == initial[0][1, :, 1].tobytes()
    assert right[1, :, 1].tobytes() == initial[1][1, :, 1].tobytes()


def test_negative_zero_support_is_preserved_and_invalid_binary_products_are_not_repaired():
    total = _mass([1, 2, 3, 4]).reshape(4, 1)
    F = np.broadcast_to(np.array([-0.0, 1.0, -0.0]), (4, 1, 3)).copy()
    parts = total[..., None] * F
    original = parts.tobytes()
    pt._repair_phase_parts(np, total, F, parts, -np.zeros_like(total))
    assert parts.tobytes() == original
    a = np.array([-U, np.inf, np.nan, -0.0]).reshape(4, 1, 1)
    z = np.array([0.0, 0.0, 0.0, 4.0 * U]).reshape(4, 1, 1)
    initial = a.tobytes(), z.tobytes()
    pt._repair_binary_parts(np, total[..., None], a, z, total)
    assert (a.tobytes(), z.tobytes()) == initial


def _random_operator(xp, seed, *, nb=8):
    rng = np.random.default_rng(seed)
    shape = (2, 4); ny, nx = shape
    net = pt.face_network(np.ones(shape, bool), 1.0, xp=xp)
    M = _mass(rng.integers(1, 1000, size=(*shape, 2), dtype=np.uint64))
    P = _mass(rng.integers(0, 40, size=M.shape, dtype=np.uint64))
    F = rng.random((*M.shape, nb)); F[rng.random(F.shape) < 0.2] = 0.0
    F[..., 0] += 0.1; F /= F.sum(-1, keepdims=True)
    X = np.broadcast_to((np.arange(nb) + 0.25) / nb, F.shape).copy(); X[F == 0] = 0.0
    phase = replace(pt.empty_phase_state(shape, 2, nb, 1.0, xp=xp),
                    fraction=xp.asarray(F), position_m=xp.asarray(X))
    vx, vy = np.zeros((ny, nx+1)), np.zeros((ny+1, nx))
    vx[:, 1:-1] = rng.uniform(-1.0, 1.0, size=(ny, nx-1))
    vy[1:-1] = rng.uniform(-1.0, 1.0, size=(ny-1, nx))
    V, R, S = rng.uniform(0.2, 1.0, size=M.shape), rng.uniform(0.0, 4.0, size=M.shape), np.zeros_like(M, bool)
    S[1, 1] = True
    arrays = [xp.asarray(a) for a in (M, P, V, R, S, vx, vy)]
    before = [a.copy() for a in arrays]
    mm, pp, vv, rr, ss, xx, yy = arrays
    out = pt.pond_transport_step(net, mm, phase, pp, vv, rr, ss, xx, yy, 1.5, n_substeps=6)
    _assert_exact(out, mm, pp)
    for original, actual in zip(before, arrays):
        assert _host(original).tobytes() == _host(actual).tobytes()
    # Feeding a generated small-pool phase back is a new accepted physical call, not replaying pickup.
    second = pt.pond_transport_step(net, out.mobile_remaining_kg, out.phase_after, xp.zeros_like(pp),
                                    vv, rr, ss, xx, yy, 0.25)
    _assert_exact(second, out.mobile_remaining_kg, xp.zeros_like(pp))
    return out


@pytest.mark.parametrize("nb", [8, 32])
@pytest.mark.parametrize("seed", range(12))
def test_random_subnormal_pickup_multisubstep_settling_and_phase_reentry(nb, seed):
    _random_operator(np, seed, nb=nb)


def test_normal_sender_subnormal_arrival_into_empty_receiver_is_repaired():
    net, arrays, phase = _case(kind="arrival", mass=1.0)
    M, P, V, R, S, vx, vy = arrays
    R[0, 0, 0] = -math.log(U) / 0.125
    out = pt.pond_transport_step(net, M, phase, P, V, R, S, vx, vy, 0.25)
    # Source keeps its original arithmetic. Its one-quantum outflow is the receiver's actual authority.
    assert out.transport.deposition_request_kg[0, 0, 0] == 1.0
    assert out.transport.internal_transfer_in_kg[0, 1, 0] == U
    assert out.transport.mobile_after_transfer_kg[0, 1, 0] == U
    assert out.mobile_remaining_kg[0, 1, 0] + out.transport.deposition_request_kg[0, 1, 0] == U


def test_signed_zero_receiver_owner_is_included_and_inputs_stay_signed_zero():
    net, arrays, phase = _case(kind="arrival", mass=3.0 * U)
    M, P, V, R, S, vx, vy = arrays
    M[0, 1] = -0.0; P[0, 1] = -0.0
    before = M.tobytes(), P.tobytes()
    assert np.signbit((M + P)[0, 1, 0])
    out = pt.pond_transport_step(net, M, phase, P, V, R, S, vx, vy, 0.25)
    _assert_exact(out, M, P)
    assert (M.tobytes(), P.tobytes()) == before


@pytest.mark.cuda
@pytest.mark.parametrize("nb", [8, 32])
def test_cuda_subnormal_multisubstep_and_phase_reentry(nb):
    _random_operator(_backend("cupy"), 81, nb=nb)


def _assert_same(a, b):
    if isinstance(a, (np.ndarray, np.generic)) or hasattr(a, "__cuda_array_interface__"):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert _host(a).tobytes() == _host(b).tobytes()
    elif hasattr(a, "__dataclass_fields__"):
        for f in fields(a):
            _assert_same(getattr(a, f.name), getattr(b, f.name))
    else:
        assert a == b


@pytest.mark.parametrize("kind", ["decay", "arrival", "faces", "phase"])
@pytest.mark.parametrize("mass", [1.0, 1.0e-200, TINY, 2.0 * U, 10.0 * U])
def test_ordinary_and_already_closed_controls_match_the_historical_source_bitwise(kind, mass):
    kwargs = dict(kind=kind, mass=mass, nb=2 if kind == "phase" else 1)
    actual, _ = _run(**kwargs)
    expected, _ = _run(_reference(), **kwargs)
    _assert_same(actual, expected)


def test_zero_input_keeps_zero_bounds_and_one_quantum_corruption_is_visible():
    out, (M, P) = _run(kind="phase", mass=0.0)
    _assert_exact(out, M, P)
    assert not out.transport.budget_tolerance_by_class_kg.any()
    zero = np.zeros_like(M)
    wrong = zero.copy(); wrong[0, 0, 0] = U
    bal = composite_mobile_balance(np, mobile_old=zero, mobile_new=wrong,
                                   pick_wet=zero, pick_splash=zero, dep_wet=zero, dep_splash=zero)
    # The existing composite bookkeeping scale is U, whose bound correctly remains represented zero.
    assert bal["bound"].item() == 0.0 and bal["excess"].item() == U


def test_migration_allowlist_binds_exact_original_and_current_three_repair_sources():
    from maple_syrup import accepted_boundary_source_migration_cuda as migration
    assert migration.PATCH_ID == "pond_transport_balance_20261211"
    assert migration.OLD_PACKAGE_SHA256 == "39b04d8aaa829c9f8c72394540085f7927a17f646b6a5e1f58801c5af0396726"
    assert migration.OLD_PROFILE == "masy.paired_shallow_wind_loss_wtw_runner.cuda.v1"
    assert migration.NEW_PROFILE == "masy.paired_transport_balance_wtw_runner.cuda.v1"
    assert set(migration.PATCH_FILES) == {"floating_soil_layers.py", "subsurface_cuda_floating.py", "pond_transport.py"}
    assert migration.PATCH_FILES["pond_transport.py"][0] == "a1fdb4d4dbb9f912995932b6bcafd5a505fc7dd947f94b7cca5406a91eb5fefd"
    root = Path(pt.__file__).parent
    for name, (_, expected) in migration.PATCH_FILES.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected


@pytest.mark.parametrize("invalid", ["negative", "nonfinite", "phase", "closed_flux", "courant"])
def test_invalid_inputs_still_refuse_with_the_historical_message(invalid):
    messages = []
    for module in (pt, _reference()):
        net, arrays, phase = _case(module, mass=U)
        M, P, V, R, S, vx, vy = arrays
        if invalid == "negative": M[0, 0, 0] = -U
        elif invalid == "nonfinite": R[0, 0, 0] = np.inf
        elif invalid == "phase": phase = replace(phase, fraction=np.full_like(phase.fraction, 0.5))
        elif invalid == "closed_flux": vx[0, 0] = 1.0
        else: V[0, 0, 0] = 3.0
        with pytest.raises(TransportError) as exc:
            module.pond_transport_step(net, M, phase, P, V, R, S, vx, vy, 0.25)
        messages.append(str(exc.value))
    assert messages[0] == messages[1]


@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["decay", "arrival", "faces", "phase"])
@pytest.mark.parametrize("units", [1, 3, 33])
def test_cuda_public_operator_and_composite_really_close(kind, units):
    xp = _backend("cupy")
    out, (M, P) = _run(xp=xp, kind=kind, mass=float(_mass(units)), nb=64 if kind == "phase" else 1)
    _assert_exact(out, M, P)


@pytest.mark.cuda
def test_cuda_ordinary_and_closed_controls_match_historical_source_bitwise():
    xp = _backend("cupy")
    for kind in ("decay", "arrival", "faces", "phase"):
        for mass in (1.0, 1.0e-200, TINY, 2.0 * U, 10.0 * U):
            kwargs = dict(kind=kind, mass=mass, nb=2 if kind == "phase" else 1)
            actual, _ = _run(xp=xp, **kwargs)
            expected, _ = _run(_reference(), xp=xp, **kwargs)
            _assert_same(actual, expected)


@pytest.mark.cuda
def test_cuda_repairs_match_numpy_on_identical_strided_inputs():
    cp = _backend("cupy")
    rng = np.random.default_rng(52411)
    units = rng.integers(1, 1 << 52, size=(7, 3, 4), dtype=np.uint64)
    source = _mass(units)
    # Non-unit, including negative, strides on reads AND newly owned output views.
    source = source[::-1, :, ::-1]
    owner = np.array(np.zeros((7, 3))[::-1], copy=True)[::-1]
    receiver = np.arange(7, dtype=np.int64)[::-1]
    def host_view(a):
        return np.array(a[::-1], copy=True, order="C")[::-1]
    def device_view(a):
        return cp.asarray(np.array(a[::-1], copy=True, order="C"))[::-1]
    a, z = host_view(source * 0.5), host_view(source * 0.5)
    ca, cz = device_view(a), device_view(z)
    csource, cowner, creceiver = device_view(source), device_view(owner), device_view(receiver)
    assert all(x.strides[0] < 0 for x in (source, owner, receiver, a, z, csource, cowner, creceiver, ca, cz))
    pt._repair_binary_parts(np, source, a, z, owner, receiver=receiver)
    pt._repair_binary_parts(cp, csource, ca, cz, cowner, receiver=creceiver)
    np.testing.assert_array_equal(a.view(np.uint64), cp.asnumpy(ca).view(np.uint64))
    np.testing.assert_array_equal(z.view(np.uint64), cp.asnumpy(cz).view(np.uint64))
    total = source[..., 0]
    f = rng.random((7, 3, 8)); f[..., [0, 7]] = 0.0; f /= f.sum(-1, keepdims=True)
    f = f[..., ::-1]
    p = host_view(total[..., None] * f)
    cp_total = device_view(total)
    cp_f = cp.asarray(np.array(f[..., ::-1], copy=True, order="C"))[..., ::-1]
    cp_p = device_view(p)
    assert f.strides[-1] < 0 and cp_f.strides[-1] < 0
    assert all(x.strides[0] < 0 for x in (total, p, cp_total, cp_p))
    pt._repair_phase_parts(np, total, f, p, owner)
    pt._repair_phase_parts(cp, cp_total, cp_f, cp_p, cowner)
    np.testing.assert_array_equal(p.view(np.uint64), cp.asnumpy(cp_p).view(np.uint64))
    wi = rng.random((7, 4)); wi /= wi.sum(-1, keepdims=True)
    we = np.zeros_like(wi); we[:, 2], wi[:, 2] = wi[:, 2].copy(), 0.0
    wi, we = host_view(wi), host_view(we)
    cwi, cwe = device_view(wi), device_view(we)
    assert all(x.strides[0] < 0 for x in (wi, we, cwi, cwe))
    accumulated = np.zeros_like(source)
    for d in range(4):
        a, z = host_view(source * wi[:, d, None, None]), host_view(source * we[:, d, None, None])
        ca, cz = device_view(a), device_view(z)
        pt._repair_direction_parts(np, source, wi, we, d, a, z, owner)
        pt._repair_direction_parts(cp, csource, cwi, cwe, d, ca, cz, cowner)
        np.testing.assert_array_equal(a.view(np.uint64), cp.asnumpy(ca).view(np.uint64))
        np.testing.assert_array_equal(z.view(np.uint64), cp.asnumpy(cz).view(np.uint64))
        accumulated += a + z
    np.testing.assert_array_equal(accumulated.view(np.uint64), source.view(np.uint64))


@pytest.mark.cuda
def test_cuda_repair_helpers_allocate_no_additional_device_array():
    cp = _backend("cupy")
    total = cp.asarray(_mass([1, 3, 33]).reshape(3, 1, 1))
    owner = cp.zeros((3, 1), dtype=cp.float64)
    left, right = total * 0.5, total * 0.5
    F = cp.full((3, 1, 64), 1.0/64, dtype=cp.float64)
    phase = total[..., 0, None] * F
    wi = cp.full((3, 4), 0.25, dtype=cp.float64); we = cp.zeros_like(wi)
    inside, outside = total * 0.25, cp.zeros_like(total)
    # Warm all three compiled entry points before measuring the existing CuPy pool.
    for name in ("phase_parts", "binary_parts", "direction_parts"):
        pt._partition_kernel(cp, name, (total,))
    cp.cuda.get_current_stream().synchronize()
    pool = cp.get_default_memory_pool(); before = pool.used_bytes()
    pt._repair_phase_parts(cp, total[..., 0], F, phase, owner)
    pt._repair_binary_parts(cp, total, left, right, owner)
    pt._repair_direction_parts(cp, total, wi, we, 0, inside, outside, owner)
    cp.cuda.get_current_stream().synchronize()
    assert pool.used_bytes() == before
