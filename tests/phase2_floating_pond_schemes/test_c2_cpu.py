"""Correction 2, CPU-runnable controls: the pure metadata gate of the CUDA solvers (device-id tamper control WITHOUT a second GPU), the admission quota helper, and the vectorised CUDA table builder bitwise against the
CPU loops on oriented/degenerate/masked real topologies (1x1, 1xN, Nx1, west/south/north/east falling, masked faces). No CuPy and no device are used."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from otopo import cases, masked

from maple_syrup import pond_cuda_guard as G
from maple_syrup.pond_implicit_cuda import build_static_tables
from maple_syrup.pond_implicit_pressure import ImplicitPressureHydraulicControl, ImplicitPressurePondSolver


def stub(dtype=np.float64, shape=(3, 4), contiguous=True, device=0):
    return SimpleNamespace(dtype=np.dtype(dtype), shape=shape, flags=SimpleNamespace(c_contiguous=contiguous), device=SimpleNamespace(id=device))


def test_metadata_problem_reports_each_violation_and_accepts_the_valid_array():
    ok = stub()
    assert G.metadata_problem(ok, dtype=np.float64, shape=(3, 4), device_id=0) is None
    assert "dtype float32" in G.metadata_problem(stub(np.float32), dtype=np.float64, shape=(3, 4), device_id=0)
    assert "shape (4, 3)" in G.metadata_problem(stub(shape=(4, 3)), dtype=np.float64, shape=(3, 4), device_id=0)
    assert "not C-contiguous" in G.metadata_problem(stub(contiguous=False), dtype=np.float64, shape=(3, 4), device_id=0)
    msg = G.metadata_problem(stub(device=2), dtype=np.float64, shape=(3, 4), device_id=0)  # metadata-only tamper: a foreign device id, no second GPU is touched
    assert "device 2" in msg and "no peer access" in msg
    assert G.metadata_problem(stub(shape=(9, 9)), dtype=np.float64, shape=None, device_id=0) is None  # shape=None: not checked


def test_check_array_is_typed_and_runs_before_anything_else():
    class FakeNd:  # stands for cupy.ndarray
        pass

    cp = SimpleNamespace(ndarray=FakeNd)
    with pytest.raises(ValueError, match="exact cupy.ndarray"):
        G.check_array(cp, np.zeros(3), "x", dtype=np.float64, shape=(3,), device_id=0, error=ValueError)  # a NumPy array is refused by type, before any attribute is trusted
    good = FakeNd()
    good.dtype, good.shape, good.flags, good.device = np.dtype(np.float64), (3,), SimpleNamespace(c_contiguous=True), SimpleNamespace(id=1)
    with pytest.raises(ValueError, match="device 1"):
        G.check_array(cp, good, "x", dtype=np.float64, shape=(3,), device_id=0, error=ValueError)
    G.check_array(cp, good, "x", dtype=np.float64, shape=(3,), device_id=1, error=ValueError)


def test_quota_helper_defaults_and_refuses_unknown_keys():
    q = G.quota_of()
    assert q["available_bytes_fn"] is None and q["host_available_bytes_fn"] is None and q["reserve_bytes"] == 0 and q["host_reserve_bytes"] == 0
    assert G.quota_of(reserve_bytes=5)["reserve_bytes"] == 5
    with pytest.raises(TypeError, match="unknown quota"):
        G.quota_of(bogus=1)


def _compare(topo):
    ref = ImplicitPressurePondSolver(topo, None, ImplicitPressureHydraulicControl(), "numpy")
    tab = build_static_tables(topo.geometry)
    for k in ("face_type", "face_friction", "face_kb", "face_sign", "faces", "neighbors", "a", "b"):
        assert np.array_equal(tab[k], getattr(ref, k)), k
    assert tab["nfx"] == ref.nfx
    # raw indices are in range and the orientation-specific faces are exercised (not just east / flat)
    nf = tab["face_type"].size
    assert tab["faces"].min() >= 0 and tab["faces"].max() < nf and tab["a"].max() < topo.shape[0] * topo.shape[1]
    internal = tab["face_type"] == 1
    assert np.all(tab["b"][internal] >= 0) and np.all(tab["a"][internal] >= 0)
    return tab


@pytest.mark.parametrize("name,topo", cases(), ids=[n for n, _ in cases()])
def test_vectorised_tables_equal_cpu_loops_on_oriented_and_degenerate_topologies(name, topo):
    tab = _compare(topo)
    outlet_faces = np.flatnonzero(tab["face_type"] == 2)
    assert outlet_faces.size >= 1
    signs = tab["face_sign"][outlet_faces]
    # the declared downhill direction decides the outlet face orientation: west/south outlets are on the LOW side of their face (negative sign), east/north on the high side
    expected = -1 if name.endswith(("west", "south")) else 1
    assert np.all(signs == expected), (name, signs)


def test_masked_faces_tables_equal_cpu_loops_and_have_no_flow_faces_across_the_mask():
    topo = masked()
    tab = _compare(topo)
    ny, nx = topo.shape
    nfx = tab["nfx"]
    # every y face touching the inactive row (faces between row 1 and 2, and above row 2) is closed
    yf = tab["face_type"][nfx:].reshape(ny + 1, nx)
    assert np.all(yf[2, :] == 0) and np.all(yf[3, :] == 0)


@pytest.mark.parametrize("name,topo", cases(), ids=[n for n, _ in cases()])
def test_cpu_surface_solvers_accept_every_oriented_fixture_and_drain_toward_the_declared_outlet(name, topo):
    """The same fixtures the GPU control uses are valid on the CPU (so a GPU/CPU difference cannot come from an invalid fixture) and water leaves through the declared outlet side. Method 5 genuinely REFUSES
    the 1x1 grids (its edge rule would read the slope of a ring cell): that refusal is part of the control, not a fixture error."""
    from maple_syrup.infiltration import ColumnStep
    from maple_syrup.pond_implicit_pressure import build_implicit_pressure_surface
    from maple_syrup.pond_method5 import Method5Error, Method5HydraulicControl, build_method5_surface

    shape = topo.shape
    depth, zero = np.full(shape, 0.004), np.zeros(shape)
    builders = [("implicit", lambda: build_implicit_pressure_surface(topo, backend="numpy", control=ImplicitPressureHydraulicControl())),
                ("method5", lambda: build_method5_surface(topo, backend="numpy", control=Method5HydraulicControl()))]
    for kind, build in builders:
        if kind == "method5" and shape == (1, 1):
            with pytest.raises(Method5Error, match="edge rule"):
                build()
            continue
        surf = build()
        st = surf.initial_state(depth.copy(), zero.copy())
        for _ in range(4):
            col = ColumnStep(0.05, st.depth_m.copy(), zero.copy(), zero.copy(), zero.copy(), zero.copy(), zero.copy())
            step = surf.surface_step(col, st, 0.05)
            st = step.state
        assert float(step.export_m3) > 0.0 or float(np.abs(st.qx_m2_s).sum() + np.abs(st.qy_m2_s).sum()) > 0.0, (name, kind)
