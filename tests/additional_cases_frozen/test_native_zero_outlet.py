"""Task I: native zero-conveyance outlet under the EXISTING explicit masked + terminal-storage opt-in.

A legacy outlet whose edge-rule opposite neighbour is an INACTIVE INTERIOR export (rmask < 0) cell copies that cell's
native slope 0 (topog_attrib 190-197 / 265-293): it stays a native OUTLET (receiver EXPORT, aspect kept) with slope 0
and conveyance 0 and never drains. No new flag, no new state field, no policy-string change.

Real objects only. No Fortran, storm or GPU is run. The few-second CPU runs are PLUMBING checks with declared forcing,
not qualification; the GPU test is PREPARATION-ONLY (host backend). Root confirms the native outlet against the actual
Wise Fortran capture before any qualification claim."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import prepare_abbott as PA
import prepare_wise as PW
import os
FIXTURE_ROOT = Path(os.environ.get("SYRUP_FIXTURE_ROOT", str(Path(__file__).resolve().parents[2])))  # external data/artifact root; see docs/additional_mahleran_cases/portable_fixtures.md

ISO = Path(__file__).resolve().parents[2]
H_FROZEN = Path("/tmp/syrup-wise-qualification-20261028/src/maple_syrup/routing.py")
P1_CASE = (FIXTURE_ROOT / "outputs/additional_mahleran_cases/input_p1/maple_case")
WISE_CELL = (0, 8)  # MAPLE (row, col) = north-first (57, 9)


# ----------------------------------------------------------------------------- synthetic native configuration
def _synthetic():
    """Full 4 x 5 grid (MAPLE south-first), interior 2 x 3. A = (0,1) active, drains EAST to the inactive export cell
    Y = (0,2); its opposite W cell X = (0,0) is an inactive interior export cell (native slope 0). D = (1,1) is an
    active donor draining SOUTH into A. Every other cell is an inactive/ring export cell, higher."""
    z = np.full((4, 5), 10.0)
    inner = np.array([[2.0, 1.0, 0.5],   # row 0: X, A, Y
                      [3.0, 1.5, 3.0]])  # row 1: -, D, -
    z[1:-1, 1:-1] = inner
    active = np.array([[False, True, False], [False, True, False]])
    export = np.ones((4, 5), dtype=bool)
    export[1:-1, 1:-1] = ~active
    ff = np.full((2, 3), 21.45)
    return z, export, ff, active


def _build(**policy):
    from maple_syrup.routing import build_routing_graph
    z, export, ff, active = _synthetic()
    return build_routing_graph(z, export, ff, 0.5, active_mask=active, nodata_value=-9999.0, **policy)


def test_only_the_explicit_masked_plus_pit_policy_admits_the_native_zero_outlet(qualified):
    from maple_syrup.routing import EXPORT, RoutingGraphError
    from maple_syrup.sediment_bed import graph_policy_flags
    for policy in ({}, {"allow_pit_storage": True}, {"allow_masked_nodata": True},
                   {"allow_pit_storage": True, "allow_flat_storage": True}):
        with pytest.raises(RoutingGraphError, match=r"edge rule at \(r=0, c=1\)"):
            _build(**policy)
    for policy in ({"allow_masked_nodata": True, "allow_pit_storage": True},
                   {"allow_masked_nodata": True, "allow_pit_storage": True, "allow_flat_storage": True}):
        g = _build(**policy)
        a = (0, 1)
        assert bool(g.outlet[a]) and int(g.receiver[a]) == EXPORT and int(g.aspect[a]) == 2  # native E outlet kept
        assert g.slope[a] == 0.0 and g.slope_before_edge_rule[a] > 0.0 and bool(g.edge_rule_applied[a])
        assert float(np.asarray(g.conveyance).reshape(2, 3)[a]) == 0.0
        assert not bool(np.asarray(g.pit_storage)[a])  # NOT reclassified as terminal storage
        assert int(g.receiver[1, 1]) == 0 * 3 + 1 and g.slope[1, 1] > 0.0  # donor D -> A unchanged
        assert graph_policy_flags(g.policy) == {"allow_masked_nodata": True, "allow_pit_storage": True,
                                                "allow_flat_storage": "allow_flat_storage" in policy}


def test_ring_reads_non_export_opposites_and_other_zero_slopes_stay_refused(qualified):
    from maple_syrup.routing import RoutingGraphError, build_routing_graph
    both = {"allow_masked_nodata": True, "allow_pit_storage": True}
    z, export, ff, active = _synthetic()
    # (1) opposite read OUTSIDE the interior (the ring): A2 at interior (0,0) draining east, its west is the ring
    z1 = z.copy()
    z1[1:-1, 1:-1] = [[1.0, 0.5, 3.0], [1.5, 3.0, 3.0]]
    act1 = np.array([[True, False, False], [True, False, False]])
    exp1 = np.ones((4, 5), dtype=bool)
    exp1[1:-1, 1:-1] = ~act1
    with pytest.raises(RoutingGraphError, match="edge rule"):
        build_routing_graph(z1, exp1, ff, 0.5, active_mask=act1, nodata_value=-9999.0, **both)
    # (2) inactive interior opposite that is NOT an export cell: refused (it is not the native rmask < 0 case)
    exp2 = export.copy()
    exp2[1, 1] = False  # X
    with pytest.raises(RoutingGraphError, match="edge rule"):
        build_routing_graph(z, exp2, ff, 0.5, active_mask=active, nodata_value=-9999.0, **both)
    # (3) an ACTIVE opposite with slope 0 (a terminal pit) copies 0: the general zero-slope refusal is kept
    z3 = np.full((3, 5), 10.0)
    z3[1, 1:-1] = [1.0, 2.0, 0.5]  # P (pit), A, Y
    act3 = np.array([[True, True, False]])
    exp3 = np.ones((3, 5), dtype=bool)
    exp3[1, 1:-1] = ~act3[0]
    with pytest.raises(RoutingGraphError, match="zero slope on an active cell"):
        build_routing_graph(z3, exp3, np.full((1, 3), 21.45), 0.5, active_mask=act3, nodata_value=-9999.0, **both)


def test_analytic_water_step_zero_outlet_retains_inflow(qualified):
    """Independent check of one method-5 step: the zero-conveyance outlet discharges nothing and exports nothing, and
    holds exactly its start depth plus the donor's face volume (the donor D still drains into it)."""
    from maple_syrup.routing import route_step
    g = _build(allow_masked_nodata=True, allow_pit_storage=True)
    h0 = np.zeros((2, 3))
    h0[0, 1], h0[1, 1] = 0.002, 0.01  # A, D
    step = route_step(g, h0, h0, 1.0)
    q = np.asarray(step.discharge_m2_s)
    assert q[0, 1] == 0.0 and float(np.asarray(step.export_m3).sum()) == 0.0
    face = np.asarray(step.face_volume_m3)
    assert face[0, 1] == 0.0 and face[1, 1] > 0.0
    depth = np.asarray(step.depth_m)
    np.testing.assert_allclose(depth[0, 1], h0[0, 1] + face[1, 1] / 0.25, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose((depth - h0).sum() * 0.25, 0.0, atol=1e-18)


def _load_frozen_routing():
    spec = importlib.util.spec_from_file_location("h_frozen_routing", H_FROZEN)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not H_FROZEN.is_file(), reason="root's frozen H candidate absent")
def test_accepted_graphs_and_digests_unchanged(qualified):
    """Every graph the frozen H routing accepted is reproduced exactly; Wise is the only behaviour change."""
    from maple_syrup.routing import build_routing_graph
    frozen = _load_frozen_routing()
    cases = []
    if P1_CASE.is_dir():
        with np.load(P1_CASE / "syrup/plot1_fields.npz") as data:
            fields = {k: data[k] for k in data.files}
        report = json.loads((P1_CASE / "syrup/plot1_import_report.json").read_text())
        full_z, full_rm = fields["legacy_full_elevation_m"], fields["legacy_full_rainfall_scaling"]
        ff = np.full(full_z[1:-1, 1:-1].shape, 21.45)
        cases.append((full_z, full_rm < 0, ff, full_rm[1:-1, 1:-1] >= 0, {}))
        cases.append((full_z, full_rm < 0, ff, full_rm[1:-1, 1:-1] >= 0, {"allow_pit_storage": True}))
        assert report["grid"]["cellsize_m"] == 0.5
    rd = lambda p: np.array([float(t) for t in Path(p).read_bytes().decode("latin-1").split()[12:]])  # noqa: E731
    up = (FIXTURE_ROOT / "cases/mahleran_inputs/source/Test2_Abbott_300700")
    z, m = rd(up / "adem0402_2.asc").reshape(35, 19)[::-1], rd(up / "arm0402_2.asc").reshape(35, 19)[::-1]
    cases.append((z, m < 0, np.full((33, 17), 21.45), m[1:-1, 1:-1] >= 0,
                  {"allow_masked_nodata": True, "allow_pit_storage": True, "allow_flat_storage": True}))
    for z_, exp, ff_, act, policy in cases:
        kw = dict(active_mask=act, nodata_value=-9999.0, **policy)
        a, b = build_routing_graph(z_, exp, ff_, 0.5, **kw), frozen.build_routing_graph(z_, exp, ff_, 0.5, **kw)
        assert a.input_sha256 == b.input_sha256 and a.policy == b.policy
        for name in ("aspect", "slope", "slope_before_edge_rule", "edge_rule_applied", "receiver", "outlet", "active",
                     "level", "level_order_host"):
            assert np.array_equal(np.asarray(getattr(a, name)), np.asarray(getattr(b, name))), name
        assert np.array_equal(np.asarray(a.conveyance), np.asarray(b.conveyance))
    # the synthetic native configuration: frozen H refused, this candidate admits it
    zs, es, fs, acts = _synthetic()
    with pytest.raises(frozen.RoutingGraphError, match="edge rule"):
        frozen.build_routing_graph(zs, es, fs, 0.5, active_mask=acts, nodata_value=-9999.0, allow_masked_nodata=True,
                                   allow_pit_storage=True)


# ----------------------------------------------------------------------------- real Wise
@pytest.fixture(scope="module")
def wise_case(qualified, tmp_path_factory):
    from maple_syrup.case_import import generate_plot1_case, load_recipe
    root = tmp_path_factory.mktemp("i_wise")
    PW.prepare(root / "prep")
    generate_plot1_case(load_recipe(ISO / "cases/wise_companion/recipe.yaml", mahleran_root=root / "prep"), root / "case",
                        expected_maple_root=qualified["expected_maple_root"])
    return root / "case"


@pytest.fixture(scope="module")
def wise_verified(qualified, wise_case):
    from maple_syrup.case_import import verify_plot1_case
    return verify_plot1_case(wise_case, expected_maple_root=qualified["expected_maple_root"])


def test_real_wise_graph_matches_the_native_d4_audit(qualified, wise_verified):
    from maple_syrup.routing import EXPORT, PIT_STORAGE, plot1_routing_graph
    f = wise_verified.fields
    g = plot1_routing_graph(f, wise_verified.report, allow_masked_nodata=True, allow_pit_storage=True,
                            allow_flat_storage=True)
    active = f["active"]
    assert int(np.asarray(g.active).sum()) == 1185 and g.policy == "masked_nodata=True;pit_storage=True;flat_storage=True"
    assert np.array_equal(np.asarray(g.aspect)[active], f["legacy_d4_aspect"][active])  # independent native audit
    # native outlets = active cells with a nonzero aspect whose D4 receiver is not active (independent recount)
    steps = {1: (1, 0), 2: (0, 1), 3: (-1, 0), 4: (0, -1)}
    ny, nx = active.shape
    native_outlet = np.zeros_like(active)
    for r, c in zip(*np.nonzero(active & (f["legacy_d4_aspect"] > 0)), strict=True):
        dr, dc = steps[int(f["legacy_d4_aspect"][r, c])]
        rr, cc = r + dr, c + dc
        native_outlet[r, c] = not (0 <= rr < ny and 0 <= cc < nx and active[rr, cc])
    assert np.array_equal(np.asarray(g.outlet), native_outlet) and int(native_outlet.sum()) == 8
    assert np.array_equal(np.asarray(g.pit_storage), active & (f["legacy_d4_aspect"] == 0))
    # the special cell: native E outlet, slope 0, k 0, export receiver; never a NoData receiver
    assert bool(g.outlet[WISE_CELL]) and int(g.receiver[WISE_CELL]) == EXPORT and int(g.aspect[WISE_CELL]) == 2
    assert g.slope[WISE_CELL] == 0.0 and float(np.asarray(g.conveyance).reshape(ny, nx)[WISE_CELL]) == 0.0
    assert int(g.receiver[WISE_CELL]) != PIT_STORAGE and int(g.edge_rule_applied.sum()) >= 1
    zero = active & (np.asarray(g.slope) == 0.0) & ~np.asarray(g.pit_storage)
    assert [tuple(map(int, rc)) for rc in zip(*np.nonzero(zero), strict=True)] == [WISE_CELL]  # the ONLY one
    full = f["legacy_full_elevation_m"]
    for r, c in zip(*np.nonzero(active & (np.asarray(g.aspect) > 0)), strict=True):
        dr, dc = steps[int(g.aspect[r, c])]
        assert full[r + 1 + dr, c + 1 + dc] != -9999.0  # NoData neighbours are never receivers


def test_wise_preparation_terrain_reference_refresh_and_compiled_hydrology(qualified, wise_verified):
    """The existing consumers keep the native zero outlet: terrain_reference's rebuild check (inside the preparation),
    refresh_routing / routing_graph_from_elevation, and the prepared Numba hydrology accept it (no new state field)."""
    from maple_syrup import hydrology_numba as hn
    from maple_syrup.sediment_bed import refresh_routing
    from maple_syrup.sediment_experiment import prepare_verified_sediment_case
    p = prepare_verified_sediment_case(wise_verified, allow_masked_nodata=True, allow_pit_storage=True,
                                       allow_flat_storage=True)
    g, terrain = p["graph"], p["state0"].terrain
    rebuilt = refresh_routing(terrain, p["state0"].bed)
    assert rebuilt.input_sha256 == g.input_sha256 and rebuilt.policy == g.policy
    for name in ("aspect", "slope", "receiver", "outlet", "pit_storage"):
        assert np.array_equal(np.asarray(getattr(rebuilt, name)), np.asarray(getattr(g, name))), name
    assert (terrain.allow_masked_nodata, terrain.allow_pit_storage, terrain.allow_flat_storage) == (True, True, True)
    ctx = hn.prepare_hydrology(g, p["column"])
    assert ctx.summary()["n_active"] == 1185


def test_wise_legacy_cpu_few_steps_zero_outlet_retains_water(qualified, wise_case, tmp_path, monkeypatch):
    """PLUMBING ONLY: 30 s of the CPU/Numba legacy replay with the case's own rainfall (wet laws, transport, native
    network). The zero outlet never discharges and holds water; the run's own identity / budget guards pass."""
    from maple_syrup import legacy_driver as D
    monkeypatch.setenv("MAPLE_SYRUP_EXPECTED_MAPLE_ROOT", str(qualified["expected_maple_root"]))
    out = tmp_path / "legacy"
    rc = D.main(["--case-kind", "plot1", "--case", str(wise_case), "--output", str(out), "--end-s", "30",
                 "--allow-pit-storage", "--allow-flat-storage", "--allow-masked-nodata"])
    assert rc == 0
    with np.load(out / "legacy_ledger.npz") as z:
        q, h, outlet = z["final_discharge_m2_s"], z["final_depth_m"], z["outlet"].astype(bool)
        assert outlet[WISE_CELL] and int(outlet.sum()) == 8
        assert q[WISE_CELL] == 0.0 and h[WISE_CELL] > 0.0
    summary = json.loads((out / "legacy_summary.json").read_text())
    assert summary["routing_policy"]["allow_masked_nodata"] is True and summary["steps"] == 30


def test_wise_finite_window_few_steps(qualified, wise_case, tmp_path):
    """PLUMBING ONLY: 6 s CPU frozen window on the actual MAPLE bed with a DECLARED synthetic 60 mm/h CSV; the existing
    water-budget and per-class sediment-closure guards of the utility pass with the zero outlet present."""
    import run_frozen_bed as RFB
    forcing = tmp_path / "forcing"
    forcing.mkdir()
    csv = forcing / "synthetic_constant_60mm_h.csv"
    csv.write_text("start_s,end_s,logged_applied_rain_mm_h\n" + "".join(f"{t},{t + 1},60\n" for t in range(6)))
    s = RFB.run_frozen_bed(wise_case, tmp_path / "window", applied_rainfall_csv=csv, end_s=6.0,
                           expected_maple_root=qualified["expected_maple_root"], require_exchange=False,
                           allow_pit_storage=True, allow_flat_storage=True, allow_masked_nodata=True)
    assert s["mode"]["routing_policy"]["n_active_cells"] == 1185
    grids = {}
    for path in sorted((tmp_path / "window").glob("*.npz")):
        with np.load(path) as data:
            grids.update({k: np.asarray(data[k]) for k in data.files if k not in grids})
    assert grids["discharge_m2_s"][WISE_CELL] == 0.0 and grids["depth_m"][WISE_CELL] > 0.0
    active = grids["active"].astype(bool)
    assert np.all(grids["cumulative_rain_m"][~active] == 0.0) and np.all(grids["depth_m"][~active] == 0.0)


def test_wise_gpu_preparation_forwards_the_policy(qualified, wise_case, monkeypatch):
    """PREPARATION-ONLY: real CPU LegacyCase, then the real device-side preparation with the host backend; the
    forwarded keywords and the existing host/device digest guard. Not a GPU result."""
    import maple_syrup.sediment_experiment as se
    from maple_syrup.legacy_case import legacy_case_for
    from maple_syrup.legacy_gpu_driver import gpu_hydrology_inputs, plot1_graph_policy_kwargs
    monkeypatch.setenv("MAPLE_SYRUP_EXPECTED_MAPLE_ROOT", str(qualified["expected_maple_root"]))
    case = legacy_case_for("plot1", wise_case, allow_pit_storage=True, allow_flat_storage=True, allow_masked_nodata=True)
    kwargs = plot1_graph_policy_kwargs(case.graph)
    assert kwargs == {"allow_pit_storage": True, "allow_flat_storage": True, "allow_masked_nodata": True}
    real, calls = se.prepare_verified_sediment_case, []
    monkeypatch.setattr(se, "prepare_verified_sediment_case",
                        lambda verified, **kw: calls.append(dict(kw)) or real(verified, **{**kw, "backend": "numpy"}))
    graph, _column, _field, _storm = gpu_hydrology_inputs(case)
    assert calls == [{"backend": "cupy", "end_s": case.end_s, **kwargs}]
    assert graph.input_sha256 == case.graph.input_sha256 and np.array_equal(np.asarray(graph.slope), case.graph.slope)


def test_abbott_strict_bytes_unchanged(qualified, tmp_path):
    """G's Abbott import and graph are unaffected (no Abbott outlet reads an inactive opposite)."""
    from maple_syrup.case_import import generate_plot1_case, load_recipe, verify_plot1_case
    from maple_syrup.routing import plot1_routing_graph
    PA.prepare(tmp_path / "prep")
    generate_plot1_case(load_recipe(ISO / "cases/abbott_companion/recipe.yaml", mahleran_root=tmp_path / "prep"),
                        tmp_path / "case", expected_maple_root=qualified["expected_maple_root"])
    v = verify_plot1_case(tmp_path / "case", expected_maple_root=qualified["expected_maple_root"])
    g = plot1_routing_graph(v.fields, v.report, allow_masked_nodata=True, allow_pit_storage=True, allow_flat_storage=True)
    assert int(np.asarray(g.outlet).sum()) == 20 and int(np.asarray(g.edge_rule_applied).sum()) >= 0
    assert np.all(np.asarray(g.slope)[np.asarray(g.active)] > 0.0)  # no zero outlet in Abbott
