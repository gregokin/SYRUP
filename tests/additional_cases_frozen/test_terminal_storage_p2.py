"""Task D2: explicit opt-in exposure of the EXISTING terminal-storage routing policies for the Plot1-schema case path
(plot2 companion has one D4 flat). No new routing math; defaults unchanged. A p2 companion is prepared and compiled
in tmp (read-only inputs). Wet steps use a declared synthetic forcing (p2 has no native capture yet). No GPU launch."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import os
FIXTURE_ROOT = Path(os.environ.get("SYRUP_FIXTURE_ROOT", str(Path(__file__).resolve().parents[2])))  # external data/artifact root; see docs/additional_mahleran_cases/portable_fixtures.md

ISO = Path(__file__).resolve().parents[2]
P1_CASE = (FIXTURE_ROOT / "outputs/additional_mahleran_cases/input_p1/maple_case")
ROOT_ROUTING = (FIXTURE_ROOT / "src/maple_syrup/routing.py")
SUPP = (FIXTURE_ROOT / "cases/mahleran_inputs/supplemental/mahleran_305bd95d3212/source_manifest.json")
pytestmark = pytest.mark.skipif(not SUPP.is_file(), reason="p2 supplement not present")


@pytest.fixture(scope="module")
def p2(qualified, tmp_path_factory):
    import prepare_companion as PC

    from maple_syrup.case_import import generate_plot1_case, load_recipe, verify_plot1_case
    root = tmp_path_factory.mktemp("p2")
    PC.prepare("input_p2", root / "prep")
    generate_plot1_case(load_recipe(ISO / "cases/plot2_companion/recipe.yaml", mahleran_root=root / "prep"),
                        root / "case", expected_maple_root=qualified["expected_maple_root"])
    forcing = root / "forcing" / "synthetic_applied_rainfall.csv"
    forcing.parent.mkdir()
    # declared TEST forcing: the first p2 record (18 mm/h) for 120 one-second intervals; not a native capture
    forcing.write_text("start_s,end_s,logged_applied_rain_mm_h\n" + "".join(f"{i},{i + 1},18.0\n" for i in range(120)))
    return {"root": root, "case": root / "case", "forcing": forcing,
            "verified": verify_plot1_case(root / "case", expected_maple_root=qualified["expected_maple_root"])}


def _downstream_terminal_count(graph) -> int:
    rec = np.asarray(graph.receiver).reshape(-1)
    term = set(np.flatnonzero(np.asarray(graph.pit_storage).reshape(-1)).tolist())
    n = 0
    for i in np.flatnonzero(np.asarray(graph.active).reshape(-1)):
        j = int(i)
        while j not in term and rec[j] >= 0:
            j = int(rec[j])
        n += j in term
    return n


def test_routing_defaults_refuse_p2_and_both_opt_ins_give_one_terminal_flat(p2):
    from maple_syrup.routing import RoutingGraphError, plot1_routing_graph
    v = p2["verified"]
    with pytest.raises(RoutingGraphError, match="no filling, carving or pit storage"):
        plot1_routing_graph(v.fields, v.report)
    with pytest.raises(RoutingGraphError, match="flat-sink storage"):
        plot1_routing_graph(v.fields, v.report, allow_pit_storage=True)
    with pytest.raises(RoutingGraphError, match="needs it"):
        plot1_routing_graph(v.fields, v.report, allow_flat_storage=True)
    with pytest.raises(RoutingGraphError, match="must be bool"):
        plot1_routing_graph(v.fields, v.report, allow_pit_storage=1)
    g = plot1_routing_graph(v.fields, v.report, allow_pit_storage=True, allow_flat_storage=True)
    assert g.policy == "masked_nodata=False;pit_storage=True;flat_storage=True"
    assert np.argwhere(np.asarray(g.pit_storage)).tolist() == [[22, 0]]
    assert int(np.asarray(g.flat_storage).sum()) == 1
    assert _downstream_terminal_count(g) == 17 and int(np.asarray(g.active).sum()) - 17 == 1183


@pytest.mark.skipif(not (P1_CASE.is_dir() and ROOT_ROUTING.is_file()), reason="root p1 case / routing absent")
def test_p1_default_graph_identical_to_root_routing_module(qualified):
    from maple_syrup.case_import import verify_plot1_case
    from maple_syrup.routing import plot1_routing_graph
    import sys
    spec = importlib.util.spec_from_file_location("root_routing_baseline", ROOT_ROUTING)
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old  # dataclasses resolve their module through sys.modules during exec
    try:
        spec.loader.exec_module(old)
    finally:
        sys.modules.pop(spec.name, None)
    v = verify_plot1_case(P1_CASE, expected_maple_root=qualified["expected_maple_root"])
    new_g, old_g = plot1_routing_graph(v.fields, v.report), old.plot1_routing_graph(v.fields, v.report)
    assert new_g.policy == old_g.policy == "strict" and new_g.input_sha256 == old_g.input_sha256
    for name in ("aspect", "slope", "receiver", "outlet", "active", "level"):
        assert np.array_equal(getattr(new_g, name), getattr(old_g, name)), name


def test_legacy_case_and_driver_refusals_before_any_work(qualified, tmp_path):
    from maple_syrup import legacy_driver as D
    from maple_syrup import legacy_gpu_driver as G
    from maple_syrup.legacy_case import LegacyCaseError, legacy_case_for
    missing = tmp_path / "never_verified"
    with pytest.raises(LegacyCaseError, match="plot1 only"):
        legacy_case_for("rfid", missing, allow_pit_storage=True)
    with pytest.raises(LegacyCaseError, match="needs it"):
        legacy_case_for("plot1", missing, allow_flat_storage=True)
    with pytest.raises(LegacyCaseError, match="must be bool"):
        legacy_case_for("plot1", missing, allow_pit_storage="yes")
    base = ["--case", str(missing), "--output", str(tmp_path / "o")]
    for argv, msg in ((["--case-kind", "plot1", "--allow-flat-storage"], "needs it"),
                      (["--case-kind", "chastre", "--allow-pit-storage"], "plot1 only")):
        with pytest.raises(D.DriverError, match=msg):
            D.validate_controls(D.build_parser().parse_args(argv + base))
        with pytest.raises(D.DriverError, match=msg):
            G.validate_gpu_controls(G.build_parser().parse_args(argv + base))  # preparation only: no device touched
    old_ns = D.build_parser().parse_args(["--case-kind", "plot1"] + base)
    del old_ns.allow_pit_storage, old_ns.allow_flat_storage  # an older Namespace without the new attributes
    D.validate_controls(old_ns)
    assert D.storage_options(old_ns) == (False, False)
    assert not (tmp_path / "o").exists()


def test_legacy_cpu_replay_with_terminal_flat(p2, qualified, tmp_path):
    from maple_syrup import legacy_driver as D
    out = tmp_path / "legacy"
    args = D.build_parser().parse_args(["--case-kind", "plot1", "--case", str(p2["case"]), "--output", str(out),
                                        "--end-s", "60", "--applied-rainfall", str(p2["forcing"]),
                                        "--allow-pit-storage", "--allow-flat-storage", "--progress-every-s", "0"])
    summary = D.run(args)
    rp = summary["routing_policy"]
    assert rp["graph_policy"].endswith("flat_storage=True") and rp["n_terminal_storage_cells"] == 1
    assert rp["n_flat_sink_cells"] == 1 and summary["config"]["allow_flat_storage"] is True
    assert summary["terminal_storage"]["n_terminal_storage_cells"] == 1
    assert summary["water"]["whole_storm_budget"]["closed"]
    z = np.load(out / "legacy_ledger.npz")
    assert np.argwhere(z["terminal_storage"]).tolist() == [[22, 0]]


def test_frozen_bed_cpu_wet_steps_conserve_with_terminal_flat(p2, qualified, tmp_path):
    import run_frozen_bed as R
    with pytest.raises(R.FrozenBedError, match="needs it"):
        R.run_frozen_bed(p2["case"], tmp_path / "x", applied_rainfall_csv=p2["forcing"], allow_flat_storage=True)
    from maple_syrup.routing import RoutingGraphError
    with pytest.raises(RoutingGraphError, match="unsupported sinks"):  # the strict default still refuses p2
        R.run_frozen_bed(p2["case"], tmp_path / "y", applied_rainfall_csv=p2["forcing"], end_s=5.0,
                         expected_maple_root=qualified["expected_maple_root"])
    assert not (tmp_path / "x").exists() and not (tmp_path / "y").exists()
    s = R.run_frozen_bed(p2["case"], tmp_path / "w", applied_rainfall_csv=p2["forcing"], end_s=60.0,
                         expected_maple_root=qualified["expected_maple_root"], allow_pit_storage=True,
                         allow_flat_storage=True)
    rp = s["mode"]["routing_policy"]
    assert rp["n_terminal_storage_cells"] == 1 and rp["graph_policy"].endswith("flat_storage=True")
    c = s["sediment"]["closure"]
    assert c["closed"] and c["request_reconciled"] and s["sediment"]["exchange"]["nonzero"]
    assert abs(s["water"]["residual_m3"]) <= s["water"]["tolerance_m3"]
    assert s["mode"]["frozen_geometry"]["frozen"]
