"""Task D3: strict bool guard for the driver storage options (no coercion), the opt-in terminal-storage audit of the
completed P2 whole-program Fortran reference (root outputs read-only; SYRUP case compiled in tmp), and the unchanged
default prepared payload. No model is run, no GPU is touched."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import os
FIXTURE_ROOT = Path(os.environ.get("SYRUP_FIXTURE_ROOT", str(Path(__file__).resolve().parents[2])))  # external data/artifact root; see docs/additional_mahleran_cases/portable_fixtures.md

P2 = (FIXTURE_ROOT / "outputs/additional_mahleran_cases/input_p2")
P1_CASE = (FIXTURE_ROOT / "outputs/additional_mahleran_cases/input_p1/maple_case")
ISO = Path(__file__).resolve().parents[2]
HAVE_P2 = all((P2 / d / "execution.json").is_file() for d in ("fortran_ledger", "fortran_ledger_repeat")) and \
    (P2 / "fortran_prepared_ledger/benchmark_manifest.json").is_file()


def _args(parser, tmp_path, *extra):
    return parser.parse_args(["--case-kind", "plot1", "--case", str(tmp_path / "c"), "--output", str(tmp_path / "o"),
                              *extra])


@pytest.mark.parametrize("bad", ["false", "False", 0, 1, None, "true"])
def test_storage_options_refuse_non_bool_on_cpu_and_gpu_validation(qualified, tmp_path, bad):
    from maple_syrup import legacy_driver as D
    from maple_syrup import legacy_gpu_driver as G
    for parser, validate in ((D.build_parser(), D.validate_controls), (G.build_parser(), G.validate_gpu_controls)):
        for name in ("allow_pit_storage", "allow_flat_storage"):
            ns = _args(parser, tmp_path)
            setattr(ns, name, bad)
            with pytest.raises(D.DriverError, match=f"{name} must be bool"):
                validate(ns)
    assert not (tmp_path / "o").exists()


def test_storage_options_bool_and_absent_attributes(qualified, tmp_path):
    from maple_syrup import legacy_driver as D
    ns = _args(D.build_parser(), tmp_path, "--allow-pit-storage", "--allow-flat-storage")
    assert D.storage_options(ns) == (True, True)
    old = argparse.Namespace(case_kind="plot1")  # an older programmatic Namespace without the new attributes
    assert D.storage_options(old) == (False, False)


def test_audit_flat_without_pit_refused_before_any_read_or_output(qualified, tmp_path):
    import audit_companion as A
    out = tmp_path / "audit"
    with pytest.raises(SystemExit, match="needs it"):
        A.main(["--prepared", str(tmp_path / "nope"), "--run", str(tmp_path / "r"), "--repeat", str(tmp_path / "q"),
                "--case", str(tmp_path / "c"), "--output", str(out), "--allow-flat-storage"])
    assert not out.exists()


@pytest.fixture(scope="module")
def p2_case(qualified, tmp_path_factory):
    if not HAVE_P2:
        pytest.skip("completed root P2 Fortran reference not present")
    from maple_syrup.case_import import generate_plot1_case, load_recipe
    case = tmp_path_factory.mktemp("p2case") / "case"
    generate_plot1_case(load_recipe(ISO / "cases/plot2_companion/recipe.yaml", mahleran_root=P2 / "fortran_prepared_ledger"),
                        case, expected_maple_root=qualified["expected_maple_root"])
    return case


def _audit_argv(case, out, *extra):
    return ["--prepared", str(P2 / "fortran_prepared_ledger"), "--run", str(P2 / "fortran_ledger"),
            "--repeat", str(P2 / "fortran_ledger_repeat"), "--case", str(case), "--output", str(out), *extra]


def test_p2_audit_strict_default_still_refuses_and_writes_nothing(qualified, p2_case, tmp_path, monkeypatch):
    import audit_companion as A

    from maple_syrup.routing import RoutingGraphError
    monkeypatch.setenv("MAPLE_SYRUP_EXPECTED_MAPLE_ROOT", str(qualified["expected_maple_root"]))
    out = tmp_path / "strict"
    with pytest.raises(RoutingGraphError, match="unsupported sinks"):
        A.main(_audit_argv(p2_case, out))
    with pytest.raises(RoutingGraphError, match="flat-sink storage"):  # pit only does not cover a flat
        A.main(_audit_argv(p2_case, out, "--allow-pit-storage"))
    assert not out.exists()


def test_p2_audit_with_explicit_terminal_storage_matches_native_aspect(qualified, p2_case, tmp_path, monkeypatch):
    import audit_companion as A
    monkeypatch.setenv("MAPLE_SYRUP_EXPECTED_MAPLE_ROOT", str(qualified["expected_maple_root"]))
    out = tmp_path / "audit"
    assert A.main(_audit_argv(p2_case, out, "--allow-pit-storage", "--allow-flat-storage")) == 0
    s = json.loads((out / "summary.json").read_text())
    rp = s["routing_policy"]
    assert rp["graph_policy"] == "masked_nodata=False;pit_storage=True;flat_storage=True"
    assert rp["n_terminal_storage_cells"] == 1 and rp["n_flat_sink_cells"] == 1
    assert rp["terminal_cells_maple_rc"] == [[22, 0]] and rp["fortran_aspect_at_terminal_cells"] == [0]
    assert s["routing_matches_imported_syrup_cells"] == 1200 and s["case"] == "input_p2"
    aspect = np.load(out / "routing_aspect_maple_order.npy")
    assert aspect[22, 0] == 0 and int((aspect == 0).sum()) == 1
    for name in (P2 / "fortran_ledger/execution.json", P2 / "fortran_prepared_ledger/benchmark_manifest.json"):
        assert name.is_file()  # root inputs only read


@pytest.mark.skipif(not P1_CASE.is_dir(), reason="root p1 case absent")
def test_default_prepared_payload_keys_unchanged_and_opt_in_record_uses_graph_policy(qualified, p2_case, monkeypatch):
    from maple_syrup.case_import import verify_plot1_case
    from maple_syrup.legacy_case import legacy_case_for
    from maple_syrup.sediment_experiment import prepare_verified_sediment_case
    root = qualified["expected_maple_root"]
    strict = prepare_verified_sediment_case(verify_plot1_case(P1_CASE, expected_maple_root=root))
    opted = prepare_verified_sediment_case(verify_plot1_case(p2_case, expected_maple_root=root),
                                           allow_pit_storage=True, allow_flat_storage=True)
    assert "graph_policy" not in strict and set(strict) == set(opted)
    assert strict["graph"].policy == "strict" and opted["graph"].policy.endswith("flat_storage=True")
    monkeypatch.setenv("MAPLE_SYRUP_EXPECTED_MAPLE_ROOT", str(root))
    case = legacy_case_for("plot1", p2_case, allow_pit_storage=True, allow_flat_storage=True)
    assert case.record["routing_policy"]["graph_policy"] == case.graph.policy
