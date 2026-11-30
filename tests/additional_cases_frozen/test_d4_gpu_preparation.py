"""Task D4 PREPARATION-ONLY tests of `legacy_gpu_driver.gpu_hydrology_inputs`: the second (device-side) case preparation
must reproduce the admitted host graph's routing policy. The real `prepare_verified_sediment_case` is spied and run with
backend "numpy" (no GPU in these tests): the forwarded keywords and the existing host/device digest check are exercised on
actual prepared objects. This is NOT a GPU verification; root runs the real device."""

from __future__ import annotations

import types
from pathlib import Path

import pytest
import os
FIXTURE_ROOT = Path(os.environ.get("SYRUP_FIXTURE_ROOT", str(Path(__file__).resolve().parents[2])))  # external data/artifact root; see docs/additional_mahleran_cases/portable_fixtures.md

ISO = Path(__file__).resolve().parents[2]
P1_CASE = (FIXTURE_ROOT / "outputs/additional_mahleran_cases/input_p1/maple_case")
SUPP = (FIXTURE_ROOT / "cases/mahleran_inputs/supplemental/mahleran_305bd95d3212/source_manifest.json")


def test_policy_kwargs_parse_known_policies_and_refuse_unknown(qualified):
    from maple_syrup import legacy_driver as D
    from maple_syrup.legacy_gpu_driver import plot1_graph_policy_kwargs as kw
    g = lambda policy: types.SimpleNamespace(policy=policy)  # noqa: E731  (only the policy string is read)
    assert kw(g("strict")) == {}
    assert kw(g("masked_nodata=False;pit_storage=True")) == {"allow_pit_storage": True, "allow_flat_storage": False}
    assert kw(g("masked_nodata=False;pit_storage=True;flat_storage=True")) == {"allow_pit_storage": True,
                                                                              "allow_flat_storage": True}
    # Task G: a masked-nodata policy is now FORWARDED as the explicit opt-in (the preparation then requires the import's
    # declared masked_input policy to equal it exactly), never dropped.
    assert kw(g("masked_nodata=True;pit_storage=True;flat_storage=True")) == {
        "allow_pit_storage": True, "allow_flat_storage": True, "allow_masked_nodata": True}
    for bad, msg in (("pit_storage=maybe", "cannot be reproduced"),
                     ("unknown_policy", "cannot be reproduced"), ("masked_nodata=False;pit_storage=False;flat_storage=True",
                                                                   "cannot be reproduced")):
        with pytest.raises(D.DriverError, match=msg):
            kw(g(bad))


@pytest.fixture
def spy(monkeypatch):
    """Record every call of the real preparation and run it on the host backend (preparation-only)."""
    import maple_syrup.sediment_experiment as se
    real, calls = se.prepare_verified_sediment_case, []

    def recorder(verified, **kwargs):
        calls.append(dict(kwargs))
        return real(verified, **{**kwargs, "backend": "numpy"})
    monkeypatch.setattr(se, "prepare_verified_sediment_case", recorder)
    return calls


@pytest.mark.skipif(not P1_CASE.is_dir(), reason="root p1 case absent")
def test_default_p1_keeps_historical_call_shape_and_digest(qualified, spy, monkeypatch):
    from maple_syrup.legacy_case import legacy_case_for
    from maple_syrup.legacy_gpu_driver import gpu_hydrology_inputs
    monkeypatch.setenv("MAPLE_SYRUP_EXPECTED_MAPLE_ROOT", str(qualified["expected_maple_root"]))
    case = legacy_case_for("plot1", P1_CASE)
    spy.clear()
    graph, _column, _field, _storm = gpu_hydrology_inputs(case)
    assert spy == [{"backend": "cupy", "end_s": case.end_s}]  # no policy keywords: the strict historical call
    assert graph.input_sha256 == case.graph.input_sha256 and graph.policy == "strict"


@pytest.fixture(scope="module")
def p2_case(qualified, tmp_path_factory):
    if not SUPP.is_file():
        pytest.skip("p2 supplement absent")
    import prepare_companion as PC

    from maple_syrup.case_import import generate_plot1_case, load_recipe
    root = tmp_path_factory.mktemp("d4p2")
    PC.prepare("input_p2", root / "prep")
    generate_plot1_case(load_recipe(ISO / "cases/plot2_companion/recipe.yaml", mahleran_root=root / "prep"),
                        root / "case", expected_maple_root=qualified["expected_maple_root"])
    return root / "case"


def test_explicit_p2_forwards_the_admitted_pit_and_flat_policy(qualified, p2_case, spy, monkeypatch):
    from maple_syrup.legacy_case import legacy_case_for
    from maple_syrup.legacy_gpu_driver import gpu_hydrology_inputs
    monkeypatch.setenv("MAPLE_SYRUP_EXPECTED_MAPLE_ROOT", str(qualified["expected_maple_root"]))
    case = legacy_case_for("plot1", p2_case, allow_pit_storage=True, allow_flat_storage=True)
    spy.clear()
    graph, _column, _field, _storm = gpu_hydrology_inputs(case)
    assert spy == [{"backend": "cupy", "end_s": case.end_s, "allow_pit_storage": True, "allow_flat_storage": True}]
    assert graph.input_sha256 == case.graph.input_sha256
    assert graph.policy == case.graph.policy == "masked_nodata=False;pit_storage=True;flat_storage=True"


@pytest.mark.skipif(not P1_CASE.is_dir(), reason="root p1 case absent")
def test_host_device_digest_mismatch_still_refused(qualified, p2_case, monkeypatch):
    """The existing digest guard: a device preparation of a DIFFERENT actual case (P1) for the P2 host case is refused."""
    import maple_syrup.sediment_experiment as se
    from maple_syrup import legacy_driver as D
    from maple_syrup.case_import import verify_plot1_case
    from maple_syrup.legacy_case import legacy_case_for
    from maple_syrup.legacy_gpu_driver import gpu_hydrology_inputs
    monkeypatch.setenv("MAPLE_SYRUP_EXPECTED_MAPLE_ROOT", str(qualified["expected_maple_root"]))
    case = legacy_case_for("plot1", p2_case, allow_pit_storage=True, allow_flat_storage=True)
    other = se.prepare_verified_sediment_case(verify_plot1_case(P1_CASE), backend="numpy")
    monkeypatch.setattr(se, "prepare_verified_sediment_case", lambda verified, **kwargs: other)
    with pytest.raises(D.DriverError, match="digest mismatch"):
        gpu_hydrology_inputs(case)
