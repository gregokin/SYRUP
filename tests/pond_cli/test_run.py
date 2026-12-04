"""REAL short CLI runs (subprocess, CPU) of every solver on the verified Plot 1 case, config-vs-native equality, honest horizon/completion,
checkpoint resume and restart refusals. Short horizons only: these prove the interface composes the native event, not a storm."""
import json
import os
import shutil

import numpy as np
import pytest

from helpers import cli, summary, write

pytestmark = pytest.mark.skipif(os.environ.get("POND_CLI_SKIP_RUNS") == "1", reason="runs disabled")

LI = "solver:\n  kind: local_inertial\n"
M5 = "solver:\n  kind: method5\n"
IP = "solver:\n  kind: implicit_pressure\n"


def arrays(tmp, out):
    with np.load(tmp / out / "final_arrays.npz") as z:
        return {k: z[k].copy() for k in z.files}


def native_reference(case, end_s, hydraulic, report_every_s):
    """The same event assembled by hand from the SAME existing APIs (not through pond_experiment) and advanced with identical segments."""
    import dataclasses

    from maple.core.backend import to_host
    from maple.core.parameters.avalanching import AvalanchingSpec

    from maple_syrup.case_import import verify_plot1_case
    from maple_syrup.experimental_hydrology import open_faces_from_graph
    from maple_syrup.experimental_storm import ExperimentalControl
    from maple_syrup.pond_event import PondEvent, PondEventControl
    from maple_syrup.pond_network import build_pond_topology
    from maple_syrup.sediment_experiment import prepare_verified_sediment_case

    v = verify_plot1_case(case)
    p = prepare_verified_sediment_case(v, backend="numpy")
    g = p["graph"]
    topo = build_pond_topology(np.asarray(v.fields["legacy_full_elevation_m"], float), np.asarray(g.active), np.asarray(g.friction_factor), g.dx_m,
                               open_faces_from_graph(g))
    ctx = dataclasses.replace(p["context"], avalanching_spec=AvalanchingSpec(enabled=False))
    ev = PondEvent(ctx, p["column"], p["sediment"], p["schedule"], topo,
                   control=PondEventControl(backend="numpy", hydraulic=hydraulic, time=ExperimentalControl(max_dt_s=0.5)),
                   vegetation_cover_fraction=np.asarray(v.fields["vegetation_cover_fraction"], float), rain_scale=np.asarray(p["host"]["rainfall_scale"], float))
    st = ev.initial_state(p["state0"].bed, p["soil0"])
    while st.t_s < end_s:
        st = ev.evolve(st, min(end_s, st.t_s + report_every_s)).state
    return {"depth_m": to_host(st.hydraulic.depth_m), "soil_water_m": to_host(st.hydraulic.soil_water_m)}


@pytest.mark.parametrize("name, solver", [("li", LI), ("m5", M5), ("ip", IP)])
def test_each_solver_runs_natively_records_options_audits_and_is_honest_about_the_horizon(tmp_path, case_dir, name, solver):
    p = write(tmp_path, name, case_dir, solver)
    r = cli("--config", p, check=True)
    s = summary(tmp_path, f"out_{name}")
    assert s["status"] == "horizon_only" and s["genuine_completion"] is False and s["completion"]["status"] == "horizon_only"
    assert s["horizon_reached"] is True and s["stop_reason"] is None and s["t_final_s"] == 4.0
    assert s["final_audit"]["water"]["closes"] and s["final_audit"]["sediment"]["closes"]
    assert s["source_stability"]["stable"] is True and s["report_rows_truncated"] is False and len(s["raw_config_sha256"]) == 64
    assert s["effective_options"]["solver"]["kind"] == {"li": "local_inertial", "m5": "method5", "ip": "implicit_pressure"}[name]
    rep = {"li": "HydraulicControl", "m5": "Method5HydraulicControl", "ip": "ImplicitPressureHydraulicControl"}[name]
    assert rep in s["event_control_repr"]
    assert (tmp_path / f"out_{name}" / "config.yaml").read_bytes() == p.read_bytes()
    assert (tmp_path / f"out_{name}" / "report.csv").read_text().count("\n") >= 3
    a = arrays(tmp_path, f"out_{name}")
    assert np.isfinite(a["depth_m"]).all() and (a["depth_m"] >= 0).all()
    # a second run into the same output directory is refused before anything is read
    again = cli("--config", p)
    assert again.returncode == 2 and "already exists" in again.stderr


def test_default_donor_run_is_bitwise_the_native_event_and_the_explicit_donor_run(tmp_path, case_dir):
    from maple_syrup.experimental_hydrology import HydraulicControl

    d = write(tmp_path, "d", case_dir, LI)
    e = write(tmp_path, "e", case_dir, "solver:\n  kind: local_inertial\n  limiter: donor\n")
    cli("--config", d, check=True)
    cli("--config", e, check=True)
    ad, ae = arrays(tmp_path, "out_d"), arrays(tmp_path, "out_e")
    for k in ad:
        assert np.array_equal(ad[k], ae[k]), k
    ref = native_reference(case_dir, 4.0, HydraulicControl(friction_treatment="implicit_quadratic"), 2.0)
    for k in ref:
        assert np.array_equal(ad[k], ref[k]), f"CLI differs from the hand-assembled native event: {k}"
    sd, se = summary(tmp_path, "out_d"), summary(tmp_path, "out_e")
    assert sd["event_control_repr"] == se["event_control_repr"] and "limiter='donor'" in sd["event_control_repr"]


def test_explicit_off_is_a_distinct_recorded_option_and_matches_the_native_off_event(tmp_path, case_dir):
    from maple_syrup.experimental_hydrology import HydraulicControl

    o = write(tmp_path, "o", case_dir, 'solver:\n  kind: local_inertial\n  limiter: "off"\n')
    cli("--config", o, check=True)
    s = summary(tmp_path, "o".join(["out_", ""]))
    assert "limiter='off'" in s["event_control_repr"] and s["effective_options"]["solver"]["limiter_source"] == "explicit"
    ref = native_reference(case_dir, 4.0, HydraulicControl(friction_treatment="implicit_quadratic", limiter="off"), 2.0)
    a = arrays(tmp_path, "out_o")
    for k in ref:
        assert np.array_equal(a[k], ref[k]), k


def test_numba_backend_and_damping_weight_run_and_are_recorded(tmp_path, case_dir):
    pytest.importorskip("numba")
    p = write(tmp_path, "n", case_dir, "solver:\n  kind: local_inertial\n  momentum_weight: 0.9\n", backend="numba")
    cli("--config", p, check=True)
    s = summary(tmp_path, "out_n")
    assert "DampedHydraulicControl" in s["event_control_repr"] and "momentum_weight=0.9" in s["event_control_repr"] and s["effective_options"]["backend"] == "numba"
    assert s["final_audit"]["water"]["closes"]


def test_a_requested_completion_that_cannot_be_established_is_incomplete_not_complete(tmp_path, case_dir):
    p = write(tmp_path, "c", case_dir, LI, extra_event="  completion:\n    mode: finalize\n    max_end_s: 8.0\n")
    r = cli("--config", p)
    assert r.returncode == 3, (r.stdout, r.stderr)
    s = summary(tmp_path, "out_c")
    assert s["status"] == "incomplete" and s["genuine_completion"] is False and s["completion"]["status"] == "incomplete"


def test_cuda_without_a_selected_device_is_a_refusal_never_a_cpu_fallback(tmp_path, case_dir):
    # CUDA_VISIBLE_DEVICES is empty under the CPU-only runner: nothing may run, nothing may be created
    p = write(tmp_path, "g", case_dir, LI, backend="cuda")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "-m", "maple_syrup.pond_experiment", "--config", str(p)], capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 2 and "no fallback" in r.stderr
    assert not (tmp_path / "out_g").exists()


def test_checkpoint_resume_is_bitwise_and_changed_inputs_are_refused(tmp_path, case_dir):
    ck = "checkpoint:\n  dir: ck\n  every_s: 2.0\n  keep_last: 3\n"  # cadence (2 s) independent of, and finer than, the report window (5 s)
    first = write(tmp_path, "r1", case_dir, LI, end_s=6.0, report_every_s=5.0, tail=ck)
    cli("--config", first, check=True)
    ckpts = sorted((tmp_path / "ck").glob("ckpt_*")) + [tmp_path / "ck" / "horizon"]
    assert len(ckpts) >= 3 and (tmp_path / "ck" / "horizon").is_dir(), "periodic (every_s < report_every_s) and horizon checkpoints expected"
    assert summary(tmp_path, "out_r1")["horizon_checkpoint"].endswith("horizon")
    straight = write(tmp_path, "r0", case_dir, LI, end_s=8.0)
    cli("--config", straight, check=True)
    resumed = write(tmp_path, "r2", case_dir, LI, end_s=8.0, tail=f"checkpoint:\n  resume: {ckpts[-1]}\n")
    cli("--config", resumed, check=True)
    s = summary(tmp_path, "out_r2")
    assert s["resumed_from"] == str(ckpts[-1])
    a0, a2 = arrays(tmp_path, "out_r0"), arrays(tmp_path, "out_r2")
    for k in a0:
        assert np.array_equal(a0[k], a2[k]), f"resume differs from the uninterrupted run: {k}"
    # a changed solver option is a different physical identity: the actual codec refuses
    bad = write(tmp_path, "r3", case_dir, "solver:\n  kind: local_inertial\n  limiter: \"off\"\n", end_s=8.0, tail=f"checkpoint:\n  resume: {ckpts[-1]}\n")
    r = cli("--config", bad)
    assert r.returncode == 1 and "identity differs" in r.stderr, r.stderr
    wrong = write(tmp_path, "r4", case_dir, M5, end_s=8.0, tail=f"checkpoint:\n  resume: {ckpts[-1]}\n")
    assert cli("--config", wrong).returncode == 1


def test_installed_entry_point_declaration_binds_to_the_module():
    import importlib
    import tomllib
    from pathlib import Path

    meta = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())
    target = meta["project"]["scripts"]["maple-syrup-pond"]
    mod, fn = target.split(":")
    assert callable(getattr(importlib.import_module(mod), fn)) and "pyyaml" in meta["project"]["dependencies"]


def test_run_level_step_budget_is_not_reset_by_reporting_windows(tmp_path, case_dir):
    p = write(tmp_path, "b", case_dir, LI, end_s=40.0, report_every_s=1.0)
    text = p.read_text().replace("time: {max_dt_s: 0.5}", "time: {max_dt_s: 0.5, max_steps: 6}")
    p.write_text(text)
    r = cli("--config", p)
    assert r.returncode == 3, (r.stdout, r.stderr)
    s = summary(tmp_path, "out_b")
    assert s["status"] == "incomplete" and s["stop_reason"] in ("run_max_steps", "max_steps") and s["n_accepted_steps"] <= 6 and s["t_final_s"] < 40.0


def test_a_source_change_during_the_run_is_a_failure_not_an_annotation(tmp_path, case_dir, monkeypatch):
    from maple_syrup import pond_experiment as pe

    p = write(tmp_path, "s", case_dir, LI, end_s=2.0, report_every_s=1.0)
    real = pe._source_digests_now
    calls = []

    def fake(prov):
        calls.append(1)
        d = real(prov)
        return d if len(calls) == 1 else {**d, "maple": "0" * 64}

    monkeypatch.setattr(pe, "_source_digests_now", fake)
    with pytest.raises(pe.PondSourceChanged):
        pe.run(pe.load_config(p))
    s = json.loads((tmp_path / "out_s" / "summary.json").read_text())
    assert s["status"] == "failed_source_changed" and s["genuine_completion"] is False and s["source_stability"]["stable"] is False
    assert (tmp_path / "out_s" / "FAILED.json").is_file()


def test_oversized_or_nonregular_parameter_files_are_refused_before_parsing(tmp_path):
    from maple_syrup import pond_experiment as pe

    big = tmp_path / "big.yaml"
    big.write_bytes(b"#" * (pe.MAX_YAML_BYTES + 5))
    with pytest.raises(pe.PondRunConfigError, match="larger"):
        pe.load_config(big)
    link = tmp_path / "link.yaml"
    link.symlink_to(big)
    with pytest.raises(pe.PondRunConfigError):
        pe.load_config(link)
    with pytest.raises(pe.PondRunConfigError, match="regular"):
        pe.load_config(tmp_path)
