"""Correction-1 controls: positive finalize / retain_water completion on a dry genuine case (original default quiet gates), the final checkpoint at the actual
last-accepted clock, restart across spelled-out defaults, source-stability failures, protected paths. Real CPU runs on the verified Plot 1 case."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from helpers import DRY, cli, summary, write

LI = "solver:\n  kind: local_inertial\n"
LI_SPELLED = ("solver:\n  kind: local_inertial\n  cfl_max: 0.5\n  limiter: donor\n  friction_treatment: implicit_quadratic\n  momentum_weight: 1.0\n")
CK = "checkpoint:\n  dir: ck\n  every_s: 5.0\n"


def dry(tmp, case, name, mode, *, solver=LI, end_s=10.0, max_end=400.0, tail=CK):
    return write(tmp, name, case, solver, end_s=end_s, report_every_s=5.0, rain=DRY, max_dt=10.0,
                 extra_event=f"  completion:\n    mode: {mode}\n    max_end_s: {max_end}\n", tail=tail)


def arrays(tmp, out):
    with np.load(tmp / out / "final_arrays.npz") as z:
        return {k: z[k].copy() for k in z.files}


def test_finalize_completes_genuinely_with_the_original_gates_and_saves_the_dry_handoff(tmp_path, case_dir):
    cli("--config", dry(tmp_path, case_dir, "f", "finalize"), check=True)
    s = summary(tmp_path, "out_f")
    assert s["status"] == "complete" and s["genuine_completion"] is True and s["completion"]["status"] == "complete"
    assert s["final_audit"]["water"]["closes"] and s["final_audit"]["sediment"]["closes"] and s["final_audit"]["status"] != "wet"
    assert s["t_final_s"] > 10.0 and s["completion_policy_repr"].count("hold_s=60.0") == 1  # default 60 s quiet hold, no loosened gate
    assert s["final_checkpoint"]["role"] == "dry_handoff" and (tmp_path / "ck" / "complete").is_dir()
    a = arrays(tmp_path, "out_f")
    assert {"depth_m", "soil_water_m", "qx_m2_s", "qy_m2_s", "mobile_mass_by_cell_class_kg", "active_layer_mass_kg"} <= set(a)
    assert a["mobile_mass_by_cell_class_kg"].shape[-1] == 6 and not a["depth_m"].any()


def test_retain_water_completes_and_the_final_checkpoint_restarts_from_its_actual_clock(tmp_path, case_dir):
    cli("--config", dry(tmp_path, case_dir, "t", "retain_water"), check=True)
    s = summary(tmp_path, "out_t")
    assert s["status"] == "complete" and s["genuine_completion"] is True and s["final_checkpoint"]["role"] == "retained_wet"
    t_final = s["t_final_s"]
    assert t_final > 10.0 and (tmp_path / "ck" / "final").is_dir()
    resumed = write(tmp_path, "t2", case_dir, LI, end_s=t_final + 20.0, rain=DRY, max_dt=10.0, tail=f"checkpoint:\n  resume: {tmp_path / 'ck' / 'final'}\n")
    cli("--config", resumed, check=True)
    s2 = summary(tmp_path, "out_t2")
    assert s2["resumed_t_s"] == t_final and s2["t_final_s"] == t_final + 20.0


def test_incomplete_completion_keeps_and_saves_the_actual_last_accepted_state_beyond_the_horizon(tmp_path, case_dir):
    # the case's own storm is still raining: the search runs past the 4 s horizon to max_end_s, fails, and the latest accepted state is saved
    p = write(tmp_path, "i", case_dir, LI, end_s=4.0, report_every_s=2.0, extra_event="  completion:\n    mode: finalize\n    max_end_s: 8.0\n", tail=CK)
    r = cli("--config", p)
    assert r.returncode == 3, r.stderr
    s = summary(tmp_path, "out_i")
    assert s["status"] == "incomplete" and s["genuine_completion"] is False and s["t_final_s"] == 8.0
    assert s["final_checkpoint"] == {"path": str(tmp_path / "ck" / "last_accepted"), "role": "wet_last_accepted", "t_s": 8.0}
    assert s["horizon_checkpoint"].endswith("horizon")
    resumed = write(tmp_path, "i2", case_dir, LI, end_s=10.0, tail=f"checkpoint:\n  resume: {tmp_path / 'ck' / 'last_accepted'}\n")
    cli("--config", resumed, check=True)
    s2 = summary(tmp_path, "out_i2")
    assert s2["resumed_t_s"] == 8.0 and s2["t_final_s"] == 10.0  # continues from the saved final clock, not from the 4 s horizon


def test_completion_bound_equal_to_the_horizon_never_evolves_backwards(tmp_path, case_dir):
    p = write(tmp_path, "e", case_dir, LI, end_s=10.0, report_every_s=5.0, rain=DRY, max_dt=10.0, extra_event="  completion:\n    mode: finalize\n    max_end_s: 10.0\n", tail=CK)
    r = cli("--config", p)
    assert r.returncode == 3 and "Traceback" not in r.stderr, r.stderr
    s = summary(tmp_path, "out_e")
    assert s["status"] == "incomplete" and "at_max_end_s" in s["completion"]["reason"] and s["t_final_s"] == 10.0
    assert s["final_checkpoint"]["role"] == "wet_last_accepted" and s["final_checkpoint"]["t_s"] == 10.0


def test_completion_bound_below_the_default_horizon_is_refused_before_any_output(tmp_path, case_dir):
    p = write(tmp_path, "b", case_dir, LI, end_s=4.0, tail="")
    text = p.read_text().replace("event:\n  end_s: 4.0\n", "event:\n  completion:\n    mode: finalize\n    max_end_s: 100.0\n")  # default horizon = the case storm (5400 s)
    p.write_text(text)
    r = cli("--config", p)
    assert r.returncode == 2 and "below the horizon" in r.stderr
    assert not (tmp_path / "out_b").exists()


def test_a_default_run_resumes_under_spelled_out_defaults_and_different_physics_or_forcing_refuse(tmp_path, case_dir):
    first = write(tmp_path, "d1", case_dir, LI, end_s=4.0, tail=CK)
    cli("--config", first, check=True)
    ck = tmp_path / "ck" / "horizon"
    straight = write(tmp_path, "d0", case_dir, LI, end_s=6.0)
    cli("--config", straight, check=True)
    spelled = write(tmp_path, "d2", case_dir, LI_SPELLED, end_s=6.0, tail=f"checkpoint:\n  resume: {ck}\n")
    spelled.write_text(spelled.read_text().replace("time: {max_dt_s: 0.5}", "time: {max_dt_s: 0.5, min_dt_s: 0.0009765625, max_retries: 10, max_steps: 10000000}"))
    cli("--config", spelled, check=True)
    a0, a2 = arrays(tmp_path, "out_d0"), arrays(tmp_path, "out_d2")
    for k in a0:
        assert np.array_equal(a0[k], a2[k]), k
    off = write(tmp_path, "d3", case_dir, "solver:\n  kind: local_inertial\n  limiter: \"off\"\n", end_s=6.0, tail=f"checkpoint:\n  resume: {ck}\n")
    assert cli("--config", off).returncode == 1
    other = write(tmp_path, "d4", case_dir, "solver:\n  kind: method5\n", end_s=6.0, tail=f"checkpoint:\n  resume: {ck}\n")
    assert cli("--config", other).returncode == 1
    forcing = write(tmp_path, "d5", case_dir, LI, end_s=6.0, rain="rainfall:\n  kind: constant\n  start_s: 0\n  end_s: 1000\n  intensity_mm_per_h: 10.0\n", tail=f"checkpoint:\n  resume: {ck}\n")
    r = cli("--config", forcing)
    assert r.returncode == 1 and "identity differs" in r.stderr


def test_source_change_during_preparation_is_not_adopted_as_the_baseline(tmp_path, case_dir, monkeypatch):
    from maple_syrup import pond_experiment as pe

    p = write(tmp_path, "p", case_dir, LI, end_s=2.0)
    real = pe._source_digests_now
    monkeypatch.setattr(pe, "_source_digests_now", lambda prov: {**real(prov), "maple_syrup": "f" * 64})
    with pytest.raises(pe.PondSourceChanged, match="DURING preparation"):
        pe.run(pe.load_config(p))
    assert not (tmp_path / "out_p").exists()


def test_an_unreadable_source_at_the_end_is_a_failure_with_a_truthful_receipt(tmp_path, case_dir, monkeypatch):
    from maple_syrup import pond_experiment as pe

    p = write(tmp_path, "u", case_dir, LI, end_s=2.0, report_every_s=1.0)
    real, calls = pe._source_digests_now, []

    def reader(prov):
        calls.append(1)
        if len(calls) >= 2:
            raise OSError("simulated unreadable source tree")
        return real(prov)

    monkeypatch.setattr(pe, "_source_digests_now", reader)
    rc = pe.main(["--config", str(p)])
    assert rc == 4
    f = json.loads((tmp_path / "out_u" / "FAILED.json").read_text())
    assert f["status"] == "failed_source_unreadable" and f["genuine_completion"] is False and "unreadable" in f["error"]
    assert not (tmp_path / "out_u" / "summary.json").exists()


def test_setup_refuses_an_output_inside_the_imported_source_before_creating_anything(tmp_path, case_dir):
    import maple_syrup

    target = os.path.join(os.path.dirname(maple_syrup.__file__), "pond_cli_must_not_exist")
    p = write(tmp_path, "o", case_dir, LI, out=target)
    r = subprocess.run([sys.executable, "-m", "maple_syrup.pond_experiment", "--config", str(p)], capture_output=True, text=True, env=os.environ.copy(), timeout=300)
    assert r.returncode == 2 and "inside the" in r.stderr and not os.path.exists(target)
