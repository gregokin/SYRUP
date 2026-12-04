"""Parameter-file parsing, method-aware defaults and refusals. No case is read and no device is used (the loader validates first)."""
from pathlib import Path

import pytest

from maple_syrup.pond_experiment import PondRunConfigError, parse_config

BASE = """schema: maple_syrup.pond_run/1
case: {kind: verified_plot1, dir: some_case, avalanching: disabled}
output: {dir: new_out}
"""


def cfg(tmp_path, solver, extra=""):
    return parse_config((BASE + solver + extra).encode(), tmp_path / "run.yaml")


def test_local_inertial_defaults_are_donor_weight_one_implicit_friction(tmp_path):
    from maple_syrup.experimental_hydrology import HydraulicControl

    c = cfg(tmp_path, "solver: {kind: local_inertial}\n")
    assert c.hydraulic == HydraulicControl(limiter="donor", friction_treatment="implicit_quadratic")
    assert repr(c.hydraulic) == repr(HydraulicControl(limiter="donor", friction_treatment="implicit_quadratic"))
    assert c.hydraulic_declared["limiter_source"].startswith("default") and c.hydraulic_declared["momentum_weight"] == 1.0
    assert c.backend == "numpy" and c.completion_mode == "none"


def test_default_donor_equals_explicit_donor_and_off_is_a_distinct_recorded_identity(tmp_path):
    from maple_syrup.pond_event import _control_identity  # noqa: F401  (identity helper exists)

    d = cfg(tmp_path, "solver: {kind: local_inertial}\n")
    e = cfg(tmp_path, "solver: {kind: local_inertial, limiter: donor}\n")
    o = cfg(tmp_path, 'solver: {kind: local_inertial, limiter: "off"}\n')
    assert repr(d.hydraulic) == repr(e.hydraulic) and d.hydraulic == e.hydraulic
    assert o.hydraulic.limiter == "off" and repr(o.hydraulic) != repr(d.hydraulic)


def test_damping_weight_selects_the_damped_class_and_range_is_enforced(tmp_path):
    c = cfg(tmp_path, "solver: {kind: local_inertial, momentum_weight: 0.8}\n")
    assert type(c.hydraulic).__name__ == "DampedHydraulicControl" and c.hydraulic.momentum_weight == 0.8
    for bad in ("0.5", "1.5", "true", ".nan", '"x"'):
        with pytest.raises(PondRunConfigError):
            cfg(tmp_path, f"solver: {{kind: local_inertial, momentum_weight: {bad}}}\n")


def test_unquoted_off_is_a_refused_boolean_not_a_silent_limiter_choice(tmp_path):
    with pytest.raises(PondRunConfigError, match="boolean"):
        cfg(tmp_path, "solver: {kind: local_inertial, limiter: off}\n")


@pytest.mark.parametrize("solver, key", [
    ("method5", "limiter: donor"), ("method5", "cfl_max: 0.4"), ("method5", "friction_treatment: lagged"), ("method5", "momentum_weight: 0.9"),
    ("implicit_pressure", "momentum_weight: 0.9"), ("implicit_pressure", "courant_max: 0.4"), ("local_inertial", "courant_max: 0.4"),
    ("local_inertial", "max_sweeps: 3")])
def test_keys_of_another_solver_are_refused_not_ignored(tmp_path, solver, key):
    with pytest.raises(PondRunConfigError, match="unknown key"):
        cfg(tmp_path, f"solver: {{kind: {solver}, {key}}}\n")


def test_implicit_pressure_refuses_donor_and_lagged_but_accepts_explicit_off_and_implicit_friction(tmp_path):
    with pytest.raises(PondRunConfigError, match="donor"):
        cfg(tmp_path, "solver: {kind: implicit_pressure, limiter: donor}\n")
    with pytest.raises(PondRunConfigError, match="implicit_quadratic"):
        cfg(tmp_path, "solver: {kind: implicit_pressure, friction_treatment: lagged}\n")
    c = cfg(tmp_path, 'solver: {kind: implicit_pressure, limiter: "off", friction_treatment: implicit_quadratic, max_sweeps: 8}\n')
    assert c.hydraulic.max_sweeps == 8


def test_method5_fields_and_range(tmp_path):
    c = cfg(tmp_path, "solver: {kind: method5, courant_max: 0.4, bisection_iterations: 30, root_tolerance_m: 1.0e-9}\n")
    assert (c.hydraulic.courant_max, c.hydraulic.bisection_iterations) == (0.4, 30)
    with pytest.raises(PondRunConfigError):
        cfg(tmp_path, "solver: {kind: method5, courant_max: -1}\n")


@pytest.mark.parametrize("text", [
    "solver: {kind: local_inertial, cfl_max: .inf}\n", "solver: {kind: local_inertial, cfl_max: true}\n", "solver: {kind: local_inertial, cfl_max: 0.9}\n",
    "solver: {kind: fancy}\n", "solver: {kind: local_inertial, kind: method5}\n", "solver: {kind: implicit_pressure, max_sweeps: 2.5}\n",
    "solver: {kind: implicit_pressure, max_sweeps: true}\n", "solver: !!python/object/apply:os.getcwd []\n"])
def test_types_ranges_duplicates_and_unsafe_yaml_are_refused(tmp_path, text):
    with pytest.raises(PondRunConfigError):
        cfg(tmp_path, text)


def test_unknown_top_level_and_section_keys_and_wrong_schema(tmp_path):
    with pytest.raises(PondRunConfigError, match="unknown key"):
        cfg(tmp_path, "solver: {kind: local_inertial}\nsurprise: 1\n")
    with pytest.raises(PondRunConfigError, match="unknown key"):
        cfg(tmp_path, "solver: {kind: local_inertial}\ntime: {max_dt: 1}\n")
    with pytest.raises(PondRunConfigError, match="schema"):
        parse_config(BASE.replace("pond_run/1", "other/1").encode() + b"solver: {kind: local_inertial}\n", tmp_path / "r.yaml")
    with pytest.raises(PondRunConfigError, match="avalanching"):
        parse_config(BASE.replace("avalanching: disabled", "avalanching: enabled").encode() + b"solver: {kind: local_inertial}\n", tmp_path / "r.yaml")


def test_paths_resolve_against_the_file_and_existing_or_nested_outputs_are_refused(tmp_path):
    (tmp_path / "sub").mkdir()
    c = parse_config((BASE + "solver: {kind: local_inertial}\n").encode(), tmp_path / "sub" / "run.yaml")
    assert c.case_dir == (tmp_path / "sub" / "some_case").resolve() and c.output_dir == (tmp_path / "sub" / "new_out").resolve()
    (tmp_path / "sub" / "new_out").mkdir()
    with pytest.raises(PondRunConfigError, match="already exists"):
        parse_config((BASE + "solver: {kind: local_inertial}\n").encode(), tmp_path / "sub" / "run.yaml")
    with pytest.raises(PondRunConfigError, match="inside the case"):
        parse_config((BASE.replace("new_out", "some_case/out") + "solver: {kind: local_inertial}\n").encode(), tmp_path / "run.yaml")


def test_completion_mode_needs_its_bound_and_horizon_is_not_completion(tmp_path):
    with pytest.raises(PondRunConfigError, match="max_end_s"):
        cfg(tmp_path, "solver: {kind: local_inertial}\nevent: {completion: {mode: finalize}}\n")
    with pytest.raises(PondRunConfigError, match="max_end_s"):
        cfg(tmp_path, "solver: {kind: local_inertial}\nevent: {completion: {mode: none, max_end_s: 5}}\n")
    c = cfg(tmp_path, "solver: {kind: local_inertial}\nevent: {end_s: 10, completion: {mode: retain_water, max_end_s: 99, hold_s: 5}}\n")
    assert c.completion_mode == "retain_water" and c.policy == {"hold_s": 5.0}


def test_checkpoint_keys_must_pair_and_backend_is_a_closed_set(tmp_path):
    with pytest.raises(PondRunConfigError, match="together"):
        cfg(tmp_path, "solver: {kind: local_inertial}\ncheckpoint: {dir: ck}\n")
    with pytest.raises(PondRunConfigError):
        cfg(tmp_path, "solver: {kind: local_inertial}\nbackend: opencl\n")
    assert cfg(tmp_path, "solver: {kind: method5}\nbackend: cuda\n").backend == "cuda"  # selection parses; availability is checked at run time (never a fallback)


def test_every_shipped_example_parses_and_its_solver_matches_its_name():
    root = Path(__file__).resolve().parents[2] / "cases" / "pond_cli_examples"
    files = sorted(root.glob("*.yaml"))
    assert len(files) >= 9
    for f in files:
        try:
            c = parse_config(f.read_bytes(), f)
        except PondRunConfigError as exc:  # only an already-existing run output may refuse an example
            assert "already exists" in str(exc), (f, exc)
            continue
        stem = f.stem
        assert (stem.startswith(c.solver) or stem.startswith("local_inertial") and c.solver == "local_inertial"), (f, c.solver)
        assert stem.endswith("cuda") == (c.backend == "cuda") or c.backend in ("numpy", "numba")


# ---- correction 1 ------------------------------------------------------------------------------------------------
def test_output_and_checkpoint_dirs_inside_the_imported_source_trees_are_refused_and_nothing_is_created(tmp_path):
    import maple
    import maple_syrup

    for pkg in (Path(maple_syrup.__file__).resolve().parent, Path(maple.__file__).resolve().parent):
        target = pkg / "pond_cli_must_not_exist"
        for section in (f"output: {{dir: {target}}}\n", ):
            text = (BASE.replace("output: {dir: new_out}\n", section) + "solver: {kind: local_inertial}\n")
            with pytest.raises(PondRunConfigError, match="inside the"):
                parse_config(text.encode(), tmp_path / "run.yaml")
            assert not target.exists()
        ck = BASE + "solver: {kind: local_inertial}\ncheckpoint: {dir: " + str(target) + ", every_s: 5}\n"
        with pytest.raises(PondRunConfigError, match="inside the"):
            parse_config(ck.encode(), tmp_path / "run.yaml")
        assert not target.exists()
    text = BASE.replace("output: {dir: new_out}", "output: {dir: new_out}").replace("some_case, avalanching", "some_case, mahleran_root: mah, avalanching")
    with pytest.raises(PondRunConfigError, match="MAHLERAN"):
        parse_config(text.replace("new_out", "mah/out").encode() + b"solver: {kind: local_inertial}\n", tmp_path / "run.yaml")


@pytest.mark.parametrize("rain, ok", [
    ("rainfall: {kind: case}\n", True), ("rainfall: {kind: constant, start_s: 0, end_s: 10, intensity_mm_per_h: 0}\n", True),
    ("rainfall: {kind: constant, start_s: 0, end_s: 10, intensity_mm_per_h: 30.5}\n", True),
    ("rainfall: {kind: constant, start_s: 0, end_s: 10, intensity_mm_per_h: -1}\n", False), ("rainfall: {kind: constant, start_s: 5, end_s: 5, intensity_mm_per_h: 1}\n", False),
    ("rainfall: {kind: constant, start_s: -1, end_s: 5, intensity_mm_per_h: 1}\n", False), ("rainfall: {kind: constant, start_s: 0, end_s: 5}\n", False),
    ("rainfall: {kind: constant, start_s: 0, end_s: 5, intensity_mm_per_h: .nan}\n", False), ("rainfall: {kind: constant, start_s: 0, end_s: 5, intensity_mm_per_h: true}\n", False),
    ("rainfall: {kind: case, path: x}\n", False), ("rainfall: {kind: legacy_file, path: missing.rain}\n", False), ("rainfall: {kind: storm}\n", False), ("rainfall: {}\n", False)])
def test_rainfall_section_strict_units_intervals_and_kinds(tmp_path, rain, ok):
    if ok:
        c = cfg(tmp_path, "solver: {kind: local_inertial}\n", rain)
        assert c.rainfall["kind"] in ("case", "constant")
    else:
        with pytest.raises(PondRunConfigError):
            cfg(tmp_path, "solver: {kind: local_inertial}\n", rain)


def test_constant_rainfall_identity_is_the_actual_values_and_changes_with_them(tmp_path):
    a = cfg(tmp_path, "solver: {kind: local_inertial}\n", "rainfall: {kind: constant, start_s: 0, end_s: 10, intensity_mm_per_h: 5}\n")
    b = cfg(tmp_path, "solver: {kind: local_inertial}\n", "rainfall: {kind: constant, start_s: 0, end_s: 10, intensity_mm_per_h: 5.0}\n")
    c = cfg(tmp_path, "solver: {kind: local_inertial}\n", "rainfall: {kind: constant, start_s: 0, end_s: 10, intensity_mm_per_h: 6}\n")
    assert a.rainfall["sha256"] == b.rainfall["sha256"] != c.rainfall["sha256"]


def test_legacy_rainfall_file_is_parsed_by_the_actual_parser_with_a_relative_path_and_its_hash(tmp_path):
    from maple_syrup.rainfall import parse_legacy_rainfall_file

    src = next(iter((Path(__file__).resolve().parents[2] / "outputs").glob("*/case/syrup/rainfall/*")), None) if (Path(__file__).resolve().parents[2] / "outputs").is_dir() else None
    if src is None or not src.is_file():
        pytest.skip("no legacy rainfall file available locally")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "r.txt").write_bytes(src.read_bytes())
    c = parse_config((BASE + "solver: {kind: local_inertial}\nrainfall: {kind: legacy_file, path: r.txt}\n").encode(), tmp_path / "sub" / "run.yaml")
    assert c.rainfall["path"] == (tmp_path / "sub" / "r.txt").resolve() and c.rainfall["sha256"] == parse_legacy_rainfall_file(src).provenance.sha256


def test_physical_identity_ignores_how_a_default_was_spelled_but_not_its_value(tmp_path):
    omitted = cfg(tmp_path, "solver: {kind: local_inertial}\n")
    spelled = cfg(tmp_path, "solver: {kind: local_inertial, cfl_max: 0.5, limiter: donor, friction_treatment: implicit_quadratic, momentum_weight: 1.0}\n",
                  "time: {max_dt_s: 1.0, min_dt_s: 0.0009765625, max_retries: 10, max_steps: 10000000}\ntransport: {phase_bins: 32}\nevent: {completion: {hold_s: 60.0}}\n")
    assert omitted.physical == spelled.physical and omitted.hydraulic_declared != spelled.hydraulic_declared  # declaration origin differs, physics does not
    for text in ("solver: {kind: local_inertial, limiter: \"off\"}\n", "solver: {kind: local_inertial, momentum_weight: 0.9}\n", "solver: {kind: method5}\n", "solver: {kind: implicit_pressure}\n",
                 "solver: {kind: local_inertial, friction_treatment: lagged}\n"):
        assert cfg(tmp_path, text).physical != omitted.physical, text
    assert cfg(tmp_path, "solver: {kind: local_inertial}\nevent: {completion: {hold_s: 30}}\n").physical != omitted.physical
    assert cfg(tmp_path, "solver: {kind: local_inertial}\ntime: {max_dt_s: 0.5}\n").physical != omitted.physical
    # output path and horizon are provenance only
    assert cfg(tmp_path, "solver: {kind: local_inertial}\nevent: {end_s: 77}\n").physical == omitted.physical


def test_completion_bound_may_not_precede_an_explicit_horizon_but_equality_is_allowed(tmp_path):
    with pytest.raises(PondRunConfigError, match="below the horizon"):
        cfg(tmp_path, "solver: {kind: local_inertial}\nevent: {end_s: 100, completion: {mode: finalize, max_end_s: 50}}\n")
    assert cfg(tmp_path, "solver: {kind: local_inertial}\nevent: {end_s: 100, completion: {mode: finalize, max_end_s: 100}}\n").max_end_s == 100.0


def test_retry_range_follows_the_native_control_and_bool_is_refused(tmp_path):
    # the native ExperimentalControl requires max_retries >= 1 (a 0 is refused there, not widened here)
    for bad in ("0", "true", "-1", "1.5"):
        with pytest.raises(PondRunConfigError):
            cfg(tmp_path, f"solver: {{kind: local_inertial}}\ntime: {{max_retries: {bad}}}\n")
    assert cfg(tmp_path, "solver: {kind: local_inertial}\ntime: {max_retries: 1}\n").time["max_retries"] == 1


def test_method5_numeric_defaults_are_the_published_values(tmp_path):
    c = cfg(tmp_path, "solver: {kind: method5}\n")
    assert (c.hydraulic.courant_max, c.hydraulic.bisection_iterations, c.hydraulic.root_tolerance_m) == (1.0, 40, 1e-11)
