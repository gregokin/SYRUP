"""`maple-syrup-pond --config run.yaml`: the native Pond runner driven by ONE strict YAML parameter file.

What it runs (and what it does not). The runner builds the actual `pond_event.PondEvent` (local-inertial hydraulics with the opt-in
donor limiter and q-centred damping weight, the typed Method-5 directed-D4 surface, or the typed implicit-pressure surface) on a
VERIFIED MAPLE case that `maple-syrup-plot1-import` (`case_import.verify_plot1_case`) produced, with the case's own bucket column
parameters, rainfall, sediment physics and the evolving MAPLE bed. Nothing is faked: the ring/outlet geometry is the case's own
`legacy_full_elevation_m` and legacy outlet faces, the friction field is the case's graph friction, and `prepare_verified_sediment_case`
is the one place that builds the soil, rainfall field, sediment parameters and bed. It reuses the existing source guards, the actual
PondEvent audits and the existing `pond_checkpoint` codec. It is NOT the MAHLERAN legacy replay (`maple-syrup-legacy`), NOT the
directed-solver event/windowed runners, and adds no physics.

Declared limits (an interface gap is reported, never faked): the vertical is the case's BUCKET column and the bed storage is Dense.
The floating/layered soil vertical and native Windowed storage need a native layered case + floating configuration that this file
format does not yet express; they stay available through the Python API (`pond_event`, `floating_pond`) and are refused here by
having no key. Method-5 and implicit pressure keep their own positivity treatment (no limiter / friction / momentum weight).

Validation order: the whole file (safe YAML, duplicate keys, unknown keys, types, finite numbers, solver-specific keys, typed control
validation) is checked BEFORE any case is read, any device is touched or any output path is created. The output directory must not
exist (no overwrite) and may not lie inside the case; the backend is never downgraded (`cuda` without a usable device is a refusal).
All relative paths resolve against the directory of the parameter file.

Completion honesty. `event.completion.mode`:
  * `none`    -- run to the horizon `event.end_s` only. The record says `horizon_only`; it is never called a completion.
  * `finalize` -- `PondEvent.complete`: rain off, quiet hold satisfied, terminal settlement, explicit dry reset with its accounting.
  * `retain_water` -- the continuous-soil completion (`settle_retaining_water`, repeated while it requires recession).
A resource/time stop (`max_steps`, retries, `min_dt`, `max_end_s`) is reported as `incomplete` with its stop reason and a nonzero exit.

Restart: `checkpoint.every_s` writes NEW `pond_checkpoint` directories (the oldest beyond `keep_last` are removed, only those this run
wrote); `checkpoint.resume` loads one into a freshly built identical event. The checkpoint identity binds the physical inputs and
effective hydraulic/transport/completion options (see `identity`); the raw file hash, output paths and horizons are provenance only, so
a new output directory or an extended horizon is legitimate, while a changed case, forcing, solver option or class set is refused by
the actual codec. There is no generic converter and no source rebinding.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "maple_syrup.pond_run/1"
CLI_ID = "maple-syrup-pond/1"
SOLVERS = ("local_inertial", "method5", "implicit_pressure")
BACKENDS = ("numpy", "numba", "cuda")
COMPLETION_MODES = ("none", "finalize", "retain_water")
MAX_YAML_BYTES = 1 << 20
MAX_REPORT_ROWS = 100_000


class PondRunConfigError(ValueError):
    """A refused parameter file / run request (raised before any state, device or output exists)."""


class PondRunError(RuntimeError):
    """A refused or failed run (the underlying typed error is chained)."""


class PondSourceChanged(PondRunError):
    """The SYRUP or MAPLE source changed while the run was executing: the result is not accepted (exit code 4)."""


# --- strict YAML -----------------------------------------------------------------------------------------------------
def _loader():
    import yaml

    class Strict(yaml.SafeLoader):
        pass

    def construct_mapping(loader, node, deep=False):
        seen = set()
        for k, _v in node.value:
            key = loader.construct_object(k, deep=True)
            if not isinstance(key, str):
                raise PondRunConfigError(f"line {k.start_mark.line + 1}: mapping keys must be strings, got {key!r}")
            if key in seen:
                raise PondRunConfigError(f"line {k.start_mark.line + 1}: duplicate key {key!r}")
            seen.add(key)
        return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)

    Strict.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_mapping)
    return Strict


def parse_yaml_bytes(raw: bytes) -> Any:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise PondRunConfigError("PyYAML is required for the parameter file (declared dependency `pyyaml`)") from exc
    if len(raw) > MAX_YAML_BYTES:
        raise PondRunConfigError(f"parameter file larger than {MAX_YAML_BYTES} bytes")
    try:
        text = raw.decode("utf-8")
        docs = list(yaml.load_all(text, Loader=_loader()))
    except PondRunConfigError:
        raise
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise PondRunConfigError(f"parameter file is not valid YAML: {exc}") from None
    if len(docs) != 1:
        raise PondRunConfigError(f"the parameter file must hold exactly one YAML document, found {len(docs)}")
    return docs[0]


# --- typed readers ---------------------------------------------------------------------------------------------------
def _section(d: Any, where: str, required: tuple, optional: tuple, *, owner: str | None = None) -> dict:
    if not isinstance(d, dict):
        raise PondRunConfigError(f"{where} must be a mapping, got {type(d).__name__}")
    bad = sorted(set(d) - set(required) - set(optional))
    if bad:
        hint = f" (belongs to another solver than {owner!r})" if owner else ""
        raise PondRunConfigError(f"{where}: unknown key(s) {bad}{hint}; allowed {sorted(set(required) | set(optional))}")
    missing = [k for k in required if k not in d]
    if missing:
        raise PondRunConfigError(f"{where}: missing required key(s) {missing}")
    return d


def _real(v: Any, where: str, *, lo: float | None = None, hi: float | None = None, lo_open: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise PondRunConfigError(f"{where} must be a number, got {v!r}")
    x = float(v)
    if not math.isfinite(x):
        raise PondRunConfigError(f"{where} must be finite, got {v!r}")
    if lo is not None and (x <= lo if lo_open else x < lo):
        raise PondRunConfigError(f"{where} must be {'>' if lo_open else '>='} {lo}, got {v!r}")
    if hi is not None and x > hi:
        raise PondRunConfigError(f"{where} must be <= {hi}, got {v!r}")
    return x


def _int(v: Any, where: str, lo: int = 1) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise PondRunConfigError(f"{where} must be an integer, got {v!r}")
    if v < lo:
        raise PondRunConfigError(f"{where} must be >= {lo}, got {v!r}")
    return int(v)


def _str_in(v: Any, where: str, allowed: tuple) -> str:
    if isinstance(v, bool):
        extra = " (YAML 1.1 reads an unquoted off/on/yes/no as a boolean: write \"off\" in quotes)" if "off" in allowed else ""
        raise PondRunConfigError(f"{where} must be one of {allowed}, got the boolean {v!r}{extra}")
    if not isinstance(v, str) or v not in allowed:
        raise PondRunConfigError(f"{where} must be one of {allowed}, got {v!r}")
    return v


def _path(v: Any, where: str, base: Path) -> Path:
    if not isinstance(v, str) or not v or "\x00" in v:
        raise PondRunConfigError(f"{where} must be a non-empty path string")
    p = Path(v)
    return (p if p.is_absolute() else base / p).resolve()


# --- the parsed run ----------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class PondRunConfig:
    raw_sha256: str
    config_path: Path
    case_dir: Path
    mahleran_root: Path | None
    solver: str
    hydraulic: Any  # the typed, validated hydraulic control (HydraulicControl / DampedHydraulicControl / Method5 / ImplicitPressure)
    hydraulic_declared: dict
    backend: str
    time: dict
    transport: dict
    splash_inverse_distance_per_m: tuple | None
    end_s: float | None
    completion_mode: str
    max_end_s: float | None
    policy: dict
    max_completion_rounds: int
    report_every_s: float
    max_report_rows: int
    write_final_arrays: bool
    output_dir: Path
    checkpoint_dir: Path | None
    checkpoint_every_s: float | None
    checkpoint_keep_last: int
    resume: Path | None
    effective: dict
    rainfall: dict
    physical: dict  # canonical ACTUAL typed values (identity); declaration-origin fields stay in `effective`


def _hydraulic(solver: str, raw: dict) -> tuple[Any, dict]:
    from maple_syrup.experimental_hydrology import (
        DEFAULT_CFL_MAX,
        DEFAULT_LIMITER,
        damped_control,
    )
    from maple_syrup.pond_implicit_pressure import ImplicitPressureHydraulicControl
    from maple_syrup.pond_method5 import Method5HydraulicControl

    if solver == "local_inertial":
        d = _section(raw, "solver", ("kind",), ("cfl_max", "limiter", "friction_treatment", "momentum_weight"), owner=solver)
        cfl = _real(d.get("cfl_max", DEFAULT_CFL_MAX), "solver.cfl_max", lo=0.0, hi=0.5, lo_open=True)
        limiter = str(DEFAULT_LIMITER) if "limiter" not in d else _str_in(d["limiter"], "solver.limiter", ("off", "donor"))
        friction = "implicit_quadratic" if "friction_treatment" not in d else _str_in(
            d["friction_treatment"], "solver.friction_treatment", ("lagged", "implicit_quadratic"))
        weight = _real(d.get("momentum_weight", 1.0), "solver.momentum_weight", lo=0.7, hi=1.0)
        try:
            control = damped_control(weight, cfl_max=cfl, limiter=limiter, friction_treatment=friction)
        except Exception as exc:  # noqa: BLE001 -- typed refusal, reported as a config error
            raise PondRunConfigError(f"solver: {exc}") from None
        return control, {"kind": solver, "cfl_max": cfl, "limiter": limiter, "friction_treatment": friction,
                         "momentum_weight": weight, "limiter_source": "explicit" if "limiter" in d else "default (donor)",
                         "momentum_weight_source": "explicit" if "momentum_weight" in d else "default (1.0)"}
    if solver == "implicit_pressure":
        d = _section(raw, "solver", ("kind",), ("cfl_max", "max_sweeps", "max_scalar_iterations", "friction_treatment", "limiter"),
                     owner=solver)
        if "limiter" in d and _str_in(d["limiter"], "solver.limiter", ("off", "donor")) != "off":
            raise PondRunConfigError("solver.limiter: implicit pressure has its own positivity treatment; a donor limiter is refused (use \"off\" or omit)")
        if "friction_treatment" in d and _str_in(d["friction_treatment"], "solver.friction_treatment",
                                                 ("lagged", "implicit_quadratic")) != "implicit_quadratic":
            raise PondRunConfigError("solver.friction_treatment: implicit pressure requires implicit_quadratic")
        kw = {}
        if "cfl_max" in d:
            kw["cfl_max"] = _real(d["cfl_max"], "solver.cfl_max", lo=0.0, hi=0.5, lo_open=True)
        if "max_sweeps" in d:
            kw["max_sweeps"] = _int(d["max_sweeps"], "solver.max_sweeps")
        if "max_scalar_iterations" in d:
            kw["max_scalar_iterations"] = _int(d["max_scalar_iterations"], "solver.max_scalar_iterations")
        try:
            control = ImplicitPressureHydraulicControl(**kw).validated()
        except Exception as exc:  # noqa: BLE001
            raise PondRunConfigError(f"solver: {exc}") from None
        return control, {"kind": solver, **dataclasses.asdict(control)}
    d = _section(raw, "solver", ("kind",), ("courant_max", "bisection_iterations", "root_tolerance_m"), owner=solver)
    kw = {}
    if "courant_max" in d:
        kw["courant_max"] = _real(d["courant_max"], "solver.courant_max", lo=0.0, lo_open=True)
    if "bisection_iterations" in d:
        kw["bisection_iterations"] = _int(d["bisection_iterations"], "solver.bisection_iterations")
    if "root_tolerance_m" in d:
        kw["root_tolerance_m"] = _real(d["root_tolerance_m"], "solver.root_tolerance_m", lo=0.0, lo_open=True)
    try:
        control = Method5HydraulicControl(**kw).validated()
    except Exception as exc:  # noqa: BLE001
        raise PondRunConfigError(f"solver: {exc}") from None
    return control, {"kind": solver, **dataclasses.asdict(control)}


def hydraulic_from_parameters(raw: dict) -> tuple[Any, dict]:
    """Parse native solver parameters without reading a case or touching a device.

    This narrow API reuses the strict CLI parameter validation and typed native
    controls for coupling clients. The physical record fills every default and
    can be bound into their restart identity. No solver is selected implicitly.
    """
    if type(raw) is not dict or "kind" not in raw:
        raise PondRunConfigError("solver parameters require an explicit kind")
    kind = _str_in(raw["kind"], "solver.kind", SOLVERS)
    control, effective = _hydraulic(kind, raw)
    return control, {"effective": effective, "physical": _canonical_hydraulic(control)}


def _canonical_hydraulic(control: Any) -> dict:
    """The ACTUAL typed control as plain values (class name, every dataclass field, the admitted momentum weight): independent of how the file spelled it."""
    out = {"class": type(control).__name__, **{k: (str(v) if isinstance(v, str) else v) for k, v in dataclasses.asdict(control).items()}}
    if "momentum_weight" not in out and hasattr(control, "momentum_weight"):
        out["momentum_weight"] = float(control.momentum_weight)
    return out


def _source_roots() -> dict:
    """The ACTUAL imported SYRUP and MAPLE package roots (and the source trees holding them): output may never be created there."""
    import maple
    import maple_syrup

    roots = {}
    for label, mod in (("SYRUP source", maple_syrup), ("MAPLE source", maple)):
        pkg = Path(mod.__file__).resolve().parent
        roots[label] = pkg
        roots[label + " tree"] = pkg.parent
    return roots


def _rainfall_section(raw: Any, base: Path) -> dict:
    """`rainfall:` selects the forcing: the case's own schedule (default), a constant descriptor (`constant_rainfall`) or a legacy file
    (`parse_legacy_rainfall_file`). Validated here through the actual constructors; the schedule is rebuilt at run time and its identity compared."""
    from maple_syrup.rainfall import RainfallError, constant_rainfall, parse_legacy_rainfall_file

    kind = _str_in(raw.get("kind") if isinstance(raw, dict) else None, "rainfall.kind", ("case", "constant", "legacy_file"))
    if kind == "case":
        _section(raw, "rainfall", ("kind",), ())
        return {"kind": "case", "declared": {"kind": "case"}}
    try:
        if kind == "constant":
            d = _section(raw, "rainfall", ("kind", "start_s", "end_s", "intensity_mm_per_h"), ())
            start = _real(d["start_s"], "rainfall.start_s", lo=0.0)
            end = _real(d["end_s"], "rainfall.end_s", lo=0.0, lo_open=True)
            inten = _real(d["intensity_mm_per_h"], "rainfall.intensity_mm_per_h", lo=0.0)  # zero is a valid dry forcing
            if end <= start:
                raise PondRunConfigError("rainfall.end_s must exceed rainfall.start_s")
            sch = constant_rainfall(start, end, inten)
            rec = {"kind": "constant", "start_s": start, "end_s": end, "intensity_mm_per_h": inten}
            sha = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
            return {"kind": "constant", "start_s": start, "end_s": end, "intensity_mm_per_h": inten, "sha256": sha, "declared": rec}
        d = _section(raw, "rainfall", ("kind", "path"), ())
        path = _path(d["path"], "rainfall.path", base)
        if not path.is_file():
            raise PondRunConfigError(f"rainfall.path is not a file: {path}")
        sch = parse_legacy_rainfall_file(path)
        return {"kind": "legacy_file", "path": path, "sha256": sch.provenance.sha256, "declared": {"kind": "legacy_file", "path": str(path), "sha256": sch.provenance.sha256}}
    except RainfallError as exc:
        raise PondRunConfigError(f"rainfall: {exc}") from None


def parse_config(raw: bytes, config_path: str | os.PathLike) -> PondRunConfig:
    """Strict, side-effect-free validation of a parameter file (no case is read, no path created)."""
    from maple_syrup.pond_event import PondCompletionPolicy, PondEventControl

    cpath = Path(config_path).resolve()
    base = cpath.parent
    top = parse_yaml_bytes(raw)
    top = _section(top, "the file", ("schema", "case", "solver", "output"),
                   ("backend", "time", "transport", "splash", "rainfall", "event", "checkpoint"))
    if top["schema"] != SCHEMA:
        raise PondRunConfigError(f"schema must be {SCHEMA!r}, got {top['schema']!r}")
    case = _section(top["case"], "case", ("kind", "dir", "avalanching"), ("mahleran_root",))
    _str_in(case["kind"], "case.kind", ("verified_plot1",))
    if case["avalanching"] != "disabled":
        raise PondRunConfigError("case.avalanching must be the string 'disabled': the Pond event requires MAPLE avalanching OFF and "
                                 "overrides the case's declared spec for this run (recorded in the summary); no other value exists")
    case_dir = _path(case["dir"], "case.dir", base)
    mah = _path(case["mahleran_root"], "case.mahleran_root", base) if "mahleran_root" in case else None
    solver_raw = top["solver"]
    if not isinstance(solver_raw, dict) or "kind" not in solver_raw:
        raise PondRunConfigError("solver must be a mapping with the key 'kind'")
    solver = _str_in(solver_raw["kind"], "solver.kind", SOLVERS)
    hydraulic, hydraulic_declared = _hydraulic(solver, solver_raw)
    backend = _str_in(top.get("backend", "numpy"), "backend", BACKENDS)
    t = _section(top.get("time", {}), "time", (), ("max_dt_s", "min_dt_s", "max_retries", "max_steps"))
    time_d = {"max_dt_s": _real(t.get("max_dt_s", 1.0), "time.max_dt_s", lo=0.0, lo_open=True),
              "min_dt_s": _real(t.get("min_dt_s", 1.0 / 1024.0), "time.min_dt_s", lo=0.0, lo_open=True),
              "max_retries": _int(t.get("max_retries", 10), "time.max_retries"),
              "max_steps": _int(t.get("max_steps", 10_000_000), "time.max_steps")}
    if time_d["min_dt_s"] > time_d["max_dt_s"]:
        raise PondRunConfigError("time.min_dt_s exceeds time.max_dt_s")
    tr = _section(top.get("transport", {}), "transport", (), ("phase_bins", "sediment_courant_max", "max_transport_substeps",
                                                              "splash_implementation", "shear_slope", "stream_power_slope", "froude_reference"))
    transport = {}
    for k, v in tr.items():
        if k in ("phase_bins", "max_transport_substeps"):
            transport[k] = _int(v, f"transport.{k}")
        elif k in ("sediment_courant_max", "froude_reference"):
            transport[k] = _real(v, f"transport.{k}", lo=0.0, lo_open=True)
        elif k == "splash_implementation":
            transport[k] = _str_in(v, f"transport.{k}", ("array", "cuda", "auto"))
        else:
            transport[k] = _str_in(v, f"transport.{k}", ("friction", "topographic"))
    splash = None
    if "splash" in top:
        s = _section(top["splash"], "splash", ("inverse_distance_per_m",), ())
        seq = s["inverse_distance_per_m"]
        if not isinstance(seq, list) or not seq:
            raise PondRunConfigError("splash.inverse_distance_per_m must be a non-empty list (one value per grain class; there is no default)")
        splash = tuple(_real(x, f"splash.inverse_distance_per_m[{i}]", lo=0.0) for i, x in enumerate(seq))
    rain = _rainfall_section(top.get("rainfall", {"kind": "case"}), base)
    ev = _section(top.get("event", {}), "event", (), ("end_s", "completion"))
    end_s = _real(ev["end_s"], "event.end_s", lo=0.0, lo_open=True) if "end_s" in ev else None
    comp = _section(ev.get("completion", {}), "event.completion", (),
                    ("mode", "max_end_s", "max_rounds", "hold_s", "max_depth_change_m", "max_unit_discharge_m2_s", "outlet_discharge_m3_s",
                     "mobile_per_cell_class_kg", "deposit_mobile_at_flow_end", "max_depth_m", "surface_volume_m3"))
    mode = _str_in(comp.get("mode", "none"), "event.completion.mode", COMPLETION_MODES)
    max_end = _real(comp["max_end_s"], "event.completion.max_end_s", lo=0.0, lo_open=True) if "max_end_s" in comp else None
    if mode != "none" and max_end is None:
        raise PondRunConfigError("event.completion.max_end_s is required for mode finalize / retain_water (the bound of the completion search)")
    if max_end is not None and end_s is not None and max_end < end_s:
        raise PondRunConfigError(f"event.completion.max_end_s {max_end} is below the horizon event.end_s {end_s}; the completion bound may not precede the horizon (refused before any output)")
    if mode == "none" and max_end is not None:
        raise PondRunConfigError("event.completion.max_end_s belongs to a completion mode; mode 'none' only runs to event.end_s")
    pol = {}
    for k in ("hold_s", "max_depth_change_m", "max_unit_discharge_m2_s", "outlet_discharge_m3_s", "mobile_per_cell_class_kg", "max_depth_m",
              "surface_volume_m3"):
        if k in comp:
            pol[k] = _real(comp[k], f"event.completion.{k}", lo=0.0, lo_open=True)
    if "deposit_mobile_at_flow_end" in comp:
        if not isinstance(comp["deposit_mobile_at_flow_end"], bool):
            raise PondRunConfigError("event.completion.deposit_mobile_at_flow_end must be true or false")
        pol["deposit_mobile_at_flow_end"] = comp["deposit_mobile_at_flow_end"]
    rounds = _int(comp.get("max_rounds", 16), "event.completion.max_rounds")
    out = _section(top["output"], "output", ("dir",), ("report_every_s", "max_report_rows", "final_arrays"))
    out_dir = _path(out["dir"], "output.dir", base)
    report_every = _real(out.get("report_every_s", 60.0), "output.report_every_s", lo=0.0, lo_open=True)
    max_rows = _int(out.get("max_report_rows", MAX_REPORT_ROWS), "output.max_report_rows")
    fa = out.get("final_arrays", False)
    if not isinstance(fa, bool):
        raise PondRunConfigError("output.final_arrays must be true or false")
    ck = _section(top.get("checkpoint", {}), "checkpoint", (), ("dir", "every_s", "keep_last", "resume"))
    ck_dir = _path(ck["dir"], "checkpoint.dir", base) if "dir" in ck else None
    ck_every = _real(ck["every_s"], "checkpoint.every_s", lo=0.0, lo_open=True) if "every_s" in ck else None
    if (ck_dir is None) != (ck_every is None):
        raise PondRunConfigError("checkpoint.dir and checkpoint.every_s must be given together")
    keep = _int(ck.get("keep_last", 2), "checkpoint.keep_last")
    resume = _path(ck["resume"], "checkpoint.resume", base) if "resume" in ck else None
    # the typed event/policy controls validate NOW (before any case read or output)
    try:
        pec = PondEventControl(backend=backend, hydraulic=hydraulic, time=_exp_control(time_d), **transport).validated()
        pol_full = PondCompletionPolicy(**pol).validated()
    except Exception as exc:  # noqa: BLE001
        raise PondRunConfigError(f"controls refused: {exc}") from None
    if out_dir.exists():
        raise PondRunConfigError(f"output.dir {out_dir} already exists (no overwrite); choose a new directory")
    forbidden = {"case": case_dir, "MAHLERAN input": mah, **_source_roots()}
    for label, p in (("output.dir", out_dir), ("checkpoint.dir", ck_dir)):
        if p is None:
            continue
        for what, root in forbidden.items():
            if root is not None and (p == root or p.is_relative_to(root)):
                raise PondRunConfigError(f"{label} may not lie inside the {what} tree {root} (it would change a bound input or the source identity); nothing was created")
    if ck_dir is not None and ck_dir.exists():
        raise PondRunConfigError("checkpoint.dir must be a NEW directory (it exists; no overwrite)")
    physical = {"hydraulic": _canonical_hydraulic(pec.hydraulic), "time": dataclasses.asdict(pec.time),
                "transport": {k: getattr(pec, k) for k in ("phase_bins", "sediment_courant_max", "max_transport_substeps", "splash_implementation",
                                                           "shear_slope", "stream_power_slope", "froude_reference")},
                "completion_policy": dataclasses.asdict(pol_full), "backend": backend,
                "splash": list(splash) if splash is not None else None}
    effective = {"solver": hydraulic_declared, "rainfall": rain["declared"], "backend": backend, "time": time_d, "transport": transport,
                 "splash_declared": splash is not None, "event": {"end_s": end_s, "completion_mode": mode, "max_end_s": max_end,
                                                                  "policy_declared": pol, "max_rounds": rounds},
                 "vertical": "bucket column of the verified case", "bed_storage": "dense", "avalanching": "disabled (Pond requirement)"}
    return PondRunConfig(hashlib.sha256(raw).hexdigest(), cpath, case_dir, mah, solver, hydraulic, hydraulic_declared, backend, time_d,
                         transport, splash, end_s, mode, max_end, pol, rounds, report_every, max_rows, fa, out_dir, ck_dir, ck_every, keep,
                         resume, effective, rain, physical)


def _exp_control(time_d: dict):
    from maple_syrup.experimental_storm import ExperimentalControl

    return ExperimentalControl(**time_d)


def _read_bounded(path: Path) -> bytes:
    import stat

    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        raise PondRunConfigError(f"parameter file cannot be opened (symlinks refused): {exc}") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise PondRunConfigError(f"parameter file is not a regular file: {path}")
        with os.fdopen(fd, "rb", closefd=False) as f:
            data = f.read(MAX_YAML_BYTES + 1)
    finally:
        os.close(fd)
    if len(data) > MAX_YAML_BYTES:
        raise PondRunConfigError(f"parameter file larger than {MAX_YAML_BYTES} bytes")
    return data


def load_config(path: str | os.PathLike) -> PondRunConfig:
    p = Path(path)
    if not p.exists():
        raise PondRunConfigError(f"parameter file not found: {p}")
    return parse_config(_read_bounded(p), p)


# --- the run -----------------------------------------------------------------------------------------------------------
def _jsonable(v: Any) -> Any:
    from maple_syrup.sediment_experiment import _jsonable as j

    return j(v)


def build_event(cfg: PondRunConfig):
    """`(event, bed, soil0, provenance, horizon_default_s)` on the verified case, through the existing mechanisms only. Output paths are checked against the
    ACTUAL imported source roots and the case's recorded inputs BEFORE the heavy preparation; the verified-case holder and the cold preparation are
    released before return."""
    from maple.core.parameters.avalanching import AvalanchingSpec

    from maple_syrup.case_import import verify_plot1_case
    from maple_syrup.column_experiment import _syrup_provenance
    from maple_syrup.experimental_hydrology import open_faces_from_graph
    from maple_syrup.pond_event import PondCompletionPolicy, PondEvent, PondEventControl
    from maple_syrup.pond_network import build_pond_topology
    from maple_syrup.rainfall import constant_rainfall, parse_legacy_rainfall_file
    from maple_syrup.sediment_experiment import prepare_verified_sediment_case
    from maple_syrup.splash import splash_parameters

    if cfg.backend == "cuda":
        from maple.core.backend import gpu_execution_available

        if not gpu_execution_available():
            raise PondRunError("backend 'cuda' was requested but CuPy or a CUDA device is unavailable; there is no fallback to the CPU")
    elif cfg.backend == "numba":
        from maple_syrup.routing_numba import numba_available

        if not numba_available():
            raise PondRunError("backend 'numba' was requested but Numba is not importable; there is no fallback to NumPy")
    syrup = _syrup_provenance()
    verified = verify_plot1_case(cfg.case_dir, mahleran_root=cfg.mahleran_root)
    rec = verified.report["recipe"]
    forbidden = {"case": cfg.case_dir, "imported MAPLE source": verified.maple_dependency.source_root, "imported MAPLE package": verified.maple_dependency.package_dir,
                 "SYRUP package": Path(syrup["package_dir"]), "MAHLERAN": Path(cfg.mahleran_root or rec["mahleran_root"]), "recorded MAHLERAN": Path(rec["mahleran_root"]),
                 "recipe": Path(rec["recipe_path"]).parent}
    for label, target in (("output.dir", cfg.output_dir), ("checkpoint.dir", cfg.checkpoint_dir)):
        if target is None:
            continue
        for what, root in forbidden.items():
            r = Path(root).resolve()
            if target == r or target.is_relative_to(r):
                raise PondRunError(f"refusing {label} {target}: it lies inside the {what} tree {r}; nothing was created")
    prep = prepare_verified_sediment_case(verified, backend="cupy" if cfg.backend == "cuda" else "numpy", mahleran_root=cfg.mahleran_root)
    xp, graph, host, context = prep["xp"], prep["graph"], prep["host"], prep["context"]
    schedule, rk = prep["schedule"], cfg.rainfall["kind"]
    if rk == "constant":
        schedule = constant_rainfall(cfg.rainfall["start_s"], cfg.rainfall["end_s"], cfg.rainfall["intensity_mm_per_h"])
        forcing = {"kind": "constant", "sha256": cfg.rainfall["sha256"], "start_s": cfg.rainfall["start_s"], "end_s": cfg.rainfall["end_s"],
                   "intensity_mm_per_h": cfg.rainfall["intensity_mm_per_h"]}
        horizon_default = float(schedule.edges_s[-1])
    elif rk == "legacy_file":
        schedule = parse_legacy_rainfall_file(cfg.rainfall["path"])
        if schedule.provenance.sha256 != cfg.rainfall["sha256"]:
            raise PondRunError("the rainfall file changed after it was validated; refusing to run under the earlier hash")
        forcing = {"kind": "legacy_file", "sha256": schedule.provenance.sha256}
        horizon_default = float(schedule.edges_s[-1])
    else:
        forcing = {"kind": "case", "sha256": schedule.provenance.sha256}
        horizon_default = float(prep["end"])
    full = np.asarray(verified.fields["legacy_full_elevation_m"], dtype=np.float64)
    ny, nx = prep["ny"], prep["nx"]
    interior = np.asarray(verified.fields["elevation_source_m"], dtype=np.float64)
    if full.shape != (ny + 2, nx + 2) or not np.array_equal(full[1:-1, 1:-1], interior):
        raise PondRunError("legacy_full_elevation_m interior differs from elevation_source_m")
    topology = build_pond_topology(full, np.asarray(graph.active), np.asarray(graph.friction_factor), graph.dx_m,
                                   open_faces_from_graph(graph), allow_closed_components=False)
    declared_av = dataclasses.asdict(context.avalanching_spec) if dataclasses.is_dataclass(context.avalanching_spec) else repr(context.avalanching_spec)
    context = dataclasses.replace(context, avalanching_spec=AvalanchingSpec(enabled=False))
    control = PondEventControl(backend=cfg.backend, hydraulic=cfg.hydraulic, time=_exp_control(cfg.time), **cfg.transport).validated()
    policy = PondCompletionPolicy(**cfg.policy).validated()
    nc = len(context.grain_classes.classes)
    splash = None
    if cfg.splash_inverse_distance_per_m is not None:
        if len(cfg.splash_inverse_distance_per_m) != nc:
            raise PondRunConfigError(f"splash.inverse_distance_per_m has {len(cfg.splash_inverse_distance_per_m)} values, the case has {nc} classes")
        splash = splash_parameters(np.asarray(cfg.splash_inverse_distance_per_m, dtype=np.float64), xp=xp)
    event = PondEvent(context, prep["column"], prep["sediment"], schedule, topology, control=control, policy=policy, splash=splash,
                      vegetation_cover_fraction=np.asarray(verified.fields["vegetation_cover_fraction"], dtype=np.float64),
                      rain_scale=np.asarray(host["rainfall_scale"], dtype=np.float64))
    bed, soil0 = prep["state0"].bed, prep["soil0"]
    b = verified.binding
    case_binding = {k: b.get(k) for k in ("case_yaml_sha256", "maple_case_identity_sha256", "maple_artifact_sha256", "syrup_fields_sha256",
                                          "syrup_report_sha256", "provenance_yaml_sha256")}
    if any(v is None for v in case_binding.values()):
        raise PondRunError("the verified case binding lacks a required identity field; refusing to run without a bound case identity")
    prov = {"maple_syrup": syrup, "maple": verified.maple_provenance, "declared_avalanching_overridden": declared_av,
            "case_binding": case_binding, "stormlength_s": horizon_default, "forcing": forcing, "n_classes": nc,
            "source_dirs": {"maple_syrup": str(syrup["package_dir"]), "maple": str(verified.maple_dependency.package_dir)}}
    del prep, verified, graph, host, full, interior
    return event, bed, soil0, prov, horizon_default


def identity_of(cfg: PondRunConfig, prov: dict) -> dict:
    """The checkpoint identity = the bound case identity (verified artifact hashes), the ACTUAL forcing, both source digests and the canonical
    typed physical values (`cfg.physical`: hydraulic control, time, transport, completion policy, backend, splash, all with defaults filled).
    Declaration-origin fields (omitted vs explicit), the raw file hash, output paths and horizons are provenance only."""
    return {"cli": CLI_ID, "case_binding": prov["case_binding"], "forcing": prov["forcing"],
            "maple_source_sha256": prov["maple"]["package_source_digest"]["digest_sha256"],
            "syrup_source_sha256": prov["maple_syrup"]["package_source_digest"]["digest_sha256"], "physical": cfg.physical}


def _row(event, state, wall: float) -> dict:
    a = event.audit(state)
    w, s = a["water"], a["sediment"]
    return {"t_s": a["t_s"], "wall_s": wall, "water_closes": w["closes"], "sediment_closes": s["closes"], "rain_m3": w["rain_m3"],
            "intake_m3": w["intake_m3"], "export_m3": w["export_m3"], "surface_change_m3": w["surface_change_m3"],
            "global_residual_m3": w["global_residual_m3"], "n_steps": w["n_steps"],
            "mobile_kg": float(np.sum(s["mobile_kg"])), "export_kg": float(np.sum(s["export_wet_kg"]) + np.sum(s["export_splash_kg"])),
            "geometry_generation": a["geometry"]["generation"]}


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(_jsonable(obj), indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _source_digests_now(prov: dict) -> dict:
    from maple_syrup.column_experiment import _source_digests

    return _source_digests(Path(prov["source_dirs"]["maple_syrup"]), Path(prov["source_dirs"]["maple"]))


def _final_arrays(state: Any) -> dict:
    """Small final diagnostics of the accepted state (no deep bed, no history): hydraulics, soil water, face fluxes, mobile pool, active-layer class mass."""
    from maple.core.backend import to_host

    out = {"depth_m": to_host(state.hydraulic.depth_m), "soil_water_m": to_host(state.hydraulic.soil_water_m)}
    if state.hydraulic.qx_m2_s is not None:
        out["qx_m2_s"], out["qy_m2_s"] = to_host(state.hydraulic.qx_m2_s), to_host(state.hydraulic.qy_m2_s)
    out["mobile_mass_by_cell_class_kg"] = to_host(state.bed.water.mobile_mass_by_cell_class_kg)
    out["active_layer_mass_kg"] = to_host(state.bed.active_layer.mass_kg)
    return {k: np.asarray(v) for k, v in out.items()}


def _fail_receipt(cfg: PondRunConfig, summary: dict, status: str, error: str, rows: list) -> None:
    summary.update(status=status, error=error, genuine_completion=False)
    _write_json(cfg.output_dir / "FAILED.json", summary)
    if rows and not (cfg.output_dir / "report.csv").exists():
        with open(cfg.output_dir / "report.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def run(cfg: PondRunConfig) -> dict:
    """Execute the run described by `cfg`; returns the summary dict (also written). Raises on refusal. `time.max_steps` bounds the accepted steps of the
    WHOLE run (all segments and the completion search). The SYRUP and MAPLE source digests recorded before preparation must equal those read after it
    and again at the end; a mismatch OR an unreadable source is a FAILURE (`PondSourceChanged`, exit 4, truthful FAILED.json), never a success."""
    from maple_syrup.pond_checkpoint import load_pond_checkpoint, save_pond_checkpoint
    from maple_syrup.pond_event import PondEventIncomplete

    t0 = time.perf_counter()
    raw_now = _read_bounded(cfg.config_path)
    if hashlib.sha256(raw_now).hexdigest() != cfg.raw_sha256:
        raise PondRunError("the parameter file changed after it was validated; refusing to run under the earlier hash")
    event, bed, soil0, prov, horizon_default = build_event(cfg)
    ident = identity_of(cfg, prov)
    recorded = {"maple_syrup": prov["maple_syrup"]["package_source_digest"]["digest_sha256"], "maple": prov["maple"]["package_source_digest"]["digest_sha256"]}
    try:
        digests_before = _source_digests_now(prov)
    except Exception as exc:  # noqa: BLE001
        raise PondSourceChanged(f"the source could not be read after preparation ({type(exc).__name__}: {exc}); nothing was created") from None
    if digests_before != recorded:
        raise PondSourceChanged("the SYRUP or MAPLE source changed DURING preparation (recorded before it, differs after it); nothing was created")
    end_s = cfg.end_s if cfg.end_s is not None else float(horizon_default)
    if cfg.max_end_s is not None and cfg.max_end_s < end_s:
        raise PondRunError(f"event.completion.max_end_s {cfg.max_end_s} is below the horizon {end_s} s; refused before any output")
    if cfg.output_dir.exists():
        raise PondRunError(f"output.dir {cfg.output_dir} already exists (no overwrite)")
    cfg.output_dir.mkdir(parents=True, exist_ok=False)
    (cfg.output_dir / "config.yaml").write_bytes(raw_now)
    summary: dict = {"schema": SCHEMA, "cli": CLI_ID, "raw_config_sha256": cfg.raw_sha256, "config_path": str(cfg.config_path),
                     "effective_options": cfg.effective, "event_control_repr": repr(event.control), "completion_policy_repr": repr(event.policy),
                     "provenance": prov, "checkpoint_identity": ident, "horizon_s": end_s, "status": "running",
                     "step_budget": {"time.max_steps": cfg.time["max_steps"], "scope": "accepted steps of the whole run"}}
    rows: list[dict] = []
    periodic: list[Path] = []
    n_ck = 0
    truncated = False
    handoff = None
    try:
        if cfg.resume is not None:
            state = load_pond_checkpoint(cfg.resume, event, ident)
            summary["resumed_from"] = str(cfg.resume)
            summary["resumed_t_s"] = float(state.t_s)
        else:
            state = event.initial_state(bed, soil0)
        del bed, soil0
        if state.t_s >= end_s:
            raise PondRunError(f"the event time {state.t_s} s is already at or beyond the horizon {end_s} s; raise event.end_s")

        def add_row(st):
            nonlocal truncated
            if len(rows) < cfg.max_report_rows:
                rows.append(_row(event, st, time.perf_counter() - t0))
            else:
                truncated = True

        def save(st, name):
            cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            return str(save_pond_checkpoint(cfg.checkpoint_dir / name, st, event, ident))

        add_row(state)
        next_report = state.t_s + cfg.report_every_s
        next_ck = state.t_s + cfg.checkpoint_every_s if cfg.checkpoint_dir is not None else math.inf
        stop_reason = None
        total_steps = 0
        while state.t_s < end_s:
            remaining = cfg.time["max_steps"] - total_steps
            if remaining <= 0:
                stop_reason = "run_max_steps"
                break
            res = event.evolve(state, min(end_s, next_report, next_ck), max_steps=remaining)
            state, total_steps = res.state, total_steps + res.n_accepted_steps
            if not res.reached_target:
                add_row(state)
                stop_reason = res.stop_reason
                break
            if state.t_s >= next_report or state.t_s >= end_s:
                add_row(state)
                while next_report <= state.t_s:
                    next_report += cfg.report_every_s
            if state.t_s >= next_ck and state.t_s < end_s:
                n_ck += 1
                periodic.append(Path(save(state, f"ckpt_{n_ck:06d}")))
                while len(periodic) > cfg.checkpoint_keep_last:
                    shutil.rmtree(periodic.pop(0))
                while next_ck <= state.t_s:
                    next_ck += cfg.checkpoint_every_s
        summary["horizon_reached"] = stop_reason is None
        summary["stop_reason"] = stop_reason
        if cfg.checkpoint_dir is not None and stop_reason is None:
            summary["horizon_checkpoint"] = save(state, "horizon")  # the accepted state AT the horizon
        final: Any = state
        final_role = "wet_last_accepted"
        completion: dict = {"mode": cfg.completion_mode}
        if stop_reason is not None:
            completion.update(status="incomplete", reason=f"the evolve call stopped: {stop_reason}")
        elif cfg.completion_mode == "none":
            completion.update(status="horizon_only", note="the horizon was reached; completion was not requested or checked")
        else:
            try:
                rounds = 1 if cfg.completion_mode == "finalize" else cfg.max_completion_rounds
                for rnd in range(rounds):
                    remaining = cfg.time["max_steps"] - total_steps
                    if final.t_s < cfg.max_end_s:
                        if remaining <= 0:
                            raise PondEventIncomplete("the run step budget time.max_steps is exhausted before completion")
                        r = event.evolve(final, cfg.max_end_s, stop_when_quiet=True, max_steps=remaining)
                        total_steps += r.n_accepted_steps
                        final, quiet, why = r.state, r.quiet_ready, r.stop_reason
                    else:  # already at the completion bound: never evolve at an equal time; settle a genuinely ready state or report incomplete
                        quiet, why = bool(final.quiet.ready), "at_max_end_s"
                    if not quiet:
                        raise PondEventIncomplete(f"no quiet hold by t = {final.t_s} s (stop_reason = {why!r}); nothing was reset")
                    if cfg.completion_mode == "finalize":
                        handoff = event.finalize(final)
                        final, final_role = handoff.dry_state, "dry_handoff"
                        completion.update(status="complete", accounting=handoff.accounting)
                        break
                    handoff = event.settle_retaining_water(final)
                    final, final_role = handoff.state, "retained_wet"
                    if handoff.complete:
                        completion.update(status="complete", accounting=handoff.accounting, rounds=rnd + 1)
                        break
                if completion.get("status") != "complete":
                    raise PondEventIncomplete(f"retained-water completion not established in {rounds} round(s) (last reason: "
                                              f"{getattr(handoff, 'reason', None)!r}); the last accepted state is kept")
                add_row(final)
            except PondEventIncomplete as exc:
                final_role = "wet_last_accepted"
                completion.update(status="incomplete", reason=str(exc), last_accepted_t_s=final.t_s)
        summary["n_accepted_steps"] = total_steps
        a = event.audit(final)
        summary.update(completion=completion, final_audit=a, t_final_s=final.t_s,
                       genuine_completion=completion["status"] == "complete" and a["water"]["closes"] and a["sediment"]["closes"])
        if cfg.checkpoint_dir is not None and not (completion["status"] == "horizon_only"):
            # a distinct native final / last-accepted checkpoint (never an active-event converter): the dry handoff, the retained wet state, or the last accepted wet state
            name = {"dry_handoff": "complete", "retained_wet": "final", "wet_last_accepted": "last_accepted"}[final_role]
            to_save = handoff if final_role == "dry_handoff" else final
            summary["final_checkpoint"] = {"path": save(to_save, name), "role": final_role, "t_s": float(final.t_s)}
        if cfg.write_final_arrays:
            np.savez(cfg.output_dir / "final_arrays.npz", **_final_arrays(final))
        summary["status"] = {"complete": "complete", "horizon_only": "horizon_only"}.get(completion["status"], "incomplete")
    except BaseException as exc:
        _fail_receipt(cfg, summary, "failed", f"{type(exc).__name__}: {exc}", rows)
        raise
    finally:
        if rows and not (cfg.output_dir / "FAILED.json").exists():
            with open(cfg.output_dir / "report.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    summary["report_rows_truncated"] = truncated
    summary["checkpoints_kept"] = [str(p) for p in periodic]
    try:
        digests_after = _source_digests_now(prov)
    except Exception as exc:  # noqa: BLE001
        _fail_receipt(cfg, summary, "failed_source_unreadable", f"the source could not be re-read at the end: {type(exc).__name__}: {exc}", rows)
        raise PondSourceChanged("the source could not be re-read at the end of the run; the result is NOT accepted (FAILED.json kept)") from None
    summary["source_stability"] = {"recorded_before_preparation": recorded, "before": digests_before, "after": digests_after, "stable": digests_after == recorded}
    summary["wall_s"] = time.perf_counter() - t0
    if digests_after != recorded:
        _write_json(cfg.output_dir / "summary.json", {**summary, "status": "failed_source_changed", "genuine_completion": False})
        _fail_receipt(cfg, summary, "failed_source_changed", "the SYRUP or MAPLE source changed during the run", rows)
        raise PondSourceChanged("the SYRUP or MAPLE source changed during the run; the result is NOT accepted (status failed_source_changed, diagnostics kept)")
    _write_json(cfg.output_dir / "summary.json", summary)
    return summary


# --- CLI ---------------------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="maple-syrup-pond", description="Run the native Pond event from one strict YAML parameter file.")
    ap.add_argument("--config", required=True, help="path of the run.yaml parameter file (paths inside resolve against its directory)")
    ap.add_argument("--check", action="store_true", help="validate the file and print the effective options; read no case, create nothing")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except PondRunConfigError as exc:
        print(f"maple-syrup-pond: configuration refused: {exc}", file=sys.stderr)
        return 2
    if args.check:
        print(json.dumps({"raw_config_sha256": cfg.raw_sha256, "effective_options": _jsonable(cfg.effective)}, indent=1, sort_keys=True))
        return 0
    try:
        summary = run(cfg)
    except PondSourceChanged as exc:
        print(f"maple-syrup-pond: source changed: {exc}", file=sys.stderr)
        return 4
    except (PondRunConfigError, PondRunError) as exc:
        print(f"maple-syrup-pond: refused: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 -- typed model refusals are reported, never swallowed silently
        print(f"maple-syrup-pond: run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"status": summary["status"], "genuine_completion": summary["genuine_completion"], "t_final_s": summary["t_final_s"],
                      "summary": str(cfg.output_dir / "summary.json")}, indent=1))
    return 0 if summary["status"] in ("complete", "horizon_only") else 3


if __name__ == "__main__":
    raise SystemExit(main())
