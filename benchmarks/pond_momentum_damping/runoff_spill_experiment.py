"""Open runoff plane and depression fill/spill controls with/without q-centred damping (actual native MAPLE bed, wet erosion + splash,
no infiltration). usage: runoff_spill_experiment.py OUTDIR CASE(runoff|spill) THETA|none [MAX_DT_S]. Records timing/volumes/peaks/closure;
makes no equivalence claim."""
from __future__ import annotations

import json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2] / "tests"
sys.path[:0] = [str(HERE / "pond_momentum_damping"), str(HERE / "pond_event")]
import pond_helpers as ph  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from maple_syrup.experimental_storm import ExperimentalControl  # noqa: E402
from maple_syrup.pond_event import PondEventControl  # noqa: E402
from maple_syrup import sediment_bed as sb  # noqa: E402


def jsonable(x):
    """Robust serialisation for audit dicts: dataclasses, NumPy scalars/arrays, device arrays via host, sets, paths."""
    import dataclasses
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: jsonable(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)
from maple_syrup.rainfall import RainfallSchedule, constant_rainfall  # noqa: E402
import damp_builders as db  # noqa: E402

ARGS = sys.argv[2:] if sys.argv[1].endswith("_config.json") else sys.argv[1:]
out = Path(ARGS[0]); out.mkdir(parents=True, exist_ok=True)
case = ARGS[1]
theta = None if ARGS[2] == "none" else float(ARGS[2])
max_dt = float(ARGS[3]) if len(ARGS) > 3 else 0.2
be = SimpleNamespace(hydraulics="numpy", xp=np)
if case == "runoff":
    z, outlets, rain_mm_h, rain_end, total = ph.plane(), ph.east_outlets(3, 4), 100.0, 100.0, 100.0
    depth = 0.003
else:
    z, outlets, rain_mm_h, rain_end, total = ph.basin(), [(1, 4, 0, 1)], 300.0, 90.0, 180.0
    depth = 0.0
bed, ctx = ph.make_bed(z, depth=depth)
topo = ph.make_topology(bed, outlets, drop=0.02)
ctl = PondEventControl(backend="numpy", time=ExperimentalControl(max_dt_s=max_dt, min_dt_s=1 / 1024, max_retries=12, max_steps=50_000),
                       hydraulic=db.hydraulic_control(theta))
ev = ph.make_event(bed, ctx, topo, backend=be, schedule=constant_rainfall(0.0, rain_end, rain_mm_h), splash=True, control=ctl)
st = ev.initial_state(bed, np.zeros(ev.shape))
area = topo.dx_m ** 2
native0 = np.array(sb.current_routing_surface_m(st.bed, ev.context), dtype=float)  # ACTUAL native MAPLE surface at start
held0 = np.array(st.topology.source_bed_m)
t0 = time.perf_counter()
series, prev_exp, prev_t, steps, rej = [], 0.0, 0.0, 0, 0
dts = []
first_export_t = None
first_overtop_t = None
peak_q, peak_h = 0.0, 0.0
t = 0.0
while t < total - 1e-9:
    t = min(t + 2.0, total)
    r = ev.evolve(st, t, stop_when_quiet=False)
    assert r.reached_target, r.stop_reason
    st = r.state; steps += r.n_accepted_steps; rej += r.n_rejected_attempts; dts += [r.min_accepted_dt_s, r.max_accepted_dt_s]
    aud = ev.audit(st)
    exp_m3 = aud["water"]["export_m3"]
    q_out = (exp_m3 - prev_exp) / (t - prev_t)  # mean outlet discharge over the 2 s window (m3/s)
    if first_export_t is None and exp_m3 > 1e-12:
        first_export_t = t
    if case == "spill" and first_overtop_t is None:
        eta = (np.asarray(st.topology.source_bed_m) + np.asarray(st.hydraulic.depth_m))[1, 1:4]
        if eta.max() >= 0.22 - 1e-9:
            first_overtop_t = t  # basin water surface reached the 0.22 m rim (window end)
    peak_q = max(peak_q, q_out)
    h = np.asarray(st.hydraulic.depth_m); peak_h = max(peak_h, float(h.max()))
    series.append([t, exp_m3, q_out, float(h.max()), float(h.sum() * area), float(np.sum(aud["sediment"]["export_wet_kg"]) + np.sum(aud["sediment"]["export_splash_kg"]))])
    prev_exp, prev_t = exp_m3, t
aud = ev.audit(st)
S = aud["sediment"]
res = {"case": case, "theta": theta, "max_dt_s": max_dt, "wall_s": time.perf_counter() - t0, "accepted_steps": steps, "rejected_attempts": rej,
       "min_accepted_dt_s": min(dts), "max_accepted_dt_s": max(dts), "first_export_window_end_s": first_export_t, "first_basin_rim_reached_window_end_s": first_overtop_t,
       "peak_window_mean_outlet_m3_s": peak_q, "peak_depth_m": peak_h, "export_water_m3": aud["water"]["export_m3"], "rain_m3": aud["water"]["rain_m3"],
       "surface_storage_end_m3": float(np.asarray(st.hydraulic.depth_m).sum() * area), "water_closes": bool(aud["water"]["closes"]), "sediment_closes": bool(S["closes"]),
       "export_sediment_kg_by_class": (np.asarray(S["export_wet_kg"]) + np.asarray(S["export_splash_kg"])).tolist(),
       "export_sediment_total_kg": float(np.sum(S["export_wet_kg"]) + np.sum(S["export_splash_kg"])),
       "picked_up_total_kg": float(np.sum(S["pickup_wet_kg"])) if "pickup_wet_kg" in S else None,
       "deposited_total_kg": float(np.sum(S["deposited_wet_kg"])) if "deposited_wet_kg" in S else None,
       "mobile_end_kg": float(np.sum(S["mobile_kg"])), "native_maple_surface_net_change_max_abs_m": float(np.abs(np.asarray(sb.current_routing_surface_m(st.bed, ev.context), dtype=float) - native0).max()),
       "held_hydraulic_source_change_max_abs_m": float(np.abs(np.asarray(st.topology.source_bed_m) - held0).max()),
       "held_hydraulic_geometry_generation": int(st.topology.generation),
       "full_final_audit": jsonable(aud),
       "series_columns": ["t_s", "cum_export_m3", "window_mean_outlet_m3_s", "max_depth_m", "surface_storage_m3", "cum_sediment_export_kg"]}
(out / "summary.json").write_text(json.dumps(res, indent=2, default=repr) + "\n")
np.savetxt(out / "series.csv", np.array(series), delimiter=",", header=",".join(res["series_columns"]))
print(json.dumps({k: v for k, v in res.items() if k != "export_sediment_kg_by_class"}, default=repr))
