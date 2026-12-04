"""Communicating-lake completion experiment: first genuine quiet -> real terminal settlement -> genuine rain-0 recession sampled each
second until the ACTUAL retained settlement completes (continuous quiet hold + gates + audits) or the 4800 s post-settlement bound.
Never fakes completion. usage: lake_experiment.py OUTDIR THETA|none HOLD_S [MAX_DT_S] [SATURATION|nearsat|0.999999] [comm|isolated|onecell]"""
from __future__ import annotations

import csv, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "pond_momentum_damping"))
import damp_builders as db  # noqa: E402
from maple_syrup.pond_event import PondEventIncomplete  # noqa: E402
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

ARGS = sys.argv[2:] if sys.argv[1].endswith("_config.json") else sys.argv[1:]  # the verified bootstrap passes its config first
out = Path(ARGS[0]); out.mkdir(parents=True, exist_ok=True)
theta = None if ARGS[1] == "none" else float(ARGS[1])
hold = float(ARGS[2])
max_dt = float(ARGS[3]) if len(ARGS) > 3 else 1.0
sat = db.NEAR_SATURATION if len(ARGS) <= 4 or ARGS[4] == "nearsat" else float(ARGS[4])
fixture = ARGS[5] if len(ARGS) > 5 else "comm"
BACKEND = ARGS[6] if len(ARGS) > 6 else "numpy"
BOUND_S = 4800.0
FIRST_BOUND = 60.0 if hold <= 1.0 else 600.0

t_build = time.perf_counter()
ev, st0, vert = db.lake(theta=theta, communicating=fixture == "comm", saturation=sat, hold_s=hold, max_dt_s=max_dt, backend=BACKEND, one_cell=fixture == "onecell")
build_s = time.perf_counter() - t_build
res = {"backend": BACKEND, "theta": theta, "hold_s": hold, "max_dt_s": max_dt, "saturation": sat, "fixture": fixture, "build_s": build_s,
       "post_settlement_bound_s": BOUND_S, "config_sha256": ev.config_sha256}
t_run = time.perf_counter()
first = ev.evolve(st0, FIRST_BOUND, stop_when_quiet=True)
res.update(first_quiet=bool(first.quiet_ready), first_quiet_time_s=first.state.t_s, first_stop=first.stop_reason,
           first_steps=first.n_accepted_steps, first_rejections=first.n_rejected_attempts)
dts = [first.min_accepted_dt_s, first.max_accepted_dt_s]
steps, rejects = first.n_accepted_steps, first.n_rejected_attempts
if not first.quiet_ready:
    res.update(status="FIRST_QUIET_NOT_REACHED", completed=False, wall_s=time.perf_counter() - t_run)
    # the first-refusal distinct issue: settlement must refuse and leave state unchanged
    try:
        ev.settle_retaining_water(first.state); res["settle_refusal"] = "NOT REFUSED (unexpected)"
    except PondEventIncomplete as exc:
        res["settle_refusal"] = str(exc)[:300]
    (out / "summary.json").write_text(json.dumps(res, indent=2, default=repr) + "\n"); print(json.dumps(res, default=repr)); sys.exit(0)
held0 = np.array(st0.topology.source_bed_m)  # HELD hydraulic routing source (changes only past the net-elevation trigger)
native0 = np.array(sb.current_routing_surface_m(st0.bed, ev.context), dtype=float)  # ACTUAL native MAPLE surface at start
pre = ev.audit(first.state)
handoff = ev.settle_retaining_water(first.state)
st = handoff.state
t0 = st.t_s
res.update(settlement_status=handoff.status, settlement_reason=handoff.reason, settlement_clock_s=t0,
           terminal_deposition_kg=float(np.asarray(handoff.terminal_deposition_kg).sum()),
           pre_settlement_audit_closes=[pre["water"]["closes"], pre["sediment"]["closes"]])
rows = []
completed = None
eta_cols = lambda s: (np.asarray(s.topology.source_bed_m) + np.asarray(s.hydraulic.depth_m))[1, 1:4]
def rec(s):
    h = np.asarray(s.hydraulic.depth_m)[1, 1:4]
    eta = eta_cols(s); dep = eta - eta.mean()
    q = max(float(np.abs(s.hydraulic.qx_m2_s).max()), float(np.abs(s.hydraulic.qy_m2_s).max()))
    rows.append([s.t_s - t0, *eta, *h, *(dep * 1e6), float(np.abs(dep).max() * 1e6), q, int(s.quiet.ready)])
rec(st)
k = 0
while k < BOUND_S:
    k += 1
    r = ev.evolve(st, t0 + k, stop_when_quiet=False)
    if not r.reached_target:
        res["stopped"] = r.stop_reason; break
    st = r.state; steps += r.n_accepted_steps; rejects += r.n_rejected_attempts
    dts += [r.min_accepted_dt_s, r.max_accepted_dt_s]
    rec(st)
    q = st.quiet
    if q.ready and q.since_s is not None and st.t_s - q.since_s >= hold:
        try:
            done = ev.settle_retaining_water(st)
        except PondEventIncomplete:
            continue
        if done.complete:
            completed = done; break
        st = done.state; res.setdefault("re_settlements", []).append({"t_since_s": k, "reason": done.reason})
res["wall_s"] = time.perf_counter() - t_run
res.update(completed=completed is not None, post_settlement_physical_s=k, accepted_steps=steps, rejected_attempts=rejects,
           min_accepted_dt_s=float(min(dts)), max_accepted_dt_s=float(max(dts)),
           status="COMPLETE" if completed else "INCOMPLETE_AT_BOUND_OR_STOP")
final = completed.state if completed else st
aud = ev.audit(final)
area = float(final.topology.dx_m ** 2)
res.update(final_audit_water_closes=bool(aud["water"]["closes"]), final_audit_sediment_closes=bool(aud["sediment"]["closes"]),
           retained_surface_m3=float(np.asarray(final.hydraulic.depth_m).sum() * area), retained_soil_m3=float(np.asarray(final.hydraulic.soil_water_m).sum() * area),
           native_maple_surface_change_max_abs_m=float(np.abs(np.asarray(sb.current_routing_surface_m(final.bed, ev.context), dtype=float) - native0).max()),
           held_hydraulic_source_change_max_abs_m=float(np.abs(np.asarray(final.topology.source_bed_m) - held0).max()),
           held_hydraulic_geometry_generation=int(final.topology.generation),
           native_surface_change_cells_m=(np.asarray(sb.current_routing_surface_m(final.bed, ev.context), dtype=float) - native0).tolist(),
           completion_time_sampling="1 s sampling: ready is checked at integer seconds after settlement, so post_settlement_physical_s is an UPPER bound (<= 1 s late) of the earliest continuous-quiet time; the native monitor itself runs every substep",
           bed_change_note="no zero-actual-bed-change claim: the native deposit changes the MAPLE surface; held hydraulic source is separate",
           final_max_unit_discharge=rows[-1][-2], final_quiet_ready=bool(final.quiet.ready),
           late_peak_departure_um_last_minute=float(max(r[-3] for r in rows[-60:])),
           q_peak_last_minute=float(max(r[-2] for r in rows[-60:])),
           peak_departure_um=float(max(r[-3] for r in rows)), mobile_remaining_kg=float(np.asarray(final.bed.water.mobile_mass_by_cell_class_kg).sum()))
res["full_final_audit"] = jsonable(aud)
res["full_pre_settlement_audit"] = jsonable(pre)
if completed:
    res["completion_accounting_full"] = jsonable(completed.accounting)
    res["completion_accounting"] = {k_: v for k_, v in completed.accounting.items() if k_ in ("retained_surface_m3", "retained_soil_m3", "terminal_deposition_by_class_kg")}
header = ["since_settlement_s", "eta_l", "eta_c", "eta_r", "h_l", "h_c", "h_r", "dep_l_um", "dep_c_um", "dep_r_um", "max_abs_dep_um", "qmax_m2_s", "quiet_ready"]
with (out / "timeseries.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(header); w.writerows(rows)
(out / "summary.json").write_text(json.dumps(res, indent=2, default=repr) + "\n")
print(json.dumps(res, default=repr))
