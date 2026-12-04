"""C1 component trial (CPU numpy/numba, or CUDA via the guarded GPU launcher). usage: run_component_c1.py OUTDIR BACKEND [--continue-s S]
Fail-closed reconstruction; OFF and ON from IDENTICAL inputs; scalars only written. Run under run_frozen_c1.py (capsule + before/after guards)."""
import json, os, sys, time
from pathlib import Path
out, backend = Path(sys.argv[1]), sys.argv[2]
cont = float(sys.argv[sys.argv.index("--continue-s") + 1]) if "--continue-s" in sys.argv else 0.0
HERE = Path(os.environ["C1_DIAG_DIR"])
sys.path.insert(0, str(HERE))
import numpy as np
import fixture_c1 as fc
import fixture_lib as fl
out.mkdir(parents=True, exist_ok=False)
t_start = time.time()
rep = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "backend": backend, "label": "COMPONENT diagnostic on a reconstructed inspection fixture (genuine fsl/fmi stages + genuine router; NOT a native owner, NOT PondEvent, NOT a restart)"}
rep["source_files"] = fl.verify_source_files()
arr, meta = fl.load_arrays()
topo, topo_cmp = fl.build_topology(arr, meta)
if not all(v for k, v in topo_cmp.items() if isinstance(v, bool)):
    raise SystemExit(f"FAIL CLOSED topology checks: {topo_cmp}")
rep["topology_checks"] = topo_cmp
col, op, hist, st, checks, info = fc.build_components(arr, meta, backend)
rep["soil_checks"], rep["soil_info"] = checks, info
rep["input_hashes_before"] = fl.input_hashes(arr)
cuda = backend == "cuda"
if cuda:
    import cupy as cp
    cpu = lambda a: cp.asnumpy(a)  # noqa: E731
    dev = cp.asarray
else:
    cpu = np.asarray
    dev = lambda a: a  # noqa: E731
depth_h, qx_h, qy_h = np.array(arr["state.hydraulic.depth_m"]), np.array(arr["state.hydraulic.qx_m2_s"]), np.array(arr["state.hydraulic.qy_m2_s"])
depth, qx, qy = dev(depth_h.copy()), dev(qx_h.copy()), dev(qy_h.copy())
from maple_syrup.experimental_hydrology import HydraulicStepRejected
g = topo.geometry
area = g.dx_m ** 2
rep["recorded_next_dt_cap_s"] = fl.DT_ACCEPTED_S
runs = {}
for limiter in ("off", "donor"):
    router, ctl = fc.build_router(topo, limiter, backend)
    rows = []
    for dt in (fl.DT_ACCEPTED_S, fl.DT_TRIAL_S):
        rec = {"dt_s": dt, "role": "recorded last-accepted dt (re-attempted on the accepted END state)" if dt == fl.DT_ACCEPTED_S else "recorded first rejected user trial dt"}
        t0 = time.time()
        try:
            surf, m, c, post = fc.stage_and_route(arr, col, op, hist, st, router, backend, dt, qx, qy, depth, fl.T_FAIL_S)
            h = cpu(surf.state.depth_m)
            rec.update(accepted=True, min_depth_m=float(h.min()), export_m3=float(surf.export_m3), limited_cells=int(surf.limited_cells), limited_volume_m3=float(surf.limited_volume_m3),
                       max_cfl=float(surf.max_cfl), budget_residual_m3=float(surf.budget_residual_m3), max_cell_balance_residual_m=float(surf.max_cell_balance_residual_m),
                       storage_change_m3=float(surf.storage_change_m3), intake_m3=float(cpu(m.intake_m).sum()) * area, drainage_m3=float(cpu(c.drainage_m).sum()) * area,
                       soil_after_m3=float(cpu(c.state.water_m).sum()) * area, surface_after_m3=float(h.sum()) * area)
            # global water residual of the whole step (surface+soil): before - after - export - bottom drainage (rain 0)
            before = (float(depth_h.sum()) + float(np.array(arr["floating_payload.state.water_m"]).sum())) * area
            rec["global_water_residual_m3"] = rec["surface_after_m3"] + rec["soil_after_m3"] - before + rec["export_m3"] + rec["drainage_m3"]
            ind = fc.independent_from_pool(g, cpu(post), qx_h, qy_h, dt)
            hh, qxl, qyl = ind.pop("_h"), ind.pop("_qx"), ind.pop("_qy")
            rec["independent"] = ind
            rec["router_vs_independent_max_abs"] = {"depth": float(np.max(np.abs(h - hh))), "qx": float(np.max(np.abs(cpu(surf.state.qx_m2_s) - qxl))), "qy": float(np.max(np.abs(cpu(surf.state.qy_m2_s) - qyl)))}
            rec["same_limited_flux_feeds_momentum_and_face_volume"] = bool(np.array_equal(cpu(surf.state.qx_m2_s), cpu(surf.used_flux_m2_s["x"])) and np.array_equal(cpu(surf.state.qy_m2_s), cpu(surf.used_flux_m2_s["y"])))
        except HydraulicStepRejected as exc:
            rec.update(accepted=False, rejection=str(exc))
            post = None
            # independent unlimited evidence (host) from the same stages, without the router
            from maple_syrup import floating_matrix_infiltration as fmi
            from maple_syrup import floating_soil_layers as fsl
            xp = cp if cuda else np
            N = depth.size
            kw = {} if cuda else {"available_bytes_fn": fc.host_avail, "reserve_bytes": 0}
            h0 = depth.reshape(N); rv = xp.zeros(N)
            m = fmi.floating_matrix_step(op, h0, h0, rv, st, hist, dt, **kw)
            c = fsl.floating_step(col, m.state, dt, added_water_m=xp.zeros((col.n_layers, N)), potential_evaporation_m_s=xp.zeros(N), **kw)
            ind = fc.independent_from_pool(g, cpu((m.surface_pool_m + c.surface_return_m).reshape(depth.shape)), qx_h, qy_h, dt)
            for k in ("_h", "_qx", "_qy"):
                ind.pop(k)
            rec["independent_unlimited_evidence"] = ind
        rec["wall_s"] = time.time() - t0
        rows.append(rec)
    runs[limiter] = rows
rep["runs"] = runs
if cuda:
    import cupy as cp
    rep["device"] = {"id": int(cp.cuda.runtime.getDevice()), "name": cp.cuda.runtime.getDeviceProperties(0)["name"].decode()}
rep["input_hashes_after"] = {"depth": fl.sha256_array(cpu(depth)), "qx": fl.sha256_array(cpu(qx)), "qy": fl.sha256_array(cpu(qy))}
rep["inputs_unchanged"] = rep["input_hashes_after"] == {"depth": fl.sha256_array(depth_h), "qx": fl.sha256_array(qx_h), "qy": fl.sha256_array(qy_h)}
rep["total_wall_s"] = time.time() - t_start
(out / f"component_{backend}.json").write_text(json.dumps(rep, indent=1) + "\n")
print(json.dumps({"backend": backend, "off": [(r["dt_s"], r["accepted"]) for r in runs["off"]], "on": [(r["dt_s"], r["accepted"], r.get("limited_cells"), r.get("limited_volume_m3"), r.get("min_depth_m"), r.get("global_water_residual_m3")) for r in runs["donor"]], "inputs_unchanged": rep["inputs_unchanged"]}, indent=1))
