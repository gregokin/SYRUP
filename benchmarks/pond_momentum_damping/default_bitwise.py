"""Digest of default (undamped) solver outputs: run once against the BASE source and once against the candidate; the digests must be identical.
Covers NumPy core, Numba router (both frictions, closed/open), and a 200 s native pond-event recession (state arrays)."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
ARGS = sys.argv[2:] if sys.argv[1].endswith("_config.json") else sys.argv[1:]
T = Path(__file__).resolve().parents[2] / "tests" / "pond_momentum_damping"
sys.path.insert(0, str(T))
import maple_syrup
from momentum_helpers import random_case
from maple_syrup import experimental_hydrology as eh
from maple_syrup.surface_routing import build_surface_router
import damp_builders as db
h = hashlib.sha256()
def feed(*arrs):
    for a in arrs:
        a = np.ascontiguousarray(np.asarray(a)); h.update(str(a.dtype).encode() + str(a.shape).encode()); h.update(a.tobytes())
rows = {}
for fr in ("lagged", "implicit_quadratic"):
    for open_south in (False, True):
        for seed in (1, 2, 3):
            graph, geo, z, hh, qx, qy = random_case(seed, open_south=open_south)
            c = eh.HydraulicControl(friction_treatment=fr).validated()
            r = eh.local_inertial_surface_core(geo, c, hh, qx, qy, 0.04, 0.04, check_depth=True)
            feed(r.state.depth_m, r.state.qx_m2_s, r.state.qy_m2_s, r.velocity_m_s, r.max_cfl, r.export_m3)
            rn = build_surface_router("local_inertial", graph, backend="numba", geometry=geo, control=c).step(eh.SurfaceState(0.0, hh, qx, qy), 0.04)
            feed(rn.state.depth_m, rn.state.qx_m2_s, rn.state.qy_m2_s, rn.velocity_m_s, rn.max_cfl, rn.export_m3)
rows["core_numpy_numba"] = h.hexdigest()
h2 = hashlib.sha256()
ev, st, v = db.lake(theta=None)
r = ev.evolve(st, 60.0, stop_when_quiet=True); sset = ev.settle_retaining_water(r.state).state
r2 = ev.evolve(sset, sset.t_s + 200.0)
for a in (r2.state.hydraulic.depth_m, r2.state.hydraulic.qx_m2_s, r2.state.hydraulic.qy_m2_s, r2.state.hydraulic.soil_water_m, r2.state.topology.source_bed_m):
    a = np.ascontiguousarray(np.asarray(a)); h2.update(a.tobytes())
rows["pond_event_recession_200s"] = h2.hexdigest()
rows["maple_syrup_file"] = maple_syrup.__file__
print(json.dumps(rows)); Path(ARGS[0]).write_text(json.dumps(rows, indent=1))
