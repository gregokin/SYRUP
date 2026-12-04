"""PNG of oscillation envelopes / late signed departures / unit discharge, damped vs undamped (data: lake_experiment.py outputs), plus a markdown/JSON summary table."""
import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
GATE_Q = 1e-10
def load(name):
    d = root / name
    rows = list(csv.DictReader((d / "timeseries.csv").open()))
    a = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    return a, json.loads((d / "summary.json").read_text())
runs = [("none", "undamped (baseline)", "#222222"), ("0.9", "θ = 0.9", "#176c9e"), ("0.8", "θ = 0.8", "#2e9e5b"), ("0.7", "θ = 0.7", "#d0661f")]
fig, ax = plt.subplots(3, 1, figsize=(11, 11), layout="constrained")
for hold, ls in (("hold1", "-"),):
    for th, label, col in runs:
        a, s = load(f"lake_{hold}_theta{th}")
        t = a["since_settlement_s"] / 60.0
        env = a["max_abs_dep_um"]
        peak = np.array([env[max(0, i - 59):i + 1].max() for i in range(len(env))])
        ax[0].semilogy(t, np.maximum(peak, 1e-9), color=col, lw=1.6, label=label + (f" — complete at {s['post_settlement_physical_s']} s" if s["completed"] else " — NOT complete at 4800 s"))
        ax[1].semilogy(t, np.maximum(a["qmax_m2_s"], 1e-16), color=col, lw=0.8, label=label)
ax[0].set(xlabel="time since settlement (min)", ylabel="trailing-60 s peak |departure of\nfree surface from pond mean| (µm)", title="A  oscillation envelope, original 1 s hold fixture (native three-cell lake)")
ax[0].legend(fontsize=8); ax[0].set_xlim(0, 80)
ax[1].axhline(GATE_Q, color="red", ls="--", lw=1, label="completion gate 1e-10 m²/s"); ax[1].legend(fontsize=8)
ax[1].set(xlabel="time since settlement (min)", ylabel="max |unit discharge| (m²/s)", title="B  unit discharge vs the unchanged completion gate"); ax[1].set_xlim(0, 80)
# C: signed departures of the centre cell over the final 60 s of each run (late signed departure)
for th, label, col in runs:
    a, s = load(f"lake_hold1_theta{th}")
    n = min(60, len(a["since_settlement_s"]))
    tt = a["since_settlement_s"][-n:] - a["since_settlement_s"][-1]
    ax[2].plot(tt, a["dep_c_um"][-n:], color=col, lw=1.2, label=label)
ax[2].set(xlabel="seconds before end of record (run end = completion or 4800 s)", ylabel="signed centre-cell departure (µm)", title="C  late signed water-level departure, final minute of each record")
ax[2].legend(fontsize=8)
fig.suptitle("Opt-in q-centred momentum damping (de Almeida et al. 2012) on the original communicating lake", fontweight="bold")
fig.savefig(out / "pond_momentum_damping_oscillation.png", dpi=140)

table = []
for f in sorted(root.glob("*/summary.json")):
    d = json.loads(f.read_text()); d["run"] = f.parent.name; table.append(d)
cols = ["run", "status", "first_quiet_time_s", "post_settlement_physical_s", "accepted_steps", "rejected_attempts", "min_accepted_dt_s", "max_accepted_dt_s", "wall_s",
        "late_peak_departure_um_last_minute", "final_max_unit_discharge", "final_audit_water_closes", "final_audit_sediment_closes", "retained_surface_m3", "terminal_deposition_kg"]
lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
for d in table:
    if "post_settlement_physical_s" not in d and d.get("status") != "FIRST_QUIET_NOT_REACHED":
        continue
    lines.append("| " + " | ".join("" if d.get(c) is None else (f"{d[c]:.4g}" if isinstance(d[c], float) else str(d[c])) for c in cols) + " |")
(out / "lake_summary_table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
