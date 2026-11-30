"""Plot existing Wise boundary exports; no model execution or input modification.

One-second interval means from the CN face-export ledgers, summed over all
native outlet faces. These are not records at one downstream gauging point.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

import compare_first_case as CF


ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "outputs/additional_mahleran_cases/Test3_Wise_110801"
OUT = CASE / "outflow_figures"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    # Require a fresh destination; never replace evidence from an earlier run.
    OUT.mkdir(exist_ok=False)
    records = {name: CF.verify_fortran_run(CASE / name)
               for name in ("fortran_ledger", "fortran_capture")}
    files = [CASE / "fortran_ledger/Output/syrup_sediment_ledger.dat",
             CASE / "fortran_capture/Output/syrup_hydro_steps.txt",
             CASE / "fortran_capture/Output/syrup_hydro_static.txt"]
    fl = CF.load_fortran_ledger(files[0])
    steps = CF.CD.load_steps(files[1])
    static = CF.CD.load_capture(files[2], "static")
    t = steps["t_s"]
    dt = np.diff(np.r_[0.0, t])
    if not np.array_equal(dt, np.ones(5400)):
        raise ValueError("Expected the completed one-second Wise comparison")
    if not np.array_equal(t, fl[:, 0, 1]):
        raise ValueError("Native water and sediment time coordinates differ")
    nr, nc = static.scalars["nr"], static.scalars["nc"]
    convert = lambda a: CF.CD.interior_south_first(a, nr, nc)
    outlet = convert(CF.CD.legacy_outlet_mask(
        static.arrays["aspect"], static.arrays["rmask"], nr, nc))
    active = convert(static.arrays["rmask"]) >= 0
    slope = convert(static.arrays["slope"])
    dx = static.scalars["dx_mm"] * 1e-3
    names = ["Fortran MAHLERAN", "SYRUP legacy CPU/Numba", "SYRUP legacy GPU"]
    water = [steps["cn_export_step_m3"] / dt]
    sediment = [fl[:, :, CF.FORTRAN_LEDGER_COLUMNS.index("cn_export_kg")].sum(axis=1) / dt]
    for directory in ("cpu_native_forcing_v2", "gpu_native_forcing_v2"):
        z, records[directory] = CF.load_syrup(CASE / directory, len(t))
        if not np.array_equal(z["outlet"], outlet) or not np.array_equal(z["active"], active):
            raise ValueError("Native and SYRUP boundary masks differ")
        water.append(z["water_export_m3"] / dt)
        sediment.append(z["ledger"][:, CF.A1_COLUMNS.index("cn_export_kg"), :].sum(axis=1) / dt)
        files += [CASE / directory / f for f in ("legacy_ledger.npz", "legacy_summary.json")]
    before = {str(p.relative_to(ROOT)): sha(p) for p in files}
    all_rates = np.column_stack(water + sediment)
    if not np.all(np.isfinite(all_rates)) or np.any(all_rates < 0):
        raise ValueError("Nonfinite or negative export rate")
    if int(outlet.sum()) != 8 or slope[0, 8] != 0 or not outlet[0, 8]:
        raise ValueError("Unexpected Wise outlet topology")
    csv = OUT / "wise_boundary_outflow.csv"
    np.savetxt(csv, np.column_stack([t, dt, all_rates]), delimiter=",", fmt="%.17g",
               header="time_end_s,interval_s,fortran_water_m3_s,syrup_cpu_water_m3_s,syrup_gpu_water_m3_s,fortran_sediment_kg_s,syrup_cpu_sediment_kg_s,syrup_gpu_sediment_kg_s", comments="")
    fig = plt.figure(figsize=(14, 8.3), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[2.5, 1])
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])]
    colors, styles = ["#202020", "#1673b1", "#e58b23"], ["-", "-", "--"]
    for ax, rates, title, ylabel in zip(
        axes, (water, sediment), ("Hydrograph", "Sedigraph (all six grain classes)"),
        ("Water export (L/s)", "Sediment export (g/s)"), strict=True
    ):
        for label, values, color, style in zip(names, rates, colors, styles, strict=True):
            ax.plot(t / 60, values * 1000, label=label, color=color, ls=style, lw=1.7)
        ax.set(title=title, ylabel=ylabel, xlim=(0, 90))
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=10)
    axes[1].set_xlabel("Time since storm start (minutes)")
    m = fig.add_subplot(grid[:, 1])
    m.imshow(active, origin="lower", extent=(0, active.shape[1] * dx, 0, active.shape[0] * dx),
             cmap=ListedColormap(["#e9e9e9", "#c9dace"]), interpolation="nearest", vmin=0, vmax=1)
    rows, cols = np.where(outlet)
    m.scatter((cols + .5) * dx, (rows + .5) * dx, color="#ba3030", s=48, zorder=3, label="Export face cells")
    m.scatter([8.5 * dx], [.5 * dx], marker="x", color="black", s=60, zorder=4)
    for n, (r, c) in enumerate(zip(rows, cols, strict=True), 1):
        m.annotate(str(n), ((c + .5) * dx, (r + .5) * dx), xytext=(2, 7), textcoords="offset points", fontsize=9)
    m.set(title="Wise lower boundary: 8 exit cells", xlabel="Across interior (m)",
          ylabel="Along interior (m)", ylim=(0, 10))
    m.text(.5, -.22, "Lowest cell (#1, black ×):\nzero slope; no water export.\nSide-edge exits are included.",
           transform=m.transAxes, ha="center", va="top", fontsize=10)
    fig.suptitle("Wise: water and sediment leaving the modeled boundary\nShared terrain/mask; fixed elevation and routing; legacy unlimited sediment supply", fontsize=15)
    fig.text(.02, -.035, "Rates are 1-second mean face exports, summed over all 8 exits (not a single bottom gauge).\n"
             "No vegetation/ET or direct dry-cell splash; rain-assisted wet detachment enabled. CPU/GPU curves overlap.", fontsize=10)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"wise_hydrograph_sedigraph.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    after = {str(p.relative_to(ROOT)): sha(p) for p in files}
    if before != after:
        raise ValueError("Input changed while plotting")
    totals = {}
    for name, w, s in zip(names, water, sediment, strict=True):
        totals[name] = dict(water_export_m3=float(np.sum(w * dt)), sediment_export_kg=float(np.sum(s * dt)),
                            peak_water_L_s=float(w.max() * 1000), peak_water_time_s=float(t[w.argmax()]),
                            peak_sediment_g_s=float(s.max() * 1000), peak_sediment_time_s=float(t[s.argmax()]))
    receipt = dict(scope="existing Wise legacy runs only; all native outlet faces, not one downstream gauge",
                   rate_definition="CN face-export amount divided by its 1 s interval; interval ends at time_end_s",
                   outlet_cells_south_first_zero_based=np.argwhere(outlet).tolist(),
                   input_hashes_before_and_after=before, verification=records, totals=totals,
                   output_hashes={p.name: sha(p) for p in OUT.iterdir() if p.is_file()})
    (OUT / "figure_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
