from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from parse_outfiles import parse_many, parse_run_resources

parser = ArgumentParser(description="Plot the L=1 water VQE results and estimated QPU time.")
parser.add_argument("--data-dir", type=Path, default=Path("L1_layer"), help="Directory with the run logs and JSON files")
parser.add_argument("--output", type=Path, help="Save the figure to this file instead of opening it")
args = parser.parse_args()

tols = ["1e-3", "1e-4"]   # row 0: 1e-3, row 1: 1e-4
ideal_prefix = "H2O_4_4_aug-cc-pvdz_ideal_VQE_tUPS_OptimalOrbitalsFromIdealVQE_L=1"
data = {
    tol: json.loads((args.data_dir / f"{ideal_prefix}_tol={tol}_maxiter=100.json").read_text())
    for tol in tols
}
T1Q_NS = 32
TCZ_NS = 60
NS_PER_HOUR = 3600 * 10**9
SUMMARY_RUNS = (1, 2, 3)

# Shot-noise runs (started from the optimal orbitals of the ideal VQE)
# (shots, runs, label, color, x offset of the boxes)
shot_settings = [
    (1000,   (1, 2, 3, 4, 5), "10$^3$ shots", "tab:purple", -0.006),
    (10000,  (1, 2, 3),       "10$^4$ shots", "tab:green",   0.0),
    (100000, (1, 2, 3),        "10$^5$ shots", "tab:orange",  0.006),
]
LOG_STD = True            # log-scale y axis for the Std(H) boxplots (set False for a linear axis)
box_width = 0.005

def shot_file(shots, tol, run, ext):
    return args.data_dir / (
        f"H2O_4_4_aug-cc-pvdz_ShotNoise_VQE_tUPS_OptimalOrbitalsFromIdealVQE_L=1_shots{shots}"
        f"_tol={tol}_maxiter=100_run{run}.{ext}"
    )

def load_shot_runs(shots, runs, tol):
    """Return run energies, pooled Std(H) values, and per-run shot and gate counts."""
    jsons, outs, shot_runs = [], [], {}
    for r in runs:
        fj, fo = shot_file(shots, tol, r, "json"), shot_file(shots, tol, r, "out")
        has_log = fo.is_file()
        if has_log:
            resources = parse_run_resources(fo)
            if resources:
                shot_runs[r] = resources
            missing = [
                distance for distance, point in resources.items()
                if point.one_qubit_gates is None or point.two_qubit_gates is None
            ]
            if missing:
                print(f"WARNING: missing gate counts for {fo.name} at distances {missing}")
        if has_log and fj.is_file():
            jsons.append(json.loads(fj.read_text()))
            outs.append(fo)
        else:
            print(f"WARNING: skipping energy and Std(H) for shots={shots}, tol={tol}, run{r} "
                  f"(file not found: {fj} / {fo})")
    return jsons, parse_many(outs), shot_runs


def qpu_hours(point):
    if point.one_qubit_gates is None or point.two_qubit_gates is None:
        return np.nan
    # The timing model charges each logged two-qubit gate as a CNOT.
    time_per_shot_ns = (
        point.one_qubit_gates * T1Q_NS
        + point.two_qubit_gates * (2 * T1Q_NS + TCZ_NS)
    )
    return point.shots * time_per_shot_ns / NS_PER_HOUR


def mean_scan_hours(shot_runs, distances):
    """Average full distance-scan totals for runs 1–3."""
    totals = []
    for run in SUMMARY_RUNS:
        points = shot_runs.get(run, {})
        if any(distance not in points for distance in distances):
            return np.nan
        totals.append(sum(qpu_hours(points[distance]) for distance in distances))
    return np.mean(totals)


loaded = {(shots, tol): load_shot_runs(shots, runs, tol)
          for tol in tols for shots, runs, _, _, _ in shot_settings}

fig, axs = plt.subplots(
    2, 4, figsize=(22, 9), sharex=True,
    gridspec_kw={"width_ratios": [1, 1, 1, 0.34]},
)

for row, tol in enumerate(tols):
    axE, axBox, axShots, axSummary = axs[row]
    d = data[tol]
    x = d["distance"]
    n_iter = [len(e) for e in d["energies"]]          # VQE iterations at each distance

    # ---- Energy vs distance ----
    for shots, runs, label, color, offset in shot_settings:
        jsons, _, _ = loaded[(shots, tol)]
        for i, s in enumerate(jsons):                  # all shot-noise runs of this setting, faded
            axE.plot(s["distance"], s["best_energy"], "o-", color=color, alpha=0.3, ms=3, lw=1,
                     label=f"Shot noise VQE, {label} ({len(jsons)} runs)" if i == 0 else None)
    axE.plot(x, d["best_energy"], "o-", color="tab:blue", ms=5,
             label="ideal VQE tUPS (from optimal orbitals)")
    for xi, yi, n in zip(x, d["best_energy"], n_iter):
        axE.annotate(str(n), (xi, yi), xytext=(0, 9), textcoords="offset points",
                     ha="center", fontsize=12)

    axE.margins(y=0.12)
    axE.set_title(f"tol = {tol}", fontsize=16)
    axE.set_ylabel("Energy (Hartree)", fontsize=16)
    axE.grid(alpha=0.3)
    axE.tick_params(axis="both", labelsize=14, length=8, width=2)
    if row == 0:                                       # legend only in the upper-left plot
        axE.legend(fontsize=10)

    # ---- Boxplot of Std(H): one box per distance and shot setting, number above = n data points ----
    for shots, runs, label, color, offset in shot_settings:
        _, s_tol, _ = loaded[(shots, tol)]
        dists = [k for k in sorted(s_tol) if len(s_tol[k]) > 0]
        if not dists:
            continue
        pos = [k + offset for k in dists]
        axBox.boxplot([s_tol[k] for k in dists], positions=pos, widths=box_width, manage_ticks=False,
                      patch_artist=True, boxprops=dict(facecolor=color, alpha=0.4),
                      medianprops=dict(color="black"))
        for p, k in zip(pos, dists):
            axBox.annotate(str(len(s_tol[k])), (p, max(s_tol[k])), xytext=(0, 4),
                           textcoords="offset points", ha="center", fontsize=8, color=color)
    if LOG_STD:
        axBox.set_yscale("log")
    axBox.margins(y=0.12)
    axBox.set_title(f"Std(H), shot-noise runs (tol = {tol})", fontsize=16)
    axBox.set_ylabel("Std(H) (Hartree)", fontsize=16)
    axBox.tick_params(labelbottom=True)
    axBox.grid(alpha=0.3)
    axBox.tick_params(axis="both", labelsize=14, length=8, width=2)
    if row == 0:                                       # legend only in the upper-middle plot
        handles = [Patch(facecolor=c, alpha=0.4, label=lab) for _, _, lab, c, _ in shot_settings]
        axBox.legend(handles=handles, fontsize=10,
                     title_fontsize=9)

    # ---- Total shots and estimated QPU time vs distance ----
    axTime = axShots.twinx()
    for shots, _, label, color, _ in shot_settings:
        _, _, shot_runs = loaded[(shots, tol)]
        for i, totals in enumerate(shot_runs.values()):
            distances, points = zip(*sorted(totals.items()))
            axShots.plot(distances, [point.shots for point in points],
                         "o-", color=color, alpha=0.5, ms=3.5, lw=1,
                         label=label if i == 0 else None)
            axTime.plot(distances, [qpu_hours(point) for point in points],
                        "s", color=color, markerfacecolor="none", alpha=0.75, ms=5.5)
    axShots.set_yscale("log")
    axTime.set_yscale("log")
    y_margin = 0.25 if row == 0 else 0.16
    axShots.margins(y=y_margin)
    axTime.margins(y=y_margin)
    axShots.set_title(f"Total shots and QPU time (tol = {tol})", fontsize=16)
    axShots.yaxis.tick_right()
    axShots.yaxis.set_label_position("right")
    axShots.set_ylabel("Total shots used", fontsize=16)
    axTime.yaxis.tick_left()
    axTime.yaxis.set_label_position("left")
    axTime.set_ylabel("Estimated QPU time (h)", fontsize=16)
    axShots.grid(alpha=0.3)
    axShots.tick_params(axis="both", labelsize=14, length=8, width=2)
    axTime.tick_params(axis="y", labelsize=14, length=8, width=2)
    if row == 0 and axShots.lines:
        shot_handles, _ = axShots.get_legend_handles_labels()
        metric_handles = [
            Line2D([], [], color="0.35", marker="o", label="Shots"),
            Line2D([], [], color="0.35", marker="s", markerfacecolor="none",
                   linestyle="none", label="QPU time"),
        ]
        axTime.legend(handles=shot_handles + metric_handles, fontsize=10, loc="upper center", ncol=3)

    axSummary.set_axis_off()
    axSummary.text(0, 0.74, "", transform=axSummary.transAxes,
                   fontsize=14, weight="bold")
    axSummary.text(0, 0.66, "", transform=axSummary.transAxes,
                   fontsize=10)
    for index, (shots, _, label, color, _) in enumerate(reversed(shot_settings)):
        _, _, shot_runs = loaded[(shots, tol)]
        hours = mean_scan_hours(shot_runs, x)
        value = f"{hours:,.2f} h" if np.isfinite(hours) else "—"
        y = 0.51 - 0.13 * index
        #axSummary.text(0, y, label, transform=axSummary.transAxes, color=color, fontsize=12)
        axSummary.text(1, y, value, transform=axSummary.transAxes,
                       color=color, fontsize=12, weight="bold", ha="right")

axs[0, 0].set_xticks(np.arange(-0.10, 0.101, 0.05))        # shared x axis: fewer, shorter tick labels
axs[0, 0].xaxis.set_major_formatter(lambda v, pos: f"{v:.2f}")
for ax in axs[1, :3]:
    ax.set_xlabel("Distance displacement (Å)", fontsize=16)

fig.suptitle("H$_2$O (4,4) aug-cc-pVDZ / tUPS with L=1", fontsize=16)
plt.tight_layout()
if args.output:
    fig.savefig(args.output, dpi=200)
else:
    plt.show()
