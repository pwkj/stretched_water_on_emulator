# import json
# import matplotlib.pyplot as plt
# from parse_outfiles import parse_many

# tols = ["1e-3", "1e-4"]   # row 0: 1e-3, row 1: 1e-4
# best_sol = {tol: json.load(open(f"L1_layer/H2O_4_4_aug-cc-pvdz_ideal_VQE_tUPS_bestsolution_L=1_tol={tol}_maxiter=100.json"))
#             for tol in tols}
# data = {tol: json.load(open(f"L1_layer/H2O_4_4_aug-cc-pvdz_ideal_VQE_tUPS_OptimalOrbitalsFromIdealVQE_L=1_tol={tol}_maxiter=100.json"))
#         for tol in tols}

# # Shot-noise runs 1-3 (started from the optimal orbitals of the ideal VQE)
# shot_prefix = "L1_layer/H2O_4_4_aug-cc-pvdz_ShotNoise_VQE_tUPS_OptimalOrbitalsFromIdealVQE_L=1_shots1000"
# shot = {tol: [json.load(open(f"{shot_prefix}_tol={tol}_maxiter=100_run{i}.json")) for i in (1, 2, 3)]
#         for tol in tols}
# std = {tol: parse_many([f"{shot_prefix}_tol={tol}_maxiter=100_run{i}.out" for i in (1, 2, 3)])
#        for tol in tols}

# fig, axs = plt.subplots(2, 2, figsize=(13, 9), sharex=True)

# for row, tol in enumerate(tols):
#     axE, axBox = axs[row, 0], axs[row, 1]
#     d = data[tol]
#     x = d["distance"]
#     n_iter = [len(e) for e in d["energies"]]          # VQE iterations at each distance

#     # ---- Energy vs distance ----
#     for i, s in enumerate(shot[tol], 1):               # three shot-noise runs, faded
#         axE.plot(s["distance"], s["best_energy"], "o-", color="tab:purple", alpha=0.3, ms=3, lw=1,
#                  label="Shot noise VQE runs (from optimal orbitals)" if i == 1 else None)
#     axE.plot(x, d["best_energy"], "o-", color="tab:blue", ms=5,
#              label="ideal VQE tUPS (from optimal orbitals)")
#     #axE.plot(best_sol[tol]["distance"], best_sol[tol]["best_energy"], "x", color="tab:red", ms=11, mew=2,
#     #         label="ideal VQE tUPS (from optimal orbitals)")
#     for xi, yi, n in zip(x, d["best_energy"], n_iter):
#         axE.annotate(str(n), (xi, yi), xytext=(0, 9), textcoords="offset points",
#                      ha="center", fontsize=12)

#     axE.margins(y=0.12)
#     axE.set_title(f"tol = {tol}", fontsize=16)
#     axE.set_ylabel("Energy (Hartree)", fontsize=16)
#     axE.grid(alpha=0.3)
#     axE.tick_params(axis="both", labelsize=14, length=8, width=2)
#     if row == 0:                                       # legend only in the upper-left plot
#         axE.legend(fontsize=10)

#     # ---- Boxplot of Std(H): one box per distance, n = number of data points ----
#     s_tol = std[tol]
#     dists = [k for k in sorted(s_tol) if len(s_tol[k]) > 0]
#     axBox.boxplot([s_tol[k] for k in dists], positions=dists, widths=0.012, manage_ticks=False,
#                   patch_artist=True, boxprops=dict(facecolor="tab:purple", alpha=0.4),
#                   medianprops=dict(color="black"))
#     for k in dists:
#         axBox.annotate(f"n={len(s_tol[k])}", (k, max(s_tol[k])), xytext=(0, 5),
#                        textcoords="offset points", ha="center", fontsize=9)
#     axBox.margins(y=0.12)
#     axBox.set_title(f"Std(H), shot-noise runs 1-3 (tol = {tol})", fontsize=16)
#     axBox.set_ylabel("Std(H) (Hartree)", fontsize=16)
#     axBox.tick_params(labelbottom=True)
#     axBox.grid(alpha=0.3)
#     axBox.tick_params(axis="both", labelsize=14, length=8, width=2)

# for ax in axs[1]:
#     ax.set_xlabel("Distance displacement (Å)", fontsize=16)

# fig.suptitle("H$_2$O (4,4) aug-cc-pVDZ / tUPS with L=1", fontsize=16)
# plt.tight_layout()
# #plt.savefig("energy_vs_distance_shotnoise_std.png", dpi=200)
# plt.show()


import json
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from parse_outfiles import parse_many

tols = ["1e-3", "1e-4"]   # row 0: 1e-3, row 1: 1e-4
best_sol = {tol: json.load(open(f"L1_layer/H2O_4_4_aug-cc-pvdz_ideal_VQE_tUPS_bestsolution_L=1_tol={tol}_maxiter=100.json"))
            for tol in tols}
data = {tol: json.load(open(f"L1_layer/H2O_4_4_aug-cc-pvdz_ideal_VQE_tUPS_OptimalOrbitalsFromIdealVQE_L=1_tol={tol}_maxiter=100.json"))
        for tol in tols}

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
    return (f"L1_layer/H2O_4_4_aug-cc-pvdz_ShotNoise_VQE_tUPS_OptimalOrbitalsFromIdealVQE_L=1_shots{shots}"
            f"_tol={tol}_maxiter=100_run{run}.{ext}")

def load_shot_runs(shots, runs, tol):
    """Return (list of json dicts, {distance: [std(H) values]}), skipping runs whose files are missing."""
    jsons, outs = [], []
    for r in runs:
        fj, fo = shot_file(shots, tol, r, "json"), shot_file(shots, tol, r, "out")
        if os.path.exists(fj) and os.path.exists(fo):
            jsons.append(json.load(open(fj)))
            outs.append(fo)
        else:
            print(f"WARNING: skipping shots={shots}, tol={tol}, run{r} (file not found: {fj} / {fo})")
    return jsons, (parse_many(outs) if outs else {})

# load everything once: loaded[(shots, tol)] = (list of run jsons, {distance: [std(H) values]})
loaded = {(shots, tol): load_shot_runs(shots, runs, tol)
          for tol in tols for shots, runs, _, _, _ in shot_settings}

fig, axs = plt.subplots(2, 2, figsize=(13, 9), sharex=True)

for row, tol in enumerate(tols):
    axE, axBox = axs[row, 0], axs[row, 1]
    d = data[tol]
    x = d["distance"]
    n_iter = [len(e) for e in d["energies"]]          # VQE iterations at each distance

    # ---- Energy vs distance ----
    for shots, runs, label, color, offset in shot_settings:
        jsons, _ = loaded[(shots, tol)]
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
        _, s_tol = loaded[(shots, tol)]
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
    if row == 0:                                       # legend only in the upper-right plot
        handles = [Patch(facecolor=c, alpha=0.4, label=lab) for _, _, lab, c, _ in shot_settings]
        axBox.legend(handles=handles, fontsize=10,
                     title_fontsize=9)

axs[0, 0].set_xticks(np.arange(-0.10, 0.101, 0.05))        # shared x axis: fewer, shorter tick labels
axs[0, 0].xaxis.set_major_formatter(lambda v, pos: f"{v:.2f}")
for ax in axs[1]:
    ax.set_xlabel("Distance displacement (Å)", fontsize=16)

fig.suptitle("H$_2$O (4,4) aug-cc-pVDZ / tUPS with L=1", fontsize=16)
plt.tight_layout()
#plt.savefig("energy_vs_distance_shotnoise_std.png", dpi=200)
plt.show()
