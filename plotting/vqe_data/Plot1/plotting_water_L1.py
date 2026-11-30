import json
import matplotlib.pyplot as plt
from parse_outfiles import parse_many

best_tups_tol3 = json.load(open("L1_layer/H2O_4_4_aug-cc-pvdz_ideal_VQE_tUPS_bestsolution_L=1_tol=1e-3_maxiter=100.json"))
best_tups_tol4 = json.load(open("L1_layer/H2O_4_4_aug-cc-pvdz_ideal_VQE_tUPS_bestsolution_L=1_tol=1e-4_maxiter=100.json"))
best = json.load(open("quantum_chemistry_methods/H2O_4_4_aug-cc-pvdz_classical_methods_bestsolution.json"))
hfo = json.load(open("quantum_chemistry_methods/H2O_4_4_aug-cc-pvdz_classical_methods_HFstartorbitals.json"))

# Ideal VQE (HF start orbitals): only available for tol = 1e-2 and 1e-3
ideal_hf = {
    "1e-3": json.load(open("L1_layer/H2O_4_4_aug-cc-pvdz_ideal_VQE_tUPS_HFstartorbs_L=1_tol=1e-3_maxiter=100.json")),
    "1e-4": json.load(open("L1_layer/H2O_4_4_aug-cc-pvdz_ideal_VQE_tUPS_HFstartorbs_L=1_tol=1e-4_maxiter=100.json")),
}

# Ideal VQE (bestsolution) for the tolerance of each row
best_tups = {"1e-3": best_tups_tol3, "1e-4": best_tups_tol4}

tols = ["1e-3", "1e-4"]   # row 0: 1e-3, row 1: 1e-4
fig, axs = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey="col")

for row, tol in enumerate(tols):
    axE, axBox = axs[row, 0], axs[row, 1]
    shot = [json.load(open(f"L1_layer/H2O_4_4_aug-cc-pvdz_ShotNoise_VQE_tUPS_HFstartorbs_L=1_shots1000_tol={tol}_maxiter=100_run{i}_.json"))
            for i in (1, 2, 3)]
    std = parse_many([f"L1_layer/H2O_4_4_aug-cc-pvdz_ShotNoise_VQE_tUPS_HFstartorbs_L=1_shots1000_tol={tol}_maxiter=100_run{i}_.out"
                      for i in (1, 2, 3)])

    # ---- Energy vs distance ----
    for i, s in enumerate(shot, 1):
        axE.plot(s["distance"], s["min_energy"], "o-", color="tab:purple", alpha=0.3, ms=3, lw=1,
                 label="Shot noise VQE runs (HF start orbitals)" if i == 1 else None)
    if tol in ideal_hf:
        d = ideal_hf[tol]
        axE.plot(d["distance"], [v[0] for v in d["energies"]], "o-", color="tab:blue", ms=4,
                 label="ideal VQE (HF start orbitals)")
    x = best["distance"]
    axE.plot(best_tups[tol]["distance"], best_tups[tol]["best_energy"], "D-", color="tab:red", ms=4, lw=1,
             label=f"ideal VQE tUPS (best solution)")
    axE.plot(x, best["HF_energy"], "s--", color="gray", ms=7, label="HF")
    axE.plot(x, hfo["CASCI_energy"], "v-", color="tab:green", ms=5, label="CASCI (HF start orbitals)")
    axE.plot(x, best["CASCI_energy"], "^-", color="tab:orange", ms=5, label="CASCI (best solution)")
    axE.set_title(f"tol = {tol}", fontsize=16)
    axE.set_ylabel("Energy (Hartree)", fontsize=16)
    axE.grid(alpha=0.3)
    if row == 0:   # legend only in the upper-left plot
        axE.legend(fontsize=10)
    axE.tick_params(axis="both", labelsize=14, length=8, width=2)

    # ---- Boxplot of Std(H): one box per distance, n = number of data points ----
    dists = [k for k in sorted(std) if len(std[k]) > 0]
    axBox.boxplot([std[k] for k in dists], positions=dists, widths=0.012, manage_ticks=False,
                  patch_artist=True, boxprops=dict(facecolor="tab:purple", alpha=0.4),
                  medianprops=dict(color="black"))
    for k in dists:
        axBox.annotate(f"n={len(std[k])}", (k, max(std[k])), xytext=(0, 5),
                       textcoords="offset points", ha="center", fontsize=9)
    axBox.margins(y=0.12)
    axBox.set_title(f"Std(H), shot-noise runs 1-3 (tol = {tol})", fontsize=16)
    axBox.set_ylabel("Std(H) (Hartree)", fontsize=16)
    axBox.tick_params(labelbottom=True)
    axBox.grid(alpha=0.3)
    axBox.tick_params(axis="both", labelsize=14, length=8, width=2)

for ax in axs[1]:
    ax.set_xlabel("Distance displacement (Å)", fontsize=16)

fig.suptitle("H$_2$O (4,4) aug-cc-pVDZ / tUPS with L=1", fontsize=16)
plt.tight_layout()
#plt.savefig("energy_vs_distance_std_tol1e-3_1e-4.png", dpi=200)
plt.show()