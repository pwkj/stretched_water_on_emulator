import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path("L2_layer")
DISTANCE_OFFSET = 0.957848

# Global-minimum reference data
GLOBAL_MIN_FILE = Path("L2_layer/H2O_4_4_aug-cc-pvdz_tUPS_L=2_ideal.txt")

COLORS = {
    "run1": "tab:blue",
    "run2": "cornflowerblue",
    "hf": "tab:green",
    "ideal": "tab:orange",
    "tolerance": "red",
    "global_min": "black",
}

FIGSIZE = (18, 13)
TITLE_SIZE = 15
LABEL_SIZE = 16
TICK_SIZE = 12


# ============================================================
# File-loading helpers
# ============================================================

def load_json(filename):
    """Load and return data from a JSON file."""
    with open(filename, "r") as file:
        return json.load(file)


def get_std_data(filename):
    """
    Extract Std(H) values for each molecular distance from an .out file.
    """
    marker = "#### INFO FOR EACH RUN ####"

    distance_pattern = re.compile(
        r"distance\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)",
        re.IGNORECASE,
    )

    row_pattern = re.compile(
        r"^\s*-{2,}\s*\d+\s*\|.*\|\s*"
        r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*$"
    )

    with open(filename, "r", errors="replace") as file:
        lines = file.readlines()

    data = {}
    previous_boundary = 0

    for i, line in enumerate(lines):
        if marker not in line:
            continue

        if i + 1 >= len(lines):
            break

        match = distance_pattern.search(lines[i + 1])

        if not match:
            previous_boundary = i + 1
            continue

        distance = float(match.group(1)) + DISTANCE_OFFSET
        std_values = []
        in_std_table = False

        for row in lines[previous_boundary:i]:

            if "Std(H)" in row:
                in_std_table = True
                continue

            if (
                "--------Ansatz optimization" in row
                or "--------Orbital optimization" in row
            ):
                in_std_table = False

            if in_std_table:
                row_match = row_pattern.match(row)

                if row_match:
                    std_values.append(float(row_match.group(1)))

        if std_values:
            data[distance] = std_values

        previous_boundary = i + 1

    return data


def load_global_min_data(filename):
    """
    Load global-minimum energies from a two-column text file.

    Column 1: distance offset
    Column 2: energy

    The distance offset is added to DISTANCE_OFFSET to obtain
    the molecular distance used in the plots.
    """
    raw_data = np.loadtxt(filename)

    if raw_data.ndim == 1:
        raw_data = raw_data.reshape(1, -1)

    if raw_data.shape[1] < 2:
        raise ValueError(
            f"{filename} must contain at least two columns."
        )

    distances = raw_data[:, 0] + DISTANCE_OFFSET
    energies = raw_data[:, 1]

    return dict(zip(distances, energies))


def match_reference_data(distances, reference_data, atol=1e-8):
    """
    Match reference energies to the requested distances.

    Distances without a matching reference value receive NaN.
    """
    reference_distances = np.array(list(reference_data.keys()))
    reference_energies = np.array(list(reference_data.values()))

    matched_energies = []

    for distance in distances:

        if len(reference_distances) == 0:
            matched_energies.append(np.nan)
            continue

        idx = np.argmin(
            np.abs(reference_distances - distance)
        )

        if np.isclose(
            reference_distances[idx],
            distance,
            atol=atol,
            rtol=0,
        ):
            matched_energies.append(reference_energies[idx])
        else:
            matched_energies.append(np.nan)

    return np.array(matched_energies)


# ============================================================
# Energy plotting helper
# ============================================================

def plot_energy(
    ax,
    distances,
    hf_energy,
    shot_energy,
    title,
    run2_energy=None,
    ideal_energy=None,
    global_min_energy=None,
):
    """Plot energy curves and reference energies."""

    # Hartree-Fock energy
    ax.plot(
        distances,
        hf_energy,
        color=COLORS["hf"],
        marker="^",
        linestyle="-.",
        linewidth=2,
        markersize=7,
        markerfacecolor="none",
        label="HF energy",
        zorder=2,
    )

    # Run 1
    ax.plot(
        distances,
        shot_energy,
        color=COLORS["run1"],
        marker="o",
        linestyle="-",
        linewidth=1.5,
        markersize=7,
        alpha=0.75,
        label="1000 shots",
        zorder=4,
    )

    # Run 2
    if run2_energy is not None:
        ax.plot(
            distances,
            run2_energy,
            color=COLORS["run2"],
            marker="s",
            linestyle="-",
            linewidth=1.5,
            markersize=7,
            alpha=0.85,
            label="_nolegend_",
            zorder=4,
        )

    # Ideal energy
    if ideal_energy is not None:
        ax.plot(
            distances,
            ideal_energy,
            color=COLORS["ideal"],
            marker="o",
            linestyle="--",
            linewidth=2,
            markersize=6,
            label="Ideal",
            zorder=3,
        )

    # Global-minimum reference from the text file
    if global_min_energy is not None:
        ax.plot(
            distances,
            global_min_energy,
            color=COLORS["global_min"],
            marker="o",
            linestyle=":",
            linewidth=2,
            markersize=6,
            markerfacecolor="none",
            label=r"Global minimum ($L=2$)",
            zorder=2,
        )

    ax.set_xlabel(r"O–H distance [$\AA$]", fontsize=LABEL_SIZE)
    ax.set_ylabel("Energy (Hartree)", fontsize=LABEL_SIZE)
    ax.set_title(title, fontsize=TITLE_SIZE, pad=12)

    ax.set_xticks(distances)
    ax.set_xticklabels([f"{d:.2f}" for d in distances])

    ax.tick_params(axis="both", labelsize=TICK_SIZE)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="best", fontsize=13, framealpha=0.95)


# ============================================================
# Std(H) boxplot helper
# ============================================================

def plot_std_boxplots(
    ax,
    distances,
    data_run1,
    tolerance,
    data_run2=None,
):
    """Plot Std(H) distributions as boxplots."""

    positions = np.arange(1, len(distances) + 1)
    paired_runs = data_run2 is not None

    offset = 0.18 if paired_runs else 0.0
    box_width = 0.32 if paired_runs else 0.5

    def add_boxplots(data, color, marker, shift):

        available = [
            (i, distance, data[distance])
            for i, distance in enumerate(distances)
            if distance in data and data[distance]
        ]

        if not available:
            return

        box_positions = np.array(
            [positions[i] + shift for i, _, _ in available]
        )

        values = [samples for _, _, samples in available]

        ax.boxplot(
            values,
            positions=box_positions,
            widths=box_width,
            patch_artist=True,
            manage_ticks=False,
            boxprops={
                "facecolor": color,
                "edgecolor": color,
                "alpha": 0.65,
                "linewidth": 1.5,
            },
            medianprops={
                "color": "black",
                "linewidth": 1.8,
            },
            whiskerprops={
                "color": color,
                "linewidth": 1.3,
            },
            capprops={
                "color": color,
                "linewidth": 1.3,
            },
            flierprops={
                "marker": marker,
                "markerfacecolor": color,
                "markeredgecolor": color,
                "markersize": 4,
                "alpha": 0.7,
            },
        )

        # Sample-count annotations
        for x, samples in zip(box_positions, values):
            ax.annotate(
                f"n={len(samples)}",
                xy=(x, max(samples)),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=color,
            )

    # Run 1
    add_boxplots(
        data=data_run1,
        color=COLORS["run1"],
        marker="o",
        shift=-offset,
    )

    # Run 2
    if data_run2 is not None:
        add_boxplots(
            data=data_run2,
            color=COLORS["run2"],
            marker="s",
            shift=offset,
        )

    # Tolerance reference line
    ax.axhline(
        y=tolerance,
        color=COLORS["tolerance"],
        linestyle="--",
        linewidth=1.8,
    )

    # Axis formatting
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{d:.2f}" for d in distances])

    ax.set_xlabel(r"O–H distance [$\AA$]", fontsize=LABEL_SIZE)
    ax.set_ylabel("Std(H)", fontsize=LABEL_SIZE)

    ax.tick_params(axis="both", labelsize=TICK_SIZE)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    # Legend
    handles = [
        plt.Line2D(
            [0],
            [0],
            color=COLORS["run1"],
            marker="o",
            linestyle="",
            label="1000 shots",
        ),
        plt.Line2D(
            [0],
            [0],
            color=COLORS["tolerance"],
            linestyle="--",
            linewidth=1.8,
            label=rf"$E_{{\mathrm{{tol}}}}={tolerance:g}$",
        ),
    ]

    ax.legend(
        handles=handles,
        loc="best",
        fontsize=13,
        framealpha=0.95,
    )

    # Leave room for sample-count annotations
    ymin, ymax = ax.get_ylim()

    if ymax > 0:
        ax.set_ylim(ymin, ymax * 1.18)


# ============================================================
# Load energy data
# ============================================================

classical_methods = load_json(
    "H2O_4_4_aug-cc-pvdz_classical_methods_HFstartorbs.json"
)

# Load global-minimum energies from the text file
global_min_data = load_global_min_data(GLOBAL_MIN_FILE)

ideal_tol2 = load_json(
    BASE_DIR
    / "H2O_4_4_aug-cc-pvdz_tUPS_HFstartorbs_"
      "L=2_ideal_tol=1e-2_maxiter=100.json"
)

ideal_tol3 = load_json(
    BASE_DIR
    / "H2O_4_4_aug-cc-pvdz_tUPS_HFstartorbs_"
      "L=2_ideal_tol=1e-3_maxiter=100.json"
)

energy_tol2_run1 = load_json(
    BASE_DIR
    / "H2O_4_4_aug-cc-pvdz_tUPS_HFstartorbs_"
      "L=2_shots1000_tol=1e-2_maxiter=100_run1.json"
)

energy_tol2_run2 = load_json(
    BASE_DIR
    / "H2O_4_4_aug-cc-pvdz_tUPS_HFstartorbs_"
      "L=2_shots1000_tol=1e-2_maxiter=100_run2.json"
)

energy_tol3_run1 = load_json(
    BASE_DIR
    / "H2O_4_4_aug-cc-pvdz_tUPS_HFstartorbs_"
      "L=2_shots1000_tol=1e-3_maxiter=100_run1.json"
)

energy_tol3_run2 = load_json(
    BASE_DIR
    / "H2O_4_4_aug-cc-pvdz_tUPS_HFstartorbs_"
      "L=2_shots1000_tol=1e-3_maxiter=100_run2.json"
)


# ============================================================
# Load Std(H) data
# ============================================================

std_tol2_run1 = get_std_data(
    BASE_DIR
    / "H2O_4_4_aug-cc-pvdz_tUPS_HFstartorbs_"
      "L=2_shots1000_tol=1e-2_maxiter=100_run1.out"
)

std_tol2_run2 = get_std_data(
    BASE_DIR
    / "H2O_4_4_aug-cc-pvdz_tUPS_HFstartorbs_"
      "L=2_shots1000_tol=1e-2_maxiter=100_run2.out"
)

std_tol3_run1 = get_std_data(
    BASE_DIR
    / "H2O_4_4_aug-cc-pvdz_tUPS_HFstartorbs_"
      "L=2_shots1000_tol=1e-3_maxiter=100_run1.out"
)


std_tol3_run2 = get_std_data(
    BASE_DIR
    / "H2O_4_4_aug-cc-pvdz_tUPS_HFstartorbs_"
      "L=2_shots1000_tol=1e-3_maxiter=100_run2.out"
)


# ============================================================
# Define distance grids
# ============================================================

distances_tol2 = sorted(
    set(std_tol2_run1) | set(std_tol2_run2)
)

distances_tol3 = sorted(
    set(std_tol3_run1) | set(std_tol3_run2)
)

# Match reference energies to the distances in each energy plot
global_min_tol2 = match_reference_data(
    distances_tol2,
    global_min_data,
)

global_min_tol3 = match_reference_data(
    distances_tol3,
    global_min_data,
)


# ============================================================
# Create figure
# ============================================================

fig, ax = plt.subplots(
    2,
    2,
    figsize=FIGSIZE,
)

fig.subplots_adjust(
    left=0.09,
    right=0.97,
    bottom=0.09,
    top=0.94,
    wspace=0.32,
    hspace=0.38,
)


# ============================================================
# [0, 0] Energy comparison: tolerance = 1e-2
# ============================================================

plot_energy(
    ax=ax[0, 0],
    distances=distances_tol2,
    hf_energy=classical_methods["HF_energy_classical_method"],
    shot_energy=energy_tol2_run1["min_energy"],
    run2_energy=energy_tol2_run2["min_energy"],
    ideal_energy=ideal_tol2["min_energy"],
    global_min_energy=global_min_tol2,
    title=(
        r"AS(4,4)/tUPS$_{\mathrm{L=2}}$/HF$_{\mathrm{init}}$/"
        r"$E_{\mathrm{tol}}=10^{-2}$/maxiter=100"
    ),
)


# ============================================================
# [0, 1] Std(H) distributions: tolerance = 1e-2
# ============================================================

plot_std_boxplots(
    ax=ax[0, 1],
    distances=distances_tol2,
    data_run1=std_tol2_run1,
    data_run2=std_tol2_run2,
    tolerance=1e-2,
)

ax[0, 1].set_title(
    r"Std(H) distributions: $E_{\mathrm{tol}}=10^{-2}$",
    fontsize=TITLE_SIZE,
    pad=12,
)


# ============================================================
# [1, 0] Energy comparison: tolerance = 1e-3
# ============================================================

plot_energy(
    ax=ax[1, 0],
    distances=distances_tol3,
    hf_energy=classical_methods["HF_energy_classical_method"],
    shot_energy=energy_tol3_run1["min_energy"],
    run2_energy=energy_tol3_run2["min_energy"],
    ideal_energy=ideal_tol3["min_energy"],
    global_min_energy=global_min_tol3,
    title=(
        r"AS(4,4)/tUPS$_{\mathrm{L=2}}$/HF$_{\mathrm{init}}$/"
        r"$E_{\mathrm{tol}}=10^{-3}$/maxiter=100"
    ),
)


# ============================================================
# [1, 1] Std(H) distributions: tolerance = 1e-3
# ============================================================

plot_std_boxplots(
    ax=ax[1, 1],
    distances=distances_tol3,
    data_run1=std_tol3_run1,
    data_run2=std_tol3_run2,
    tolerance=1e-3,
)

ax[1, 1].set_title(
    r"Std(H) distributions: $E_{\mathrm{tol}}=10^{-3}$",
    fontsize=TITLE_SIZE,
    pad=12,
)


# ============================================================
# Display figure
# ============================================================

plt.show()