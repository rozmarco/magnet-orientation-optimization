"""
Plots the optimizer results (summary.json / generators.csv) in three
orthogonal projections: XY, XZ, YZ.

Produces two figures, each with 3 subplots (XY, XZ, YZ):

  FIGURE 1 -- geometry: magnet positions (top vs bottom layer, colored),
              the sensor location, and an arrow per magnet showing its
              optimized dipole direction (projected onto that plane).

  FIGURE 2 -- generator field-change vectors: every perturbation-response
              dB vector (top vs bottom layer, colored) drawn as an arrow
              from the origin, projected onto that plane.

USAGE
-----
    python plot_results.py
    python plot_results.py --dir some/other/dir
    python plot_results.py --save

Requires: matplotlib, numpy
"""

import argparse
import csv
import json
import os

import numpy as np
import matplotlib.pyplot as plt


PLANES = [
    ("X", "Y", 0, 1),
    ("X", "Z", 0, 2),
    ("Y", "Z", 1, 2),
]


# ============================================================
# LOAD RESULTS
# ============================================================

def load_summary(path):
    with open(path) as f:
        return json.load(f)


def load_generators_csv(path):
    rows = []

    with open(path, newline="") as f:
        reader = csv.DictReader(f)

        for r in reader:
            rows.append({
                "design": r["design"],
                "layer": r["layer"],
                "generator": r["generator"],
                "labels": r["labels"],
                "is_pair": r["is_pair"] == "True",
                "mode": r["mode"],
                "dB": np.array([
                    float(r["dBx"]),
                    float(r["dBy"]),
                    float(r["dBz"]),
                ]),
                "magnitude": float(r["magnitude"]),
            })

    return rows


# ============================================================
# RECONSTRUCT GEOMETRY
# ============================================================

def reconstruct_layers(summary):
    """
    Reconstruct the exact top/bottom magnet positions used by
    the optimizer from the geometry parameters saved in summary.json.
    """

    sensor = np.array(summary["sensor_position_mm"], dtype=float)

    geom = summary["geometry"]

    n = geom["n_magnets_per_layer"]
    ring_radius = geom["ring_radius_mm"]
    c_nominal = geom["c_nominal_mm"]
    equal_r = geom["equal_r"]
    target_r = geom["target_r"]

    xs, ys = sensor[0], sensor[1]

    azimuths = np.linspace(
        0,
        2 * np.pi,
        n,
        endpoint=False,
    )

    top_layer = {}
    bottom_layer = {}

    for i, az in enumerate(azimuths):

        px = ring_radius * np.cos(az)
        py = ring_radius * np.sin(az)

        label = f"az{int(np.degrees(az)) % 360}"

        if equal_r:
            horizontal_distance = np.hypot(
                px - xs,
                py - ys,
            )

            z_squared = target_r**2 - horizontal_distance**2

            if z_squared < 0:
                raise ValueError(
                    f"Cannot reconstruct z position for {label}: "
                    f"target_r={target_r}, "
                    f"horizontal distance={horizontal_distance}"
                )

            z = np.sqrt(z_squared)

        else:
            z = c_nominal

        top_layer[label] = np.array([
            px,
            py,
            z,
        ])

        bottom_layer[label] = np.array([
            px,
            py,
            -z,
        ])

    return sensor, top_layer, bottom_layer


# ============================================================
# GEOMETRY PLOT
# ============================================================

def plot_geometry(summary, save=False, outdir="."):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5),
    )

    sensor, top_layer, bottom_layer = reconstruct_layers(summary)

    # Optimized orientations
    optimized = summary["optimized"]

    orient_top_raw = optimized["orientation_top_deg"]
    orient_bottom_raw = optimized["orientation_bottom_deg"]

    orientations_top = {
        lbl: {
            "theta": vals[0],
            "phi": vals[1],
        }
        for lbl, vals in orient_top_raw.items()
    }

    orientations_bottom = {
        lbl: {
            "theta": vals[0],
            "phi": vals[1],
        }
        for lbl, vals in orient_bottom_raw.items()
    }

    layers = {
        "top": (
            {
                "positions_mm": top_layer,
                "orientation_deg": orientations_top,
            },
            "tab:blue",
        ),
        "bottom": (
            {
                "positions_mm": bottom_layer,
                "orientation_deg": orientations_bottom,
            },
            "tab:red",
        ),
    }

    # Overall arrow length scale.
    all_pos = []

    for layer_data, _ in layers.values():
        all_pos.extend(
            layer_data["positions_mm"].values()
        )

    all_pos = np.array(all_pos)

    scale = 0.35 * np.max(np.abs(all_pos))

    # --------------------------------------------------------
    # Three projections
    # --------------------------------------------------------

    for ax, (a_name, b_name, ai, bi) in zip(
        axes,
        PLANES,
    ):

        for layer_name, (
            layer_data,
            color,
        ) in layers.items():

            positions = layer_data["positions_mm"]
            orientations = layer_data["orientation_deg"]

            for lbl, pos in positions.items():

                pos = np.array(pos)

                theta = orientations[lbl]["theta"]
                phi = orientations[lbl]["phi"]

                t = np.radians(theta)
                p = np.radians(phi)

                # Convert spherical orientation to Cartesian vector
                direction = np.array([
                    np.sin(t) * np.cos(p),
                    np.sin(t) * np.sin(p),
                    np.cos(t),
                ])

                # Magnet position
                ax.scatter(
                    pos[ai],
                    pos[bi],
                    color=color,
                    s=40,
                    zorder=3,
                )

                # Magnet label
                ax.annotate(
                    lbl.replace("az", ""),
                    (pos[ai], pos[bi]),
                    fontsize=7,
                    xytext=(3, 3),
                    textcoords="offset points",
                )

                # Dipole orientation arrow
                ax.annotate(
                    "",
                    xy=(
                        pos[ai] + scale * direction[ai],
                        pos[bi] + scale * direction[bi],
                    ),
                    xytext=(
                        pos[ai],
                        pos[bi],
                    ),
                    arrowprops=dict(
                        arrowstyle="->",
                        color=color,
                        lw=1.3,
                    ),
                    zorder=2,
                )

        # Sensor
        ax.scatter(
            sensor[ai],
            sensor[bi],
            color="black",
            marker="*",
            s=150,
            zorder=4,
        )

        ax.set_xlabel(f"{a_name} (mm)")
        ax.set_ylabel(f"{b_name} (mm)")

        ax.set_title(
            f"{a_name}{b_name} plane"
        )

        ax.set_aspect(
            "equal",
            adjustable="datalim",
        )

        ax.grid(alpha=0.3)

    # --------------------------------------------------------
    # Legend
    # --------------------------------------------------------

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="tab:blue",
            markersize=8,
            label="top layer",
        ),

        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="tab:red",
            markersize=8,
            label="bottom layer",
        ),

        plt.Line2D(
            [0],
            [0],
            marker="*",
            color="w",
            markerfacecolor="black",
            markersize=12,
            label="sensor",
        ),
    ]

    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.05),
    )

    # Optimized TB separation
    tb_angle = optimized["tb_angle_deg"]

    fig.suptitle(
        "Magnet positions + optimized dipole orientations "
        f"(worst-case separation: {tb_angle:.2f} deg)",
        y=1.12,
    )

    fig.tight_layout()

    if save:
        fig.savefig(
            os.path.join(
                outdir,
                "geometry_projections.png",
            ),
            dpi=200,
            bbox_inches="tight",
        )

    return fig


# ============================================================
# GENERATOR VECTOR PLOT
# ============================================================

def plot_generators(
    gens,
    worst_pair_labels,
    save=False,
    outdir=".",
):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5),
    )

    colors = {
        "top": "tab:blue",
        "bottom": "tab:red",
    }

    if not gens:
        raise ValueError(
            "No optimized generator data found in generators.csv."
        )

    max_mag = max(
        g["magnitude"]
        for g in gens
    ) or 1.0

    for ax, (a_name, b_name, ai, bi) in zip(
        axes,
        PLANES,
    ):

        for g in gens:

            color = colors[g["layer"]]

            is_worst = (
                worst_pair_labels is not None
                and g["generator"] in worst_pair_labels
            )

            lw = 2.2 if is_worst else 0.8
            alpha = 1.0 if is_worst else 0.55
            zorder = 5 if is_worst else 2

            ax.annotate(
                "",
                xy=(
                    g["dB"][ai],
                    g["dB"][bi],
                ),
                xytext=(0, 0),
                arrowprops=dict(
                    arrowstyle="->",
                    color=color,
                    lw=lw,
                    alpha=alpha,
                ),
                zorder=zorder,
            )

        # Origin
        ax.scatter(
            0,
            0,
            color="black",
            s=20,
            zorder=6,
        )

        ax.set_xlabel(
            f"dB{a_name} (mT)"
        )

        ax.set_ylabel(
            f"dB{b_name} (mT)"
        )

        ax.set_title(
            f"{a_name}{b_name} plane"
        )

        ax.set_aspect(
            "equal",
            adjustable="datalim",
        )

        ax.grid(alpha=0.3)

    handles = [
        plt.Line2D(
            [0],
            [0],
            color="tab:blue",
            lw=2,
            label="top-layer generators",
        ),

        plt.Line2D(
            [0],
            [0],
            color="tab:red",
            lw=2,
            label="bottom-layer generators",
        ),

        plt.Line2D(
            [0],
            [0],
            color="black",
            lw=2.2,
            label="most-confusable pair (bold)",
        ),
    ]

    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.05),
    )

    fig.suptitle(
        "Optimized perturbation-response field-change "
        "vectors (dB) by projection",
        y=1.12,
    )

    fig.tight_layout()

    if save:
        fig.savefig(
            os.path.join(
                outdir,
                "generator_vector_projections.png",
            ),
            dpi=200,
            bbox_inches="tight",
        )

    return fig


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dir",
        default="optim_results",
        help="folder containing summary.json / generators.csv",
    )

    parser.add_argument(
        "--save",
        action="store_true",
        help="also save PNGs into --dir",
    )

    args = parser.parse_args()

    summary_path = os.path.join(
        args.dir,
        "summary.json",
    )

    generators_path = os.path.join(
        args.dir,
        "generators.csv",
    )

    # --------------------------------------------------------
    # Load saved optimizer results
    # --------------------------------------------------------

    summary = load_summary(summary_path)

    all_gens = load_generators_csv(
        generators_path
    )

    # IMPORTANT:
    # generators.csv contains both baseline and optimized
    # results. Only plot the optimized design.
    gens = [
        g
        for g in all_gens
        if g["design"] == "optimized"
    ]

    # --------------------------------------------------------
    # Identify worst top-bottom pair
    # --------------------------------------------------------

    worst_pair = summary["optimized"].get(
        "tb_worst_pair"
    )

    worst_pair_labels = None

    if worst_pair:
        worst_pair_labels = {
            worst_pair[0],
            worst_pair[1],
        }

    # --------------------------------------------------------
    # Make plots
    # --------------------------------------------------------

    plot_geometry(
        summary,
        save=args.save,
        outdir=args.dir,
    )

    plot_generators(
        gens,
        worst_pair_labels,
        save=args.save,
        outdir=args.dir,
    )

    plt.show()


if __name__ == "__main__":
    main()