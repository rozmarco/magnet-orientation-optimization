#!/usr/bin/env python3

"""
===============================================================================
VISUALIZE MAGNETIC MEASUREMENT-SPACE RESPONSE SWEEP
===============================================================================

Reads:
    response_sweep_results.csv
    response_sweep_metrics.csv

Generated figures:
    1. 3-D measurement-space response clouds
    2. Minimum cross-side separation heatmap
    3. Centroid separation heatmap
    4. Separation-to-spread heatmap
    5. Minimum cross-side gap vs polar tilt
    6. Top/bottom centroid trajectories

Baseline:
    All magnets +Z

Perturbations:
    inward
    toward_axis
    away_from_axis

Top and bottom are deliberately shown using related but distinct
colour families.
===============================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# CONFIGURATION
# =============================================================================

RESULTS_FILE = "response_sweep_results.csv"
METRICS_FILE = "response_sweep_metrics.csv"

OUTPUT_DIR = "response_sweep_figures"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# COLOUR DEFINITIONS
# =============================================================================

# TOP = teal family
TOP_COLORS = {
    "inward": "#66c2c2",
    "toward_axis": "#2a9d9d",
    "away_from_axis": "#087f8c",
}

# BOTTOM = purple family
BOTTOM_COLORS = {
    "inward": "#c7a4d8",
    "toward_axis": "#9565b5",
    "away_from_axis": "#663399",
}

# Centroid colours
TOP_CENTROID = "#006d77"
BOTTOM_CENTROID = "#542788"

# Perturbation marker styles
MARKERS = {
    "inward": "o",
    "toward_axis": "^",
    "away_from_axis": "s",
}


# =============================================================================
# LOAD DATA
# =============================================================================

def load_data():

    if not os.path.exists(RESULTS_FILE):
        raise FileNotFoundError(
            f"Could not find {RESULTS_FILE}"
        )

    if not os.path.exists(METRICS_FILE):
        raise FileNotFoundError(
            f"Could not find {METRICS_FILE}"
        )

    responses = pd.read_csv(RESULTS_FILE)
    metrics = pd.read_csv(METRICS_FILE)

    print("=" * 80)
    print("MAGNETIC MEASUREMENT-SPACE RESPONSE VISUALIZATION")
    print("=" * 80)

    print("\nResponse data:")
    print(f"  {len(responses)} records")

    print("\nMetrics data:")
    print(f"  {len(metrics)} conditions")

    print("\nResponse columns:")
    print(list(responses.columns))

    print("\nMetric columns:")
    print(list(metrics.columns))

    return responses, metrics


# =============================================================================
# COLUMN IDENTIFICATION
# =============================================================================

def find_column(df, possible_names):

    lower_map = {
        c.lower().replace(" ", "_"): c
        for c in df.columns
    }

    for name in possible_names:

        key = name.lower().replace(" ", "_")

        if key in lower_map:
            return lower_map[key]

    return None


def identify_columns(responses, metrics):

    # Response columns
    response_columns = {
        "displacement": find_column(
            responses,
            [
                "displacement_mm",
                "displacement",
                "disp_mm",
                "disp"
            ]
        ),

        "tilt": find_column(
            responses,
            [
                "tilt_deg",
                "polar_tilt_deg",
                "tilt",
                "polar_tilt"
            ]
        ),

        "side": find_column(
            responses,
            [
                "side",
                "layer"
            ]
        ),

        "magnet": find_column(
            responses,
            [
                "magnet",
                "magnet_id",
                "magnet_index"
            ]
        ),

        "perturbation": find_column(
            responses,
            [
                "perturbation",
                "mode",
                "event"
            ]
        ),

        "Bx": find_column(
            responses,
            [
                "Bx",
                "delta_Bx",
                "dBx"
            ]
        ),

        "By": find_column(
            responses,
            [
                "By",
                "delta_By",
                "dBy"
            ]
        ),

        "Bz": find_column(
            responses,
            [
                "Bz",
                "delta_Bz",
                "dBz"
            ]
        ),
    }

    # Metric columns
    metric_columns = {
        "displacement": find_column(
            metrics,
            [
                "displacement_mm",
                "displacement",
                "disp_mm",
                "disp"
            ]
        ),

        "tilt": find_column(
            metrics,
            [
                "tilt_deg",
                "polar_tilt_deg",
                "tilt",
                "polar_tilt"
            ]
        ),

        "centroid_separation": find_column(
            metrics,
            [
                "centroid_separation",
                "centroid_separation_T",
                "centroid_distance"
            ]
        ),

        "minimum_gap": find_column(
            metrics,
            [
                "minimum_cross_side_gap",
                "min_cross_side_gap",
                "minimum_gap",
                "cross_side_gap"
            ]
        ),

        "separation_spread": find_column(
            metrics,
            [
                "separation_spread",
                "separation_to_spread",
                "separation_ratio"
            ]
        ),
    }

    print("\nIdentified response columns:")
    for key, value in response_columns.items():
        print(f"  {key:15s}: {value}")

    print("\nIdentified metric columns:")
    for key, value in metric_columns.items():
        print(f"  {key:22s}: {value}")

    missing_response = [
        k for k, v in response_columns.items()
        if v is None
    ]

    missing_metric = [
        k for k, v in metric_columns.items()
        if v is None
    ]

    if missing_response:
        raise ValueError(
            f"\nCould not identify response columns: {missing_response}"
        )

    if missing_metric:
        raise ValueError(
            f"\nCould not identify metric columns: {missing_metric}"
        )

    return response_columns, metric_columns


# =============================================================================
# HELPER
# =============================================================================

def get_condition(responses, columns, displacement, tilt):

    dcol = columns["displacement"]
    tcol = columns["tilt"]

    mask = (
        np.isclose(
            responses[dcol].astype(float),
            displacement
        )
        &
        np.isclose(
            responses[tcol].astype(float),
            tilt
        )
    )

    return responses.loc[mask].copy()


# =============================================================================
# FIGURE 1
# 3-D MEASUREMENT-SPACE RESPONSE CLOUDS
# =============================================================================

def plot_3d_response_condition(
    responses,
    columns,
    displacement,
    tilt
):

    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    data = get_condition(
        responses,
        columns,
        displacement,
        tilt
    )

    if data.empty:
        print(
            f"No response data for d={displacement}, "
            f"tilt={tilt}"
        )
        return

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    side_col = columns["side"]
    perturbation_col = columns["perturbation"]

    bx_col = columns["Bx"]
    by_col = columns["By"]
    bz_col = columns["Bz"]

    # Convert to mT for easier interpretation
    scale = 1000.0

    # -------------------------------------------------------------------------
    # Plot individual response vectors
    # -------------------------------------------------------------------------

    for _, row in data.iterrows():

        side = str(row[side_col]).lower()
        perturbation = str(row[perturbation_col]).lower()

        x = float(row[bx_col]) * scale
        y = float(row[by_col]) * scale
        z = float(row[bz_col]) * scale

        if "top" in side:
            color = TOP_COLORS.get(
                perturbation,
                TOP_COLORS["inward"]
            )
        else:
            color = BOTTOM_COLORS.get(
                perturbation,
                BOTTOM_COLORS["inward"]
            )

        marker = MARKERS.get(
            perturbation,
            "o"
        )

        # Vector from origin to response
        ax.plot(
            [0, x],
            [0, y],
            [0, z],
            color=color,
            alpha=0.35,
            linewidth=1.0
        )

        ax.scatter(
            x,
            y,
            z,
            color=color,
            marker=marker,
            s=55,
            alpha=0.85
        )

    # -------------------------------------------------------------------------
    # Plot centroids
    # -------------------------------------------------------------------------

    for side_name, color, centroid_color in [
        ("top", TOP_COLORS["toward_axis"], TOP_CENTROID),
        ("bottom", BOTTOM_COLORS["toward_axis"], BOTTOM_CENTROID)
    ]:

        side_data = data[
            data[side_col].astype(str).str.lower().str.contains(side_name)
        ]

        if len(side_data) == 0:
            continue

        cx = side_data[bx_col].mean() * scale
        cy = side_data[by_col].mean() * scale
        cz = side_data[bz_col].mean() * scale

        ax.scatter(
            cx,
            cy,
            cz,
            color=centroid_color,
            marker="*",
            s=300,
            edgecolor="black",
            linewidth=0.8,
            label=f"{side_name.capitalize()} centroid"
        )

    # -------------------------------------------------------------------------
    # Formatting
    # -------------------------------------------------------------------------

    ax.set_xlabel(r"$\Delta B_x$ [mT]", labelpad=10)
    ax.set_ylabel(r"$\Delta B_y$ [mT]", labelpad=10)
    ax.set_zlabel(r"$\Delta B_z$ [mT]", labelpad=10)

    ax.set_title(
        f"Measurement-Space Responses\n"
        f"Inward displacement = {displacement:g} mm, "
        f"polar tilt = {tilt:g}°"
    )

    # Create custom legend
    from matplotlib.lines import Line2D

    legend_elements = [

        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=TOP_COLORS["inward"],
            markersize=8,
            label="Top: inward"
        ),

        Line2D(
            [0], [0],
            marker="^",
            color="none",
            markerfacecolor=TOP_COLORS["toward_axis"],
            markersize=8,
            label="Top: toward axis"
        ),

        Line2D(
            [0], [0],
            marker="s",
            color="none",
            markerfacecolor=TOP_COLORS["away_from_axis"],
            markersize=8,
            label="Top: away from axis"
        ),

        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor=BOTTOM_COLORS["inward"],
            markersize=8,
            label="Bottom: inward"
        ),

        Line2D(
            [0], [0],
            marker="^",
            color="none",
            markerfacecolor=BOTTOM_COLORS["toward_axis"],
            markersize=8,
            label="Bottom: toward axis"
        ),

        Line2D(
            [0], [0],
            marker="s",
            color="none",
            markerfacecolor=BOTTOM_COLORS["away_from_axis"],
            markersize=8,
            label="Bottom: away from axis"
        ),

        Line2D(
            [0], [0],
            marker="*",
            color="none",
            markerfacecolor=TOP_CENTROID,
            markeredgecolor="black",
            markersize=12,
            label="Top centroid"
        ),

        Line2D(
            [0], [0],
            marker="*",
            color="none",
            markerfacecolor=BOTTOM_CENTROID,
            markeredgecolor="black",
            markersize=12,
            label="Bottom centroid"
        ),
    ]

    ax.legend(
        handles=legend_elements,
        loc="upper left",
        fontsize=8
    )

    plt.tight_layout()

    filename = (
        f"response_3D_d{displacement:g}_"
        f"tilt{tilt:g}.png"
    )

    path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {path}")


# =============================================================================
# HEATMAP HELPER
# =============================================================================

def make_heatmap(
    metrics,
    columns,
    value_key,
    title,
    colorbar_label,
    filename,
    log_scale=False
):

    dcol = columns["displacement"]
    tcol = columns["tilt"]
    vcol = columns[value_key]

    pivot = metrics.pivot_table(
        index=dcol,
        columns=tcol,
        values=vcol,
        aggfunc="mean"
    )

    pivot = pivot.sort_index()

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    values = pivot.values

    if log_scale:
        from matplotlib.colors import LogNorm

        positive_values = values[
            np.isfinite(values) & (values > 0)
        ]

        vmin = positive_values.min()
        vmax = positive_values.max()

        im = ax.imshow(
            values,
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            norm=LogNorm(
                vmin=vmin,
                vmax=vmax
            )
        )

    else:

        im = ax.imshow(
            values,
            aspect="auto",
            origin="lower",
            interpolation="nearest"
        )

    ax.set_xticks(
        np.arange(len(pivot.columns))
    )

    ax.set_xticklabels(
        [f"{x:g}°" for x in pivot.columns]
    )

    ax.set_yticks(
        np.arange(len(pivot.index))
    )

    ax.set_yticklabels(
        [f"{x:g}" for x in pivot.index]
    )

    ax.set_xlabel("Polar tilt")
    ax.set_ylabel("Inward displacement [mm]")

    ax.set_title(title)

    cbar = fig.colorbar(
        im,
        ax=ax
    )

    cbar.set_label(colorbar_label)

    # Add numerical values to cells
    for i in range(values.shape[0]):

        for j in range(values.shape[1]):

            value = values[i, j]

            if np.isfinite(value):

                if abs(value) < 0.001:
                    text = f"{value:.1e}"
                else:
                    text = f"{value:.3f}"

                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=7
                )

    plt.tight_layout()

    path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {path}")


# =============================================================================
# FIGURE 2
# MINIMUM CROSS-SIDE GAP
# =============================================================================

def plot_minimum_gap_heatmap(metrics, columns):

    make_heatmap(
        metrics,
        columns,
        "minimum_gap",
        "Minimum Top–Bottom Measurement-Space Separation",
        "Minimum cross-side gap [T]",
        "heatmap_minimum_cross_side_gap.png",
        log_scale=True
    )


# =============================================================================
# FIGURE 3
# CENTROID SEPARATION
# =============================================================================

def plot_centroid_separation_heatmap(metrics, columns):

    make_heatmap(
        metrics,
        columns,
        "centroid_separation",
        "Top–Bottom Centroid Separation",
        "Centroid separation [T]",
        "heatmap_centroid_separation.png",
        log_scale=False
    )


# =============================================================================
# FIGURE 4
# SEPARATION / SPREAD
# =============================================================================

def plot_separation_spread_heatmap(metrics, columns):

    make_heatmap(
        metrics,
        columns,
        "separation_spread",
        "Measurement-Space Separation-to-Spread Ratio",
        "Separation / spread",
        "heatmap_separation_to_spread.png",
        log_scale=False
    )


# =============================================================================
# FIGURE 5
# MINIMUM GAP VS TILT
# =============================================================================

def plot_minimum_gap_vs_tilt(metrics, columns):

    dcol = columns["displacement"]
    tcol = columns["tilt"]
    vcol = columns["minimum_gap"]

    displacements = sorted(
        metrics[dcol].unique()
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for d in displacements:

        subset = metrics[
            np.isclose(
                metrics[dcol],
                d
            )
        ].sort_values(tcol)

        ax.plot(
            subset[tcol],
            subset[vcol] * 1000.0,
            marker="o",
            linewidth=2,
            markersize=5,
            label=f"{d:g} mm"
        )

    ax.set_xlabel("Polar tilt [deg]")
    ax.set_ylabel(
        "Minimum cross-side gap [mT]"
    )

    ax.set_title(
        "Worst-Case Top–Bottom Separation vs Polar Tilt"
    )

    ax.grid(
        True,
        alpha=0.25
    )

    ax.legend(
        title="Inward displacement"
    )

    plt.tight_layout()

    path = os.path.join(
        OUTPUT_DIR,
        "minimum_gap_vs_tilt.png"
    )

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {path}")


# =============================================================================
# FIGURE 6
# CENTROID TRAJECTORIES
# =============================================================================

def plot_centroid_trajectories(
    responses,
    columns
):

    dcol = columns["displacement"]
    tcol = columns["tilt"]
    side_col = columns["side"]

    bx_col = columns["Bx"]
    by_col = columns["By"]
    bz_col = columns["Bz"]

    displacements = sorted(
        responses[dcol].unique()
    )

    # -------------------------------------------------------------------------
    # Plot centroid trajectory for each tilt
    # -------------------------------------------------------------------------

    fig = plt.figure(
        figsize=(10, 8)
    )

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    tilts = sorted(
        responses[tcol].unique()
    )

    # Use a colormap only for tilt trajectories
    cmap = plt.cm.viridis

    for side_name, centroid_color in [
        ("top", TOP_CENTROID),
        ("bottom", BOTTOM_CENTROID)
    ]:

        for tilt_index, tilt in enumerate(tilts):

            points = []

            for displacement in displacements:

                data = get_condition(
                    responses,
                    columns,
                    displacement,
                    tilt
                )

                side_data = data[
                    data[side_col]
                    .astype(str)
                    .str.lower()
                    .str.contains(side_name)
                ]

                if len(side_data) == 0:
                    continue

                cx = side_data[bx_col].mean() * 1000
                cy = side_data[by_col].mean() * 1000
                cz = side_data[bz_col].mean() * 1000

                points.append(
                    [cx, cy, cz]
                )

            if len(points) < 2:
                continue

            points = np.asarray(points)

            color = cmap(
                tilt_index /
                max(len(tilts) - 1, 1)
            )

            linestyle = "-"
            linewidth = 1.8

            if side_name == "bottom":
                linestyle = "--"

            ax.plot(
                points[:, 0],
                points[:, 1],
                points[:, 2],
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                alpha=0.8
            )

            # Mark displacement positions
            ax.scatter(
                points[:, 0],
                points[:, 1],
                points[:, 2],
                color=color,
                s=35
            )

    ax.set_xlabel(r"$\Delta B_x$ [mT]")
    ax.set_ylabel(r"$\Delta B_y$ [mT]")
    ax.set_zlabel(r"$\Delta B_z$ [mT]")

    ax.set_title(
        "Top and Bottom Centroid Trajectories\n"
        "Solid = top, dashed = bottom; colour = polar tilt"
    )

    plt.tight_layout()

    path = os.path.join(
        OUTPUT_DIR,
        "centroid_trajectories.png"
    )

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {path}")


# =============================================================================
# SUMMARY PRINT
# =============================================================================

def print_summary(metrics, columns):

    dcol = columns["displacement"]
    tcol = columns["tilt"]

    print("\n")
    print("=" * 80)
    print("VISUALIZATION SUMMARY")
    print("=" * 80)

    for key, label in [
        (
            "minimum_gap",
            "Minimum cross-side gap"
        ),
        (
            "centroid_separation",
            "Centroid separation"
        ),
        (
            "separation_spread",
            "Separation-to-spread ratio"
        )
    ]:

        col = columns[key]

        idx = metrics[col].idxmax()

        row = metrics.loc[idx]

        print(f"\nBest {label}:")
        print(
            f"  displacement = "
            f"{row[dcol]:g} mm"
        )

        print(
            f"  tilt = "
            f"{row[tcol]:g}°"
        )

        print(
            f"  value = "
            f"{row[col]:.6e}"
        )

    # Specifically report worst-case gap
    idx = metrics[columns["minimum_gap"]].idxmin()

    row = metrics.loc[idx]

    print("\nWorst minimum cross-side separation:")

    print(
        f"  displacement = "
        f"{row[dcol]:g} mm"
    )

    print(
        f"  tilt = "
        f"{row[tcol]:g}°"
    )

    print(
        f"  gap = "
        f"{row[columns['minimum_gap']]:.6e} T"
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    responses, metrics = load_data()

    response_columns, metric_columns = identify_columns(
        responses,
        metrics
    )

    # -------------------------------------------------------------------------
    # Representative 3-D response plots
    # -------------------------------------------------------------------------

    representative_conditions = [

        # Small deformation, no tilt
        (0.5, 0),

        # Moderate deformation, no tilt
        (2, 0),

        # Large deformation, no tilt
        (5, 0),

        # Large deformation, intermediate tilt
        (5, 20),

        # Large deformation, large tilt
        (5, 45),
    ]

    print("\nGenerating 3-D measurement-space plots...")

    for displacement, tilt in representative_conditions:

        plot_3d_response_condition(
            responses,
            response_columns,
            displacement,
            tilt
        )

    # -------------------------------------------------------------------------
    # Heatmaps
    # -------------------------------------------------------------------------

    print("\nGenerating heatmaps...")

    plot_minimum_gap_heatmap(
        metrics,
        metric_columns
    )

    plot_centroid_separation_heatmap(
        metrics,
        metric_columns
    )

    plot_separation_spread_heatmap(
        metrics,
        metric_columns
    )

    # -------------------------------------------------------------------------
    # Line plot
    # -------------------------------------------------------------------------

    print("\nGenerating minimum-gap plot...")

    plot_minimum_gap_vs_tilt(
        metrics,
        metric_columns
    )

    # -------------------------------------------------------------------------
    # Centroid trajectories
    # -------------------------------------------------------------------------

    print("\nGenerating centroid trajectories...")

    plot_centroid_trajectories(
        responses,
        response_columns
    )

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    print_summary(
        metrics,
        metric_columns
    )

    print("\n")
    print("=" * 80)
    print("VISUALIZATION COMPLETE")
    print("=" * 80)

    print(
        f"\nAll figures saved to:\n"
        f"  {os.path.abspath(OUTPUT_DIR)}"
    )


if __name__ == "__main__":
    main()