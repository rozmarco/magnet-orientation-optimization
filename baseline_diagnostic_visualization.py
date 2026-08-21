#!/usr/bin/env python3

"""
BASELINE DIAGNOSTIC VISUALIZATION
=================================

Reads:
    response_sweep_results.csv
    response_sweep_metrics.csv

Designed specifically to diagnose the +Z baseline:

1. Full 3-D measurement-space response
2. Worst-case overlap condition
3. Cross-side minimum-gap heatmap
4. Separation/spread heatmap
5. Centroid separation vs displacement
6. Symmetry residual analysis

Top and bottom are deliberately shown using different shades.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# =============================================================================
# SETTINGS
# =============================================================================

RESPONSE_FILE = "response_sweep_results.csv"
METRICS_FILE = "response_sweep_metrics.csv"

OUT_DIR = "baseline_diagnostic_figures"

os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================================
# LOAD DATA
# =============================================================================

print("=" * 80)
print("BASELINE DIAGNOSTIC VISUALIZATION")
print("=" * 80)

responses = pd.read_csv(RESPONSE_FILE)
metrics = pd.read_csv(METRICS_FILE)

print(f"\nLoaded {len(responses)} response records")
print(f"Loaded {len(metrics)} metric conditions")


# =============================================================================
# STANDARDIZE COLUMN NAMES
# =============================================================================

responses["layer"] = responses["layer"].astype(str).str.lower()
responses["mode"] = responses["mode"].astype(str).str.lower()


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_condition(df, displacement, tilt):
    return df[
        np.isclose(df["displacement_mm"], displacement)
        & np.isclose(df["tilt_deg"], tilt)
    ].copy()


def centroid(df):
    return np.array([
        df["delta_Bx"].mean(),
        df["delta_By"].mean(),
        df["delta_Bz"].mean(),
    ])


def euclidean_distance(a, b):
    return np.linalg.norm(a - b)


def find_closest_cross_side_pair(df):
    top = df[df["layer"] == "top"].reset_index(drop=True)
    bottom = df[df["layer"] == "bottom"].reset_index(drop=True)

    best_distance = np.inf
    best_top = None
    best_bottom = None

    for i in range(len(top)):
        a = top.loc[i, ["delta_Bx", "delta_By", "delta_Bz"]].to_numpy(float)

        for j in range(len(bottom)):
            b = bottom.loc[j, ["delta_Bx", "delta_By", "delta_Bz"]].to_numpy(float)

            d = np.linalg.norm(a - b)

            if d < best_distance:
                best_distance = d
                best_top = top.iloc[i]
                best_bottom = bottom.iloc[j]

    return best_distance, best_top, best_bottom


# =============================================================================
# COLORS / MARKERS
# =============================================================================

# Slightly different shades for top and bottom
TOP_COLOR = "#008C95"
BOTTOM_COLOR = "#7B4FA3"

TOP_LIGHT = "#55B8BF"
BOTTOM_LIGHT = "#A985C5"

MODE_MARKERS = {
    "inward": "o",
    "toward_axis": "^",
    "away_from_axis": "s",
}


# =============================================================================
# FIND IMPORTANT CONDITIONS
# =============================================================================

best_gap_row = metrics.loc[
    metrics["minimum_cross_side_gap"].idxmax()
]

worst_gap_row = metrics.loc[
    metrics["minimum_cross_side_gap"].idxmin()
]

best_ratio_row = metrics.loc[
    metrics["separation_to_spread"].idxmax()
]

best_gap_d = best_gap_row["displacement_mm"]
best_gap_t = best_gap_row["tilt_deg"]

worst_d = worst_gap_row["displacement_mm"]
worst_t = worst_gap_row["tilt_deg"]

print("\nIMPORTANT CONDITIONS")
print("-" * 80)

print(
    f"Best minimum gap: "
    f"d={best_gap_d:g} mm, tilt={best_gap_t:g}°, "
    f"gap={best_gap_row['minimum_cross_side_gap']:.4e} T"
)

print(
    f"Worst minimum gap: "
    f"d={worst_d:g} mm, tilt={worst_t:g}°, "
    f"gap={worst_gap_row['minimum_cross_side_gap']:.4e} T"
)

print(
    f"Best separation/spread: "
    f"d={best_ratio_row['displacement_mm']:g} mm, "
    f"tilt={best_ratio_row['tilt_deg']:g}°, "
    f"ratio={best_ratio_row['separation_to_spread']:.4f}"
)


# =============================================================================
# FIGURE 1
# FULL MEASUREMENT-SPACE OVERVIEW
# =============================================================================

print("\n[1/6] Full measurement-space overview...")

fig = plt.figure(figsize=(11, 9))
ax = fig.add_subplot(111, projection="3d")

for layer, color, light_color in [
    ("top", TOP_COLOR, TOP_LIGHT),
    ("bottom", BOTTOM_COLOR, BOTTOM_LIGHT),
]:

    layer_data = responses[responses["layer"] == layer]

    for mode, marker in MODE_MARKERS.items():

        subset = layer_data[layer_data["mode"] == mode]

        ax.scatter(
            subset["delta_Bx"] * 1e6,
            subset["delta_By"] * 1e6,
            subset["delta_Bz"] * 1e6,
            s=24,
            marker=marker,
            alpha=0.55,
            color=color,
            label=f"{layer.capitalize()} — {mode.replace('_', ' ')}",
        )

# Global centroids
top_centroid = centroid(responses[responses["layer"] == "top"])
bottom_centroid = centroid(responses[responses["layer"] == "bottom"])

ax.scatter(
    top_centroid[0] * 1e6,
    top_centroid[1] * 1e6,
    top_centroid[2] * 1e6,
    s=180,
    marker="*",
    color=TOP_COLOR,
    edgecolor="black",
    linewidth=1.2,
    label="Top centroid",
)

ax.scatter(
    bottom_centroid[0] * 1e6,
    bottom_centroid[1] * 1e6,
    bottom_centroid[2] * 1e6,
    s=180,
    marker="*",
    color=BOTTOM_COLOR,
    edgecolor="black",
    linewidth=1.2,
    label="Bottom centroid",
)

ax.plot(
    [top_centroid[0] * 1e6, bottom_centroid[0] * 1e6],
    [top_centroid[1] * 1e6, bottom_centroid[1] * 1e6],
    [top_centroid[2] * 1e6, bottom_centroid[2] * 1e6],
    linestyle="--",
    linewidth=2,
    color="black",
)

ax.set_xlabel(r"$\Delta B_x$ ($\mu$T)")
ax.set_ylabel(r"$\Delta B_y$ ($\mu$T)")
ax.set_zlabel(r"$\Delta B_z$ ($\mu$T)")

ax.set_title(
    "Baseline (+Z) Magnetic Measurement-Space Response\n"
    "Top vs Bottom Single-Magnet Perturbations"
)

ax.legend(fontsize=8, loc="best")

plt.tight_layout()

path = os.path.join(OUT_DIR, "01_full_measurement_space.png")
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved: {path}")


# =============================================================================
# FIGURE 2
# WORST-CASE CONDITION
# =============================================================================

print("\n[2/6] Worst-case overlap visualization...")

worst_data = get_condition(responses, worst_d, worst_t)

gap, closest_top, closest_bottom = find_closest_cross_side_pair(
    worst_data
)

print(
    f"Closest pair at d={worst_d:g} mm, "
    f"tilt={worst_t:g}°: {gap:.4e} T"
)

top_point = closest_top[
    ["delta_Bx", "delta_By", "delta_Bz"]
].to_numpy(float)

bottom_point = closest_bottom[
    ["delta_Bx", "delta_By", "delta_Bz"]
].to_numpy(float)


fig = plt.figure(figsize=(11, 9))
ax = fig.add_subplot(111, projection="3d")

for layer, color in [
    ("top", TOP_COLOR),
    ("bottom", BOTTOM_COLOR),
]:

    layer_data = worst_data[worst_data["layer"] == layer]

    for mode, marker in MODE_MARKERS.items():

        subset = layer_data[layer_data["mode"] == mode]

        ax.scatter(
            subset["delta_Bx"] * 1e6,
            subset["delta_By"] * 1e6,
            subset["delta_Bz"] * 1e6,
            s=55,
            marker=marker,
            alpha=0.7,
            color=color,
            label=f"{layer.capitalize()} — {mode.replace('_', ' ')}",
        )

# Closest pair
ax.scatter(
    top_point[0] * 1e6,
    top_point[1] * 1e6,
    top_point[2] * 1e6,
    s=220,
    marker="*",
    color=TOP_LIGHT,
    edgecolor="black",
    linewidth=2,
    label="Closest top response",
)

ax.scatter(
    bottom_point[0] * 1e6,
    bottom_point[1] * 1e6,
    bottom_point[2] * 1e6,
    s=220,
    marker="*",
    color=BOTTOM_LIGHT,
    edgecolor="black",
    linewidth=2,
    label="Closest bottom response",
)

ax.plot(
    [top_point[0] * 1e6, bottom_point[0] * 1e6],
    [top_point[1] * 1e6, bottom_point[1] * 1e6],
    [top_point[2] * 1e6, bottom_point[2] * 1e6],
    color="black",
    linewidth=3,
    linestyle="--",
)

midpoint = (top_point + bottom_point) / 2

ax.text(
    midpoint[0] * 1e6,
    midpoint[1] * 1e6,
    midpoint[2] * 1e6,
    f"  gap = {gap * 1e6:.3f} μT",
    fontsize=11,
)

ax.set_xlabel(r"$\Delta B_x$ ($\mu$T)")
ax.set_ylabel(r"$\Delta B_y$ ($\mu$T)")
ax.set_zlabel(r"$\Delta B_z$ ($\mu$T)")

ax.set_title(
    f"Worst-Case Cross-Side Overlap\n"
    f"d = {worst_d:g} mm, polar tilt = {worst_t:g}°"
)

ax.legend(fontsize=8)

plt.tight_layout()

path = os.path.join(OUT_DIR, "02_worst_case_overlap.png")
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved: {path}")


# =============================================================================
# FIGURE 3
# MINIMUM CROSS-SIDE GAP HEATMAP
# =============================================================================

print("\n[3/6] Minimum-gap heatmap...")

pivot_gap = metrics.pivot(
    index="displacement_mm",
    columns="tilt_deg",
    values="minimum_cross_side_gap",
)

fig, ax = plt.subplots(figsize=(11, 6))

im = ax.imshow(
    pivot_gap.values * 1e6,
    aspect="auto",
    origin="lower",
)

ax.set_xticks(range(len(pivot_gap.columns)))
ax.set_xticklabels([f"{x:g}°" for x in pivot_gap.columns])

ax.set_yticks(range(len(pivot_gap.index)))
ax.set_yticklabels([f"{x:g}" for x in pivot_gap.index])

ax.set_xlabel("Polar tilt")
ax.set_ylabel("Inward displacement (mm)")

ax.set_title(
    "Baseline Minimum Cross-Side Response Separation"
)

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Minimum cross-side gap (μT)")

# Write values into cells
for i in range(len(pivot_gap.index)):
    for j in range(len(pivot_gap.columns)):

        value = pivot_gap.iloc[i, j] * 1e6

        ax.text(
            j,
            i,
            f"{value:.3g}",
            ha="center",
            va="center",
            fontsize=8,
        )

# Mark worst condition
worst_i = list(pivot_gap.index).index(worst_d)
worst_j = list(pivot_gap.columns).index(worst_t)

ax.scatter(
    worst_j,
    worst_i,
    marker="x",
    s=180,
    color="black",
    linewidths=3,
)

plt.tight_layout()

path = os.path.join(OUT_DIR, "03_minimum_gap_heatmap.png")
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved: {path}")


# =============================================================================
# FIGURE 4
# SEPARATION / SPREAD HEATMAP
# =============================================================================

print("\n[4/6] Separation/spread heatmap...")

pivot_ratio = metrics.pivot(
    index="displacement_mm",
    columns="tilt_deg",
    values="separation_to_spread",
)

fig, ax = plt.subplots(figsize=(11, 6))

im = ax.imshow(
    pivot_ratio.values,
    aspect="auto",
    origin="lower",
)

ax.set_xticks(range(len(pivot_ratio.columns)))
ax.set_xticklabels([f"{x:g}°" for x in pivot_ratio.columns])

ax.set_yticks(range(len(pivot_ratio.index)))
ax.set_yticklabels([f"{x:g}" for x in pivot_ratio.index])

ax.set_xlabel("Polar tilt")
ax.set_ylabel("Inward displacement (mm)")

ax.set_title(
    "Baseline Centroid Separation / Within-Side Spread"
)

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Separation / spread")

for i in range(len(pivot_ratio.index)):
    for j in range(len(pivot_ratio.columns)):

        value = pivot_ratio.iloc[i, j]

        ax.text(
            j,
            i,
            f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=8,
        )

plt.tight_layout()

path = os.path.join(OUT_DIR, "04_separation_spread_heatmap.png")
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved: {path}")


# =============================================================================
# FIGURE 5
# CENTROID SEPARATION VS DISPLACEMENT
# =============================================================================

print("\n[5/6] Centroid separation curves...")

fig, ax = plt.subplots(figsize=(10, 6))

for tilt in sorted(metrics["tilt_deg"].unique()):

    subset = metrics[
        np.isclose(metrics["tilt_deg"], tilt)
    ].sort_values("displacement_mm")

    ax.plot(
        subset["displacement_mm"],
        subset["centroid_separation"] * 1e6,
        marker="o",
        linewidth=2,
        label=f"{tilt:g}°",
    )

ax.set_xlabel("Inward displacement (mm)")
ax.set_ylabel("Centroid separation (μT)")

ax.set_title(
    "Top/Bottom Centroid Separation vs Inward Displacement"
)

ax.grid(True, alpha=0.25)
ax.legend(title="Polar tilt")

plt.tight_layout()

path = os.path.join(OUT_DIR, "05_centroid_separation.png")
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved: {path}")


# =============================================================================
# FIGURE 6
# MIRROR-SYMMETRY RESIDUAL
# =============================================================================

print("\n[6/6] Top/bottom symmetry residual...")

# We compare each top response against the geometrically
# mirrored bottom response:
#
# Bottom_predicted = [-Top_x, -Top_y, Top_z]
#
# Matching is done using:
#   displacement
#   tilt
#   azimuth
#   perturbation mode
#
# This avoids relying on magnet IDs.

residual_records = []

group_columns = [
    "displacement_mm",
    "tilt_deg",
    "azimuth_deg",
    "mode",
]

top_data = responses[responses["layer"] == "top"].copy()
bottom_data = responses[responses["layer"] == "bottom"].copy()

for _, top_row in top_data.iterrows():

    candidates = bottom_data[
        np.isclose(
            bottom_data["displacement_mm"],
            top_row["displacement_mm"]
        )
        &
        np.isclose(
            bottom_data["tilt_deg"],
            top_row["tilt_deg"]
        )
        &
        np.isclose(
            bottom_data["azimuth_deg"],
            top_row["azimuth_deg"]
        )
        &
        (
            bottom_data["mode"] == top_row["mode"]
        )
    ]

    if len(candidates) == 0:
        continue

    bottom_row = candidates.iloc[0]

    top_vector = np.array([
        top_row["delta_Bx"],
        top_row["delta_By"],
        top_row["delta_Bz"],
    ])

    predicted_bottom = np.array([
        -top_vector[0],
        -top_vector[1],
        top_vector[2],
    ])

    actual_bottom = np.array([
        bottom_row["delta_Bx"],
        bottom_row["delta_By"],
        bottom_row["delta_Bz"],
    ])

    residual = np.linalg.norm(
        actual_bottom - predicted_bottom
    )

    residual_records.append({
        "displacement_mm": top_row["displacement_mm"],
        "tilt_deg": top_row["tilt_deg"],
        "mode": top_row["mode"],
        "residual_T": residual,
    })


residual_df = pd.DataFrame(residual_records)

if len(residual_df) > 0:

    symmetry_summary = (
        residual_df
        .groupby(["displacement_mm", "tilt_deg"])
        ["residual_T"]
        .mean()
        .reset_index()
    )

    pivot_sym = symmetry_summary.pivot(
        index="displacement_mm",
        columns="tilt_deg",
        values="residual_T",
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    im = ax.imshow(
        pivot_sym.values * 1e6,
        aspect="auto",
        origin="lower",
    )

    ax.set_xticks(range(len(pivot_sym.columns)))
    ax.set_xticklabels(
        [f"{x:g}°" for x in pivot_sym.columns]
    )

    ax.set_yticks(range(len(pivot_sym.index)))
    ax.set_yticklabels(
        [f"{x:g}" for x in pivot_sym.index]
    )

    ax.set_xlabel("Polar tilt")
    ax.set_ylabel("Inward displacement (mm)")

    ax.set_title(
        "Residual from Expected Top/Bottom Mirror Symmetry"
    )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Symmetry residual (μT)")

    for i in range(len(pivot_sym.index)):
        for j in range(len(pivot_sym.columns)):

            value = pivot_sym.iloc[i, j] * 1e6

            ax.text(
                j,
                i,
                f"{value:.2g}",
                ha="center",
                va="center",
                fontsize=8,
            )

    plt.tight_layout()

    path = os.path.join(
        OUT_DIR,
        "06_symmetry_residual.png"
    )

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {path}")

    print("\nSYMMETRY DIAGNOSTIC")
    print("-" * 80)

    print(
        f"Mean symmetry residual: "
        f"{residual_df['residual_T'].mean():.4e} T"
    )

    print(
        f"Maximum symmetry residual: "
        f"{residual_df['residual_T'].max():.4e} T"
    )

else:

    print(
        "WARNING: No matching top/bottom perturbations "
        "were found for symmetry analysis."
    )


# =============================================================================
# SUMMARY
# =============================================================================

print("\n" + "=" * 80)
print("DIAGNOSTIC VISUALIZATION COMPLETE")
print("=" * 80)

print(f"\nFigures saved to:")
print(f"  {os.path.abspath(OUT_DIR)}")

print("\nFiles:")
for filename in sorted(os.listdir(OUT_DIR)):
    print(f"  {filename}")

print("\nMost important figures to inspect first:")
print("  1. 01_full_measurement_space.png")
print("  2. 02_worst_case_overlap.png")
print("  3. 03_minimum_gap_heatmap.png")
print("  4. 06_symmetry_residual.png")