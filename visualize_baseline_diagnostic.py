import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# ============================================================
# CONFIGURATION
# ============================================================

RESPONSE_FILE = "response_sweep_results.csv"
METRICS_FILE = "response_sweep_metrics.csv"

OUTDIR = "baseline_diagnostic_figures"
os.makedirs(OUTDIR, exist_ok=True)

# ------------------------------------------------------------
# Display settings
# ------------------------------------------------------------

# Different marker shapes for physical perturbation modes
MODE_MARKERS = {
    "inward": "o",
    "toward_axis": "^",
    "away_from_axis": "v",
}

# Top/bottom are intentionally close shades
TOP_COLOR = "teal"
BOTTOM_COLOR = "darkcyan"

CENTROID_TOP_COLOR = "black"
CENTROID_BOTTOM_COLOR = "gray"

# ============================================================
# LOAD DATA
# ============================================================

responses = pd.read_csv(RESPONSE_FILE)
metrics = pd.read_csv(METRICS_FILE)

print("=" * 80)
print("BASELINE MAGNETIC RESPONSE DIAGNOSTICS")
print("=" * 80)

print(f"Response records: {len(responses)}")
print(f"Metric conditions: {len(metrics)}")

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_condition(d, tilt):
    """Return response rows for a specific displacement/tilt."""
    subset = responses[
        np.isclose(responses["displacement_mm"], d)
        & np.isclose(responses["tilt_deg"], tilt)
    ].copy()

    return subset


def calculate_centroid(df):
    return np.array([
        df["delta_Bx"].mean(),
        df["delta_By"].mean(),
        df["delta_Bz"].mean(),
    ])


def nearest_cross_side_pair(df):
    """
    Find the closest top/bottom response pair in measurement space.
    """

    top = df[df["layer"].str.lower() == "top"].copy()
    bottom = df[df["layer"].str.lower() == "bottom"].copy()

    top_xyz = top[["delta_Bx", "delta_By", "delta_Bz"]].to_numpy()
    bottom_xyz = bottom[["delta_Bx", "delta_By", "delta_Bz"]].to_numpy()

    best_dist = np.inf
    best_i = None
    best_j = None

    for i in range(len(top_xyz)):
        for j in range(len(bottom_xyz)):

            dist = np.linalg.norm(top_xyz[i] - bottom_xyz[j])

            if dist < best_dist:
                best_dist = dist
                best_i = i
                best_j = j

    return (
        top.iloc[best_i],
        bottom.iloc[best_j],
        best_dist,
    )


def plot_response_cloud(
    d,
    tilt,
    filename,
    title_prefix=None,
    show_connectors=False,
    show_closest_pair=True,
):
    """
    Make a 3-D measurement-space response cloud.
    """

    df = get_condition(d, tilt)

    if len(df) == 0:
        print(f"WARNING: no data for d={d}, tilt={tilt}")
        return

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # --------------------------------------------------------
    # Plot individual responses
    # --------------------------------------------------------

    for layer_name, color in [
        ("top", TOP_COLOR),
        ("bottom", BOTTOM_COLOR),
    ]:

        layer_df = df[df["layer"].str.lower() == layer_name]

        for mode, marker in MODE_MARKERS.items():

            mode_df = layer_df[
                layer_df["mode"].str.lower() == mode
            ]

            if len(mode_df) == 0:
                continue

            ax.scatter(
                mode_df["delta_Bx"],
                mode_df["delta_By"],
                mode_df["delta_Bz"],
                s=65,
                marker=marker,
                alpha=0.85,
                color=color,
                edgecolor="black",
                linewidth=0.4,
                label=f"{layer_name.capitalize()} — {mode.replace('_', ' ')}",
            )

    # --------------------------------------------------------
    # Centroids
    # --------------------------------------------------------

    top = df[df["layer"].str.lower() == "top"]
    bottom = df[df["layer"].str.lower() == "bottom"]

    top_centroid = calculate_centroid(top)
    bottom_centroid = calculate_centroid(bottom)

    ax.scatter(
        *top_centroid,
        s=220,
        marker="X",
        color=CENTROID_TOP_COLOR,
        edgecolor="black",
        linewidth=1.5,
        label="Top centroid",
        zorder=20,
    )

    ax.scatter(
        *bottom_centroid,
        s=220,
        marker="X",
        color=CENTROID_BOTTOM_COLOR,
        edgecolor="black",
        linewidth=1.5,
        label="Bottom centroid",
        zorder=20,
    )

    # --------------------------------------------------------
    # Connect centroids
    # --------------------------------------------------------

    ax.plot(
        [top_centroid[0], bottom_centroid[0]],
        [top_centroid[1], bottom_centroid[1]],
        [top_centroid[2], bottom_centroid[2]],
        linestyle="--",
        linewidth=2,
        color="black",
        alpha=0.7,
    )

    # --------------------------------------------------------
    # Closest cross-side pair
    # --------------------------------------------------------

    if show_closest_pair:

        top_point, bottom_point, distance = nearest_cross_side_pair(df)

        ax.plot(
            [
                top_point["delta_Bx"],
                bottom_point["delta_Bx"],
            ],
            [
                top_point["delta_By"],
                bottom_point["delta_By"],
            ],
            [
                top_point["delta_Bz"],
                bottom_point["delta_Bz"],
            ],
            color="red",
            linewidth=3,
            label=f"Closest top/bottom pair ({distance:.2e} T)",
        )

        # Highlight the two points
        ax.scatter(
            top_point["delta_Bx"],
            top_point["delta_By"],
            top_point["delta_Bz"],
            s=180,
            facecolors="none",
            edgecolors="red",
            linewidth=2.5,
        )

        ax.scatter(
            bottom_point["delta_Bx"],
            bottom_point["delta_By"],
            bottom_point["delta_Bz"],
            s=180,
            facecolors="none",
            edgecolors="red",
            linewidth=2.5,
        )

    # --------------------------------------------------------
    # Formatting
    # --------------------------------------------------------

    if title_prefix is None:
        title_prefix = "Baseline"

    ax.set_title(
        f"{title_prefix}\n"
        f"Displacement = {d:g} mm, Polar tilt = {tilt:g}°",
        fontsize=14,
        pad=18,
    )

    ax.set_xlabel(r"$\Delta B_x$ (T)", labelpad=10)
    ax.set_ylabel(r"$\Delta B_y$ (T)", labelpad=10)
    ax.set_zlabel(r"$\Delta B_z$ (T)", labelpad=10)

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        fontsize=8,
    )

    plt.tight_layout()

    path = os.path.join(OUTDIR, filename)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {path}")


# ============================================================
# FIGURE 1 — BEST BASELINE CASE
# ============================================================

print("\n[1] BEST BASELINE CASE")

plot_response_cloud(
    d=5,
    tilt=0,
    filename="01_best_baseline_d5_tilt0.png",
    title_prefix="Baseline: strongest nominal separation",
)


# ============================================================
# FIGURE 2 — WORST-CASE OVERLAP
# ============================================================

print("\n[2] WORST-CASE OVERLAP")

plot_response_cloud(
    d=2,
    tilt=15,
    filename="02_worst_overlap_d2_tilt15.png",
    title_prefix="Baseline: near-indistinguishable response pair",
)


# ============================================================
# FIGURES 3–5 — TILT PROGRESSION AT 5 mm
# ============================================================

print("\n[3] 5 mm TILT PROGRESSION")

for tilt in [0, 10, 20, 30, 45]:

    plot_response_cloud(
        d=5,
        tilt=tilt,
        filename=f"03_response_d5_tilt{tilt}.png",
        title_prefix="Baseline response cloud",
    )


# ============================================================
# FIGURE 6 — MINIMUM CROSS-SIDE GAP HEATMAP
# ============================================================

print("\n[4] MINIMUM CROSS-SIDE GAP HEATMAP")

pivot_gap = metrics.pivot(
    index="displacement_mm",
    columns="tilt_deg",
    values="minimum_cross_side_gap",
)

fig, ax = plt.subplots(figsize=(10, 6))

im = ax.imshow(
    pivot_gap.values,
    aspect="auto",
    origin="lower",
)

ax.set_xticks(range(len(pivot_gap.columns)))
ax.set_xticklabels(
    [f"{x:g}°" for x in pivot_gap.columns]
)

ax.set_yticks(range(len(pivot_gap.index)))
ax.set_yticklabels(
    [f"{x:g}" for x in pivot_gap.index]
)

ax.set_xlabel("Polar tilt magnitude")
ax.set_ylabel("Inward displacement (mm)")
ax.set_title(
    "Worst-case top/bottom response separation\n"
    "Minimum cross-side distance in measurement space"
)

cbar = plt.colorbar(im, ax=ax)
cbar.set_label("Minimum cross-side gap (T)")

# Annotate every cell
for i in range(len(pivot_gap.index)):
    for j in range(len(pivot_gap.columns)):

        value = pivot_gap.iloc[i, j]

        ax.text(
            j,
            i,
            f"{value:.1e}",
            ha="center",
            va="center",
            fontsize=8,
        )

plt.tight_layout()

path = os.path.join(
    OUTDIR,
    "04_minimum_cross_side_gap_heatmap.png",
)

plt.savefig(path, dpi=300)
plt.close()

print(f"Saved: {path}")


# ============================================================
# FIGURE 7 — SEPARATION / SPREAD HEATMAP
# ============================================================

print("\n[5] SEPARATION / SPREAD HEATMAP")

pivot_ratio = metrics.pivot(
    index="displacement_mm",
    columns="tilt_deg",
    values="separation_to_spread",
)

fig, ax = plt.subplots(figsize=(10, 6))

im = ax.imshow(
    pivot_ratio.values,
    aspect="auto",
    origin="lower",
)

ax.set_xticks(range(len(pivot_ratio.columns)))
ax.set_xticklabels(
    [f"{x:g}°" for x in pivot_ratio.columns]
)

ax.set_yticks(range(len(pivot_ratio.index)))
ax.set_yticklabels(
    [f"{x:g}" for x in pivot_ratio.index]
)

ax.set_xlabel("Polar tilt magnitude")
ax.set_ylabel("Inward displacement (mm)")
ax.set_title(
    "Baseline measurement-space separability\n"
    "Centroid separation relative to within-side spread"
)

cbar = plt.colorbar(im, ax=ax)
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

path = os.path.join(
    OUTDIR,
    "05_separation_to_spread_heatmap.png",
)

plt.savefig(path, dpi=300)
plt.close()

print(f"Saved: {path}")


# ============================================================
# FIGURE 8 — CENTROID SEPARATION
# ============================================================

print("\n[6] CENTROID SEPARATION")

pivot_centroid = metrics.pivot(
    index="displacement_mm",
    columns="tilt_deg",
    values="centroid_separation",
)

fig, ax = plt.subplots(figsize=(10, 6))

im = ax.imshow(
    pivot_centroid.values,
    aspect="auto",
    origin="lower",
)

ax.set_xticks(range(len(pivot_centroid.columns)))
ax.set_xticklabels(
    [f"{x:g}°" for x in pivot_centroid.columns]
)

ax.set_yticks(range(len(pivot_centroid.index)))
ax.set_yticklabels(
    [f"{x:g}" for x in pivot_centroid.index]
)

ax.set_xlabel("Polar tilt magnitude")
ax.set_ylabel("Inward displacement (mm)")
ax.set_title(
    "Baseline top/bottom centroid separation"
)

cbar = plt.colorbar(im, ax=ax)
cbar.set_label("Centroid separation (T)")

for i in range(len(pivot_centroid.index)):
    for j in range(len(pivot_centroid.columns)):

        value = pivot_centroid.iloc[i, j]

        ax.text(
            j,
            i,
            f"{value:.2e}",
            ha="center",
            va="center",
            fontsize=8,
        )

plt.tight_layout()

path = os.path.join(
    OUTDIR,
    "06_centroid_separation_heatmap.png",
)

plt.savefig(path, dpi=300)
plt.close()


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("DIAGNOSTIC VISUALIZATION COMPLETE")
print("=" * 80)

print(f"\nFigures saved to:")
print(f"  {os.path.abspath(OUTDIR)}")

print("\nMost important figures to inspect first:")
print("  01_best_baseline_d5_tilt0.png")
print("  02_worst_overlap_d2_tilt15.png")
print("  03_response_d5_tilt*.png")
print("  04_minimum_cross_side_gap_heatmap.png")
print("  05_separation_to_spread_heatmap.png")