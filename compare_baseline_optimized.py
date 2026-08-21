#!/usr/bin/env python3

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# FILES
# ============================================================

BASELINE_RESPONSES = "response_sweep_results.csv"
OPTIMIZED_RESPONSES = "optimization_response_figures/optimized_responses.csv"

OUTDIR = "baseline_vs_optimized_figures"

os.makedirs(OUTDIR, exist_ok=True)


# ============================================================
# OPTIMIZATION CONDITION
# ============================================================

OPTIMIZATION_DISPLACEMENT = 2.0
OPTIMIZATION_TILT = 15.0


# ============================================================
# HELPERS
# ============================================================

def normalize_side(x):

    x = str(x).lower()

    if "top" in x:
        return "top"

    if "bottom" in x:
        return "bottom"

    return x


def prepare_dataframe(df):

    if "side" not in df.columns:

        if "layer" in df.columns:
            df["side"] = df["layer"].apply(normalize_side)

        else:
            raise ValueError(
                "Could not find 'layer' or 'side' column."
            )

    else:
        df["side"] = df["side"].apply(normalize_side)

    if "delta_B_mag" not in df.columns:

        df["delta_B_mag"] = np.sqrt(
            df["delta_Bx"] ** 2
            + df["delta_By"] ** 2
            + df["delta_Bz"] ** 2
        )

    return df


def calculate_metrics(df):

    top = df[df["side"] == "top"]
    bottom = df[df["side"] == "bottom"]

    if len(top) == 0:
        raise ValueError("No TOP responses found.")

    if len(bottom) == 0:
        raise ValueError("No BOTTOM responses found.")

    top_xyz = top[
        ["delta_Bx", "delta_By", "delta_Bz"]
    ].values

    bottom_xyz = bottom[
        ["delta_Bx", "delta_By", "delta_Bz"]
    ].values

    # --------------------------------------------------------
    # Centroids
    # --------------------------------------------------------

    top_centroid = top_xyz.mean(axis=0)
    bottom_centroid = bottom_xyz.mean(axis=0)

    centroid_separation = np.linalg.norm(
        top_centroid - bottom_centroid
    )

    # --------------------------------------------------------
    # Cross-side distances
    # --------------------------------------------------------

    distances = []

    for a in top_xyz:

        for b in bottom_xyz:

            distances.append(
                np.linalg.norm(a - b)
            )

    distances = np.asarray(distances)

    minimum_gap = distances.min()
    mean_cross_distance = distances.mean()

    # --------------------------------------------------------
    # Within-side spreads
    # --------------------------------------------------------

    top_spread = np.mean(
        np.linalg.norm(
            top_xyz - top_centroid,
            axis=1
        )
    )

    bottom_spread = np.mean(
        np.linalg.norm(
            bottom_xyz - bottom_centroid,
            axis=1
        )
    )

    mean_spread = (
        top_spread + bottom_spread
    ) / 2.0

    separation_to_spread = (
        centroid_separation
        / max(mean_spread, 1e-15)
    )

    return {
        "top_centroid": top_centroid,
        "bottom_centroid": bottom_centroid,
        "centroid_separation": centroid_separation,
        "minimum_gap": minimum_gap,
        "mean_cross_distance": mean_cross_distance,
        "top_spread": top_spread,
        "bottom_spread": bottom_spread,
        "mean_spread": mean_spread,
        "separation_to_spread": separation_to_spread,
        "top_mean_response": top["delta_B_mag"].mean(),
        "bottom_mean_response": bottom["delta_B_mag"].mean(),
    }


# ============================================================
# LOAD
# ============================================================

print("=" * 80)
print("BASELINE VS OPTIMIZED MAGNET DESIGN")
print("=" * 80)

baseline = pd.read_csv(BASELINE_RESPONSES)
optimized = pd.read_csv(OPTIMIZED_RESPONSES)

baseline = prepare_dataframe(baseline)
optimized = prepare_dataframe(optimized)

print("\nLoaded:")
print(f"  Baseline responses : {len(baseline)}")
print(f"  Optimized responses: {len(optimized)}")

print("\nOptimized columns:")
print(list(optimized.columns))


# ============================================================
# BASELINE CONDITION
# ============================================================

baseline_condition = baseline[
    np.isclose(
        baseline["displacement_mm"],
        OPTIMIZATION_DISPLACEMENT
    )
    &
    np.isclose(
        baseline["tilt_deg"],
        OPTIMIZATION_TILT
    )
].copy()

print("\nOptimization condition:")
print(
    f"  displacement = "
    f"{OPTIMIZATION_DISPLACEMENT:g} mm"
)

print(
    f"  tilt = "
    f"{OPTIMIZATION_TILT:g}°"
)

print(
    f"  baseline responses = "
    f"{len(baseline_condition)}"
)

print(
    f"  optimized responses = "
    f"{len(optimized)}"
)


# ============================================================
# CALCULATE
# ============================================================

baseline_m = calculate_metrics(
    baseline_condition
)

optimized_m = calculate_metrics(
    optimized
)


# ============================================================
# METRIC COMPARISON
# ============================================================

print("\n" + "=" * 80)
print("METRIC COMPARISON")
print("=" * 80)


def show_metric(
    name,
    b,
    o,
    units="T"
):

    if abs(b) > 1e-15:
        factor = o / b
    else:
        factor = np.inf

    print(f"\n{name}")

    print(
        f"  Baseline  : {b:.6e} {units}"
    )

    print(
        f"  Optimized : {o:.6e} {units}"
    )

    print(
        f"  Ratio     : {factor:.6e}x"
    )


show_metric(
    "Minimum cross-side gap",
    baseline_m["minimum_gap"],
    optimized_m["minimum_gap"]
)

show_metric(
    "Centroid separation",
    baseline_m["centroid_separation"],
    optimized_m["centroid_separation"]
)

show_metric(
    "Mean cross-side distance",
    baseline_m["mean_cross_distance"],
    optimized_m["mean_cross_distance"]
)

show_metric(
    "TOP within-side spread",
    baseline_m["top_spread"],
    optimized_m["top_spread"]
)

show_metric(
    "BOTTOM within-side spread",
    baseline_m["bottom_spread"],
    optimized_m["bottom_spread"]
)

show_metric(
    "Separation / spread",
    baseline_m["separation_to_spread"],
    optimized_m["separation_to_spread"],
    units=""
)


# ============================================================
# CENTROIDS
# ============================================================

print("\n" + "=" * 80)
print("CENTROIDS")
print("=" * 80)

for name, m in [
    ("BASELINE", baseline_m),
    ("OPTIMIZED", optimized_m)
]:

    print(f"\n{name}")

    c = m["top_centroid"]

    print(
        f"  TOP    = "
        f"[{c[0]:.6e}, {c[1]:.6e}, {c[2]:.6e}] T"
    )

    c = m["bottom_centroid"]

    print(
        f"  BOTTOM = "
        f"[{c[0]:.6e}, {c[1]:.6e}, {c[2]:.6e}] T"
    )


# ============================================================
# RESPONSE MAGNITUDES
# ============================================================

print("\n" + "=" * 80)
print("RESPONSE MAGNITUDES")
print("=" * 80)

for name, df in [
    ("BASELINE", baseline_condition),
    ("OPTIMIZED", optimized)
]:

    print(f"\n{name}")

    for side in ["top", "bottom"]:

        s = df[df["side"] == side]

        print(
            f"  {side.upper():6s}: "
            f"mean={s['delta_B_mag'].mean():.6e} T, "
            f"max={s['delta_B_mag'].max():.6e} T"
        )


# ============================================================
# PLOT 1
# 3-D MEASUREMENT SPACE
# ============================================================

fig = plt.figure(
    figsize=(10, 8)
)

ax = fig.add_subplot(
    111,
    projection="3d"
)

# Baseline = circles
# Optimized = triangles
#
# TOP = blue
# BOTTOM = orange

for df, design, marker, alpha in [
    (baseline_condition, "Baseline", "o", 0.45),
    (optimized, "Optimized", "^", 0.85)
]:

    for side, color in [
        ("top", "cornflowerblue"),
        ("bottom", "orangered")
    ]:

        s = df[df["side"] == side]

        ax.scatter(
            s["delta_Bx"],
            s["delta_By"],
            s["delta_Bz"],
            s=70,
            marker=marker,
            alpha=alpha,
            color=color,
            label=f"{design} — {side}"
        )

# Centroids

for m, design, marker in [
    (baseline_m, "Baseline", "X"),
    (optimized_m, "Optimized", "D")
]:

    ax.scatter(
        m["top_centroid"][0],
        m["top_centroid"][1],
        m["top_centroid"][2],
        s=180,
        marker=marker,
        color="blue",
        edgecolor="black",
        linewidth=1
    )

    ax.scatter(
        m["bottom_centroid"][0],
        m["bottom_centroid"][1],
        m["bottom_centroid"][2],
        s=180,
        marker=marker,
        color="red",
        edgecolor="black",
        linewidth=1
    )

ax.set_xlabel("ΔBx (T)")
ax.set_ylabel("ΔBy (T)")
ax.set_zlabel("ΔBz (T)")

ax.set_title(
    "Baseline vs Optimized Measurement Space\n"
    f"d={OPTIMIZATION_DISPLACEMENT:g} mm, "
    f"tilt={OPTIMIZATION_TILT:g}°"
)

ax.legend(fontsize=8)

fig.tight_layout()

path = os.path.join(
    OUTDIR,
    "01_measurement_space_3D.png"
)

fig.savefig(
    path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"\nSaved: {path}")


# ============================================================
# PLOT 2
# ΔBx vs ΔBy
# ============================================================

fig, ax = plt.subplots(
    figsize=(8, 7)
)

for df, design, marker in [
    (baseline_condition, "Baseline", "o"),
    (optimized, "Optimized", "^")
]:

    for side, color in [
        ("top", "cornflowerblue"),
        ("bottom", "orangered")
    ]:

        s = df[df["side"] == side]

        ax.scatter(
            s["delta_Bx"],
            s["delta_By"],
            s=75,
            marker=marker,
            alpha=0.75,
            color=color,
            label=f"{design} — {side}"
        )

ax.set_xlabel("ΔBx (T)")
ax.set_ylabel("ΔBy (T)")

ax.set_title(
    "Measurement Space: ΔBx vs ΔBy"
)

ax.grid(alpha=0.2)
ax.legend(fontsize=8)

fig.tight_layout()

path = os.path.join(
    OUTDIR,
    "02_measurement_space_Bx_By.png"
)

fig.savefig(
    path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Saved: {path}")


# ============================================================
# PLOT 3
# ΔBx vs ΔBz
# ============================================================

fig, ax = plt.subplots(
    figsize=(8, 7)
)

for df, design, marker in [
    (baseline_condition, "Baseline", "o"),
    (optimized, "Optimized", "^")
]:

    for side, color in [
        ("top", "cornflowerblue"),
        ("bottom", "orangered")
    ]:

        s = df[df["side"] == side]

        ax.scatter(
            s["delta_Bx"],
            s["delta_Bz"],
            s=75,
            marker=marker,
            alpha=0.75,
            color=color,
            label=f"{design} — {side}"
        )

ax.set_xlabel("ΔBx (T)")
ax.set_ylabel("ΔBz (T)")

ax.set_title(
    "Measurement Space: ΔBx vs ΔBz"
)

ax.grid(alpha=0.2)
ax.legend(fontsize=8)

fig.tight_layout()

path = os.path.join(
    OUTDIR,
    "03_measurement_space_Bx_Bz.png"
)

fig.savefig(
    path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Saved: {path}")


# ============================================================
# PLOT 4
# METRIC COMPARISON
# ============================================================

metric_names = [
    "Minimum gap",
    "Centroid separation",
    "Mean cross-side distance"
]

baseline_values = [
    baseline_m["minimum_gap"],
    baseline_m["centroid_separation"],
    baseline_m["mean_cross_distance"]
]

optimized_values = [
    optimized_m["minimum_gap"],
    optimized_m["centroid_separation"],
    optimized_m["mean_cross_distance"]
]

x = np.arange(
    len(metric_names)
)

width = 0.35

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.bar(
    x - width / 2,
    baseline_values,
    width,
    label="Baseline"
)

ax.bar(
    x + width / 2,
    optimized_values,
    width,
    label="Optimized"
)

ax.set_yscale("log")

ax.set_xticks(x)
ax.set_xticklabels(metric_names)

ax.set_ylabel("Measurement-space distance (T)")

ax.set_title(
    "Baseline vs Optimized Measurement-Space Metrics"
)

ax.legend()
ax.grid(axis="y", alpha=0.2, which="both")

fig.tight_layout()

path = os.path.join(
    OUTDIR,
    "04_metric_comparison.png"
)

fig.savefig(
    path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Saved: {path}")


# ============================================================
# PLOT 5
# SEPARATION / SPREAD
# ============================================================

fig, ax = plt.subplots(
    figsize=(7, 6)
)

names = [
    "Baseline",
    "Optimized"
]

values = [
    baseline_m["separation_to_spread"],
    optimized_m["separation_to_spread"]
]

bars = ax.bar(
    names,
    values
)

ax.axhline(
    1.0,
    linestyle="--",
    linewidth=1.5,
    label="ratio = 1"
)

ax.set_ylabel(
    "Centroid separation / within-side spread"
)

ax.set_title(
    "Measurement-Space Separability"
)

ax.grid(
    axis="y",
    alpha=0.2
)

ax.legend()

for bar, value in zip(
    bars,
    values
):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value,
        f"{value:.3f}",
        ha="center",
        va="bottom"
    )

fig.tight_layout()

path = os.path.join(
    OUTDIR,
    "05_separation_spread.png"
)

fig.savefig(
    path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Saved: {path}")


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = pd.DataFrame({

    "metric": [
        "minimum_cross_side_gap",
        "centroid_separation",
        "mean_cross_side_distance",
        "top_within_side_spread",
        "bottom_within_side_spread",
        "separation_to_spread"
    ],

    "baseline": [
        baseline_m["minimum_gap"],
        baseline_m["centroid_separation"],
        baseline_m["mean_cross_distance"],
        baseline_m["top_spread"],
        baseline_m["bottom_spread"],
        baseline_m["separation_to_spread"]
    ],

    "optimized": [
        optimized_m["minimum_gap"],
        optimized_m["centroid_separation"],
        optimized_m["mean_cross_distance"],
        optimized_m["top_spread"],
        optimized_m["bottom_spread"],
        optimized_m["separation_to_spread"]
    ]
})

summary["optimized_over_baseline"] = (
    summary["optimized"]
    /
    np.maximum(
        summary["baseline"],
        1e-15
    )
)

summary_path = os.path.join(
    OUTDIR,
    "comparison_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False
)

print(f"Saved: {summary_path}")


# ============================================================
# COMPACT TEXT OUTPUT
# ============================================================

gap_b = baseline_m["minimum_gap"]
gap_o = optimized_m["minimum_gap"]

sep_b = baseline_m["centroid_separation"]
sep_o = optimized_m["centroid_separation"]

ratio_b = baseline_m["separation_to_spread"]
ratio_o = optimized_m["separation_to_spread"]

print("\n" + "=" * 80)
print("COMPACT RESULT SUMMARY")
print("=" * 80)

print(
    f"Condition: d={OPTIMIZATION_DISPLACEMENT:g} mm, "
    f"tilt={OPTIMIZATION_TILT:g}°"
)

print("\nMINIMUM GAP")
print(f"  baseline  = {gap_b:.6e} T")
print(f"  optimized = {gap_o:.6e} T")
print(f"  factor    = {gap_o / max(gap_b, 1e-15):.4e}x")

print("\nCENTROID SEPARATION")
print(f"  baseline  = {sep_b:.6e} T")
print(f"  optimized = {sep_o:.6e} T")
print(f"  factor    = {sep_o / max(sep_b, 1e-15):.4f}x")

print("\nSEPARATION / SPREAD")
print(f"  baseline  = {ratio_b:.6f}")
print(f"  optimized = {ratio_o:.6f}")
print(f"  change    = {ratio_o - ratio_b:+.6f}")

print("\nWITHIN-SIDE SPREAD")
print(
    f"  baseline TOP    = "
    f"{baseline_m['top_spread']:.6e} T"
)

print(
    f"  baseline BOTTOM = "
    f"{baseline_m['bottom_spread']:.6e} T"
)

print(
    f"  optimized TOP   = "
    f"{optimized_m['top_spread']:.6e} T"
)

print(
    f"  optimized BOTTOM= "
    f"{optimized_m['bottom_spread']:.6e} T"
)

print("\nFIGURES:")
print(
    f"  {os.path.abspath(OUTDIR)}"
)

print("\nDONE.")