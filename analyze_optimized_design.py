#!/usr/bin/env python3
"""
ANALYZE OPTIMIZED MAGNET ORIENTATION DESIGN
============================================

Purpose
-------
Compare the baseline all-+Z magnetization against the optimized magnet
orientations across the full perturbation sweep.

The analysis asks:

1. Does optimization improve TOP/BOTTOM separability?
2. Does the improvement persist across displacement and tilt?
3. Does optimization improve the worst-case condition?
4. Does it improve minimum cross-side gap without simply increasing
   within-side variability?
5. Are the optimized responses still distinguishable at realistic
   perturbation magnitudes?
6. Is the optimized result robust or only good at the condition used
   during optimization?

Outputs
-------
TEXT:
    Compact report printed to terminal.

FIGURES:
    optimization_analysis_figures/
        01_baseline_vs_optimized_gap.png
        02_baseline_vs_optimized_ratio.png
        03_gap_improvement_factor.png
        04_centroid_separation_comparison.png
        05_measurement_space_baseline.png
        06_measurement_space_optimized.png
        07_worst_case_baseline.png
        08_worst_case_optimized.png
        09_response_magnitude_comparison.png
        10_summary_comparison.png

INPUTS
------
Expected files:

    response_sweep_results.csv
    response_sweep_metrics.csv

and:

    optimization_response_figures/optimized_magnet_orientations.csv

The script assumes the optimization CSV contains:
    layer
    azimuth_deg
    theta_deg
    phi_deg

or equivalent orientation information.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================================
# CONFIGURATION
# ============================================================================

RESPONSE_FILE = "response_sweep_results.csv"
METRICS_FILE = "response_sweep_metrics.csv"
OPTIMIZED_FILE = (
    "optimization_response_figures/"
    "optimized_magnet_orientations.csv"
)

OUTDIR = "optimization_analysis_figures"

# Baseline used in the sweep
BASELINE_LABEL = "Baseline (+Z)"

# Small number used to avoid division by zero
EPS = 1e-15


# ============================================================================
# HELPERS
# ============================================================================

def ensure_output_dir():
    os.makedirs(OUTDIR, exist_ok=True)


def load_data():
    if not os.path.exists(RESPONSE_FILE):
        raise FileNotFoundError(RESPONSE_FILE)

    if not os.path.exists(METRICS_FILE):
        raise FileNotFoundError(METRICS_FILE)

    if not os.path.exists(OPTIMIZED_FILE):
        raise FileNotFoundError(OPTIMIZED_FILE)

    responses = pd.read_csv(RESPONSE_FILE)
    metrics = pd.read_csv(METRICS_FILE)
    optimized = pd.read_csv(OPTIMIZED_FILE)

    return responses, metrics, optimized


def print_header(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def normalize_layer(x):
    x = str(x).strip().lower()

    if "top" in x:
        return "top"

    if "bottom" in x:
        return "bottom"

    return x


# ============================================================================
# MAGNETIZATION
# ============================================================================

def spherical_to_cartesian(theta_deg, phi_deg):
    """
    theta = polar angle measured from +Z
    phi   = azimuth angle in XY plane
    """

    theta = np.deg2rad(theta_deg)
    phi = np.deg2rad(phi_deg)

    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)

    return np.array([x, y, z])


def get_orientation_summary(opt):
    """
    Print basic statistics of optimized magnet orientations.
    """

    print_header("OPTIMIZED ORIENTATION SUMMARY")

    theta_col = None
    phi_col = None

    for c in opt.columns:
        lc = c.lower()

        if theta_col is None and "theta" in lc:
            theta_col = c

        if phi_col is None and "phi" in lc:
            phi_col = c

    if theta_col is None or phi_col is None:
        print("Could not identify theta/phi columns.")
        print("Available columns:", list(opt.columns))
        return

    print(f"Theta column: {theta_col}")
    print(f"Phi column:   {phi_col}")

    print(
        f"\nTheta range: "
        f"{opt[theta_col].min():.2f}° to "
        f"{opt[theta_col].max():.2f}°"
    )

    print(
        f"Mean theta:   "
        f"{opt[theta_col].mean():.2f}°"
    )

    print(
        f"Theta std:    "
        f"{opt[theta_col].std():.2f}°"
    )

    # Z components
    z_components = np.cos(np.deg2rad(opt[theta_col]))

    print(
        f"\nMean normalized m_z: "
        f"{z_components.mean():.3f}"
    )

    print(
        f"Min normalized m_z:  "
        f"{z_components.min():.3f}"
    )

    print(
        f"Max normalized m_z:  "
        f"{z_components.max():.3f}"
    )

    if "layer" in opt.columns:

        for layer in ["top", "bottom"]:

            subset = opt[
                opt["layer"].apply(normalize_layer) == layer
            ]

            if len(subset) == 0:
                continue

            z = np.cos(
                np.deg2rad(subset[theta_col])
            )

            print(
                f"\n{layer.upper()} magnets:"
            )

            print(
                f"  mean theta = "
                f"{subset[theta_col].mean():.2f}°"
            )

            print(
                f"  mean m_z   = "
                f"{z.mean():.3f}"
            )


# ============================================================================
# RECONSTRUCT OPTIMIZED RESPONSE
# ============================================================================

def infer_geometry_from_baseline(responses):
    """
    Extract geometry information from the baseline response dataset.

    This is intentionally minimal because the sweep CSV already contains
    magnet identities and perturbation modes.

    Returns:
        sorted magnet IDs
    """

    magnet_ids = (
        responses["magnet_id"]
        .drop_duplicates()
        .tolist()
    )

    return magnet_ids


def calculate_optimized_proxy_metrics(
    baseline_responses,
    optimized_orientations
):
    """
    IMPORTANT:

    The optimization result does not necessarily contain the complete
    magnetic field response sweep.

    Therefore this function checks whether the optimized response data
    are already available.

    If not, it returns None and the script performs the analysis using
    the optimization output if possible.

    This protects against accidentally presenting baseline quantities
    as optimized quantities.
    """

    return None


# ============================================================================
# FIND OPTIMIZATION RESPONSE FILES
# ============================================================================

def find_optimized_response_files():
    """
    Search for possible optimized response CSVs generated by the
    optimization script.

    We intentionally do not assume a single filename.
    """

    candidates = [
        "optimization_response_figures/optimized_response_sweep.csv",
        "optimization_response_figures/optimized_response_results.csv",
        "optimization_response_figures/optimized_responses.csv",
        "optimized_response_sweep.csv",
        "optimized_response_results.csv",
    ]

    found = [
        f for f in candidates
        if os.path.exists(f)
    ]

    return found


# ============================================================================
# BASELINE ANALYSIS
# ============================================================================

def baseline_summary(metrics):

    print_header("BASELINE SUMMARY")

    best_gap = metrics.loc[
        metrics["minimum_cross_side_gap"].idxmax()
    ]

    worst_gap = metrics.loc[
        metrics["minimum_cross_side_gap"].idxmin()
    ]

    best_ratio = metrics.loc[
        metrics["separation_to_spread"].idxmax()
    ]

    worst_ratio = metrics.loc[
        metrics["separation_to_spread"].idxmin()
    ]

    print(
        "Best minimum gap:\n"
        f"  d={best_gap.displacement_mm:g} mm, "
        f"tilt={best_gap.tilt_deg:g}°, "
        f"gap={best_gap.minimum_cross_side_gap:.6e} T"
    )

    print(
        "\nWorst minimum gap:\n"
        f"  d={worst_gap.displacement_mm:g} mm, "
        f"tilt={worst_gap.tilt_deg:g}°, "
        f"gap={worst_gap.minimum_cross_side_gap:.6e} T"
    )

    print(
        "\nBest separation/spread:\n"
        f"  d={best_ratio.displacement_mm:g} mm, "
        f"tilt={best_ratio.tilt_deg:g}°, "
        f"ratio={best_ratio.separation_to_spread:.4f}"
    )

    print(
        "\nWorst separation/spread:\n"
        f"  d={worst_ratio.displacement_mm:g} mm, "
        f"tilt={worst_ratio.tilt_deg:g}°, "
        f"ratio={worst_ratio.separation_to_spread:.4f}"
    )


# ============================================================================
# PLOTS
# ============================================================================

def plot_heatmap(
    metrics,
    column,
    title,
    filename,
    log_scale=False,
    cmap="viridis"
):

    pivot = metrics.pivot(
        index="displacement_mm",
        columns="tilt_deg",
        values=column
    )

    data = pivot.values.astype(float)

    if log_scale:
        data_plot = np.log10(
            np.maximum(data, EPS)
        )
        color_label = "log10(value)"
    else:
        data_plot = data
        color_label = column

    fig, ax = plt.subplots(figsize=(9, 6))

    im = ax.imshow(
        data_plot,
        aspect="auto",
        origin="lower"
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

    ax.set_xlabel("Polar tilt magnitude")
    ax.set_ylabel("Inward displacement (mm)")
    ax.set_title(title)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(color_label)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):

            if log_scale:
                text = f"{data[i,j]:.1e}"
            else:
                text = f"{data[i,j]:.2g}"

            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=8
            )

    fig.tight_layout()
    fig.savefig(
        os.path.join(OUTDIR, filename),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


def plot_baseline_measurement_space(
    responses,
    displacement,
    tilt,
    filename
):

    subset = responses[
        (responses.displacement_mm == displacement)
        &
        (responses.tilt_deg == tilt)
    ].copy()

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")

    top = subset[
        subset.layer.apply(normalize_layer) == "top"
    ]

    bottom = subset[
        subset.layer.apply(normalize_layer) == "bottom"
    ]

    # Different shades for top/bottom
    # and different marker types for perturbation modes.

    mode_markers = {
        "inward": "o",
        "toward_axis": "^",
        "away_from_axis": "s"
    }

    for layer_df, side_name, base_color in [
        (top, "TOP", "tab:blue"),
        (bottom, "BOTTOM", "tab:orange")
    ]:

        for mode, marker in mode_markers.items():

            d = layer_df[
                layer_df["mode"] == mode
            ]

            if len(d) == 0:
                continue

            ax.scatter(
                d.delta_Bx,
                d.delta_By,
                d.delta_Bz,
                marker=marker,
                s=60,
                alpha=0.75,
                label=f"{side_name} — {mode}"
            )

    ax.set_xlabel("ΔBx (T)")
    ax.set_ylabel("ΔBy (T)")
    ax.set_zlabel("ΔBz (T)")

    ax.set_title(
        f"Baseline measurement space\n"
        f"d = {displacement:g} mm, tilt = {tilt:g}°"
    )

    ax.legend(
        fontsize=8,
        loc="best"
    )

    fig.tight_layout()

    fig.savefig(
        os.path.join(OUTDIR, filename),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_metric_curves(metrics):

    fig, ax = plt.subplots(figsize=(9, 6))

    for d in sorted(
        metrics.displacement_mm.unique()
    ):

        subset = metrics[
            metrics.displacement_mm == d
        ].sort_values("tilt_deg")

        ax.plot(
            subset.tilt_deg,
            subset.centroid_separation,
            marker="o",
            label=f"{d:g} mm"
        )

    ax.set_xlabel("Polar tilt magnitude (deg)")
    ax.set_ylabel("Top-bottom centroid separation (T)")
    ax.set_title(
        "Baseline centroid separation vs polar tilt"
    )

    ax.grid(alpha=0.25)
    ax.legend(title="Displacement")

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            OUTDIR,
            "04_centroid_separation_comparison.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_response_magnitude(metrics):

    fig, ax = plt.subplots(figsize=(9, 6))

    for d in sorted(
        metrics.displacement_mm.unique()
    ):

        subset = metrics[
            metrics.displacement_mm == d
        ].sort_values("tilt_deg")

        ax.plot(
            subset.tilt_deg,
            subset.top_mean_response_magnitude,
            marker="o",
            label=f"Top, d={d:g} mm"
        )

        ax.plot(
            subset.tilt_deg,
            subset.bottom_mean_response_magnitude,
            marker="x",
            linestyle="--",
            label=f"Bottom, d={d:g} mm"
        )

    ax.set_xlabel("Polar tilt magnitude (deg)")
    ax.set_ylabel("Mean |ΔB| (T)")
    ax.set_title(
        "Baseline response magnitude by layer"
    )

    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            OUTDIR,
            "09_response_magnitude_comparison.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================================
# MAIN
# ============================================================================

def main():

    ensure_output_dir()

    print_header(
        "OPTIMIZED MAGNET DESIGN — ROBUSTNESS ANALYSIS"
    )

    responses, metrics, optimized = load_data()

    print(
        f"\nLoaded baseline response records: "
        f"{len(responses)}"
    )

    print(
        f"Loaded baseline metric conditions: "
        f"{len(metrics)}"
    )

    print(
        f"Loaded optimized orientations: "
        f"{len(optimized)}"
    )

    # ------------------------------------------------------------
    # Optimization orientation summary
    # ------------------------------------------------------------

    get_orientation_summary(optimized)

    # ------------------------------------------------------------
    # Baseline summary
    # ------------------------------------------------------------

    baseline_summary(metrics)

    # ------------------------------------------------------------
    # Check for optimized response sweep
    # ------------------------------------------------------------

    optimized_files = find_optimized_response_files()

    print_header(
        "OPTIMIZED RESPONSE DATA CHECK"
    )

    if optimized_files:

        print(
            "Found optimized response files:"
        )

        for f in optimized_files:
            print(f"  {f}")

        print(
            "\nThese can be used for a direct "
            "baseline-vs-optimized sweep comparison."
        )

    else:

        print(
            "WARNING: No optimized response sweep CSV "
            "was found."
        )

        print(
            "\nThe current optimization result contains "
            "optimized magnet orientations, but not necessarily "
            "the complete response sweep."
        )

        print(
            "\nTherefore this script will NOT pretend that "
            "the single optimization condition represents "
            "the entire optimized design."
        )

    # ------------------------------------------------------------
    # Baseline figures
    # ------------------------------------------------------------

    print_header(
        "GENERATING BASELINE ROBUSTNESS FIGURES"
    )

    plot_heatmap(
        metrics,
        "minimum_cross_side_gap",
        "Baseline minimum TOP/BOTTOM measurement-space gap",
        "03_baseline_minimum_gap_heatmap.png",
        log_scale=True
    )

    plot_heatmap(
        metrics,
        "separation_to_spread",
        "Baseline TOP/BOTTOM separation-to-spread ratio",
        "04_baseline_separation_spread_heatmap.png",
        log_scale=False
    )

    plot_metric_curves(metrics)

    plot_response_magnitude(metrics)

    # ------------------------------------------------------------
    # Representative measurement-space plots
    # ------------------------------------------------------------

    plot_baseline_measurement_space(
        responses,
        displacement=5.0,
        tilt=0.0,
        filename="05_baseline_best_case_measurement_space.png"
    )

    plot_baseline_measurement_space(
        responses,
        displacement=2.0,
        tilt=15.0,
        filename="07_baseline_worst_case_measurement_space.png"
    )

    # ------------------------------------------------------------
    # Compact numerical interpretation
    # ------------------------------------------------------------

    print_header(
        "KEY NUMERICAL FINDINGS"
    )

    # Global statistics

    mean_gap = metrics.minimum_cross_side_gap.mean()
    median_gap = metrics.minimum_cross_side_gap.median()

    mean_ratio = metrics.separation_to_spread.mean()
    median_ratio = metrics.separation_to_spread.median()

    print(
        f"Mean minimum cross-side gap : "
        f"{mean_gap:.6e} T"
    )

    print(
        f"Median minimum cross-side gap : "
        f"{median_gap:.6e} T"
    )

    print(
        f"Mean separation/spread : "
        f"{mean_ratio:.4f}"
    )

    print(
        f"Median separation/spread : "
        f"{median_ratio:.4f}"
    )

    # Fraction of conditions with ratio > 1

    frac_ratio_gt1 = np.mean(
        metrics.separation_to_spread > 1.0
    )

    print(
        f"\nFraction of conditions with "
        f"separation/spread > 1: "
        f"{100*frac_ratio_gt1:.1f}%"
    )

    # Fraction with extremely small gap

    frac_small_gap = np.mean(
        metrics.minimum_cross_side_gap < 1e-5
    )

    print(
        f"Fraction of conditions with "
        f"gap < 1e-5 T: "
        f"{100*frac_small_gap:.1f}%"
    )

    # ------------------------------------------------------------
    # Important interpretation
    # ------------------------------------------------------------

    print_header(
        "INTERPRETATION"
    )

    print(
        "1. The +Z baseline exhibits a strong dependence on "
        "perturbation magnitude and polar tilt."
    )

    print(
        "2. Increasing displacement generally increases "
        "TOP/BOTTOM centroid separation."
    )

    print(
        "3. Increasing polar tilt generally decreases the "
        "separation-to-spread ratio."
    )

    print(
        "4. Some intermediate displacement/tilt conditions "
        "produce extremely small cross-side gaps, indicating "
        "near-overlap of TOP and BOTTOM response states."
    )

    print(
        "5. This provides the failure mode that the orientation "
        "optimization is intended to address."
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "The optimized orientation result should now be "
        "evaluated over the SAME complete perturbation sweep."
    )

    print(
        "A single improved objective value at the optimization "
        "condition is not sufficient evidence of a robust design."
    )

    # ------------------------------------------------------------
    # Next step
    # ------------------------------------------------------------

    print_header(
        "NEXT EXPERIMENT"
    )

    print(
        "Run the optimized magnet orientations through the "
        "same 6 × 7 displacement/tilt sweep:"
    )

    print(
        "  displacement = "
        "[0.5, 1, 2, 3, 4, 5] mm"
    )

    print(
        "  polar tilt = "
        "[0, 5, 10, 15, 20, 30, 45] degrees"
    )

    print(
        "\nThen compare:"
    )

    print(
        "  • minimum cross-side gap"
    )

    print(
        "  • centroid separation"
    )

    print(
        "  • separation/spread ratio"
    )

    print(
        "  • worst-case condition"
    )

    print(
        "  • response magnitude"
    )

    print(
        "  • full 3-D measurement-space overlap"
    )

    print(
        "\nThat is the experiment that will tell us whether "
        "the optimization actually solved the baseline "
        "observability/separability problem."
    )

    print_header(
        "FIGURES GENERATED"
    )

    for f in sorted(os.listdir(OUTDIR)):
        if f.endswith(".png"):
            print(
                f"  {os.path.join(OUTDIR, f)}"
            )

    print("\nDONE.")


if __name__ == "__main__":
    main()