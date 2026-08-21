#!/usr/bin/env python3

"""
OPTIMIZATION OF MAGNETIZATION ORIENTATIONS FOR
TOP/BOTTOM MEASUREMENT-SPACE SEPARABILITY

Proof-of-concept experiment:
    d = 2 mm inward displacement
    polar tilt = 15 degrees

Baseline:
    all magnets magnetized +Z

Optimization:
    optimize theta_i, phi_i for every magnet

Perturbations for EACH magnet:
    1. inward displacement only
    2. inward displacement + polar tilt toward center axis
    3. inward displacement + polar tilt away from center axis

Objective:
    maximize the minimum Euclidean distance between
    any top response and any bottom response in ΔB-space.

IMPORTANT:
    "toward_axis" means the magnetization vector is tilted
    radially inward toward the cylinder center axis.

    "away_from_axis" means the magnetization vector is tilted
    radially outward away from the cylinder center axis.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import differential_evolution
import magpylib as magpy


# =============================================================================
# PARAMETERS
# =============================================================================

MAGNETS_PER_LAYER = 6
TOTAL_MAGNETS = 12

RING_RADIUS_MM = 14.0
LAYER_SPACING_MM = 20.0

SENSOR_POSITION_MM = np.array([12.0, 0.0, 0.0])

MAGNET_DIAMETER_MM = 5.0
MAGNET_HEIGHT_MM = 4.5

MAGNETIZATION = 1.0e6  # A/m

# The known baseline failure condition
TEST_DISPLACEMENT_MM = 2.0
TEST_TILT_DEG = 15.0

# Differential evolution settings
POP_SIZE = 12
MAX_ITER = 150
SEED = 42
TOL = 1e-7
POLISH = True

OUTPUT_DIR = "optimization_response_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# GEOMETRY
# =============================================================================

def create_magnet_positions():
    """
    Create 6 magnets in the top layer and 6 in the bottom layer.

    Top:
        z = +10 mm

    Bottom:
        z = -10 mm

    Magnets are evenly distributed around a ring.
    """

    positions = []

    z_top = +LAYER_SPACING_MM / 2.0
    z_bottom = -LAYER_SPACING_MM / 2.0

    for layer, z in [("top", z_top), ("bottom", z_bottom)]:

        for i in range(MAGNETS_PER_LAYER):

            azimuth_deg = i * 360.0 / MAGNETS_PER_LAYER
            azimuth_rad = np.deg2rad(azimuth_deg)

            x = RING_RADIUS_MM * np.cos(azimuth_rad)
            y = RING_RADIUS_MM * np.sin(azimuth_rad)

            positions.append({
                "magnet_id": len(positions),
                "layer": layer,
                "layer_index": i,
                "azimuth_deg": azimuth_deg,
                "position": np.array([x, y, z], dtype=float)
            })

    return positions


MAGNET_POSITIONS = create_magnet_positions()


# =============================================================================
# MAGNETIZATION VECTOR
# =============================================================================

def orientation_to_vector(theta_deg, phi_deg):
    """
    Convert spherical orientation angles to magnetization vector.

    theta:
        polar angle measured from +Z.

    phi:
        azimuth angle in XY plane.

    Magnitude is fixed.
    """

    theta = np.deg2rad(theta_deg)
    phi = np.deg2rad(phi_deg)

    return MAGNETIZATION * np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta)
    ])


def radial_unit_vector(position):
    """
    Radial direction from cylinder axis to magnet.
    """

    r = np.array([position[0], position[1], 0.0], dtype=float)

    norm = np.linalg.norm(r)

    if norm < 1e-12:
        raise ValueError("Magnet lies on center axis.")

    return r / norm


# =============================================================================
# PERTURBATION GEOMETRY
# =============================================================================

def rotate_vector_about_axis(vector, axis, angle_rad):
    """
    Rodrigues rotation formula.
    """

    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)

    vector = np.asarray(vector, dtype=float)

    return (
        vector * np.cos(angle_rad)
        + np.cross(axis, vector) * np.sin(angle_rad)
        + axis * np.dot(axis, vector) * (1.0 - np.cos(angle_rad))
    )


def perturb_magnet(
    magnet_index,
    nominal_position,
    nominal_magnetization,
    displacement_mm,
    tilt_deg,
    mode
):
    """
    Apply one perturbation to one magnet.

    Modes:

        inward:
            radial inward displacement, no tilt

        toward_axis:
            radial inward displacement +
            dipole tilted radially toward cylinder axis

        away_from_axis:
            radial inward displacement +
            dipole tilted radially away from cylinder axis

    The rotation axis is tangential to the ring.
    """

    position = nominal_position.copy()
    magnetization = nominal_magnetization.copy()

    radial_out = radial_unit_vector(nominal_position)

    # Inward displacement
    position = position - displacement_mm * radial_out

    if mode == "inward":
        return position, magnetization

    if mode not in ["toward_axis", "away_from_axis"]:
        raise ValueError(f"Unknown perturbation mode: {mode}")

    # Tangential axis.
    # This axis is perpendicular to both radial direction and Z.
    z_axis = np.array([0.0, 0.0, 1.0])

    tangent = np.cross(z_axis, radial_out)
    tangent = tangent / np.linalg.norm(tangent)

    angle_rad = np.deg2rad(tilt_deg)

    # For a +Z magnet:
    #
    # toward_axis:
    #     rotate +Z toward radial inward direction (-radial_out)
    #
    # away_from_axis:
    #     rotate +Z toward radial outward direction (+radial_out)
    #
    if mode == "toward_axis":
        rotation_angle = +angle_rad
    else:
        rotation_angle = -angle_rad

    magnetization = rotate_vector_about_axis(
        magnetization,
        tangent,
        rotation_angle
    )

    return position, magnetization


# =============================================================================
# MAGNETIC FIELD
# =============================================================================

def create_magnet(position, magnetization):
    """
    Create Magpylib cylinder magnet.
    """

    return magpy.magnet.Cylinder(
        magnetization=magnetization,
        dimension=(MAGNET_DIAMETER_MM, MAGNET_HEIGHT_MM),
        position=position
    )


def calculate_total_field(orientations):
    """
    Calculate nominal total magnetic field.

    orientations shape:
        (12, 2)

    columns:
        theta, phi
    """

    collection = []

    for i, info in enumerate(MAGNET_POSITIONS):

        theta = orientations[i, 0]
        phi = orientations[i, 1]

        m = orientation_to_vector(theta, phi)

        magnet = create_magnet(
            info["position"],
            m
        )

        collection.append(magnet)

    field = magpy.getB(
        collection,
        SENSOR_POSITION_MM
    )

    field = np.asarray(field, dtype=float)

    if field.ndim == 2:
        field = np.sum(field, axis=0)

    return field


def calculate_perturbed_field(
    orientations,
    magnet_index,
    displacement_mm,
    tilt_deg,
    mode
):
    """
    Calculate total field after perturbing ONE magnet.
    """

    collection = []

    for i, info in enumerate(MAGNET_POSITIONS):

        theta = orientations[i, 0]
        phi = orientations[i, 1]

        nominal_m = orientation_to_vector(theta, phi)

        if i == magnet_index:

            position, magnetization = perturb_magnet(
                i,
                info["position"],
                nominal_m,
                displacement_mm,
                tilt_deg,
                mode
            )

        else:

            position = info["position"]
            magnetization = nominal_m

        magnet = create_magnet(
            position,
            magnetization
        )

        collection.append(magnet)

    field = magpy.getB(
        collection,
        SENSOR_POSITION_MM
    )

    field = np.asarray(field, dtype=float)

    if field.ndim == 2:
        field = np.sum(field, axis=0)

    return field


# =============================================================================
# RESPONSE DATA
# =============================================================================

MODES = [
    "inward",
    "toward_axis",
    "away_from_axis"
]


def calculate_responses(orientations):
    """
    Calculate all 36 perturbation responses.
    """

    nominal_field = calculate_total_field(orientations)

    records = []

    for i, info in enumerate(MAGNET_POSITIONS):

        for mode in MODES:

            perturbed_field = calculate_perturbed_field(
                orientations,
                i,
                TEST_DISPLACEMENT_MM,
                TEST_TILT_DEG,
                mode
            )

            delta_B = perturbed_field - nominal_field

            records.append({
                "magnet_id": i,
                "layer": info["layer"],
                "layer_index": info["layer_index"],
                "azimuth_deg": info["azimuth_deg"],
                "mode": mode,
                "delta_Bx": delta_B[0],
                "delta_By": delta_B[1],
                "delta_Bz": delta_B[2],
                "delta_B_mag": np.linalg.norm(delta_B)
            })

    return nominal_field, pd.DataFrame(records)


# =============================================================================
# OBJECTIVE
# =============================================================================

def calculate_metrics(response_df):
    """
    Calculate top/bottom measurement-space metrics.
    """

    top = response_df[response_df["layer"] == "top"]

    bottom = response_df[response_df["layer"] == "bottom"]

    top_vectors = top[
        ["delta_Bx", "delta_By", "delta_Bz"]
    ].values

    bottom_vectors = bottom[
        ["delta_Bx", "delta_By", "delta_Bz"]
    ].values

    # Pairwise top-bottom distances
    differences = (
        top_vectors[:, None, :]
        -
        bottom_vectors[None, :, :]
    )

    distances = np.linalg.norm(
        differences,
        axis=2
    )

    minimum_gap = np.min(distances)
    mean_cross_distance = np.mean(distances)

    top_centroid = np.mean(top_vectors, axis=0)
    bottom_centroid = np.mean(bottom_vectors, axis=0)

    centroid_separation = np.linalg.norm(
        top_centroid - bottom_centroid
    )

    top_spread = np.sqrt(
        np.mean(
            np.sum(
                (top_vectors - top_centroid) ** 2,
                axis=1
            )
        )
    )

    bottom_spread = np.sqrt(
        np.mean(
            np.sum(
                (bottom_vectors - bottom_centroid) ** 2,
                axis=1
            )
        )
    )

    mean_spread = 0.5 * (top_spread + bottom_spread)

    separation_to_spread = (
        centroid_separation / mean_spread
        if mean_spread > 0
        else np.inf
    )

    return {
        "minimum_cross_side_gap": minimum_gap,
        "mean_cross_side_distance": mean_cross_distance,
        "centroid_separation": centroid_separation,
        "top_within_side_spread": top_spread,
        "bottom_within_side_spread": bottom_spread,
        "separation_to_spread": separation_to_spread,
        "top_mean_response": top["delta_B_mag"].mean(),
        "bottom_mean_response": bottom["delta_B_mag"].mean(),
        "top_max_response": top["delta_B_mag"].max(),
        "bottom_max_response": bottom["delta_B_mag"].max()
    }


# =============================================================================
# OPTIMIZATION OBJECTIVE
# =============================================================================

evaluation_counter = 0


def objective(x):
    """
    Objective for differential evolution.

    x contains:

        theta_0, phi_0,
        theta_1, phi_1,
        ...
        theta_11, phi_11

    We minimize negative minimum separation.
    """

    global evaluation_counter

    evaluation_counter += 1

    if evaluation_counter % 50 == 0:
        print(
            f"  Evaluation {evaluation_counter}"
        )

    orientations = x.reshape(
        TOTAL_MAGNETS,
        2
    )

    try:

        _, response_df = calculate_responses(
            orientations
        )

        metrics = calculate_metrics(
            response_df
        )

        minimum_gap = metrics[
            "minimum_cross_side_gap"
        ]

        # Maximize minimum gap
        return -minimum_gap

    except Exception as e:

        print(
            "Objective evaluation failed:",
            repr(e)
        )

        return 1e6


# =============================================================================
# BASELINE
# =============================================================================

def create_baseline_orientations():
    """
    All magnets +Z.

    theta = 0
    phi is irrelevant at theta=0.
    """

    orientations = np.zeros(
        (TOTAL_MAGNETS, 2)
    )

    orientations[:, 0] = 0.0
    orientations[:, 1] = 0.0

    return orientations


# =============================================================================
# PRINT RESULTS
# =============================================================================

def print_metrics(label, nominal_field, response_df):

    metrics = calculate_metrics(response_df)

    print()
    print("=" * 80)
    print(label)
    print("=" * 80)

    print()
    print("Nominal field:")
    print(
        f"  Bx = {nominal_field[0]: .8e} T"
    )
    print(
        f"  By = {nominal_field[1]: .8e} T"
    )
    print(
        f"  Bz = {nominal_field[2]: .8e} T"
    )
    print(
        f"  |B| = {np.linalg.norm(nominal_field): .8e} T"
    )

    print()
    print("Measurement-space metrics:")

    print(
        f"  Minimum cross-side gap     = "
        f"{metrics['minimum_cross_side_gap']:.8e} T"
    )

    print(
        f"  Mean cross-side distance   = "
        f"{metrics['mean_cross_side_distance']:.8e} T"
    )

    print(
        f"  Centroid separation        = "
        f"{metrics['centroid_separation']:.8e} T"
    )

    print(
        f"  Top within-side spread     = "
        f"{metrics['top_within_side_spread']:.8e} T"
    )

    print(
        f"  Bottom within-side spread  = "
        f"{metrics['bottom_within_side_spread']:.8e} T"
    )

    print(
        f"  Separation / spread       = "
        f"{metrics['separation_to_spread']:.4f}"
    )

    print(
        f"  Top mean response          = "
        f"{metrics['top_mean_response']:.8e} T"
    )

    print(
        f"  Bottom mean response       = "
        f"{metrics['bottom_mean_response']:.8e} T"
    )

    return metrics


# =============================================================================
# 3-D VISUALIZATION
# =============================================================================

def plot_measurement_space(
    baseline_df,
    optimized_df
):
    """
    Compare baseline and optimized response clouds.

    Top:
        blue shades

    Bottom:
        purple shades

    Different perturbation modes:
        different markers
    """

    fig = plt.figure(
        figsize=(14, 7)
    )

    ax1 = fig.add_subplot(
        121,
        projection="3d"
    )

    ax2 = fig.add_subplot(
        122,
        projection="3d"
    )

    mode_markers = {
        "inward": "o",
        "toward_axis": "^",
        "away_from_axis": "s"
    }

    # Slightly different shades for modes
    top_colors = {
        "inward": "#2c7fb8",
        "toward_axis": "#41b6c4",
        "away_from_axis": "#7fcdbb"
    }

    bottom_colors = {
        "inward": "#6a51a3",
        "toward_axis": "#9e9ac8",
        "away_from_axis": "#dadaeb"
    }

    for ax, df, title in [
        (
            ax1,
            baseline_df,
            "Baseline: all magnets +Z"
        ),
        (
            ax2,
            optimized_df,
            "Optimized magnet orientations"
        )
    ]:

        for layer, color_dict in [
            ("top", top_colors),
            ("bottom", bottom_colors)
        ]:

            layer_df = df[
                df["layer"] == layer
            ]

            for mode in MODES:

                subset = layer_df[
                    layer_df["mode"] == mode
                ]

                ax.scatter(
                    subset["delta_Bx"] * 1e3,
                    subset["delta_By"] * 1e3,
                    subset["delta_Bz"] * 1e3,
                    s=55,
                    marker=mode_markers[mode],
                    color=color_dict[mode],
                    alpha=0.85,
                    label=f"{layer} / {mode}"
                )

            # Centroid
            vectors = layer_df[
                ["delta_Bx", "delta_By", "delta_Bz"]
            ].values

            centroid = np.mean(
                vectors,
                axis=0
            )

            ax.scatter(
                centroid[0] * 1e3,
                centroid[1] * 1e3,
                centroid[2] * 1e3,
                s=220,
                marker="X",
                edgecolor="black",
                linewidth=1.5,
                color=(
                    "#08519c"
                    if layer == "top"
                    else "#54278f"
                ),
                label=f"{layer} centroid"
            )

        ax.set_xlabel(
            r"$\Delta B_x$ [mT]"
        )

        ax.set_ylabel(
            r"$\Delta B_y$ [mT]"
        )

        ax.set_zlabel(
            r"$\Delta B_z$ [mT]"
        )

        ax.set_title(title)

        ax.legend(
            fontsize=7,
            loc="best"
        )

    plt.tight_layout()

    path = os.path.join(
        OUTPUT_DIR,
        "baseline_vs_optimized_measurement_space.png"
    )

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print()
    print("Saved:")
    print(f"  {path}")


# =============================================================================
# SAVE OPTIMIZED ORIENTATIONS
# =============================================================================

def save_orientations(orientations):

    records = []

    for i, info in enumerate(
        MAGNET_POSITIONS
    ):

        theta = orientations[i, 0]
        phi = orientations[i, 1]

        m = orientation_to_vector(
            theta,
            phi
        )

        records.append({
            "magnet_id": i,
            "layer": info["layer"],
            "layer_index": info["layer_index"],
            "azimuth_deg": info["azimuth_deg"],
            "theta_deg": theta,
            "phi_deg": phi,
            "mx_A_per_m": m[0],
            "my_A_per_m": m[1],
            "mz_A_per_m": m[2]
        })

    df = pd.DataFrame(records)

    path = os.path.join(
        OUTPUT_DIR,
        "optimized_magnet_orientations.csv"
    )

    df.to_csv(
        path,
        index=False
    )

    print()
    print("Saved optimized orientations:")
    print(f"  {path}")

    return df


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 80)
    print("MAGNETIZATION ORIENTATION OPTIMIZATION")
    print("=" * 80)

    print()
    print("PURPOSE")
    print("-------")
    print(
        "Test whether changing only magnet orientations can "
        "remove the known top/bottom response ambiguity."
    )

    print()
    print("TEST CONDITION")
    print("--------------")
    print(
        f"Inward displacement : "
        f"{TEST_DISPLACEMENT_MM:.1f} mm"
    )
    print(
        f"Polar tilt          : "
        f"{TEST_TILT_DEG:.1f} deg"
    )

    print()
    print("GEOMETRY")
    print("--------")
    print(
        f"Magnets per layer   : "
        f"{MAGNETS_PER_LAYER}"
    )
    print(
        f"Total magnets       : "
        f"{TOTAL_MAGNETS}"
    )
    print(
        f"Ring radius         : "
        f"{RING_RADIUS_MM:.2f} mm"
    )
    print(
        f"Layer spacing       : "
        f"{LAYER_SPACING_MM:.2f} mm"
    )
    print(
        f"Sensor              : "
        f"{SENSOR_POSITION_MM}"
    )

    # -------------------------------------------------------------------------
    # Baseline
    # -------------------------------------------------------------------------

    print()
    print("=" * 80)
    print("1. BASELINE")
    print("=" * 80)

    baseline_orientations = (
        create_baseline_orientations()
    )

    print(
        "All 12 magnets have +Z magnetization."
    )

    baseline_nominal, baseline_df = (
        calculate_responses(
            baseline_orientations
        )
    )

    baseline_metrics = print_metrics(
        "BASELINE RESULTS",
        baseline_nominal,
        baseline_df
    )

    # -------------------------------------------------------------------------
    # Optimization
    # -------------------------------------------------------------------------

    print()
    print("=" * 80)
    print("2. OPTIMIZATION")
    print("=" * 80)

    print()
    print(
        "Objective:"
    )

    print(
        "  maximize minimum cross-side "
        "distance in measurement space"
    )

    print()
    print(
        "Number of design variables:"
    )

    print(
        f"  {TOTAL_MAGNETS * 2}"
    )

    print()
    print(
        "Differential evolution:"
    )

    print(
        f"  population size = {POP_SIZE}"
    )

    print(
        f"  max iterations  = {MAX_ITER}"
    )

    print(
        f"  seed             = {SEED}"
    )

    # Bounds
    #
    # theta:
    #     0 to 180 degrees
    #
    # phi:
    #     -180 to +180 degrees
    #
    bounds = []

    for _ in range(TOTAL_MAGNETS):

        bounds.append(
            (0.0, 180.0)
        )

        bounds.append(
            (-180.0, 180.0)
        )

    global evaluation_counter
    evaluation_counter = 0

    print()
    print("Starting differential evolution...")
    print()

    result = differential_evolution(
        objective,
        bounds=bounds,
        strategy="best1bin",
        maxiter=MAX_ITER,
        popsize=POP_SIZE,
        tol=TOL,
        mutation=(0.5, 1.0),
        recombination=0.7,
        seed=SEED,
        polish=POLISH,
        workers=1,
        updating="immediate",
        disp=True
    )

    print()
    print("=" * 80)
    print("OPTIMIZATION COMPLETE")
    print("=" * 80)

    print()
    print(
        f"Optimizer success : {result.success}"
    )

    print(
        f"Message            : {result.message}"
    )

    print(
        f"Evaluations        : {result.nfev}"
    )

    print(
        f"Best objective     : {result.fun:.8e}"
    )

    optimized_orientations = (
        result.x.reshape(
            TOTAL_MAGNETS,
            2
        )
    )

    # -------------------------------------------------------------------------
    # Optimized results
    # -------------------------------------------------------------------------

    optimized_nominal, optimized_df = (
        calculate_responses(
            optimized_orientations
        )
    )

    optimized_metrics = print_metrics(
        "OPTIMIZED RESULTS",
        optimized_nominal,
        optimized_df
    )

    # -------------------------------------------------------------------------
    # Improvement
    # -------------------------------------------------------------------------

    baseline_gap = (
        baseline_metrics[
            "minimum_cross_side_gap"
        ]
    )

    optimized_gap = (
        optimized_metrics[
            "minimum_cross_side_gap"
        ]
    )

    baseline_ratio = (
        baseline_metrics[
            "separation_to_spread"
        ]
    )

    optimized_ratio = (
        optimized_metrics[
            "separation_to_spread"
        ]
    )

    print()
    print("=" * 80)
    print("BASELINE VS OPTIMIZED")
    print("=" * 80)

    print()
    print(
        f"Minimum cross-side gap:"
    )

    print(
        f"  Baseline  : "
        f"{baseline_gap:.8e} T"
    )

    print(
        f"  Optimized : "
        f"{optimized_gap:.8e} T"
    )

    print(
        f"  Improvement factor : "
        f"{optimized_gap / max(baseline_gap, 1e-30):.3e}"
    )

    print()
    print(
        f"Separation / spread:"
    )

    print(
        f"  Baseline  : "
        f"{baseline_ratio:.6f}"
    )

    print(
        f"  Optimized : "
        f"{optimized_ratio:.6f}"
    )

    # -------------------------------------------------------------------------
    # Print orientations
    # -------------------------------------------------------------------------

    print()
    print("=" * 80)
    print("OPTIMIZED MAGNET ORIENTATIONS")
    print("=" * 80)

    for i, info in enumerate(
        MAGNET_POSITIONS
    ):

        theta = optimized_orientations[i, 0]
        phi = optimized_orientations[i, 1]

        m = orientation_to_vector(
            theta,
            phi
        )

        print(
            f"M{i:02d} | "
            f"{info['layer']:6s} | "
            f"az={info['azimuth_deg']:6.1f}° | "
            f"theta={theta:8.3f}° | "
            f"phi={phi:8.3f}° | "
            f"m=({m[0]: .3e}, "
            f"{m[1]: .3e}, "
            f"{m[2]: .3e})"
        )

    # -------------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------------

    save_orientations(
        optimized_orientations
    )

    baseline_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "baseline_responses.csv"
        ),
        index=False
    )

    optimized_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "optimized_responses.csv"
        ),
        index=False
    )

    # -------------------------------------------------------------------------
    # Plot
    # -------------------------------------------------------------------------

    plot_measurement_space(
        baseline_df,
        optimized_df
    )

    print()
    print("=" * 80)
    print("EXPERIMENT COMPLETE")
    print("=" * 80)

    print()
    print(
        "The most important file is:"
    )

    print(
        f"  {OUTPUT_DIR}/"
        "baseline_vs_optimized_measurement_space.png"
    )

    print()
    print(
        "If the optimized cloud separates substantially "
        "where the baseline overlaps, that supports the "
        "central hypothesis."
    )


if __name__ == "__main__":
    main()