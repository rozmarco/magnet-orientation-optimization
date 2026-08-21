"""
experiment_response_sweep.py

BASELINE MAGNETIC MEASUREMENT-SPACE RESPONSE SWEEP
===================================================

Purpose
-------
Characterize how a conventional all-+Z magnetization configuration
responds to single-magnet perturbations of different magnitudes.

Every magnet has nominal magnetization:

    m = [0, 0, M]

For each magnet, three perturbation modes are evaluated:

    1. inward
       - magnet displaced radially toward the cylinder center axis
       - no polar tilt

    2. toward_axis
       - magnet displaced radially inward
       - magnet also tilted toward the cylinder center axis

    3. away_from_axis
       - magnet displaced radially inward
       - magnet also tilted away from the cylinder center axis

The perturbations are applied ONE MAGNET AT A TIME.
All other magnets remain nominal.

The experiment sweeps:

    inward displacement:
        0.5, 1, 2, 3, 4, 5 mm

    polar tilt:
        0, 5, 10, 15, 20, 30, 45 degrees

The script saves:
    response_sweep_results.csv
    response_sweep_metrics.csv

These files can then be used for visualization without rerunning
the magnetic simulation.
"""

import os
import numpy as np
import pandas as pd
import magpylib as magpy

from scipy.spatial.distance import cdist


# =============================================================================
# CONFIGURATION
# =============================================================================

# -----------------------------
# Geometry
# -----------------------------

MAGNETS_PER_LAYER = 6
N_MAGNETS = 2 * MAGNETS_PER_LAYER

# Radial arrangement
RING_RADIUS = 14.0       # mm

# Separation between top and bottom layers
LAYER_SPACING = 20.0     # mm

# Sensor position
SENSOR_POSITION = np.array([12.0, 0.0, 0.0])


# -----------------------------
# Magnet dimensions
# -----------------------------

MAGNET_DIAMETER = 5.0    # mm
MAGNET_HEIGHT = 4.5      # mm

# Magnetization magnitude.
#
# IMPORTANT:
# If your previous script used a different value, replace this with
# that same value so that the baseline remains directly comparable.
#
# Magpylib magnetization is in A/m.
MAGNETIZATION = 1.0e6    # A/m


# -----------------------------
# Perturbation sweep
# -----------------------------

DISPLACEMENTS_MM = [
    0.5,
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,
]

TILTS_DEG = [
    0.0,
    5.0,
    10.0,
    15.0,
    20.0,
    30.0,
    45.0,
]


# =============================================================================
# GEOMETRY FUNCTIONS
# =============================================================================

def create_magnet(position, magnetization):
    """
    Create a cylindrical permanent magnet.

    Parameters
    ----------
    position : array-like
        [x, y, z] position in mm.

    magnetization : array-like
        Magnetization vector in A/m.

    Returns
    -------
    magpy.magnet.Cylinder
    """

    magnet = magpy.magnet.Cylinder(
        dimension=(MAGNET_DIAMETER, MAGNET_HEIGHT),
        magnetization=magnetization,
    )

    magnet.position = np.asarray(position, dtype=float)

    return magnet


def generate_nominal_positions():
    """
    Generate the 12 nominal magnet positions.

    Top layer:
        z = +LAYER_SPACING / 2

    Bottom layer:
        z = -LAYER_SPACING / 2

    Magnets are equally spaced around a ring.
    """

    positions = []

    z_top = +LAYER_SPACING / 2.0
    z_bottom = -LAYER_SPACING / 2.0

    for layer, z in [
        ("top", z_top),
        ("bottom", z_bottom),
    ]:

        for i in range(MAGNETS_PER_LAYER):

            phi = 2.0 * np.pi * i / MAGNETS_PER_LAYER

            x = RING_RADIUS * np.cos(phi)
            y = RING_RADIUS * np.sin(phi)

            positions.append({
                "magnet_id": len(positions),
                "layer": layer,
                "layer_index": i,
                "phi": phi,
                "position": np.array([x, y, z], dtype=float),
            })

    return positions


# =============================================================================
# MAGNETIZATION
# =============================================================================

def nominal_magnetization():
    """
    All magnets are nominally oriented +Z.
    """

    return np.array(
        [0.0, 0.0, MAGNETIZATION],
        dtype=float
    )


# =============================================================================
# PERTURBATION GEOMETRY
# =============================================================================

def radial_inward_unit_vector(position):
    """
    Unit vector pointing from the magnet toward the cylindrical center axis.

    The center axis is the global z-axis.

    Therefore only x/y components determine the radial direction.
    """

    xy = np.asarray(position[:2], dtype=float)

    norm = np.linalg.norm(xy)

    if norm < 1e-12:
        raise ValueError(
            "Magnet lies on the center axis; radial direction undefined."
        )

    inward = -xy / norm

    return np.array(
        [inward[0], inward[1], 0.0],
        dtype=float
    )


def apply_inward_displacement(position, displacement_mm):
    """
    Move the magnet toward the cylindrical center axis.
    """

    direction = radial_inward_unit_vector(position)

    return (
        np.asarray(position, dtype=float)
        + displacement_mm * direction
    )


def rotate_vector_about_axis(vector, axis, angle_rad):
    """
    Rodrigues rotation formula.

    Rotates 'vector' around 'axis' by angle_rad.
    """

    vector = np.asarray(vector, dtype=float)
    axis = np.asarray(axis, dtype=float)

    axis_norm = np.linalg.norm(axis)

    if axis_norm < 1e-12:
        raise ValueError("Rotation axis has zero magnitude.")

    axis = axis / axis_norm

    c = np.cos(angle_rad)
    s = np.sin(angle_rad)

    return (
        vector * c
        + np.cross(axis, vector) * s
        + axis * np.dot(axis, vector) * (1.0 - c)
    )


def apply_polar_tilt(
    nominal_position,
    nominal_magnetization,
    tilt_deg,
    direction,
):
    """
    Apply a polar tilt relative to the cylindrical center axis.

    IMPORTANT:
    ----------------
    "toward_axis" and "away_from_axis" refer to the direction of
    the magnet's magnetic moment relative to the global cylindrical
    center axis.

    The rotation axis is tangential to the ring, so the magnetization
    rotates within the radial/z plane.

    For a +Z magnet:

        toward_axis:
            rotate the +Z magnetization toward the radial direction
            pointing toward the center axis.

        away_from_axis:
            rotate the +Z magnetization toward the radial direction
            pointing away from the center axis.
    """

    inward = radial_inward_unit_vector(nominal_position)

    # Tangential axis that produces a rotation in the radial/z plane.
    tangent = np.array(
        [
            -nominal_position[1],
            nominal_position[0],
            0.0
        ],
        dtype=float
    )

    tangent_norm = np.linalg.norm(tangent)

    if tangent_norm < 1e-12:
        raise ValueError("Tangential rotation axis undefined.")

    tangent /= tangent_norm

    angle_rad = np.deg2rad(tilt_deg)

    if direction == "toward_axis":

        # Rotate +Z toward the inward radial direction.
        rotated = rotate_vector_about_axis(
            nominal_magnetization,
            tangent,
            -angle_rad
        )

    elif direction == "away_from_axis":

        # Rotate +Z toward the outward radial direction.
        rotated = rotate_vector_about_axis(
            nominal_magnetization,
            tangent,
            +angle_rad
        )

    else:
        raise ValueError(
            f"Unknown tilt direction: {direction}"
        )

    return rotated


# =============================================================================
# MAGNETIC FIELD
# =============================================================================

def calculate_field(magnets):
    """
    Calculate the TOTAL magnetic field at the sensor.

    Magpylib may return one field vector per magnet when a collection
    of magnets is supplied. We explicitly sum those contributions.

    Returns
    -------
    ndarray
        [Bx, By, Bz] total magnetic field at the sensor.
    """

    sensor = magpy.Sensor(position=SENSOR_POSITION)

    field = magpy.getB(
        magnets,
        sensor
    )

    field = np.asarray(field, dtype=float)

    # If Magpylib returns one vector per magnet:
    #
    #   shape = (N_magnets, 3)
    #
    # sum over magnets.
    if field.ndim == 2 and field.shape[1] == 3:

        total_field = np.sum(
            field,
            axis=0
        )

    # If it already returned one vector:
    #
    #   shape = (3,)
    #
    elif field.shape == (3,):

        total_field = field

    else:

        raise ValueError(
            f"Unexpected magnetic-field shape: {field.shape}. "
            f"Expected (3,) or (N, 3). Raw field was:\n{field}"
        )

    return np.asarray(
        total_field,
        dtype=float
    )


def build_nominal_magnets(nominal_positions):
    """
    Construct the complete nominal magnet configuration.
    """

    magnets = []

    m = nominal_magnetization()

    for item in nominal_positions:

        magnets.append(
            create_magnet(
                item["position"],
                m
            )
        )

    return magnets


# =============================================================================
# SINGLE PERTURBATION
# =============================================================================

def calculate_perturbation_response(
    nominal_positions,
    nominal_field,
    magnet_index,
    displacement_mm,
    tilt_deg,
    mode,
):
    """
    Perturb ONE magnet and calculate ΔB.

    Parameters
    ----------
    mode :
        "inward"
        "toward_axis"
        "away_from_axis"
    """

    perturbed_magnets = []

    nominal_m = nominal_magnetization()

    for i, item in enumerate(nominal_positions):

        if i != magnet_index:

            # All other magnets remain completely nominal.
            perturbed_magnets.append(
                create_magnet(
                    item["position"],
                    nominal_m
                )
            )

            continue

        # ---------------------------------------------------------
        # Perturbed magnet
        # ---------------------------------------------------------

        nominal_position = item["position"]

        perturbed_position = apply_inward_displacement(
            nominal_position,
            displacement_mm
        )

        if mode == "inward":

            perturbed_magnetization = nominal_m.copy()

        elif mode == "toward_axis":

            perturbed_magnetization = apply_polar_tilt(
                nominal_position,
                nominal_m,
                tilt_deg,
                "toward_axis"
            )

        elif mode == "away_from_axis":

            perturbed_magnetization = apply_polar_tilt(
                nominal_position,
                nominal_m,
                tilt_deg,
                "away_from_axis"
            )

        else:
            raise ValueError(f"Unknown perturbation mode: {mode}")

        perturbed_magnets.append(
            create_magnet(
                perturbed_position,
                perturbed_magnetization
            )
        )

    perturbed_field = calculate_field(
        perturbed_magnets
    )

    delta_B = perturbed_field - nominal_field

    return delta_B


# =============================================================================
# METRICS
# =============================================================================

def calculate_measurement_space_metrics(
    responses,
):
    """
    Calculate top/bottom measurement-space metrics.

    responses is a DataFrame containing:
        layer
        delta_Bx
        delta_By
        delta_Bz
        delta_B_mag
    """

    top = responses[
        responses["layer"] == "top"
    ]

    bottom = responses[
        responses["layer"] == "bottom"
    ]

    top_vectors = top[
        ["delta_Bx", "delta_By", "delta_Bz"]
    ].to_numpy()

    bottom_vectors = bottom[
        ["delta_Bx", "delta_By", "delta_Bz"]
    ].to_numpy()

    top_centroid = np.mean(
        top_vectors,
        axis=0
    )

    bottom_centroid = np.mean(
        bottom_vectors,
        axis=0
    )

    centroid_separation = np.linalg.norm(
        top_centroid - bottom_centroid
    )

    # Every top response compared against every bottom response.
    cross_distances = cdist(
        top_vectors,
        bottom_vectors
    )

    minimum_cross_side_gap = np.min(
        cross_distances
    )

    mean_cross_side_distance = np.mean(
        cross_distances
    )

    # Within-side RMS spread around centroid.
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

    mean_within_side_spread = (
        top_spread + bottom_spread
    ) / 2.0

    if mean_within_side_spread > 1e-20:

        separation_to_spread = (
            centroid_separation
            / mean_within_side_spread
        )

    else:

        separation_to_spread = np.inf

    return {
        "top_centroid_x": top_centroid[0],
        "top_centroid_y": top_centroid[1],
        "top_centroid_z": top_centroid[2],

        "bottom_centroid_x": bottom_centroid[0],
        "bottom_centroid_y": bottom_centroid[1],
        "bottom_centroid_z": bottom_centroid[2],

        "centroid_separation":
            centroid_separation,

        "minimum_cross_side_gap":
            minimum_cross_side_gap,

        "mean_cross_side_distance":
            mean_cross_side_distance,

        "top_within_side_spread":
            top_spread,

        "bottom_within_side_spread":
            bottom_spread,

        "mean_within_side_spread":
            mean_within_side_spread,

        "separation_to_spread":
            separation_to_spread,

        "top_mean_response_magnitude":
            np.mean(top["delta_B_mag"]),

        "bottom_mean_response_magnitude":
            np.mean(bottom["delta_B_mag"]),

        "top_max_response_magnitude":
            np.max(top["delta_B_mag"]),

        "bottom_max_response_magnitude":
            np.max(bottom["delta_B_mag"]),
    }


# =============================================================================
# MAIN EXPERIMENT
# =============================================================================

def main():

    print("=" * 80)
    print("MAGNETIC MEASUREMENT-SPACE RESPONSE SWEEP")
    print("=" * 80)

    print()
    print("BASELINE MAGNETIZATION")
    print("-----------------------")
    print("All magnets: +Z")
    print(
        f"Magnetization magnitude: "
        f"{MAGNETIZATION:.3e} A/m"
    )

    print()
    print("GEOMETRY")
    print("--------")
    print(f"Magnets per layer:       {MAGNETS_PER_LAYER}")
    print(f"Total magnets:           {N_MAGNETS}")
    print(f"Ring radius:             {RING_RADIUS:.2f} mm")
    print(f"Layer spacing:           {LAYER_SPACING:.2f} mm")
    print(f"Sensor position:         {SENSOR_POSITION}")

    print()
    print("SWEEP")
    print("-----")
    print(
        "Displacements: "
        + ", ".join(
            f"{x:g} mm"
            for x in DISPLACEMENTS_MM
        )
    )

    print(
        "Polar tilts: "
        + ", ".join(
            f"{x:g}°"
            for x in TILTS_DEG
        )
    )

    # -------------------------------------------------------------------------
    # Generate geometry
    # -------------------------------------------------------------------------

    nominal_positions = generate_nominal_positions()

    # -------------------------------------------------------------------------
    # Nominal field
    # -------------------------------------------------------------------------

    print()
    print("Calculating nominal field...")

    nominal_magnets = build_nominal_magnets(
        nominal_positions
    )

    nominal_field = calculate_field(
        nominal_magnets
    )

    print()
    print("Nominal field:")
    print(
        f"  Bx = {nominal_field[0]: .8e}"
    )
    print(
        f"  By = {nominal_field[1]: .8e}"
    )
    print(
        f"  Bz = {nominal_field[2]: .8e}"
    )
    print(
        f"  |B| = {np.linalg.norm(nominal_field): .8e}"
    )

    # -------------------------------------------------------------------------
    # Run sweep
    # -------------------------------------------------------------------------

    all_results = []
    all_metrics = []

    total_cases = (
        len(DISPLACEMENTS_MM)
        * len(TILTS_DEG)
        * N_MAGNETS
        * 3
    )

    case_number = 0

    print()
    print("=" * 80)
    print("RUNNING SWEEP")
    print("=" * 80)

    for displacement_mm in DISPLACEMENTS_MM:

        for tilt_deg in TILTS_DEG:

            print()
            print(
                f"Displacement = "
                f"{displacement_mm:g} mm | "
                f"Tilt = {tilt_deg:g}°"
            )

            condition_results = []

            for magnet_index, item in enumerate(
                nominal_positions
            ):

                for mode in [
                    "inward",
                    "toward_axis",
                    "away_from_axis",
                ]:

                    case_number += 1

                    # ---------------------------------------------------------
                    # For inward-only perturbation, tilt is physically zero.
                    #
                    # We still retain the current sweep tilt in the output
                    # so the data structure remains consistent.
                    #
                    # For inward:
                    #       displacement varies
                    #       tilt has no effect
                    #
                    # For tilted cases:
                    #       displacement and tilt both matter.
                    # ---------------------------------------------------------

                    effective_tilt = (
                        0.0
                        if mode == "inward"
                        else tilt_deg
                    )

                    delta_B = calculate_perturbation_response(
                        nominal_positions,
                        nominal_field,
                        magnet_index,
                        displacement_mm,
                        effective_tilt,
                        mode,
                    )

                    delta_mag = np.linalg.norm(
                        delta_B
                    )

                    result = {
                        "displacement_mm":
                            displacement_mm,

                        "tilt_deg":
                            effective_tilt,

                        "sweep_tilt_deg":
                            tilt_deg,

                        "magnet_id":
                            item["magnet_id"],

                        "layer":
                            item["layer"],

                        "layer_index":
                            item["layer_index"],

                        "azimuth_deg":
                            np.rad2deg(item["phi"]),

                        "mode":
                            mode,

                        "delta_Bx":
                            delta_B[0],

                        "delta_By":
                            delta_B[1],

                        "delta_Bz":
                            delta_B[2],

                        "delta_B_mag":
                            delta_mag,
                    }

                    all_results.append(result)
                    condition_results.append(result)

            # -------------------------------------------------------------
            # Metrics for this condition
            # -------------------------------------------------------------

            condition_df = pd.DataFrame(
                condition_results
            )

            metrics = calculate_measurement_space_metrics(
                condition_df
            )

            metrics["displacement_mm"] = (
                displacement_mm
            )

            metrics["tilt_deg"] = tilt_deg

            all_metrics.append(metrics)

            print(
                f"  centroid separation = "
                f"{metrics['centroid_separation']:.6e}"
            )

            print(
                f"  minimum cross-side gap = "
                f"{metrics['minimum_cross_side_gap']:.6e}"
            )

            print(
                f"  separation/spread = "
                f"{metrics['separation_to_spread']:.4f}"
            )

    # -------------------------------------------------------------------------
    # Save response data
    # -------------------------------------------------------------------------

    results_df = pd.DataFrame(
        all_results
    )

    metrics_df = pd.DataFrame(
        all_metrics
    )

    response_filename = (
        "response_sweep_results.csv"
    )

    metrics_filename = (
        "response_sweep_metrics.csv"
    )

    results_df.to_csv(
        response_filename,
        index=False
    )

    metrics_df.to_csv(
        metrics_filename,
        index=False
    )

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    print()
    print("=" * 80)
    print("SWEEP COMPLETE")
    print("=" * 80)

    print()
    print(
        f"Response records saved to:\n"
        f"  {os.path.abspath(response_filename)}"
    )

    print(
        f"Metrics saved to:\n"
        f"  {os.path.abspath(metrics_filename)}"
    )

    # Best conditions according to different metrics.
    print()
    print("=" * 80)
    print("BEST CONDITIONS")
    print("=" * 80)

    best_gap = metrics_df.loc[
        metrics_df["minimum_cross_side_gap"].idxmax()
    ]

    print()
    print("Largest minimum cross-side gap:")
    print(
        f"  displacement = "
        f"{best_gap['displacement_mm']:g} mm"
    )
    print(
        f"  tilt = "
        f"{best_gap['tilt_deg']:g}°"
    )
    print(
        f"  gap = "
        f"{best_gap['minimum_cross_side_gap']:.6e}"
    )

    best_centroid = metrics_df.loc[
        metrics_df["centroid_separation"].idxmax()
    ]

    print()
    print("Largest centroid separation:")
    print(
        f"  displacement = "
        f"{best_centroid['displacement_mm']:g} mm"
    )
    print(
        f"  tilt = "
        f"{best_centroid['tilt_deg']:g}°"
    )
    print(
        f"  separation = "
        f"{best_centroid['centroid_separation']:.6e}"
    )

    best_ratio = metrics_df.loc[
        metrics_df["separation_to_spread"].idxmax()
    ]

    print()
    print("Largest separation-to-spread ratio:")
    print(
        f"  displacement = "
        f"{best_ratio['displacement_mm']:g} mm"
    )
    print(
        f"  tilt = "
        f"{best_ratio['tilt_deg']:g}°"
    )
    print(
        f"  ratio = "
        f"{best_ratio['separation_to_spread']:.4f}"
    )

    print()
    print("The response CSV contains the individual ΔB vectors.")
    print("The metrics CSV contains aggregate measurement-space metrics.")


if __name__ == "__main__":
    main()