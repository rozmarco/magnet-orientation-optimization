"""
experiment_response_space.py

Magnetic measurement-space response experiment.

For every magnet individually, apply three perturbations:

    1. Inward translation only
    2. Inward translation + polar tilt TOWARD the cylinder center axis
    3. Inward translation + polar tilt AWAY from the cylinder center axis

The experiment is performed independently for every magnet in the
top and bottom layers.

Each perturbation produces:

    Delta B = B_perturbed - B_nominal

The script:
    - computes all perturbation responses
    - saves the complete response dataset
    - prints useful separation metrics
    - produces 3-D measurement-space plots
    - produces a 2-D projection plot

Units:
    Geometry: mm
    Magnetic field: arbitrary dipole-field units
    Angles: degrees
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass


# ============================================================
# CONFIGURATION
# ============================================================

# ----------------------------
# Sensor
# ----------------------------

SENSOR = np.array([12.0, 0.0, 0.0])  # mm


# ----------------------------
# Magnet arrangement
# ----------------------------

MAGNETS_PER_LAYER = 6

RING_RADIUS = 14.0       # mm

LAYER_SPACING = 20.0     # mm

# If True, choose z positions so every nominal magnet has
# approximately the same distance to the sensor.
EQUAL_SENSOR_DISTANCE = True

TARGET_SENSOR_DISTANCE = 30.0  # mm


# ----------------------------
# Magnet properties
# ----------------------------

MAGNET_MOMENT = 1.0

# Nominal orientation:
# +Z for every magnet
NOMINAL_ORIENTATION = np.array([0.0, 0.0, 1.0])


# ----------------------------
# Perturbations
# ----------------------------

INWARD_DISPLACEMENT = 5.0  # mm

POLAR_TILT_DEG = 45.0


# ----------------------------
# Numerical settings
# ----------------------------

EPS = 1e-12


# ============================================================
# DATA STRUCTURE
# ============================================================

@dataclass
class Magnet:
    index: int
    layer: str
    position: np.ndarray
    orientation: np.ndarray


# ============================================================
# VECTOR UTILITIES
# ============================================================

def normalize(v):
    """
    Normalize a vector.
    """
    n = np.linalg.norm(v)

    if n < EPS:
        raise ValueError("Cannot normalize near-zero vector.")

    return v / n


def rotation_matrix(axis, angle_rad):
    """
    Rodrigues rotation matrix.

    Rotates vectors around 'axis' by 'angle_rad'.
    """
    axis = normalize(axis)

    x, y, z = axis

    K = np.array([
        [0.0, -z,  y],
        [z,  0.0, -x],
        [-y, x,  0.0]
    ])

    I = np.eye(3)

    return (
        I
        + np.sin(angle_rad) * K
        + (1.0 - np.cos(angle_rad)) * (K @ K)
    )


# ============================================================
# CYLINDRICAL GEOMETRY
# ============================================================

def generate_magnet_positions():
    """
    Generate top and bottom magnet positions.

    Magnets lie on circular rings.

    Returns
    -------
    positions : list of Magnet
    """

    magnets = []

    angles = np.linspace(
        0.0,
        2.0 * np.pi,
        MAGNETS_PER_LAYER,
        endpoint=False
    )

    # --------------------------------------------------------
    # Determine layer z positions
    # --------------------------------------------------------

    if EQUAL_SENSOR_DISTANCE:

        # Sensor is at z = 0.
        # Horizontal distance from sensor to each ring
        # magnet is determined by x/y coordinates.
        #
        # We choose z such that:
        #
        # sqrt(horizontal_distance^2 + z^2)
        #     = TARGET_SENSOR_DISTANCE
        #
        # This gives one nominal distance for all magnets.
        #
        # NOTE:
        # because the sensor is offset from the ring center,
        # the horizontal distance is NOT generally identical
        # for every angular position.
        #
        # Therefore we calculate z separately for each magnet.

        top_z = []
        bottom_z = []

        for phi in angles:

            x = RING_RADIUS * np.cos(phi)
            y = RING_RADIUS * np.sin(phi)

            horizontal_distance = np.linalg.norm(
                np.array([x, y, 0.0]) - SENSOR
            )

            if TARGET_SENSOR_DISTANCE <= horizontal_distance:
                raise ValueError(
                    "Target sensor distance is too small for "
                    f"magnet at phi={np.degrees(phi):.1f} deg."
                )

            z = np.sqrt(
                TARGET_SENSOR_DISTANCE**2
                - horizontal_distance**2
            )

            top_z.append(+z)
            bottom_z.append(-z)

    else:

        top_z = [LAYER_SPACING / 2.0] * MAGNETS_PER_LAYER
        bottom_z = [-LAYER_SPACING / 2.0] * MAGNETS_PER_LAYER


    # --------------------------------------------------------
    # Create magnets
    # --------------------------------------------------------

    global_index = 0

    for i, phi in enumerate(angles):

        x = RING_RADIUS * np.cos(phi)
        y = RING_RADIUS * np.sin(phi)

        # TOP
        magnets.append(
            Magnet(
                index=global_index,
                layer="top",
                position=np.array([
                    x,
                    y,
                    top_z[i]
                ]),
                orientation=NOMINAL_ORIENTATION.copy()
            )
        )

        global_index += 1

        # BOTTOM
        magnets.append(
            Magnet(
                index=global_index,
                layer="bottom",
                position=np.array([
                    x,
                    y,
                    bottom_z[i]
                ]),
                orientation=NOMINAL_ORIENTATION.copy()
            )
        )

        global_index += 1

    return magnets


# ============================================================
# RADIAL DIRECTIONS
# ============================================================

def inward_direction(position):
    """
    Unit vector pointing from the magnet toward the
    cylinder center axis.

    Importantly, this is purely radial in x-y.

    Example:

        magnet at (+x, 0)
        inward direction = (-1, 0, 0)

        magnet at (0, +y)
        inward direction = (0, -1, 0)
    """

    radial_xy = np.array([
        position[0],
        position[1],
        0.0
    ])

    return -normalize(radial_xy)


def tangential_axis(position):
    """
    Tangential axis around which the magnet is rotated
    to produce a polar tilt.

    This is perpendicular to both:
        - radial direction
        - cylinder axis

    For a cylindrical structure this is the local
    azimuthal/tangential direction.
    """

    radial_out = normalize(
        np.array([
            position[0],
            position[1],
            0.0
        ])
    )

    z_axis = np.array([0.0, 0.0, 1.0])

    tangent = np.cross(z_axis, radial_out)

    return normalize(tangent)


# ============================================================
# PERTURBED MAGNET GEOMETRY
# ============================================================

def perturb_magnet(
    magnet,
    perturbation_type
):
    """
    Return perturbed position and orientation.

    perturbation_type:

        "inward"
        "toward_axis"
        "away_from_axis"

    The magnet is first displaced inward.

    For tilted cases, the magnet's nominal orientation is
    then rotated in the local radial-z plane.

    Positive tilt:
        orientation tilts toward the center axis.

    Negative tilt:
        orientation tilts away from the center axis.
    """

    position = magnet.position.copy()
    orientation = magnet.orientation.copy()

    # --------------------------------------------------------
    # 1. Inward displacement
    # --------------------------------------------------------

    inward = inward_direction(position)

    position = position + INWARD_DISPLACEMENT * inward

    # --------------------------------------------------------
    # 2. Polar tilt
    # --------------------------------------------------------

    if perturbation_type == "inward":

        # No rotation
        return position, orientation


    elif perturbation_type == "toward_axis":

        angle = np.radians(POLAR_TILT_DEG)


    elif perturbation_type == "away_from_axis":

        angle = np.radians(-POLAR_TILT_DEG)


    else:

        raise ValueError(
            f"Unknown perturbation type: {perturbation_type}"
        )


    # --------------------------------------------------------
    # Rotate around local tangential axis
    # --------------------------------------------------------

    axis = tangential_axis(magnet.position)

    R = rotation_matrix(axis, angle)

    orientation = R @ orientation

    orientation = normalize(orientation)

    return position, orientation


# ============================================================
# MAGNETIC FIELD MODEL
# ============================================================

def dipole_field(sensor_position, magnet_position, magnet_moment):
    """
    Magnetic dipole field.

    This is proportional to:

        B = [3 r_hat (m . r_hat) - m] / r^3

    The constant prefactor is omitted because the experiment
    is concerned with relative measurement-space geometry.

    Parameters
    ----------
    sensor_position : ndarray, shape (3,)
    magnet_position : ndarray, shape (3,)
    magnet_moment : ndarray, shape (3,)

    Returns
    -------
    B : ndarray, shape (3,)
    """

    r = sensor_position - magnet_position

    distance = np.linalg.norm(r)

    if distance < EPS:
        raise ValueError("Sensor and magnet are too close.")

    r_hat = r / distance

    return (
        3.0 * r_hat * np.dot(magnet_moment, r_hat)
        - magnet_moment
    ) / distance**3


def calculate_total_field(
    sensor_position,
    magnets,
    perturbed_index=None,
    perturbation_type=None
):
    """
    Calculate total magnetic field at sensor.

    Only perturbed_index is modified.
    All other magnets remain nominal.
    """

    B_total = np.zeros(3)

    for magnet in magnets:

        if magnet.index == perturbed_index:

            position, orientation = perturb_magnet(
                magnet,
                perturbation_type
            )

        else:

            position = magnet.position
            orientation = magnet.orientation

        moment = MAGNET_MOMENT * orientation

        B_total += dipole_field(
            sensor_position,
            position,
            moment
        )

    return B_total


# ============================================================
# RUN EXPERIMENT
# ============================================================

def run_experiment():

    magnets = generate_magnet_positions()

    print("=" * 80)
    print("MAGNETIC MEASUREMENT-SPACE RESPONSE EXPERIMENT")
    print("=" * 80)

    print()
    print(f"Magnets per layer:       {MAGNETS_PER_LAYER}")
    print(f"Total magnets:            {len(magnets)}")
    print(f"Inward displacement:      {INWARD_DISPLACEMENT:.2f} mm")
    print(f"Polar tilt magnitude:     {POLAR_TILT_DEG:.2f} deg")
    print(f"Sensor position:          {SENSOR}")
    print()

    # --------------------------------------------------------
    # Nominal field
    # --------------------------------------------------------

    B_nominal = calculate_total_field(
        SENSOR,
        magnets
    )

    print("Nominal field:")
    print(
        f"  Bx = {B_nominal[0]: .8e}"
    )
    print(
        f"  By = {B_nominal[1]: .8e}"
    )
    print(
        f"  Bz = {B_nominal[2]: .8e}"
    )
    print(
        f"  |B| = {np.linalg.norm(B_nominal): .8e}"
    )

    print()

    # --------------------------------------------------------
    # Generate perturbation responses
    # --------------------------------------------------------

    perturbations = [
        "inward",
        "toward_axis",
        "away_from_axis"
    ]

    records = []

    for magnet in magnets:

        for perturbation in perturbations:

            B_perturbed = calculate_total_field(
                SENSOR,
                magnets,
                perturbed_index=magnet.index,
                perturbation_type=perturbation
            )

            delta_B = B_perturbed - B_nominal

            # Perturbed geometry
            perturbed_position, perturbed_orientation = (
                perturb_magnet(
                    magnet,
                    perturbation
                )
            )

            records.append({
                "magnet_index": magnet.index,
                "layer": magnet.layer,
                "perturbation": perturbation,
                "nominal_x": magnet.position[0],
                "nominal_y": magnet.position[1],
                "nominal_z": magnet.position[2],
                "perturbed_x": perturbed_position[0],
                "perturbed_y": perturbed_position[1],
                "perturbed_z": perturbed_position[2],
                "delta_Bx": delta_B[0],
                "delta_By": delta_B[1],
                "delta_Bz": delta_B[2],
                "delta_B_mag": np.linalg.norm(delta_B)
            })

    return magnets, B_nominal, records


# ============================================================
# PRINT RESULTS
# ============================================================

def print_results(records):

    print("=" * 80)
    print("PERTURBATION RESPONSES")
    print("=" * 80)

    for r in records:

        print(
            f"{r['layer']:>6s} | "
            f"M{r['magnet_index']:02d} | "
            f"{r['perturbation']:>13s} | "
            f"ΔB = ["
            f"{r['delta_Bx']: .4e}, "
            f"{r['delta_By']: .4e}, "
            f"{r['delta_Bz']: .4e}] | "
            f"|ΔB| = {r['delta_B_mag']:.4e}"
        )


# ============================================================
# CONVERT RESULTS TO ARRAYS
# ============================================================

def split_response_sets(records):

    top = []
    bottom = []

    for r in records:

        vector = np.array([
            r["delta_Bx"],
            r["delta_By"],
            r["delta_Bz"]
        ])

        if r["layer"] == "top":
            top.append(vector)
        else:
            bottom.append(vector)

    return np.array(top), np.array(bottom)


# ============================================================
# SEPARATION METRICS
# ============================================================

def calculate_metrics(top, bottom):

    top_mean = np.mean(top, axis=0)
    bottom_mean = np.mean(bottom, axis=0)

    centroid_distance = np.linalg.norm(
        top_mean - bottom_mean
    )

    # All pairwise cross-side distances
    cross_distances = []

    for t in top:
        for b in bottom:
            cross_distances.append(
                np.linalg.norm(t - b)
            )

    cross_distances = np.array(cross_distances)

    # Within-side distances
    top_spread = np.mean(
        np.linalg.norm(
            top - top_mean,
            axis=1
        )
    )

    bottom_spread = np.mean(
        np.linalg.norm(
            bottom - bottom_mean,
            axis=1
        )
    )

    print()
    print("=" * 80)
    print("MEASUREMENT-SPACE METRICS")
    print("=" * 80)

    print()
    print("Top centroid:")
    print(top_mean)

    print()
    print("Bottom centroid:")
    print(bottom_mean)

    print()
    print(
        f"Centroid separation:       {centroid_distance:.6e}"
    )

    print(
        f"Minimum cross-side gap:    "
        f"{np.min(cross_distances):.6e}"
    )

    print(
        f"Mean cross-side distance:  "
        f"{np.mean(cross_distances):.6e}"
    )

    print(
        f"Top within-side spread:     "
        f"{top_spread:.6e}"
    )

    print(
        f"Bottom within-side spread:  "
        f"{bottom_spread:.6e}"
    )

    return {
        "centroid_distance": centroid_distance,
        "minimum_cross_distance": np.min(cross_distances),
        "mean_cross_distance": np.mean(cross_distances),
        "top_spread": top_spread,
        "bottom_spread": bottom_spread
    }


# ============================================================
# 3-D MEASUREMENT SPACE PLOT
# ============================================================

def plot_3d_response_space(records):

    fig = plt.figure(figsize=(10, 8))

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    # Marker styles distinguish perturbation types
    markers = {
        "inward": "o",
        "toward_axis": "^",
        "away_from_axis": "v"
    }

    labels = {
        "inward": "Inward only",
        "toward_axis": "Inward + toward axis",
        "away_from_axis": "Inward + away from axis"
    }

    plotted = set()

    for r in records:

        label = (
            r["layer"],
            r["perturbation"]
        )

        if label not in plotted:

            plot_label = (
                f"{r['layer'].capitalize()} — "
                f"{labels[r['perturbation']]}"
            )

            plotted.add(label)

        else:

            plot_label = None

        ax.scatter(
            r["delta_Bx"],
            r["delta_By"],
            r["delta_Bz"],
            marker=markers[r["perturbation"]],
            s=70,
            label=plot_label
        )

    ax.set_xlabel(r"$\Delta B_x$")
    ax.set_ylabel(r"$\Delta B_y$")
    ax.set_zlabel(r"$\Delta B_z$")

    ax.set_title(
        "Contact-Induced Magnetic Responses"
    )

    ax.legend(
        loc="best",
        fontsize=8
    )

    plt.tight_layout()

    plt.savefig(
        "measurement_space_3d.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# 2-D PROJECTION
# ============================================================

def plot_xy_projection(records):

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    markers = {
        "inward": "o",
        "toward_axis": "^",
        "away_from_axis": "v"
    }

    for r in records:

        ax.scatter(
            r["delta_Bx"],
            r["delta_By"],
            marker=markers[r["perturbation"]],
            s=70
        )

    ax.axhline(
        0.0,
        linewidth=0.8
    )

    ax.axvline(
        0.0,
        linewidth=0.8
    )

    ax.set_xlabel(r"$\Delta B_x$")
    ax.set_ylabel(r"$\Delta B_y$")

    ax.set_title(
        "Measurement-Space XY Projection"
    )

    ax.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        "measurement_space_xy.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ============================================================
# SAVE DATA
# ============================================================

def save_results(records):

    import csv

    filename = "measurement_space_responses.csv"

    if len(records) == 0:
        return

    fieldnames = list(records[0].keys())

    with open(
        filename,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(records)

    print()
    print(f"Saved response data to: {filename}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    magnets, B_nominal, records = run_experiment()

    print_results(records)

    top, bottom = split_response_sets(records)

    metrics = calculate_metrics(
        top,
        bottom
    )

    save_results(records)

    plot_3d_response_space(records)

    plot_xy_projection(records)

    print()
    print("=" * 80)
    print("EXPERIMENT COMPLETE")
    print("=" * 80)