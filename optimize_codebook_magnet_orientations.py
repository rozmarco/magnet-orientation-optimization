"""
Codebook-based optimization of 12 magnet orientations for a two-layer
magnetic sensing geometry.

PURPOSE
-------
Choose the 3-D magnetization orientation of each of 12 magnets so that
finite contact-induced sensor-field changes encode the magnet's layer and
azimuth according to a prescribed 12-state measurement-space codebook.

The codebook was selected analytically/numerically with:

    d(phi, s; alpha) =
        [cos(phi), sin(phi), s*alpha] / sqrt(1 + alpha^2)

with alpha = 0.5, giving a 53.13 deg worst-case separation between
neighboring azimuth states and same-azimuth top/bottom states.

IMPORTANT MODELING CHOICE
-------------------------
The optimization uses the TOTAL field at the sensor:

    B_nominal = sum_j B_j(nominal)

and, for a perturbation of magnet i,

    DeltaB_i,p = B_total(perturbed i) - B_nominal.

Thus the response is not the isolated field of the perturbed magnet.

GEOMETRY
--------
Sensor:
    (12, 0, 0) mm

Magnets:
    6 per layer
    radius from cylinder center = 18.5 mm
    top z = +25 mm
    bottom z = -25 mm
    azimuths = 0, 60, ..., 300 deg

The surrounding cylinder dimensions are recorded for bookkeeping:
    ID = 25.4 mm
    OD = 48 mm
    height = 50 mm

The individual permanent-magnet dimensions remain configurable below.
The defaults retain the 5 mm x 4.5 mm cylindrical magnet dimensions from
the previous optimizer. Change them if your actual magnet dimensions differ.

OPTIMIZATION VARIABLES
----------------------
24 variables:
    (theta_i, phi_i) for each of 12 magnets.

theta:
    0 deg = +z
    90 deg = in-plane
    180 deg = -z

phi:
    azimuth of the magnetization direction.

OBJECTIVE
---------
For each magnet, five representative finite perturbations are evaluated:

    translate
    rot+
    rot-
    combo+
    combo-

Every response from a given magnet is compared against THAT magnet's
assigned codebook direction.

The optimization minimizes:

    direction error
    + robustness/worst-case direction error
    + field-magnitude/SNR penalty

A hard lower bound on DeltaB is not used; a penalty is used instead so
Differential Evolution can explore the space smoothly.

OUTPUTS
-------
The script writes:

    codebook_optimization/
        summary.json
        optimized_orientations.csv
        response_vectors.csv
        codebook_targets.csv
        convergence.csv
        pairwise_response_separation.csv

        measurement_space_before.png
        measurement_space_after.png
        codebook_direction_error.png
        response_magnitude.png

RUN
---
    python optimize_codebook_magnet_orientations.py

For a quick test:
    set DE_POPSIZE = 4
    set DE_MAXITER = 10

For a serious run:
    increase both after verifying the script and objective.
"""

import csv
import json
import os
from datetime import datetime, timezone

import numpy as np
import matplotlib.pyplot as plt
import magpylib as magpy
from scipy.optimize import differential_evolution, minimize


# =============================================================================
# CONFIGURATION
# =============================================================================

# -------------------------
# Sensor
# -------------------------

X_S = 12.0
Y_S = 0.0
Z_S = 0.0


# -------------------------
# Surrounding cylinder
# (bookkeeping / geometry documentation)
# -------------------------

CYLINDER_ID_MM = 25.4
CYLINDER_OD_MM = 48.0
CYLINDER_HEIGHT_MM = 50.0


# -------------------------
# Individual permanent magnet
# -------------------------
#
# These are retained from the previous optimizer.
# CHANGE THESE if your actual permanent magnets have different dimensions.

MAGNET_SHAPE = "cylinder"

MAGNET_DIAMETER_MM = 8
MAGNET_HEIGHT_MM = 7

BR_MT = 1195.0


# -------------------------
# Exact magnet arrangement
# -------------------------

N_MAGNETS_PER_LAYER = 4

MAGNET_RADIUS_MM = 18.5

Z_TOP_MM = +25.0
Z_BOTTOM_MM = -25.0

AZIMUTHS_DEG = np.arange(
    0.0 +(360.0 / N_MAGNETS_PER_LAYER)/2,
    360.0+(360.0 / N_MAGNETS_PER_LAYER)/2,
    360.0 / N_MAGNETS_PER_LAYER,
)


# -------------------------
# Codebook
# -------------------------

ALPHA = 0.50

CODEBOOK_AZIMUTHS_DEG = AZIMUTHS_DEG.copy()

# +1 = top, -1 = bottom
TOP_SIGN = +1.0
BOTTOM_SIGN = -1.0


# -------------------------
# Contact perturbation model
# -------------------------

MAX_DISPLACEMENT_MM = 5.0
MAX_ROTATION_DEG = 45.0

USE_TRANSLATION = True
USE_ROTATION = True
USE_COMBINED = True


# -------------------------
# Sensor detectability
# -------------------------
#
# Previous sensing analysis used 100 nT sensor noise and a 10x SNR rule.
#
# Therefore:
#
#       B_MIN = 10 * 100 nT = 1000 nT
#
# Keep these as explicit parameters so they can be changed later.

SENSOR_NOISE_NT = 100.0
REQUIRED_SNR = 10.0

B_MIN_NT = SENSOR_NOISE_NT * REQUIRED_SNR


# -------------------------
# Objective weights
# -------------------------

# Mean angular error over all perturbations
W_MEAN_DIRECTION = 1.0

# Worst perturbation for each magnet
W_WORST_DIRECTION = 1.0

# Penalty for responses below B_MIN_NT
W_MAGNITUDE = 1.0


# -------------------------
# Optimizer
# -------------------------

THETA_RANGE_DEG = (0.0, 180.0)
PHI_RANGE_DEG = (0.0, 360.0)

DE_POPSIZE = 8
DE_MAXITER = 60
DE_SEED = 0

POLISH_WITH_NELDER_MEAD = True

# Objective convergence tolerance
DE_TOL = 1e-3


# -------------------------
# Output
# -------------------------

OUTPUT_DIR = "codebook_optimization"


# =============================================================================
# GEOMETRY
# =============================================================================

def build_geometry():
    """
    Build the exact 12 fixed magnet positions.

    Returns
    -------
    magnets : list of dict
        Each entry contains:
            index
            layer
            layer_sign
            azimuth_deg
            position
    """

    magnets = []

    idx = 0

    for layer, z, sign in [
        ("top", Z_TOP_MM, +1.0),
        ("bottom", Z_BOTTOM_MM, -1.0),
    ]:

        for phi_deg in AZIMUTHS_DEG:

            phi = np.deg2rad(phi_deg)

            position = np.array([
                MAGNET_RADIUS_MM * np.cos(phi),
                MAGNET_RADIUS_MM * np.sin(phi),
                z,
            ])

            magnets.append({
                "index": idx,
                "layer": layer,
                "layer_sign": sign,
                "azimuth_deg": float(phi_deg),
                "position": position,
            })

            idx += 1

    return magnets


# =============================================================================
# CODEBOOK
# =============================================================================

def codebook_direction(azimuth_deg, layer_sign):
    """
    Desired unit measurement-space direction for a magnet.
    """

    phi = np.deg2rad(azimuth_deg)

    d = np.array([
        np.cos(phi),
        np.sin(phi),
        layer_sign * ALPHA,
    ])

    return d / np.linalg.norm(d)


def build_codebook(magnets):
    """
    Return one target direction per physical magnet.
    """

    targets = {}

    for m in magnets:

        targets[m["index"]] = codebook_direction(
            m["azimuth_deg"],
            m["layer_sign"],
        )

    return targets


# =============================================================================
# MAGNET ORIENTATION
# =============================================================================

def unit_vector(theta_deg, phi_deg):
    """
    Convert spherical orientation angles to a unit magnetization vector.
    """

    theta = np.deg2rad(theta_deg)
    phi = np.deg2rad(phi_deg)

    return np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta),
    ])


def tangent_frame(theta_deg, phi_deg):
    """
    Tangent basis for finite orientation perturbations.

    e_theta corresponds to changing theta.
    e_phi corresponds to changing azimuthal direction.
    """

    theta = np.deg2rad(theta_deg)
    phi = np.deg2rad(phi_deg)

    e_theta = np.array([
        np.cos(theta) * np.cos(phi),
        np.cos(theta) * np.sin(phi),
        -np.sin(theta),
    ])

    e_phi = np.array([
        -np.sin(phi),
        np.cos(phi),
        0.0,
    ])

    return e_theta, e_phi


def make_magnet(position, theta_deg, phi_deg, extra_rotations=None):
    """
    Construct one Magpylib magnet with its physical body/magnetization
    rotated so its local +z axis points along (theta, phi).
    """

    if MAGNET_SHAPE == "cylinder":

        src = magpy.magnet.Cylinder(
            polarization=(0.0, 0.0, BR_MT / 1000.0),
            dimension=(
                MAGNET_DIAMETER_MM,
                MAGNET_HEIGHT_MM,
            ),
            position=tuple(position),
        )

    else:
        raise ValueError(
            f"Unsupported MAGNET_SHAPE={MAGNET_SHAPE!r}"
        )

    # Rotate local +z to desired magnetization direction.
    if abs(theta_deg) > 1e-12:

        phi = np.deg2rad(phi_deg)

        rot_axis = np.array([
            -np.sin(phi),
            np.cos(phi),
            0.0,
        ])

        src.rotate_from_angax(
            theta_deg,
            axis=rot_axis,
            anchor=None,
        )

    if extra_rotations:

        for angle_deg, axis in extra_rotations:

            src.rotate_from_angax(
                angle_deg,
                axis=axis,
                anchor=None,
            )

    return src


# =============================================================================
# PERTURBATION GEOMETRY
# =============================================================================

def radial_inward_direction(position):
    """
    Unit vector pointing radially toward the cylinder center.
    """

    xy = np.asarray(position[:2], dtype=float)

    norm = np.linalg.norm(xy)

    if norm < 1e-12:
        return np.zeros(3)

    return np.array([
        -xy[0] / norm,
        -xy[1] / norm,
        0.0,
    ])


def perturbation_definitions(theta_deg, phi_deg):
    """
    Return the representative finite perturbation rotations.

    Rotations are about the e_phi tangent direction, matching the previous
    optimizer's finite tilt model.
    """

    _, e_phi = tangent_frame(
        theta_deg,
        phi_deg,
    )

    perturbations = []

    if USE_TRANSLATION:
        perturbations.append(
            ("translate", 0.0, None)
        )

    if USE_ROTATION:
        perturbations.append(
            ("rot+", 0.0, [
                (MAX_ROTATION_DEG, e_phi)
            ])
        )

        perturbations.append(
            ("rot-", 0.0, [
                (-MAX_ROTATION_DEG, e_phi)
            ])
        )

    if USE_COMBINED:
        perturbations.append(
            ("combo+", 1.0, [
                (MAX_ROTATION_DEG, e_phi)
            ])
        )

        perturbations.append(
            ("combo-", 1.0, [
                (-MAX_ROTATION_DEG, e_phi)
            ])
        )

    return perturbations


# =============================================================================
# FIELD MODEL
# =============================================================================

def build_all_sources(magnets, orientations):
    """
    Build all 12 nominal Magpylib sources.
    """

    sources = []

    for m in magnets:

        theta_deg, phi_deg = orientations[m["index"]]

        src = make_magnet(
            m["position"],
            theta_deg,
            phi_deg,
        )

        sources.append(src)

    return sources


def total_sensor_field(sources):
    """
    Total B field at the sensor from all magnets.

    Magpylib returns mT for the configured polarization units.
    """

    sensor = (X_S, Y_S, Z_S)

    B = np.asarray(
        magpy.getB(
            sources,
            sensor,
            sumup=True,
        ),
        dtype=float,
    )

    return B


def build_perturbed_sources(
    magnets,
    orientations,
    perturbed_index,
    mode,
):
    """
    Build the complete 12-magnet system after perturbing exactly one magnet.

    All other magnets remain at their nominal positions/orientations.
    """

    sources = []

    for m in magnets:

        idx = m["index"]

        theta_deg, phi_deg = orientations[idx]

        if idx != perturbed_index:

            src = make_magnet(
                m["position"],
                theta_deg,
                phi_deg,
            )

            sources.append(src)
            continue

        # Perturb this magnet.
        position = np.array(
            m["position"],
            dtype=float,
        )

        extra_rotations = None

        # Determine rotation.
        _, e_phi = tangent_frame(
            theta_deg,
            phi_deg,
        )

        if mode == "translate":

            position = (
                position
                + MAX_DISPLACEMENT_MM
                * radial_inward_direction(position)
            )

        elif mode == "rot+":

            extra_rotations = [
                (MAX_ROTATION_DEG, e_phi)
            ]

        elif mode == "rot-":

            extra_rotations = [
                (-MAX_ROTATION_DEG, e_phi)
            ]

        elif mode == "combo+":

            position = (
                position
                + MAX_DISPLACEMENT_MM
                * radial_inward_direction(position)
            )

            extra_rotations = [
                (MAX_ROTATION_DEG, e_phi)
            ]

        elif mode == "combo-":

            position = (
                position
                + MAX_DISPLACEMENT_MM
                * radial_inward_direction(position)
            )

            extra_rotations = [
                (-MAX_ROTATION_DEG, e_phi)
            ]

        else:
            raise ValueError(
                f"Unknown perturbation mode: {mode}"
            )

        src = make_magnet(
            position,
            theta_deg,
            phi_deg,
            extra_rotations=extra_rotations,
        )

        sources.append(src)

    return sources


# =============================================================================
# RESPONSE CALCULATION
# =============================================================================

PERTURBATION_MODES = [
    "translate",
    "rot+",
    "rot-",
    "combo+",
    "combo-",
]


def calculate_responses(
    magnets,
    orientations,
):
    """
    Calculate all finite Delta-B responses.

    Returns
    -------
    nominal_B : ndarray, shape (3,)
        Total nominal field in mT.

    responses : dict
        responses[index][mode] = Delta-B vector in mT.
    """

    nominal_sources = build_all_sources(
        magnets,
        orientations,
    )

    nominal_B = total_sensor_field(
        nominal_sources
    )

    responses = {}

    for m in magnets:

        idx = m["index"]

        responses[idx] = {}

        for mode in PERTURBATION_MODES:

            perturbed_sources = build_perturbed_sources(
                magnets,
                orientations,
                idx,
                mode,
            )

            perturbed_B = total_sensor_field(
                perturbed_sources
            )

            responses[idx][mode] = (
                perturbed_B - nominal_B
            )

    return nominal_B, responses


# =============================================================================
# METRICS
# =============================================================================

def angle_between_deg(a, b):
    """
    Standard signed-direction angular distance in [0, 180] degrees.

    IMPORTANT:
    We do NOT sign-symmetrize this angle because +d and -d are intentionally
    different codebook states.
    """

    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)

    if na < 1e-20 or nb < 1e-20:
        return 180.0

    cosine = np.dot(a, b) / (na * nb)

    return float(
        np.degrees(
            np.arccos(
                np.clip(cosine, -1.0, 1.0)
            )
        )
    )


def direction_loss(angle_deg):
    """
    Bounded directional loss.

    0 = perfect alignment.
    1 = 90 deg error.
    2 = 180 deg error.
    """

    return angle_deg / 90.0


def magnitude_penalty(delta_B_mT):
    """
    Penalty for response magnitude below B_MIN_NT.
    """

    magnitude_nt = (
        np.linalg.norm(delta_B_mT)
        * 1e6
    )

    if magnitude_nt >= B_MIN_NT:
        return 0.0

    deficit = (
        B_MIN_NT - magnitude_nt
    ) / B_MIN_NT

    return deficit ** 2


def evaluate_solution(
    magnets,
    orientations,
    targets,
    return_details=False,
):
    """
    Evaluate the complete optimization objective.
    """

    nominal_B, responses = calculate_responses(
        magnets,
        orientations,
    )

    all_direction_losses = []
    all_magnitude_penalties = []

    per_magnet = {}

    for m in magnets:

        idx = m["index"]

        target = targets[idx]

        mode_angles = {}
        mode_magnitudes = {}
        mode_direction_losses = {}
        mode_mag_penalties = {}

        for mode in PERTURBATION_MODES:

            delta_B = responses[idx][mode]

            angle = angle_between_deg(
                delta_B,
                target,
            )

            mag_nt = (
                np.linalg.norm(delta_B)
                * 1e6
            )

            dloss = direction_loss(angle)
            mloss = magnitude_penalty(delta_B)

            mode_angles[mode] = angle
            mode_magnitudes[mode] = mag_nt
            mode_direction_losses[mode] = dloss
            mode_mag_penalties[mode] = mloss

            all_direction_losses.append(
                dloss
            )

            all_magnitude_penalties.append(
                mloss
            )

        per_magnet[idx] = {
            "target": target,
            "angles_deg": mode_angles,
            "magnitudes_nt": mode_magnitudes,
            "direction_losses": mode_direction_losses,
            "magnitude_penalties": mode_mag_penalties,
            "worst_angle_deg": max(
                mode_angles.values()
            ),
            "mean_angle_deg": np.mean(
                list(mode_angles.values())
            ),
            "minimum_magnitude_nt": min(
                mode_magnitudes.values()
            ),
        }

    mean_direction_loss = np.mean(
        all_direction_losses
    )

    worst_magnet_direction_loss = max(
        p["worst_angle_deg"] / 90.0
        for p in per_magnet.values()
    )

    mean_magnitude_penalty = np.mean(
        all_magnitude_penalties
    )

    objective = (
        W_MEAN_DIRECTION
        * mean_direction_loss
        +
        W_WORST_DIRECTION
        * worst_magnet_direction_loss
        +
        W_MAGNITUDE
        * mean_magnitude_penalty
    )

    if not return_details:
        return float(objective)

    return {
        "objective": float(objective),
        "nominal_B_mT": nominal_B,
        "responses": responses,
        "per_magnet": per_magnet,
        "mean_direction_loss": float(
            mean_direction_loss
        ),
        "worst_magnet_direction_loss": float(
            worst_magnet_direction_loss
        ),
        "mean_magnitude_penalty": float(
            mean_magnitude_penalty
        ),
    }


# =============================================================================
# PARAMETER CONVERSION
# =============================================================================

def params_to_orientations(params, n_magnets):
    """
    Convert [theta0,phi0,theta1,phi1,...] to orientation dict.
    """

    orientations = {}

    for i in range(n_magnets):

        orientations[i] = (
            float(params[2 * i]),
            float(params[2 * i + 1]),
        )

    return orientations


# =============================================================================
# BASELINE
# =============================================================================

def baseline_orientations(magnets):
    """
    Baseline configuration: all magnets magnetized +z.
    """

    return {
        m["index"]: (0.0, 0.0)
        for m in magnets
    }


# =============================================================================
# CSV OUTPUT
# =============================================================================

def save_orientations_csv(
    path,
    magnets,
    orientations,
    targets,
):
    

    rows = []

    for m in magnets:

        idx = m["index"]

        theta_deg, phi_deg = orientations[idx]

        target = targets[idx]

        moment = unit_vector(
            theta_deg,
            phi_deg,
        )

        rows.append({
            "index": idx,
            "layer": m["layer"],
            "azimuth_deg": m["azimuth_deg"],
            "x_mm": m["position"][0],
            "y_mm": m["position"][1],
            "z_mm": m["position"][2],
            "theta_deg": theta_deg,
            "phi_deg": phi_deg,
            "mx": moment[0],
            "my": moment[1],
            "mz": moment[2],
            "target_dx": target[0],
            "target_dy": target[1],
            "target_dz": target[2],
        })

    with open(
        path,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def save_targets_csv(
    path,
    magnets,
    targets,
):
    rows = []

    for m in magnets:

        d = targets[m["index"]]

        rows.append({
            "index": m["index"],
            "layer": m["layer"],
            "azimuth_deg": m["azimuth_deg"],
            "target_dx": d[0],
            "target_dy": d[1],
            "target_dz": d[2],
            "alpha": ALPHA,
        })

    with open(
        path,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def save_responses_csv(
    path,
    magnets,
    targets,
    evaluation,
):
    rows = []

    for m in magnets:

        idx = m["index"]

        target = targets[idx]

        for mode in PERTURBATION_MODES:

            delta_B = np.asarray(
                evaluation["responses"][idx][mode]
            )

            magnitude_nt = (
                np.linalg.norm(delta_B)
                * 1e6
            )

            angle = angle_between_deg(
                delta_B,
                target,
            )

            rows.append({
                "index": idx,
                "layer": m["layer"],
                "azimuth_deg": m["azimuth_deg"],
                "mode": mode,
                "dBx_mT": delta_B[0],
                "dBy_mT": delta_B[1],
                "dBz_mT": delta_B[2],
                "magnitude_nT": magnitude_nt,
                "target_dx": target[0],
                "target_dy": target[1],
                "target_dz": target[2],
                "direction_error_deg": angle,
                "snr": magnitude_nt / SENSOR_NOISE_NT,
            })

    with open(
        path,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def save_pairwise_separation_csv(
    path,
    magnets,
    evaluation,
):
    """
    Pairwise separation between the mean response direction of every pair
    of magnets.

    This is a VALIDATION metric, not the optimization objective.
    """

    mean_dirs = {}

    for m in magnets:

        idx = m["index"]

        vectors = []

        for mode in PERTURBATION_MODES:

            dB = evaluation["responses"][idx][mode]

            if np.linalg.norm(dB) > 1e-20:

                vectors.append(
                    dB / np.linalg.norm(dB)
                )

        mean_vector = np.mean(
            vectors,
            axis=0,
        )

        mean_vector /= np.linalg.norm(
            mean_vector
        )

        mean_dirs[idx] = mean_vector

    rows = []

    for i in range(len(magnets)):

        for j in range(i + 1, len(magnets)):

            a = angle_between_deg(
                mean_dirs[i],
                mean_dirs[j],
            )

            rows.append({
                "index_i": i,
                "layer_i": magnets[i]["layer"],
                "azimuth_i_deg": magnets[i]["azimuth_deg"],
                "index_j": j,
                "layer_j": magnets[j]["layer"],
                "azimuth_j_deg": magnets[j]["azimuth_deg"],
                "angular_separation_deg": a,
            })

    with open(
        path,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


# =============================================================================
# PLOTS
# =============================================================================

def plot_measurement_space(
    path,
    magnets,
    targets,
    evaluation,
    title,
    show_actual=True,
):
    """
    3-D measurement-space plot.

    Targets are plotted as dashed radial directions.
    Actual response vectors are plotted from the origin.
    """

    fig = plt.figure(
        figsize=(9, 8)
    )

    ax = fig.add_subplot(
        111,
        projection="3d",
    )

    for m in magnets:

        idx = m["index"]

        target = targets[idx]

        # Target codebook direction
        ax.quiver(
            0,
            0,
            0,
            target[0],
            target[1],
            target[2],
            linestyle="--",
            alpha=0.35,
            arrow_length_ratio=0.08,
        )

        # Actual responses
        if show_actual:

            for mode in PERTURBATION_MODES:

                dB = evaluation["responses"][idx][mode]

                norm = np.linalg.norm(dB)

                if norm < 1e-20:
                    continue

                d = dB / norm

                ax.quiver(
                    0,
                    0,
                    0,
                    d[0],
                    d[1],
                    d[2],
                    alpha=0.45,
                    arrow_length_ratio=0.06,
                )

    # Unit sphere
    u = np.linspace(
        0,
        2 * np.pi,
        40,
    )

    v = np.linspace(
        0,
        np.pi,
        20,
    )

    x = np.outer(
        np.cos(u),
        np.sin(v),
    )

    y = np.outer(
        np.sin(u),
        np.sin(v),
    )

    z = np.outer(
        np.ones_like(u),
        np.cos(v),
    )

    ax.plot_wireframe(
        x,
        y,
        z,
        alpha=0.08,
        linewidth=0.5,
    )

    ax.set_xlabel(
        r"$\Delta B_x$ direction"
    )

    ax.set_ylabel(
        r"$\Delta B_y$ direction"
    )

    ax.set_zlabel(
        r"$\Delta B_z$ direction"
    )

    ax.set_title(title)

    ax.set_box_aspect(
        [1, 1, 1]
    )

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_direction_errors(
    path,
    magnets,
    evaluation,
    title,
):
    fig = plt.figure(
        figsize=(11, 5)
    )

    ax = fig.add_subplot(111)

    labels = [
        f"{m['layer'][0].upper()}\n{int(m['azimuth_deg'])}°"
        for m in magnets
    ]

    x = np.arange(
        len(magnets)
    )

    width = 0.15

    for j, mode in enumerate(
        PERTURBATION_MODES
    ):

        values = [
            evaluation["per_magnet"][
                m["index"]
            ]["angles_deg"][mode]
            for m in magnets
        ]

        ax.bar(
            x + (j - 2) * width,
            values,
            width,
            label=mode,
        )

    ax.axhline(
        53.13,
        linestyle="--",
        label="53.13° codebook separation",
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        labels
    )

    ax.set_ylabel(
        "Direction error (deg)"
    )

    ax.set_title(title)

    ax.legend(
        ncol=3,
        fontsize=8,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_magnitudes(
    path,
    magnets,
    evaluation,
):
    fig = plt.figure(
        figsize=(11, 5)
    )

    ax = fig.add_subplot(111)

    labels = [
        f"{m['layer'][0].upper()}\n{int(m['azimuth_deg'])}°"
        for m in magnets
    ]

    x = np.arange(
        len(magnets)
    )

    width = 0.15

    for j, mode in enumerate(
        PERTURBATION_MODES
    ):

        values = [
            evaluation["per_magnet"][
                m["index"]
            ]["magnitudes_nt"][mode]
            for m in magnets
        ]

        ax.bar(
            x + (j - 2) * width,
            values,
            width,
            label=mode,
        )

    ax.axhline(
        B_MIN_NT,
        linestyle="--",
        label=f"Minimum target = {B_MIN_NT:.0f} nT",
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        labels
    )

    ax.set_ylabel(
        r"$|\Delta B|$ (nT)"
    )

    ax.set_yscale("log")

    ax.set_title(
        "Finite contact-response magnitude"
    )

    ax.legend(
        ncol=3,
        fontsize=8,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# =============================================================================
# OPTIMIZATION
# =============================================================================

def make_objective(
    magnets,
    targets,
):
    def objective(params):

        orientations = params_to_orientations(
            params,
            len(magnets),
        )

        return evaluate_solution(
            magnets,
            orientations,
            targets,
            return_details=False,
        )

    return objective


# =============================================================================
# SUMMARY
# =============================================================================

def summarize(
    magnets,
    targets,
    orientations,
    evaluation,
    optimizer_result,
):
    all_angles = []
    all_magnitudes = []

    for m in magnets:

        p = evaluation[
            "per_magnet"
        ][m["index"]]

        all_angles.extend(
            p["angles_deg"].values()
        )

        all_magnitudes.extend(
            p["magnitudes_nt"].values()
        )

    all_angles = np.asarray(
        all_angles
    )

    all_magnitudes = np.asarray(
        all_magnitudes
    )

    # Mean response direction for each magnet.
    mean_response_dirs = {}

    for m in magnets:

        idx = m["index"]

        vectors = []

        for mode in PERTURBATION_MODES:

            dB = evaluation[
                "responses"
            ][idx][mode]

            norm = np.linalg.norm(dB)

            if norm > 1e-20:

                vectors.append(
                    dB / norm
                )

        v = np.mean(
            vectors,
            axis=0,
        )

        v /= np.linalg.norm(v)

        mean_response_dirs[idx] = v

    # Pairwise minimum separation.
    pair_angles = []

    for i in range(len(magnets)):

        for j in range(i + 1, len(magnets)):

            pair_angles.append(
                angle_between_deg(
                    mean_response_dirs[i],
                    mean_response_dirs[j],
                )
            )

    pair_angles = np.asarray(
        pair_angles
    )

    summary = {
        "timestamp_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "geometry": {
            "sensor_mm": [
                X_S,
                Y_S,
                Z_S,
            ],
            "magnet_radius_mm":
                MAGNET_RADIUS_MM,
            "z_top_mm":
                Z_TOP_MM,
            "z_bottom_mm":
                Z_BOTTOM_MM,
            "n_per_layer":
                N_MAGNETS_PER_LAYER,
            "azimuths_deg":
                AZIMUTHS_DEG.tolist(),
            "cylinder_id_mm":
                CYLINDER_ID_MM,
            "cylinder_od_mm":
                CYLINDER_OD_MM,
            "cylinder_height_mm":
                CYLINDER_HEIGHT_MM,
        },

        "magnet": {
            "shape":
                MAGNET_SHAPE,
            "diameter_mm":
                MAGNET_DIAMETER_MM,
            "height_mm":
                MAGNET_HEIGHT_MM,
            "Br_mT":
                BR_MT,
        },

        "codebook": {
            "alpha":
                ALPHA,
            "theoretical_minimum_separation_deg":
                53.13010235415598,
        },

        "perturbations": {
            "max_displacement_mm":
                MAX_DISPLACEMENT_MM,
            "max_rotation_deg":
                MAX_ROTATION_DEG,
            "modes":
                PERTURBATION_MODES,
        },

        "detectability": {
            "sensor_noise_nT":
                SENSOR_NOISE_NT,
            "required_SNR":
                REQUIRED_SNR,
            "minimum_response_nT":
                B_MIN_NT,
        },

        "objective": {
            "final_value":
                float(
                    evaluation["objective"]
                ),
            "mean_direction_loss":
                float(
                    evaluation[
                        "mean_direction_loss"
                    ]
                ),
            "worst_direction_loss":
                float(
                    evaluation[
                        "worst_magnet_direction_loss"
                    ]
                ),
            "mean_magnitude_penalty":
                float(
                    evaluation[
                        "mean_magnitude_penalty"
                    ]
                ),
        },

        "results": {
            "mean_direction_error_deg":
                float(
                    np.mean(all_angles)
                ),
            "rms_direction_error_deg":
                float(
                    np.sqrt(
                        np.mean(
                            all_angles ** 2
                        )
                    )
                ),
            "max_direction_error_deg":
                float(
                    np.max(all_angles)
                ),
            "p95_direction_error_deg":
                float(
                    np.percentile(
                        all_angles,
                        95,
                    )
                ),
            "minimum_response_nT":
                float(
                    np.min(all_magnitudes)
                ),
            "median_response_nT":
                float(
                    np.median(all_magnitudes)
                ),
            "minimum_SNR":
                float(
                    np.min(all_magnitudes)
                    / SENSOR_NOISE_NT
                ),
            "minimum_pairwise_mean_response_separation_deg":
                float(
                    np.min(pair_angles)
                ),
        },

        "orientations": {
            str(m["index"]): {
                "layer":
                    m["layer"],
                "azimuth_deg":
                    m["azimuth_deg"],
                "theta_deg":
                    orientations[
                        m["index"]
                    ][0],
                "phi_deg":
                    orientations[
                        m["index"]
                    ][1],
            }
            for m in magnets
        },

        "optimizer": {
            "de_fun":
                float(
                    optimizer_result.fun
                ),
            "de_nit":
                int(
                    optimizer_result.nit
                ),
            "de_nfev":
                int(
                    optimizer_result.nfev
                ),
            "success":
                bool(
                    optimizer_result.success
                ),
            "message":
                str(
                    optimizer_result.message
                ),
        },
    }

    return summary


# =============================================================================
# MAIN
# =============================================================================

def run():
    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    print()
    print("=" * 80)
    print(
        "CODEBOOK-BASED MAGNET ORIENTATION OPTIMIZATION"
    )
    print("=" * 80)

    print()
    print("Geometry")
    print("--------")
    print(
        f"Sensor:                 "
        f"({X_S}, {Y_S}, {Z_S}) mm"
    )
    print(
        f"Magnets per layer:      "
        f"{N_MAGNETS_PER_LAYER}"
    )
    print(
        f"Magnet radius:          "
        f"{MAGNET_RADIUS_MM:.2f} mm"
    )
    print(
        f"Top z:                  "
        f"{Z_TOP_MM:.2f} mm"
    )
    print(
        f"Bottom z:               "
        f"{Z_BOTTOM_MM:.2f} mm"
    )

    print()
    print("Codebook")
    print("--------")
    print(
        f"alpha:                  "
        f"{ALPHA:.2f}"
    )
    print(
        "theoretical minimum:    "
        "53.130 deg"
    )

    print()
    print("Perturbation model")
    print("------------------")
    print(
        f"translation:            "
        f"{MAX_DISPLACEMENT_MM:.2f} mm inward"
    )
    print(
        f"rotation:               "
        f"{MAX_ROTATION_DEG:.2f} deg"
    )

    print()
    print("Detectability")
    print("-------------")
    print(
        f"sensor noise:           "
        f"{SENSOR_NOISE_NT:.1f} nT"
    )
    print(
        f"required SNR:           "
        f"{REQUIRED_SNR:.1f}"
    )
    print(
        f"minimum DeltaB target:  "
        f"{B_MIN_NT:.1f} nT"
    )

    magnets = build_geometry()

    targets = build_codebook(
        magnets
    )

    # -------------------------------------------------------------------------
    # Baseline
    # -------------------------------------------------------------------------

    print()
    print(
        "=" * 80
    )
    print("EVALUATING +Z BASELINE")
    print(
        "=" * 80
    )

    baseline = baseline_orientations(
        magnets
    )

    baseline_eval = evaluate_solution(
        magnets,
        baseline,
        targets,
        return_details=True,
    )

    print(
        f"Baseline objective: "
        f"{baseline_eval['objective']:.6f}"
    )

    baseline_angles = []

    for m in magnets:

        baseline_angles.extend(
            baseline_eval[
                "per_magnet"
            ][m["index"]][
                "angles_deg"
            ].values()
        )

    print(
        f"Baseline mean direction error: "
        f"{np.mean(baseline_angles):.3f} deg"
    )

    print(
        f"Baseline max direction error:  "
        f"{np.max(baseline_angles):.3f} deg"
    )

    # -------------------------------------------------------------------------
    # Objective
    # -------------------------------------------------------------------------

    objective = make_objective(
        magnets,
        targets,
    )

    bounds = (
        [THETA_RANGE_DEG, PHI_RANGE_DEG]
        * len(magnets)
    )

    print()
    print(
        "=" * 80
    )
    print("RUNNING DIFFERENTIAL EVOLUTION")
    print(
        "=" * 80
    )

    print(
        f"Free variables: "
        f"{len(bounds)}"
    )

    print(
        f"Population multiplier: "
        f"{DE_POPSIZE}"
    )

    print(
        f"Maximum generations: "
        f"{DE_MAXITER}"
    )

    print(
        f"Seed: "
        f"{DE_SEED}"
    )

    de_result = differential_evolution(
        objective,
        bounds=bounds,
        seed=DE_SEED,
        popsize=DE_POPSIZE,
        maxiter=DE_MAXITER,
        tol=DE_TOL,
        polish=False,
        updating="deferred",
        workers=1,
        disp=True,
    )

    best_x = de_result.x.copy()

    # -------------------------------------------------------------------------
    # Optional local polish
    # -------------------------------------------------------------------------

    if POLISH_WITH_NELDER_MEAD:

        print()
        print(
            "=" * 80
        )
        print(
            "LOCAL POLISH: NELDER-MEAD"
        )
        print(
            "=" * 80
        )

        nm_result = minimize(
            objective,
            best_x,
            method="Nelder-Mead",
            bounds=bounds,
            options={
                "xatol": 1e-3,
                "fatol": 1e-5,
                "maxiter": 1500,
                "disp": True,
            },
        )

        if nm_result.fun < de_result.fun:

            best_x = nm_result.x.copy()

            print(
                "Nelder-Mead improved the DE solution."
            )

        else:

            print(
                "Nelder-Mead did not improve the DE solution."
            )

    else:
        nm_result = None

    # -------------------------------------------------------------------------
    # Final evaluation
    # -------------------------------------------------------------------------

    orientations = params_to_orientations(
        best_x,
        len(magnets),
    )

    final_eval = evaluate_solution(
        magnets,
        orientations,
        targets,
        return_details=True,
    )

    # Extract final performance metrics before printing.
    all_direction_errors = [
        angle
        for m in magnets
        for angle in final_eval["per_magnet"][
            m["index"]
        ]["angles_deg"].values()
    ]

    all_response_magnitudes = [
        magnitude
        for m in magnets
        for magnitude in final_eval["per_magnet"][
            m["index"]
        ]["magnitudes_nt"].values()
    ]

    mean_direction_error = np.mean(all_direction_errors)
    max_direction_error = max(all_direction_errors)
    min_response_magnitude = min(all_response_magnitudes)

    print()
    print("=" * 80)
    print("FINAL OPTIMIZED RESULT")
    print("=" * 80)

    print(
        f"Final objective: "
        f"{final_eval['objective']:.6f}"
    )

    print(
        f"Mean direction error: "
        f"{mean_direction_error:.3f} deg"
    )

    print(
        f"Maximum direction error: "
        f"{max_direction_error:.3f} deg"
    )

    print(
        f"Minimum response magnitude: "
        f"{min_response_magnitude:.3f} nT"
    )

    print()
    print("Optimized orientations:")

    for m in magnets:

        idx = m["index"]

        theta, phi = orientations[idx]

        print(
            f"  {m['layer']:>6s} "
            f"{m['azimuth_deg']:6.1f} deg: "
            f"theta={theta:8.3f} deg, "
            f"phi={phi:8.3f} deg"
        )

    # -------------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------------

    save_orientations_csv(
        os.path.join(
            OUTPUT_DIR,
            "optimized_orientations.csv",
        ),
        magnets,
        orientations,
        targets,
    )

    save_targets_csv(
        os.path.join(
            OUTPUT_DIR,
            "codebook_targets.csv",
        ),
        magnets,
        targets,
    )

    save_responses_csv(
        os.path.join(
            OUTPUT_DIR,
            "response_vectors.csv",
        ),
        magnets,
        targets,
        final_eval,
    )

    save_pairwise_separation_csv(
        os.path.join(
            OUTPUT_DIR,
            "pairwise_response_separation.csv",
        ),
        magnets,
        final_eval,
    )

    # -------------------------------------------------------------------------
    # Plots
    # -------------------------------------------------------------------------

    plot_measurement_space(
        os.path.join(
            OUTPUT_DIR,
            "measurement_space_before.png",
        ),
        magnets,
        targets,
        baseline_eval,
        "Baseline (+Z): measurement-space responses vs codebook",
    )

    plot_measurement_space(
        os.path.join(
            OUTPUT_DIR,
            "measurement_space_after.png",
        ),
        magnets,
        targets,
        final_eval,
        "Optimized: measurement-space responses vs codebook",
    )

    plot_direction_errors(
        os.path.join(
            OUTPUT_DIR,
            "codebook_direction_error.png",
        ),
        magnets,
        final_eval,
        "Optimized codebook direction error",
    )

    plot_magnitudes(
        os.path.join(
            OUTPUT_DIR,
            "response_magnitude.png",
        ),
        magnets,
        final_eval,
    )

    summary = summarize(
        magnets,
        targets,
        orientations,
        final_eval,
        de_result,
    )

    summary["baseline"] = {
        "objective":
            float(
                baseline_eval["objective"]
            ),
        "mean_direction_error_deg":
            float(
                np.mean(
                    baseline_angles
                )
            ),
        "max_direction_error_deg":
            float(
                np.max(
                    baseline_angles
                )
            ),
    }

    summary["local_polish"] = (
        None
        if nm_result is None
        else {
            "fun":
                float(
                    nm_result.fun
                ),
            "nit":
                int(
                    nm_result.nit
                ),
            "nfev":
                int(
                    nm_result.nfev
                ),
        }
    )

    with open(
        os.path.join(
            OUTPUT_DIR,
            "summary.json",
        ),
        "w",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
            default=lambda o:
                o.tolist()
                if isinstance(o, np.ndarray)
                else o.item()
                if isinstance(
                    o,
                    (
                        np.floating,
                        np.integer,
                    ),
                )
                else str(o),
        )

    print()
    print(
        "=" * 80
    )
    print("SAVED OUTPUTS")
    print(
        "=" * 80
    )

    for filename in sorted(
        os.listdir(OUTPUT_DIR)
    ):
        print(
            f"  {os.path.join(OUTPUT_DIR, filename)}"
        )

    print()
    print(
        "Optimization complete."
    )


if __name__ == "__main__":
    run()