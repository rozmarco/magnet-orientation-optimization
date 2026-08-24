"""
Measurement-space coordinate-frame + magnet-orientation optimization.

WHAT THIS VERSION CHANGES
--------------------------
Instead of forcing DeltaB in the sensor's physical XYZ frame to match a
prescribed 3-D spherical codebook, this script asks a more physical question:

    Is there a single rotated measurement-space coordinate frame in which
    DeltaB_xy encodes the magnet's physical azimuth while the remaining
    DeltaB_z information helps distinguish top from bottom?

The sensor still measures the ordinary physical XYZ field.  A single global
rotation R is then applied to measurement space:

    B_frame = R^T B_sensor

Polar/azimuth quantities are defined in this rotated frame.

OPTIMIZATION VARIABLES
----------------------
27 variables total:
    24 magnet-orientation variables:
        (theta_i, phi_i), i=0..11
    3 measurement-frame rotation-vector variables:
        rx, ry, rz [deg]

The frame is GLOBAL: one frame is shared by every magnet and every
perturbation.  This prevents the optimizer from choosing a different frame
for each response.

OBJECTIVE
---------
For every finite perturbation of every magnet:

1. XY azimuth loss
       J_xy = 1 - dot(DeltaB_xy_hat, t_xy)

   where t_xy points toward the physical azimuth of the perturbed magnet.
   J_xy = 0 means perfect azimuthal agreement.
   The loss depends only on DeltaB_x/DeltaB_y in the chosen frame.

2. XY magnitude penalty
       J_mag = penalty(|DeltaB_xy| < B_MIN)

   This specifically protects the component used for azimuth encoding.

3. Layer soft-margin loss
       score = layer_sign * DeltaB_z_hat
       J_layer = max(0, LAYER_MARGIN - score)^2

   This encourages top responses to occupy one side of measurement space and
   bottom responses the other side, without requiring every perturbation to
   have one exact 3-D vector.

4. Robustness across perturbation modes
   The five perturbations of a magnet do NOT need identical 3-D vectors.
   They only need to preserve the magnet's XY azimuth identity and satisfy the
   layer constraint.

PERTURBATIONS
-------------
    translate
    rot+
    rot-
    combo+
    combo-

The current finite 5-mm inward displacement and +/-45 deg rotation are kept
as the representative perturbation model.  This remains a first-order model;
a future version can replace it with a force/deformation distribution.

TWO EXPERIMENTS ARE RUN
-----------------------
A. Baseline frame search:
   Keep all magnets at +z and optimize ONLY the measurement frame.  This
   answers: "Does a rotated coordinate frame help even before changing the
   magnet orientations?"

B. Joint optimization:
   Optimize the 12 magnet orientations AND the single global measurement
   frame.

OUTPUTS
-------
    codebook_xy_layer_frame_optimization/
        summary.json
        optimized_orientations.csv
        measurement_frame.csv
        response_vectors.csv
        baseline_response_vectors.csv
        convergence.csv
        pairwise_response_separation.csv
        measurement_space_sensor_xyz.png
        measurement_space_baseline_frame.png
        measurement_space_optimized_frame.png
        xy_azimuth_errors.png
        xy_azimuth_polar.png
        layer_scores.png
        response_magnitudes.png

Run:
    python optimize_codebook_xy_layer_frame.py

For a quick test, reduce DE_POPSIZE and DE_MAXITER below.
"""

import csv
import json
import os
from datetime import datetime, timezone

import numpy as np
import matplotlib.pyplot as plt
import magpylib as magpy
from scipy.optimize import differential_evolution, minimize
from scipy.spatial.transform import Rotation


# =============================================================================
# CONFIGURATION
# =============================================================================

# Sensor
X_S = 12.0
Y_S = 0.0
Z_S = 0.0

# Surrounding cylinder
CYLINDER_ID_MM = 25.4
CYLINDER_OD_MM = 48.0
CYLINDER_HEIGHT_MM = 50.0

# Individual permanent magnet
MAGNET_SHAPE = "cylinder"
MAGNET_DIAMETER_MM = 8
MAGNET_HEIGHT_MM = 7
BR_MT = 1195.0

# Exact magnet arrangement
N_MAGNETS_PER_LAYER = 4
MAGNET_RADIUS_MM = 18.5
Z_TOP_MM = +25.0
Z_BOTTOM_MM = -25.0

AZIMUTHS_DEG = np.arange(
    0.0 + (360.0 / N_MAGNETS_PER_LAYER) / 2.0,
    360.0 + (360.0 / N_MAGNETS_PER_LAYER) / 2.0,
    360.0 / N_MAGNETS_PER_LAYER,
)

# +1 top, -1 bottom
TOP_SIGN = +1.0
BOTTOM_SIGN = -1.0

# Contact perturbation model
MAX_DISPLACEMENT_MM = 5.0
MAX_ROTATION_DEG = 45.0

USE_TRANSLATION = True
USE_ROTATION = True
USE_COMBINED = True

PERTURBATION_MODES = [
    "translate",
    "rot+",
    "rot-",
    "combo+",
    "combo-",
]

# Sensor detectability
SENSOR_NOISE_NT = 100.0
REQUIRED_SNR = 10.0
B_MIN_NT = SENSOR_NOISE_NT * REQUIRED_SNR

# -----------------------------------------------------------------------------
# New objective weights
# -----------------------------------------------------------------------------
# These are deliberately separated so they can be tuned independently.

# XY azimuth identity: primary objective.
W_XY_AZIMUTH = 1.0

# Penalize the worst perturbation of each magnet so one mode cannot fail badly.
W_WORST_XY_AZIMUTH = 0.75

# Keep the XY component detectable.
W_XY_MAGNITUDE = 1.0

# Top/bottom separation using the soft z-margin.
W_LAYER = 1.0

# Worst layer-margin violation for each magnet.
W_WORST_LAYER = 0.50

# Soft normalized z-margin.  A response gets zero layer loss when
# layer_sign * normalized_DeltaB_z >= this value.
LAYER_MARGIN = 0.25

# Optional small penalty for responses whose TOTAL DeltaB is tiny.  Set to 0
# if you want detectability to be exclusively about DeltaB_xy.
W_TOTAL_MAGNITUDE = 0.0

# -----------------------------------------------------------------------------
# Frame parameterization
# -----------------------------------------------------------------------------
# The frame rotation is represented as a rotation vector in degrees.
# If R maps frame coordinates -> sensor XYZ coordinates:
#       B_frame = R.T @ B_sensor
#
# The bounds allow a completely general 3-D orientation.
FRAME_ROTATION_RANGE_DEG = (-180.0, 180.0)

# -----------------------------------------------------------------------------
# Magnet orientation bounds
# -----------------------------------------------------------------------------
THETA_RANGE_DEG = (0.0, 180.0)
PHI_RANGE_DEG = (0.0, 360.0)

# -----------------------------------------------------------------------------
# Differential Evolution
# -----------------------------------------------------------------------------
DE_POPSIZE = 8
DE_MAXITER = 60
DE_SEED = 0
DE_TOL = 1e-3
POLISH_WITH_NELDER_MEAD = True

# -----------------------------------------------------------------------------
# Baseline frame-only search
# -----------------------------------------------------------------------------
RUN_BASELINE_FRAME_SEARCH = True
BASELINE_FRAME_POPSIZE = 8
BASELINE_FRAME_MAXITER = 40
BASELINE_FRAME_SEED = 0

OUTPUT_DIR = "codebook_xy_layer_frame_optimization"


# =============================================================================
# GEOMETRY
# =============================================================================

def build_geometry():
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
# MAGNET ORIENTATION
# =============================================================================

def unit_vector(theta_deg, phi_deg):
    theta = np.deg2rad(theta_deg)
    phi = np.deg2rad(phi_deg)
    return np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta),
    ])


def tangent_frame(theta_deg, phi_deg):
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
    if MAGNET_SHAPE != "cylinder":
        raise ValueError(f"Unsupported MAGNET_SHAPE={MAGNET_SHAPE!r}")

    src = magpy.magnet.Cylinder(
        polarization=(0.0, 0.0, BR_MT / 1000.0),
        dimension=(MAGNET_DIAMETER_MM, MAGNET_HEIGHT_MM),
        position=tuple(position),
    )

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
    _, e_phi = tangent_frame(theta_deg, phi_deg)
    perturbations = []

    if USE_TRANSLATION:
        perturbations.append(("translate", 0.0, None))

    if USE_ROTATION:
        perturbations.append(("rot+", 0.0, [(MAX_ROTATION_DEG, e_phi)]))
        perturbations.append(("rot-", 0.0, [(-MAX_ROTATION_DEG, e_phi)]))

    if USE_COMBINED:
        perturbations.append(("combo+", 1.0, [(MAX_ROTATION_DEG, e_phi)]))
        perturbations.append(("combo-", 1.0, [(-MAX_ROTATION_DEG, e_phi)]))

    return perturbations


# =============================================================================
# FIELD MODEL
# =============================================================================

def build_all_sources(magnets, orientations):
    sources = []
    for m in magnets:
        theta_deg, phi_deg = orientations[m["index"]]
        sources.append(make_magnet(m["position"], theta_deg, phi_deg))
    return sources


def total_sensor_field(sources):
    B = np.asarray(
        magpy.getB(
            sources,
            (X_S, Y_S, Z_S),
            sumup=True,
        ),
        dtype=float,
    )
    return B


def build_perturbed_sources(magnets, orientations, perturbed_index, mode):
    sources = []

    for m in magnets:
        idx = m["index"]
        theta_deg, phi_deg = orientations[idx]

        if idx != perturbed_index:
            sources.append(make_magnet(m["position"], theta_deg, phi_deg))
            continue

        position = np.array(m["position"], dtype=float)
        extra_rotations = None
        _, e_phi = tangent_frame(theta_deg, phi_deg)

        if mode == "translate":
            position += MAX_DISPLACEMENT_MM * radial_inward_direction(position)
        elif mode == "rot+":
            extra_rotations = [(MAX_ROTATION_DEG, e_phi)]
        elif mode == "rot-":
            extra_rotations = [(-MAX_ROTATION_DEG, e_phi)]
        elif mode == "combo+":
            position += MAX_DISPLACEMENT_MM * radial_inward_direction(position)
            extra_rotations = [(MAX_ROTATION_DEG, e_phi)]
        elif mode == "combo-":
            position += MAX_DISPLACEMENT_MM * radial_inward_direction(position)
            extra_rotations = [(-MAX_ROTATION_DEG, e_phi)]
        else:
            raise ValueError(f"Unknown perturbation mode: {mode}")

        sources.append(
            make_magnet(
                position,
                theta_deg,
                phi_deg,
                extra_rotations=extra_rotations,
            )
        )

    return sources


def calculate_responses(magnets, orientations):
    nominal_sources = build_all_sources(magnets, orientations)
    nominal_B = total_sensor_field(nominal_sources)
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
            perturbed_B = total_sensor_field(perturbed_sources)
            responses[idx][mode] = perturbed_B - nominal_B

    return nominal_B, responses


# =============================================================================
# MEASUREMENT-SPACE FRAME
# =============================================================================

def frame_rotation_matrix(frame_rotvec_deg):
    """
    Convert the 3-component rotation vector to a proper 3-D rotation matrix.

    Convention:
        B_sensor = R @ B_frame
        B_frame  = R.T @ B_sensor

    Thus the columns of R are the new frame axes expressed in sensor XYZ.
    """
    rotvec_rad = np.deg2rad(np.asarray(frame_rotvec_deg, dtype=float))
    return Rotation.from_rotvec(rotvec_rad).as_matrix()


def transform_response_to_frame(delta_B_sensor_mT, frame_R):
    return frame_R.T @ np.asarray(delta_B_sensor_mT, dtype=float)


def xy_target_unit(azimuth_deg):
    phi = np.deg2rad(azimuth_deg)
    return np.array([np.cos(phi), np.sin(phi)])


def frame_coordinates(delta_B_sensor_mT, frame_R):
    b = transform_response_to_frame(delta_B_sensor_mT, frame_R)
    return b


# =============================================================================
# OBJECTIVE METRICS
# =============================================================================

def magnitude_nt(delta_B_mT):
    return float(np.linalg.norm(delta_B_mT) * 1e6)


def xy_magnitude_nt(delta_B_frame_mT):
    return float(np.linalg.norm(delta_B_frame_mT[:2]) * 1e6)


def xy_azimuth_deg(delta_B_frame_mT):
    xy = np.asarray(delta_B_frame_mT[:2], dtype=float)
    n = np.linalg.norm(xy)
    if n < 1e-20:
        return np.nan
    return float(np.degrees(np.arctan2(xy[1], xy[0])) % 360.0)


def circular_error_deg(actual_deg, target_deg):
    if not np.isfinite(actual_deg):
        return 180.0
    err = (actual_deg - target_deg + 180.0) % 360.0 - 180.0
    return float(err)


def xy_azimuth_loss(delta_B_frame_mT, target_azimuth_deg):
    """
    J_xy = 1 - dot(b_xy_hat, t_xy).

    0   = perfect XY directional encoding
    1   = 90-degree error
    2   = 180-degree/opposite-direction error

    Bz is not used here.
    """
    xy = np.asarray(delta_B_frame_mT[:2], dtype=float)
    n = np.linalg.norm(xy)
    if n < 1e-20:
        return 2.0
    t = xy_target_unit(target_azimuth_deg)
    cosine = np.clip(np.dot(xy / n, t), -1.0, 1.0)
    return float(1.0 - cosine)


def xy_magnitude_penalty(delta_B_frame_mT):
    """
    Penalize only the component used for azimuth encoding.
    """
    mag = xy_magnitude_nt(delta_B_frame_mT)
    if mag >= B_MIN_NT:
        return 0.0
    deficit = (B_MIN_NT - mag) / B_MIN_NT
    return float(deficit ** 2)


def total_magnitude_penalty(delta_B_sensor_mT):
    mag = magnitude_nt(delta_B_sensor_mT)
    if mag >= B_MIN_NT:
        return 0.0
    deficit = (B_MIN_NT - mag) / B_MIN_NT
    return float(deficit ** 2)


def layer_margin_loss(delta_B_frame_mT, layer_sign):
    """
    Soft layer separation:

        score = layer_sign * normalized(DeltaB_z)
        loss  = max(0, margin - score)^2

    Top should have positive z' and bottom negative z'.
    No exact z' target is imposed.
    """
    norm = np.linalg.norm(delta_B_frame_mT)
    if norm < 1e-20:
        score = 0.0
    else:
        score = layer_sign * delta_B_frame_mT[2] / norm

    violation = max(0.0, LAYER_MARGIN - score)
    return float(violation ** 2), float(score)


def mean_response_direction(magnets, responses, idx):
    vectors = []
    for mode in PERTURBATION_MODES:
        dB = np.asarray(responses[idx][mode], dtype=float)
        n = np.linalg.norm(dB)
        if n > 1e-20:
            vectors.append(dB / n)
    if not vectors:
        return np.zeros(3)
    v = np.mean(vectors, axis=0)
    n = np.linalg.norm(v)
    return v / n if n > 1e-20 else np.zeros(3)


def evaluate_solution(magnets, orientations, frame_rotvec_deg, return_details=False):
    nominal_B, responses = calculate_responses(magnets, orientations)
    frame_R = frame_rotation_matrix(frame_rotvec_deg)

    xy_losses = []
    xy_mag_penalties = []
    layer_losses = []
    total_mag_penalties = []

    per_magnet = {}

    for m in magnets:
        idx = m["index"]
        target_az = m["azimuth_deg"]
        layer_sign = m["layer_sign"]

        mode_data = {}

        for mode in PERTURBATION_MODES:
            dB_sensor = np.asarray(responses[idx][mode], dtype=float)
            dB_frame = frame_coordinates(dB_sensor, frame_R)

            xy_loss = xy_azimuth_loss(dB_frame, target_az)
            xy_mag_loss = xy_magnitude_penalty(dB_frame)
            layer_loss, layer_score = layer_margin_loss(dB_frame, layer_sign)
            total_mag_loss = total_magnitude_penalty(dB_sensor)

            xy_angle = xy_azimuth_deg(dB_frame)
            xy_error = circular_error_deg(xy_angle, target_az)

            data = {
                "delta_B_sensor_mT": dB_sensor,
                "delta_B_frame_mT": dB_frame,
                "xy_azimuth_deg": xy_angle,
                "xy_error_deg": xy_error,
                "xy_loss": xy_loss,
                "xy_magnitude_nt": xy_magnitude_nt(dB_frame),
                "xy_magnitude_penalty": xy_mag_loss,
                "total_magnitude_nt": magnitude_nt(dB_sensor),
                "total_magnitude_penalty": total_mag_loss,
                "layer_score": layer_score,
                "layer_loss": layer_loss,
            }
            mode_data[mode] = data

            xy_losses.append(xy_loss)
            xy_mag_penalties.append(xy_mag_loss)
            layer_losses.append(layer_loss)
            total_mag_penalties.append(total_mag_loss)

        per_mode_xy = [mode_data[mode]["xy_loss"] for mode in PERTURBATION_MODES]
        per_mode_layer = [mode_data[mode]["layer_loss"] for mode in PERTURBATION_MODES]

        per_magnet[idx] = {
            "target_azimuth_deg": target_az,
            "mode_data": mode_data,
            "mean_xy_loss": float(np.mean(per_mode_xy)),
            "worst_xy_loss": float(np.max(per_mode_xy)),
            "mean_xy_error_deg": float(np.mean([
                abs(mode_data[mode]["xy_error_deg"])
                for mode in PERTURBATION_MODES
            ])),
            "worst_xy_error_deg": float(np.max([
                abs(mode_data[mode]["xy_error_deg"])
                for mode in PERTURBATION_MODES
            ])),
            "minimum_xy_magnitude_nt": float(np.min([
                mode_data[mode]["xy_magnitude_nt"]
                for mode in PERTURBATION_MODES
            ])),
            "mean_layer_loss": float(np.mean(per_mode_layer)),
            "worst_layer_loss": float(np.max(per_mode_layer)),
            "minimum_layer_score": float(np.min([
                mode_data[mode]["layer_score"]
                for mode in PERTURBATION_MODES
            ])),
        }

    mean_xy = float(np.mean(xy_losses))
    worst_xy = float(np.mean([
        p["worst_xy_loss"] for p in per_magnet.values()
    ]))
    mean_xy_mag = float(np.mean(xy_mag_penalties))
    mean_layer = float(np.mean(layer_losses))
    worst_layer = float(np.mean([
        p["worst_layer_loss"] for p in per_magnet.values()
    ]))
    mean_total_mag = float(np.mean(total_mag_penalties))

    objective = (
        W_XY_AZIMUTH * mean_xy
        + W_WORST_XY_AZIMUTH * worst_xy
        + W_XY_MAGNITUDE * mean_xy_mag
        + W_LAYER * mean_layer
        + W_WORST_LAYER * worst_layer
        + W_TOTAL_MAGNITUDE * mean_total_mag
    )

    if not return_details:
        return float(objective)

    return {
        "objective": float(objective),
        "nominal_B_mT": nominal_B,
        "responses": responses,
        "frame_R": frame_R,
        "frame_rotvec_deg": np.asarray(frame_rotvec_deg, dtype=float),
        "per_magnet": per_magnet,
        "mean_xy_loss": mean_xy,
        "worst_xy_loss": worst_xy,
        "mean_xy_magnitude_penalty": mean_xy_mag,
        "mean_layer_loss": mean_layer,
        "worst_layer_loss": worst_layer,
        "mean_total_magnitude_penalty": mean_total_mag,
    }


# =============================================================================
# PARAMETER CONVERSION
# =============================================================================

def params_to_orientations(params, n_magnets):
    orientations = {}
    for i in range(n_magnets):
        orientations[i] = (
            float(params[2 * i]),
            float(params[2 * i + 1]),
        )
    return orientations


def split_joint_params(params, n_magnets):
    n_mag_vars = 2 * n_magnets
    orientations = params_to_orientations(params[:n_mag_vars], n_magnets)
    frame_rotvec = np.asarray(params[n_mag_vars:n_mag_vars + 3], dtype=float)
    return orientations, frame_rotvec


def baseline_orientations(magnets):
    return {m["index"]: (0.0, 0.0) for m in magnets}


# =============================================================================
# FRAME-ONLY BASELINE SEARCH
# =============================================================================

def make_baseline_frame_objective(magnets, orientations):
    def objective(frame_params):
        return evaluate_solution(
            magnets,
            orientations,
            frame_params,
            return_details=False,
        )
    return objective


def optimize_baseline_frame(magnets, baseline):
    print()
    print("=" * 80)
    print("BASELINE: SEARCHING FOR A BETTER MEASUREMENT COORDINATE FRAME")
    print("=" * 80)

    identity = np.zeros(3)
    identity_eval = evaluate_solution(
        magnets,
        baseline,
        identity,
        return_details=True,
    )

    objective = make_baseline_frame_objective(magnets, baseline)
    bounds = [FRAME_ROTATION_RANGE_DEG] * 3

    result = differential_evolution(
        objective,
        bounds=bounds,
        seed=BASELINE_FRAME_SEED,
        popsize=BASELINE_FRAME_POPSIZE,
        maxiter=BASELINE_FRAME_MAXITER,
        tol=DE_TOL,
        polish=False,
        updating="deferred",
        workers=1,
        disp=True,
    )

    best = result.x.copy()
    best_eval = evaluate_solution(
        magnets,
        baseline,
        best,
        return_details=True,
    )

    print()
    print(f"Identity-frame objective: {identity_eval['objective']:.6f}")
    print(f"Best-frame objective:     {best_eval['objective']:.6f}")
    print(f"Best frame rotvec [deg]:  {best}")

    return {
        "identity_params": identity,
        "identity_eval": identity_eval,
        "best_params": best,
        "best_eval": best_eval,
        "optimizer_result": result,
    }


# =============================================================================
# CSV OUTPUT
# =============================================================================

def save_orientations_csv(path, magnets, orientations):
    rows = []
    for m in magnets:
        idx = m["index"]
        theta_deg, phi_deg = orientations[idx]
        moment = unit_vector(theta_deg, phi_deg)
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
        })
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_frame_csv(path, frame_rotvec_deg, frame_R, label):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "parameter", "value"])
        for name, value in zip(["rx_deg", "ry_deg", "rz_deg"], frame_rotvec_deg):
            writer.writerow([label, name, float(value)])
        for i, axis in enumerate(["x_prime", "y_prime", "z_prime"]):
            writer.writerow([label, f"{axis}_in_sensor_XYZ_x", frame_R[0, i]])
            writer.writerow([label, f"{axis}_in_sensor_XYZ_y", frame_R[1, i]])
            writer.writerow([label, f"{axis}_in_sensor_XYZ_z", frame_R[2, i]])


def save_responses_csv(path, magnets, evaluation, label):
    rows = []
    for m in magnets:
        idx = m["index"]
        for mode in PERTURBATION_MODES:
            d = evaluation["per_magnet"][idx]["mode_data"][mode]
            b_sensor = d["delta_B_sensor_mT"]
            b_frame = d["delta_B_frame_mT"]
            rows.append({
                "solution": label,
                "index": idx,
                "layer": m["layer"],
                "layer_sign": m["layer_sign"],
                "azimuth_deg": m["azimuth_deg"],
                "mode": mode,
                "dBx_sensor_mT": b_sensor[0],
                "dBy_sensor_mT": b_sensor[1],
                "dBz_sensor_mT": b_sensor[2],
                "dBx_frame_mT": b_frame[0],
                "dBy_frame_mT": b_frame[1],
                "dBz_frame_mT": b_frame[2],
                "xy_azimuth_deg": d["xy_azimuth_deg"],
                "xy_error_deg": d["xy_error_deg"],
                "xy_loss": d["xy_loss"],
                "xy_magnitude_nT": d["xy_magnitude_nt"],
                "xy_magnitude_penalty": d["xy_magnitude_penalty"],
                "total_magnitude_nT": d["total_magnitude_nt"],
                "layer_score": d["layer_score"],
                "layer_loss": d["layer_loss"],
                "snr_xy": d["xy_magnitude_nt"] / SENSOR_NOISE_NT,
                "snr_total": d["total_magnitude_nt"] / SENSOR_NOISE_NT,
            })
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_pairwise_separation_csv(path, magnets, evaluation):
    mean_dirs = {}
    for m in magnets:
        idx = m["index"]
        vectors = []
        for mode in PERTURBATION_MODES:
            dB = evaluation["responses"][idx][mode]
            n = np.linalg.norm(dB)
            if n > 1e-20:
                vectors.append(dB / n)
        if vectors:
            v = np.mean(vectors, axis=0)
            n = np.linalg.norm(v)
            mean_dirs[idx] = v / n if n > 1e-20 else np.zeros(3)
        else:
            mean_dirs[idx] = np.zeros(3)

    rows = []
    for i in range(len(magnets)):
        for j in range(i + 1, len(magnets)):
            a = mean_dirs[i]
            b = mean_dirs[j]
            na = np.linalg.norm(a)
            nb = np.linalg.norm(b)
            if na < 1e-20 or nb < 1e-20:
                sep = 180.0
            else:
                sep = float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))
            rows.append({
                "index_i": i,
                "layer_i": magnets[i]["layer"],
                "azimuth_i_deg": magnets[i]["azimuth_deg"],
                "index_j": j,
                "layer_j": magnets[j]["layer"],
                "azimuth_j_deg": magnets[j]["azimuth_deg"],
                "angular_separation_deg": sep,
            })

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_convergence_csv(path, history):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["generation", "objective"])
        writer.writeheader()
        writer.writerows(history)


# =============================================================================
# PLOTS
# =============================================================================

def plot_measurement_space(path, magnets, evaluation, title):
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")

    for m in magnets:
        idx = m["index"]
        for mode in PERTURBATION_MODES:
            d = evaluation["per_magnet"][idx]["mode_data"][mode]
            b = np.asarray(d["delta_B_frame_mT"])
            n = np.linalg.norm(b)
            if n < 1e-20:
                continue
            u = b / n
            ax.quiver(0, 0, 0, u[0], u[1], u[2], alpha=0.35, arrow_length_ratio=0.06)

    # Physical-codebook azimuth directions in the chosen frame.
    for az in AZIMUTHS_DEG:
        t = xy_target_unit(az)
        ax.quiver(0, 0, 0, t[0], t[1], 0, linestyle="--", alpha=0.25, arrow_length_ratio=0.05)

    ax.set_xlabel(r"$\Delta B_{x'}$ direction")
    ax.set_ylabel(r"$\Delta B_{y'}$ direction")
    ax.set_zlabel(r"$\Delta B_{z'}$ direction")
    ax.set_title(title)
    ax.set_box_aspect([1, 1, 1])
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_xy_azimuth_errors(path, magnets, evaluation):
    fig = plt.figure(figsize=(11, 5))
    ax = fig.add_subplot(111)
    labels = [f"{m['layer'][0].upper()}\n{int(m['azimuth_deg'])}°" for m in magnets]
    x = np.arange(len(magnets))
    width = 0.15

    for j, mode in enumerate(PERTURBATION_MODES):
        values = [
            abs(evaluation["per_magnet"][m["index"]]["mode_data"][mode]["xy_error_deg"])
            for m in magnets
        ]
        ax.bar(x + (j - 2) * width, values, width, label=mode)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Absolute XY azimuth error (deg)")
    ax.set_title("XY azimuth identity across perturbations")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_xy_azimuth_polar(path, magnets, evaluation):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="polar")

    for m in magnets:
        idx = m["index"]
        target = np.deg2rad(m["azimuth_deg"])
        ax.plot([target], [1.0], marker="o", linestyle="", alpha=0.9)
        for mode in PERTURBATION_MODES:
            d = evaluation["per_magnet"][idx]["mode_data"][mode]
            az = d["xy_azimuth_deg"]
            if np.isfinite(az):
                ax.plot([np.deg2rad(az)], [1.0], marker=".", linestyle="", alpha=0.55)

    ax.set_title("XY measurement-space azimuths\nmarkers: physical target; dots: perturbation responses")
    ax.set_ylim(0, 1.15)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_layer_scores(path, magnets, evaluation):
    fig = plt.figure(figsize=(11, 5))
    ax = fig.add_subplot(111)
    labels = [f"{m['layer'][0].upper()}\n{int(m['azimuth_deg'])}°" for m in magnets]
    x = np.arange(len(magnets))
    width = 0.15

    for j, mode in enumerate(PERTURBATION_MODES):
        values = [
            evaluation["per_magnet"][m["index"]]["mode_data"][mode]["layer_score"]
            for m in magnets
        ]
        ax.bar(x + (j - 2) * width, values, width, label=mode)

    ax.axhline(LAYER_MARGIN, linestyle="--", label=f"soft margin = {LAYER_MARGIN:.2f}")
    ax.axhline(0.0, linestyle=":", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"Layer score $s\,\Delta B_{z'}/|\Delta B|$")
    ax.set_title("Top/bottom separation in the optimized measurement frame")
    ax.set_ylim(-1.05, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_magnitudes(path, magnets, evaluation):
    fig = plt.figure(figsize=(11, 5))
    ax = fig.add_subplot(111)
    labels = [f"{m['layer'][0].upper()}\n{int(m['azimuth_deg'])}°" for m in magnets]
    x = np.arange(len(magnets))
    width = 0.15

    for j, mode in enumerate(PERTURBATION_MODES):
        values = [
            evaluation["per_magnet"][m["index"]]["mode_data"][mode]["xy_magnitude_nt"]
            for m in magnets
        ]
        ax.bar(x + (j - 2) * width, values, width, label=mode)

    ax.axhline(B_MIN_NT, linestyle="--", label=f"XY minimum target = {B_MIN_NT:.0f} nT")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"$|\Delta B_{xy}|$ (nT)")
    ax.set_yscale("log")
    ax.set_title("Detectability of the XY azimuth-encoding component")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# SUMMARY HELPERS
# =============================================================================

def evaluation_summary(magnets, evaluation):
    xy_errors = []
    xy_mags = []
    layer_scores = []
    total_mags = []

    for m in magnets:
        p = evaluation["per_magnet"][m["index"]]
        xy_errors.extend([
            abs(p["mode_data"][mode]["xy_error_deg"])
            for mode in PERTURBATION_MODES
        ])
        xy_mags.extend([
            p["mode_data"][mode]["xy_magnitude_nt"]
            for mode in PERTURBATION_MODES
        ])
        layer_scores.extend([
            p["mode_data"][mode]["layer_score"]
            for mode in PERTURBATION_MODES
        ])
        total_mags.extend([
            p["mode_data"][mode]["total_magnitude_nt"]
            for mode in PERTURBATION_MODES
        ])

    return {
        "objective": float(evaluation["objective"]),
        "mean_xy_azimuth_error_deg": float(np.mean(xy_errors)),
        "rms_xy_azimuth_error_deg": float(np.sqrt(np.mean(np.asarray(xy_errors) ** 2))),
        "max_xy_azimuth_error_deg": float(np.max(xy_errors)),
        "p95_xy_azimuth_error_deg": float(np.percentile(xy_errors, 95)),
        "minimum_xy_response_nT": float(np.min(xy_mags)),
        "median_xy_response_nT": float(np.median(xy_mags)),
        "minimum_xy_SNR": float(np.min(xy_mags) / SENSOR_NOISE_NT),
        "minimum_layer_score": float(np.min(layer_scores)),
        "mean_layer_score": float(np.mean(layer_scores)),
        "minimum_total_response_nT": float(np.min(total_mags)),
    }


def frame_summary(frame_rotvec_deg, frame_R):
    return {
        "rotation_vector_deg": np.asarray(frame_rotvec_deg, dtype=float).tolist(),
        "rotation_matrix_frame_to_sensor": np.asarray(frame_R, dtype=float).tolist(),
        "x_prime_axis_in_sensor_XYZ": frame_R[:, 0].tolist(),
        "y_prime_axis_in_sensor_XYZ": frame_R[:, 1].tolist(),
        "z_prime_axis_in_sensor_XYZ": frame_R[:, 2].tolist(),
    }


# =============================================================================
# MAIN
# =============================================================================

def run():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print()
    print("=" * 80)
    print("MEASUREMENT-SPACE FRAME + MAGNET ORIENTATION OPTIMIZATION")
    print("=" * 80)

    print()
    print("Objective")
    print("---------")
    print("Primary: XY azimuth identity")
    print("Separate: XY magnitude detectability")
    print("Separate: soft top/bottom layer margin")
    print(f"Layer margin: {LAYER_MARGIN:.3f}")
    print(f"XY minimum response: {B_MIN_NT:.1f} nT")

    magnets = build_geometry()
    baseline = baseline_orientations(magnets)

    # -------------------------------------------------------------------------
    # Baseline in sensor XYZ frame
    # -------------------------------------------------------------------------
    print()
    print("=" * 80)
    print("EVALUATING +Z BASELINE IN SENSOR XYZ FRAME")
    print("=" * 80)

    identity_frame = np.zeros(3)
    baseline_identity_eval = evaluate_solution(
        magnets,
        baseline,
        identity_frame,
        return_details=True,
    )
    print(json.dumps(evaluation_summary(magnets, baseline_identity_eval), indent=2))

    # -------------------------------------------------------------------------
    # Baseline frame-only search
    # -------------------------------------------------------------------------
    baseline_frame_result = None
    if RUN_BASELINE_FRAME_SEARCH:
        baseline_frame_result = optimize_baseline_frame(magnets, baseline)
        baseline_frame_params = baseline_frame_result["best_params"]
        baseline_frame_eval = baseline_frame_result["best_eval"]
    else:
        baseline_frame_params = identity_frame.copy()
        baseline_frame_eval = baseline_identity_eval

    # Save baseline responses using the best baseline frame.
    save_responses_csv(
        os.path.join(OUTPUT_DIR, "baseline_response_vectors.csv"),
        magnets,
        baseline_frame_eval,
        "baseline_best_frame",
    )
    save_frame_csv(
        os.path.join(OUTPUT_DIR, "measurement_frame.csv"),
        baseline_frame_params,
        baseline_frame_eval["frame_R"],
        "baseline_best_frame",
    )

    # -------------------------------------------------------------------------
    # Joint optimization
    # -------------------------------------------------------------------------
    print()
    print("=" * 80)
    print("JOINT OPTIMIZATION: MAGNET ORIENTATIONS + GLOBAL FRAME")
    print("=" * 80)

    n_magnets = len(magnets)
    bounds = (
        [THETA_RANGE_DEG, PHI_RANGE_DEG] * n_magnets
        + [FRAME_ROTATION_RANGE_DEG] * 3
    )

    history = []

    def objective(params):
        orientations, frame_params = split_joint_params(params, n_magnets)
        return evaluate_solution(
            magnets,
            orientations,
            frame_params,
            return_details=False,
        )

    def callback(xk, convergence=None):
        value = objective(xk)
        history.append({
            "generation": len(history),
            "objective": float(value),
        })
        print(f"Generation {len(history):3d}: objective={value:.8f}")

    print(f"Free variables: {len(bounds)}")
    print(f"Population multiplier: {DE_POPSIZE}")
    print(f"Maximum generations: {DE_MAXITER}")
    print(f"Seed: {DE_SEED}")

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
        callback=callback,
        disp=True,
    )

    best_x = de_result.x.copy()

    # -------------------------------------------------------------------------
    # Optional local polish
    # -------------------------------------------------------------------------
    nm_result = None
    if POLISH_WITH_NELDER_MEAD:
        print()
        print("=" * 80)
        print("LOCAL POLISH: NELDER-MEAD")
        print("=" * 80)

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
            print("Nelder-Mead improved the DE solution.")
        else:
            print("Nelder-Mead did not improve the DE solution.")

    # -------------------------------------------------------------------------
    # Final evaluation
    # -------------------------------------------------------------------------
    orientations, final_frame_params = split_joint_params(best_x, n_magnets)
    final_eval = evaluate_solution(
        magnets,
        orientations,
        final_frame_params,
        return_details=True,
    )

    final_metrics = evaluation_summary(magnets, final_eval)
    baseline_xyz_metrics = evaluation_summary(magnets, baseline_identity_eval)
    baseline_best_frame_metrics = evaluation_summary(magnets, baseline_frame_eval)

    print()
    print("=" * 80)
    print("FINAL RESULT")
    print("=" * 80)
    print(json.dumps(final_metrics, indent=2))

    print()
    print("Optimized measurement frame")
    print("---------------------------")
    print("rotation vector [deg]:", final_frame_params)
    print("frame axes expressed in sensor XYZ:")
    print("  x' =", final_eval["frame_R"][:, 0])
    print("  y' =", final_eval["frame_R"][:, 1])
    print("  z' =", final_eval["frame_R"][:, 2])

    print()
    print("Optimized magnet orientations")
    print("-----------------------------")
    for m in magnets:
        theta, phi = orientations[m["index"]]
        print(
            f"  {m['layer']:>6s} {m['azimuth_deg']:6.1f} deg: "
            f"theta={theta:8.3f} deg, phi={phi:8.3f} deg"
        )

    # -------------------------------------------------------------------------
    # Save CSVs
    # -------------------------------------------------------------------------
    save_orientations_csv(
        os.path.join(OUTPUT_DIR, "optimized_orientations.csv"),
        magnets,
        orientations,
    )
    save_frame_csv(
        os.path.join(OUTPUT_DIR, "optimized_measurement_frame.csv"),
        final_frame_params,
        final_eval["frame_R"],
        "optimized_joint_frame",
    )
    save_responses_csv(
        os.path.join(OUTPUT_DIR, "response_vectors.csv"),
        magnets,
        final_eval,
        "optimized_joint_solution",
    )
    save_pairwise_separation_csv(
        os.path.join(OUTPUT_DIR, "pairwise_response_separation.csv"),
        magnets,
        final_eval,
    )
    save_convergence_csv(
        os.path.join(OUTPUT_DIR, "convergence.csv"),
        history,
    )

    # -------------------------------------------------------------------------
    # Plots
    # -------------------------------------------------------------------------
    plot_measurement_space(
        os.path.join(OUTPUT_DIR, "measurement_space_sensor_xyz.png"),
        magnets,
        baseline_identity_eval,
        "Baseline (+Z): sensor XYZ measurement space",
    )
    plot_measurement_space(
        os.path.join(OUTPUT_DIR, "measurement_space_baseline_frame.png"),
        magnets,
        baseline_frame_eval,
        "Baseline (+Z): best global measurement frame",
    )
    plot_measurement_space(
        os.path.join(OUTPUT_DIR, "measurement_space_optimized_frame.png"),
        magnets,
        final_eval,
        "Optimized magnet orientations + global measurement frame",
    )
    plot_xy_azimuth_errors(
        os.path.join(OUTPUT_DIR, "xy_azimuth_errors.png"),
        magnets,
        final_eval,
    )
    plot_xy_azimuth_polar(
        os.path.join(OUTPUT_DIR, "xy_azimuth_polar.png"),
        magnets,
        final_eval,
    )
    plot_layer_scores(
        os.path.join(OUTPUT_DIR, "layer_scores.png"),
        magnets,
        final_eval,
    )
    plot_magnitudes(
        os.path.join(OUTPUT_DIR, "response_magnitudes.png"),
        magnets,
        final_eval,
    )

    # -------------------------------------------------------------------------
    # JSON summary
    # -------------------------------------------------------------------------
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "geometry": {
            "sensor_mm": [X_S, Y_S, Z_S],
            "magnet_radius_mm": MAGNET_RADIUS_MM,
            "z_top_mm": Z_TOP_MM,
            "z_bottom_mm": Z_BOTTOM_MM,
            "n_per_layer": N_MAGNETS_PER_LAYER,
            "azimuths_deg": AZIMUTHS_DEG.tolist(),
            "cylinder_id_mm": CYLINDER_ID_MM,
            "cylinder_od_mm": CYLINDER_OD_MM,
            "cylinder_height_mm": CYLINDER_HEIGHT_MM,
        },
        "magnet": {
            "shape": MAGNET_SHAPE,
            "diameter_mm": MAGNET_DIAMETER_MM,
            "height_mm": MAGNET_HEIGHT_MM,
            "Br_mT": BR_MT,
        },
        "perturbations": {
            "max_displacement_mm": MAX_DISPLACEMENT_MM,
            "max_rotation_deg": MAX_ROTATION_DEG,
            "modes": PERTURBATION_MODES,
        },
        "detectability": {
            "sensor_noise_nT": SENSOR_NOISE_NT,
            "required_SNR": REQUIRED_SNR,
            "minimum_xy_response_nT": B_MIN_NT,
        },
        "objective": {
            "formula": {
                "xy": "1 - dot(normalized DeltaB_xy, target_xy)",
                "xy_magnitude": "hinge penalty if |DeltaB_xy| < B_MIN_NT",
                "layer": "max(0, LAYER_MARGIN - layer_sign*DeltaBz/|DeltaB|)^2",
            },
            "weights": {
                "W_XY_AZIMUTH": W_XY_AZIMUTH,
                "W_WORST_XY_AZIMUTH": W_WORST_XY_AZIMUTH,
                "W_XY_MAGNITUDE": W_XY_MAGNITUDE,
                "W_LAYER": W_LAYER,
                "W_WORST_LAYER": W_WORST_LAYER,
                "W_TOTAL_MAGNITUDE": W_TOTAL_MAGNITUDE,
            },
            "layer_margin": LAYER_MARGIN,
        },
        "baseline_sensor_xyz": baseline_xyz_metrics,
        "baseline_best_frame": {
            "metrics": baseline_best_frame_metrics,
            "frame": frame_summary(
                baseline_frame_params,
                baseline_frame_eval["frame_R"],
            ),
        },
        "optimized": {
            "metrics": final_metrics,
            "frame": frame_summary(
                final_frame_params,
                final_eval["frame_R"],
            ),
            "orientations": {
                str(m["index"]): {
                    "layer": m["layer"],
                    "azimuth_deg": m["azimuth_deg"],
                    "theta_deg": orientations[m["index"]][0],
                    "phi_deg": orientations[m["index"]][1],
                }
                for m in magnets
            },
        },
        "optimizer": {
            "de_fun": float(de_result.fun),
            "de_nit": int(de_result.nit),
            "de_nfev": int(de_result.nfev),
            "success": bool(de_result.success),
            "message": str(de_result.message),
        },
        "local_polish": None if nm_result is None else {
            "fun": float(nm_result.fun),
            "nit": int(nm_result.nit),
            "nfev": int(nm_result.nfev),
        },
    }

    with open(os.path.join(OUTPUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))

    print()
    print("=" * 80)
    print("SAVED OUTPUTS")
    print("=" * 80)
    for filename in sorted(os.listdir(OUTPUT_DIR)):
        print(f"  {os.path.join(OUTPUT_DIR, filename)}")

    print()
    print("Optimization complete.")


if __name__ == "__main__":
    run()
