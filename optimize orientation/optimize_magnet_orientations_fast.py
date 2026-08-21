#!/usr/bin/env python3
"""
FAST magnet-orientation optimization for a two-layer magnetic TDCR.

Scientific priority
-------------------
PRIMARY:
    Maximize worst-case TOP-vs-BOTTOM distinguishability.

SECONDARY:
    Within-layer distinguishability is measured, but does NOT affect the
    optimization by default.

The optimizer uses a fast analytical magnetic-dipole model during the
24-parameter global search. The best solution is then checked with the
full finite-cylinder Magpylib model.

This is intentionally structured as:

    fast dipole DE search
        -> exact Magpylib validation
        -> optional fast local polish
        -> exact final evaluation

This avoids doing millions of expensive Magpylib object constructions
inside differential evolution.

Perturbation model
------------------
Finite 3-D perturbations:
    translations:
        radial inward
        +z
        -z
    rotations:
        +/- theta tangent
        +/- phi tangent
    optionally:
        translation + rotation combinations

Single-magnet and adjacent-pair perturbations are evaluated.

Primary metric
--------------
For response vectors dB_a and dB_b:

    angular separation:
        angle(dB_a, dB_b)

    sign-symmetrized angle:
        min(angle, 180-angle)

The primary objective is:

    J_TB = min(top event, bottom event) sign-symmetrized angle

A sign-symmetrized Euclidean separation is also reported:

    D_TB = min(||dB_a-dB_b||, ||dB_a+dB_b||)

The latter is NOT the primary objective, but is a useful sanity check
against solutions with very small response magnitudes.

Outputs
-------
optim_results_fast/
    summary.json
    optimized_orientations.csv
    baseline_orientations.csv
    generators_fast.csv
    generators_exact.csv
    pairwise_top_bottom.csv
    pairwise_all.csv
    symmetry_theta_sweep.csv
    de_convergence.csv

Run:
    python3 optimize_magnet_orientations_fast.py
"""

import csv
import json
import math
import os
import time
from datetime import datetime, timezone

import numpy as np
import magpylib as magpy
from scipy.optimize import differential_evolution, minimize


# =============================================================================
# CONFIGURATION
# =============================================================================

# -----------------------------------------------------------------------------
# Sensor
# -----------------------------------------------------------------------------
X_S = 12.0
Y_S = 0.0
Z_S = 0.0

# -----------------------------------------------------------------------------
# Magnet
# -----------------------------------------------------------------------------
MAGNET_SHAPE = "cylinder"

CYL_DIAMETER_MM = 5.0
CYL_HEIGHT_MM = 4.5

CUBE_A_MM = 5.0
CUBE_B_MM = 5.0
CUBE_C_MM = 5.0

# Remanence in mT.
BR_MT = 1195.0

# -----------------------------------------------------------------------------
# Two-layer geometry
# -----------------------------------------------------------------------------
N_MAGNETS_PER_LAYER = 6

RING_RADIUS_MM = 9.0

RADII_TOP = [RING_RADIUS_MM] * N_MAGNETS_PER_LAYER
RADII_BOTTOM = [RING_RADIUS_MM] * N_MAGNETS_PER_LAYER

C_NOMINAL_MM = 10.0

# Equal sensor-to-magnet distance.
EQUAL_SENSOR_DISTANCE = True
TARGET_SENSOR_DISTANCE_MM = None

# -----------------------------------------------------------------------------
# Finite contact perturbation envelope
# -----------------------------------------------------------------------------
MAX_RADIAL_DISPLACEMENT_MM = 5.0

# Deliberately configurable because dz is now part of the model.
MAX_Z_DISPLACEMENT_MM = 3.0

MAX_ROTATION_DEG = 45.0

# Fast optimization perturbation set.
#
# Keep False for the first fast run. Turn True after the first successful
# optimization if you want the larger combined perturbation envelope.
INCLUDE_COMBINED_PERTURBATIONS = False

# Adjacent pair events are useful for the deformable Gaussian-contact model.
INCLUDE_ADJACENT_PAIRS = True

# -----------------------------------------------------------------------------
# Orientation variables
# -----------------------------------------------------------------------------
THETA_RANGE_DEG = (0.0, 180.0)
PHI_RANGE_DEG = (0.0, 360.0)

# -----------------------------------------------------------------------------
# Objective priority
# -----------------------------------------------------------------------------
#
# IMPORTANT:
#   TOP-vs-BOTTOM is the actual optimization target.
#
# Within-layer distinguishability is OFF by default. We still calculate it
# after optimization so we can see whether it improves "for free."
#
WITHIN_LAYER_BONUS = False
WITHIN_LAYER_WEIGHT = 0.05

# -----------------------------------------------------------------------------
# Differential evolution
# -----------------------------------------------------------------------------
#
# These values are deliberately much cheaper than the previous Magpylib-heavy
# implementation.
#
DE_POPSIZE = 6
DE_MAXITER = 60
DE_SEED = 0

# Run multiple seeds for the final paper-quality optimization.
#
# Start with [0] while checking the script.
# Later use [0, 1, 2, 3, 4].
DE_SEEDS = [DE_SEED]

DE_TOL = 1e-3

# Fast local polish.
#
# Leave False initially. The DE result is already a valid candidate.
# If enabled, this uses the FAST dipole model, not Magpylib.
POLISH_WITH_NELDER_MEAD = False
NM_MAXITER = 800

# -----------------------------------------------------------------------------
# Exact Magpylib validation
# -----------------------------------------------------------------------------
RUN_EXACT_MAGPYLIB_VALIDATION = True

# -----------------------------------------------------------------------------
# Symmetry diagnostic
# -----------------------------------------------------------------------------
RUN_SYMMETRY_SWEEP = True
SYMMETRY_SWEEP_POINTS = 25

SYMMETRY_SWEEP_PHI_TOP_DEG = 0.0
SYMMETRY_SWEEP_PHI_BOTTOM_DEG = 0.0

# -----------------------------------------------------------------------------
# Output
# -----------------------------------------------------------------------------
OUTPUT_DIR = "optim_results_fast"


# =============================================================================
# GEOMETRY
# =============================================================================

def build_layer(
    radii,
    z_nominal_mm,
    n,
    equal_sensor_distance=False,
    target_sensor_distance_mm=None,
    xs=0.0,
    ys=0.0,
):
    """Build one magnet layer.

    When equal_sensor_distance=True, each magnet receives its own z magnitude
    so that its nominal distance to the sensor is the same.
    """
    if len(radii) != n:
        raise ValueError("len(radii) must equal n")

    azimuths = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)

    nominal_xy = {
        i: (
            float(rad * np.cos(az)),
            float(rad * np.sin(az)),
        )
        for i, (rad, az) in enumerate(zip(radii, azimuths))
    }

    layer = {}

    if equal_sensor_distance:
        horizontal_dist = {
            i: float(np.hypot(px - xs, py - ys))
            for i, (px, py) in nominal_xy.items()
        }

        if target_sensor_distance_mm is None:
            target_sensor_distance_mm = math.sqrt(
                max(v * v for v in horizontal_dist.values())
                + z_nominal_mm * z_nominal_mm
            )

        for i, (px, py) in nominal_xy.items():
            r2 = target_sensor_distance_mm**2 - horizontal_dist[i] ** 2

            if r2 < 0:
                raise ValueError(
                    f"Target sensor distance {target_sensor_distance_mm:.4f} mm "
                    f"is too small for magnet {i}."
                )

            z_abs = math.sqrt(r2)
            sign = 1.0 if z_nominal_mm >= 0 else -1.0

            az_deg = int(round(np.degrees(azimuths[i]))) % 360
            label = f"az{az_deg}"

            layer[label] = np.array(
                [px, py, sign * z_abs],
                dtype=float,
            )

    else:
        for i, (px, py) in nominal_xy.items():
            az_deg = int(round(np.degrees(azimuths[i]))) % 360
            label = f"az{az_deg}"

            layer[label] = np.array(
                [px, py, z_nominal_mm],
                dtype=float,
            )

    return layer, target_sensor_distance_mm


def labels_sorted(layer):
    return sorted(layer.keys(), key=lambda s: int(s[2:]))


# =============================================================================
# VECTOR / ORIENTATION UTILITIES
# =============================================================================

def unit_vector(theta_deg, phi_deg):
    """Spherical direction corresponding to local +z."""
    theta = np.radians(theta_deg)
    phi = np.radians(phi_deg)

    return np.array(
        [
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta),
        ],
        dtype=float,
    )


def tangent_frame(theta_deg, phi_deg):
    """Return e_theta and e_phi for the spherical direction."""
    theta = np.radians(theta_deg)
    phi = np.radians(phi_deg)

    e_theta = np.array(
        [
            np.cos(theta) * np.cos(phi),
            np.cos(theta) * np.sin(phi),
            -np.sin(theta),
        ],
        dtype=float,
    )

    e_phi = np.array(
        [
            -np.sin(phi),
            np.cos(phi),
            0.0,
        ],
        dtype=float,
    )

    return e_theta, e_phi


def radial_inward_direction(position):
    """Unit vector in the inward radial XY direction."""
    xy = np.asarray(position[:2], dtype=float)
    norm = np.linalg.norm(xy)

    if norm < 1e-12:
        return np.zeros(3)

    return np.array(
        [
            -xy[0] / norm,
            -xy[1] / norm,
            0.0,
        ],
        dtype=float,
    )


def rotate_vector(v, axis, angle_deg):
    """Rodrigues rotation."""
    axis = np.asarray(axis, dtype=float)
    v = np.asarray(v, dtype=float)

    n = np.linalg.norm(axis)
    if n < 1e-15:
        return v.copy()

    axis = axis / n
    angle = np.radians(angle_deg)

    c = np.cos(angle)
    s = np.sin(angle)

    return (
        v * c
        + np.cross(axis, v) * s
        + axis * np.dot(axis, v) * (1.0 - c)
    )


# =============================================================================
# FAST DIPOLE MODEL
# =============================================================================

MU0 = 4.0 * np.pi * 1e-7


def dipole_moment_A_m2():
    """Magnetic dipole moment implied by Br and magnet volume."""
    if MAGNET_SHAPE == "cylinder":
        radius_m = (CYL_DIAMETER_MM * 1e-3) / 2.0
        height_m = CYL_HEIGHT_MM * 1e-3
        volume_m3 = np.pi * radius_m**2 * height_m

    elif MAGNET_SHAPE == "cube":
        volume_m3 = (
            CUBE_A_MM
            * CUBE_B_MM
            * CUBE_C_MM
            * 1e-9
        )

    else:
        raise ValueError(f"Unknown magnet shape: {MAGNET_SHAPE}")

    # Br = mu0 * M, m = M*V
    Br_T = BR_MT * 1e-3
    M_A_m = Br_T / MU0

    return M_A_m * volume_m3


DIPOLE_MOMENT_A_M2 = dipole_moment_A_m2()


def dipole_field_mT(position_mm, moment_direction, sensor_mm):
    """Magnetic dipole field in mT.

    Inputs are in mm. Internally converted to meters.
    """
    r_m = (
        np.asarray(sensor_mm, dtype=float)
        - np.asarray(position_mm, dtype=float)
    ) * 1e-3

    r = np.linalg.norm(r_m)

    if r < 1e-12:
        raise ValueError("Sensor and magnet position coincide.")

    r_hat = r_m / r

    m = (
        DIPOLE_MOMENT_A_M2
        * np.asarray(moment_direction, dtype=float)
    )

    B_T = (
        MU0
        / (4.0 * np.pi * r**3)
        * (
            3.0 * np.dot(m, r_hat) * r_hat
            - m
        )
    )

    return B_T * 1e3


def fast_response(
    position_mm,
    theta_deg,
    phi_deg,
    sensor_mm,
):
    """Return finite perturbation response vectors for one magnet.

    Response = B(perturbed) - B(nominal).

    Each value is a 3-vector in mT.
    """
    moment0 = unit_vector(theta_deg, phi_deg)

    e_theta, e_phi = tangent_frame(theta_deg, phi_deg)

    radial = radial_inward_direction(position_mm)

    translations = {
        "radial": MAX_RADIAL_DISPLACEMENT_MM * radial,
        "z+": np.array(
            [0.0, 0.0, MAX_Z_DISPLACEMENT_MM],
            dtype=float,
        ),
        "z-": np.array(
            [0.0, 0.0, -MAX_Z_DISPLACEMENT_MM],
            dtype=float,
        ),
    }

    rotations = {
        "rot_theta+": (MAX_ROTATION_DEG, e_theta),
        "rot_theta-": (-MAX_ROTATION_DEG, e_theta),
        "rot_phi+": (MAX_ROTATION_DEG, e_phi),
        "rot_phi-": (-MAX_ROTATION_DEG, e_phi),
    }

    b0 = dipole_field_mT(
        position_mm,
        moment0,
        sensor_mm,
    )

    out = {}

    # Pure translations
    for name, disp in translations.items():
        out[name] = (
            dipole_field_mT(
                np.asarray(position_mm) + disp,
                moment0,
                sensor_mm,
            )
            - b0
        )

    # Pure rotations
    for name, (angle, axis) in rotations.items():
        m_rot = rotate_vector(moment0, axis, angle)

        out[name] = (
            dipole_field_mT(
                position_mm,
                m_rot,
                sensor_mm,
            )
            - b0
        )

    # Optional combined finite perturbations
    if INCLUDE_COMBINED_PERTURBATIONS:
        for tname, disp in translations.items():
            for rname, (angle, axis) in rotations.items():
                m_rot = rotate_vector(moment0, axis, angle)

                out[f"{tname}+{rname}"] = (
                    dipole_field_mT(
                        np.asarray(position_mm) + disp,
                        m_rot,
                        sensor_mm,
                    )
                    - b0
                )

    return out


# =============================================================================
# GENERATOR CONSTRUCTION
# =============================================================================

def build_generators_fast(layer, orientations, sensor_mm):
    """Build single-magnet and adjacent-pair finite responses."""
    labels = labels_sorted(layer)

    singles = {}

    for label in labels:
        theta, phi = orientations[label]

        singles[label] = fast_response(
            layer[label],
            theta,
            phi,
            sensor_mm,
        )

    generators = {}

    # Single-magnet events
    for label in labels:
        for mode, vec in singles[label].items():
            generators[f"{label}:{mode}"] = vec

    # Adjacent pair events
    if INCLUDE_ADJACENT_PAIRS:
        modes = list(singles[labels[0]].keys())

        for i in range(len(labels)):
            label_a = labels[i]
            label_b = labels[(i + 1) % len(labels)]

            for mode in modes:
                generators[
                    f"{label_a}+{label_b}:{mode}"
                ] = (
                    singles[label_a][mode]
                    + singles[label_b][mode]
                )

    return generators


# =============================================================================
# SEPARATION METRICS
# =============================================================================

def angle_deg(u, v):
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)

    nu = np.linalg.norm(u)
    nv = np.linalg.norm(v)

    if nu < 1e-15 or nv < 1e-15:
        return 0.0

    c = np.dot(u, v) / (nu * nv)
    c = np.clip(c, -1.0, 1.0)

    return float(np.degrees(np.arccos(c)))


def sign_sym_angle_deg(u, v):
    a = angle_deg(u, v)
    return min(a, 180.0 - a)


def sign_sym_euclidean(u, v):
    """Euclidean separation allowing response sign reversal."""
    return float(
        min(
            np.linalg.norm(u - v),
            np.linalg.norm(u + v),
        )
    )


def generators_to_array(generators):
    keys = list(generators.keys())

    if not keys:
        return keys, np.empty((0, 3))

    arr = np.vstack(
        [
            np.asarray(generators[k], dtype=float)
            for k in keys
        ]
    )

    return keys, arr


def pairwise_sign_sym_angles(A, B):
    """Fast vectorized pairwise sign-symmetrized angle matrix."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)

    na = np.linalg.norm(A, axis=1, keepdims=True)
    nb = np.linalg.norm(B, axis=1, keepdims=True)

    na = np.maximum(na, 1e-15)
    nb = np.maximum(nb, 1e-15)

    An = A / na
    Bn = B / nb

    # dot product matrix
    dots = np.clip(An @ Bn.T, -1.0, 1.0)

    # Because angle(-u,v) = 180-angle(u,v), the sign-symmetrized
    # angle is simply arccos(abs(dot)).
    return np.degrees(np.arccos(np.abs(dots)))


def pairwise_sign_sym_euclidean(A, B):
    """Fast pairwise min(||a-b||, ||a+b||)."""
    aa = np.sum(A * A, axis=1)[:, None]
    bb = np.sum(B * B, axis=1)[None, :]
    ab = A @ B.T

    d_minus_sq = np.maximum(
        aa + bb - 2.0 * ab,
        0.0,
    )

    d_plus_sq = np.maximum(
        aa + bb + 2.0 * ab,
        0.0,
    )

    return np.sqrt(
        np.minimum(d_minus_sq, d_plus_sq)
    )


def worst_case_between(gens_a, gens_b):
    """Return worst angular and Euclidean separation."""
    keys_a, A = generators_to_array(gens_a)
    keys_b, B = generators_to_array(gens_b)

    angle_matrix = pairwise_sign_sym_angles(A, B)
    euclidean_matrix = pairwise_sign_sym_euclidean(A, B)

    i, j = np.unravel_index(
        np.argmin(angle_matrix),
        angle_matrix.shape,
    )

    return {
        "angle_deg": float(angle_matrix[i, j]),
        "euclidean_mT": float(euclidean_matrix[i, j]),
        "pair": (
            keys_a[i],
            keys_b[j],
            float(
                angle_deg(
                    A[i],
                    B[j],
                )
            ),
            float(euclidean_matrix[i, j]),
        ),
        "angle_matrix": angle_matrix,
        "euclidean_matrix": euclidean_matrix,
        "keys_a": keys_a,
        "keys_b": keys_b,
    }


# =============================================================================
# ORIENTATION PARAMETERIZATION
# =============================================================================

def orientations_from_params(
    params,
    labels_top,
    labels_bottom,
):
    n_top = len(labels_top)
    n_bottom = len(labels_bottom)

    top_flat = params[:2 * n_top]
    bottom_flat = params[
        2 * n_top:
        2 * (n_top + n_bottom)
    ]

    top = {
        label: (
            float(top_flat[2 * i]),
            float(top_flat[2 * i + 1]),
        )
        for i, label in enumerate(labels_top)
    }

    bottom = {
        label: (
            float(bottom_flat[2 * i]),
            float(bottom_flat[2 * i + 1]),
        )
        for i, label in enumerate(labels_bottom)
    }

    return top, bottom


# =============================================================================
# CONFIGURATION EVALUATION
# =============================================================================

def evaluate_fast(
    params,
    top_layer,
    bottom_layer,
    sensor_mm,
    include_within=True,
):
    labels_top = labels_sorted(top_layer)
    labels_bottom = labels_sorted(bottom_layer)

    orientations_top, orientations_bottom = (
        orientations_from_params(
            params,
            labels_top,
            labels_bottom,
        )
    )

    top_generators = build_generators_fast(
        top_layer,
        orientations_top,
        sensor_mm,
    )

    bottom_generators = build_generators_fast(
        bottom_layer,
        orientations_bottom,
        sensor_mm,
    )

    tb = worst_case_between(
        top_generators,
        bottom_generators,
    )

    result = {
        "tb_angle_deg": tb["angle_deg"],
        "tb_euclidean_mT": tb["euclidean_mT"],
        "tb_pair": tb["pair"],
        "top_generators": top_generators,
        "bottom_generators": bottom_generators,
        "orient_top": orientations_top,
        "orient_bottom": orientations_bottom,
    }

    if include_within:
        tt = worst_case_between(
            top_generators,
            top_generators,
        )

        bb = worst_case_between(
            bottom_generators,
            bottom_generators,
        )

        result.update(
            {
                "tt_angle_deg": tt["angle_deg"],
                "tt_euclidean_mT": tt["euclidean_mT"],
                "tt_pair": tt["pair"],
                "bb_angle_deg": bb["angle_deg"],
                "bb_euclidean_mT": bb["euclidean_mT"],
                "bb_pair": bb["pair"],
                "within_angle_deg": min(
                    tt["angle_deg"],
                    bb["angle_deg"],
                ),
                "within_euclidean_mT": min(
                    tt["euclidean_mT"],
                    bb["euclidean_mT"],
                ),
            }
        )

    return result


# =============================================================================
# BASELINE
# =============================================================================

def baseline_params(labels_top, labels_bottom):
    """Naive symmetric all-axial +Z baseline."""
    values = []

    for _ in labels_top:
        values.extend([0.0, 0.0])

    for _ in labels_bottom:
        values.extend([0.0, 0.0])

    return np.asarray(values, dtype=float)


# =============================================================================
# OPTIMIZATION
# =============================================================================

def make_objective(
    top_layer,
    bottom_layer,
    sensor_mm,
):
    labels_top = labels_sorted(top_layer)
    labels_bottom = labels_sorted(bottom_layer)

    def objective(params):
        result = evaluate_fast(
            params,
            top_layer,
            bottom_layer,
            sensor_mm,
            include_within=WITHIN_LAYER_BONUS,
        )

        # PRIMARY:
        # top-vs-bottom worst-case angular separation.
        score = result["tb_angle_deg"]

        # OPTIONAL SMALL BONUS.
        if WITHIN_LAYER_BONUS:
            score += (
                WITHIN_LAYER_WEIGHT
                * result["within_angle_deg"]
            )

        return -score

    return objective, labels_top, labels_bottom


# =============================================================================
# EXACT MAGPYLIB MODEL
# =============================================================================

def make_exact_magnet(
    position_mm,
    theta_deg,
    phi_deg,
):
    """Create the exact finite magnet used for validation."""
    if MAGNET_SHAPE == "cylinder":
        src = magpy.magnet.Cylinder(
            polarization=(
                0.0,
                0.0,
                BR_MT / 1000.0,
            ),
            dimension=(
                CYL_DIAMETER_MM,
                CYL_HEIGHT_MM,
            ),
            position=tuple(position_mm),
        )

    elif MAGNET_SHAPE == "cube":
        src = magpy.magnet.Cuboid(
            polarization=(
                0.0,
                0.0,
                BR_MT / 1000.0,
            ),
            dimension=(
                CUBE_A_MM,
                CUBE_B_MM,
                CUBE_C_MM,
            ),
            position=tuple(position_mm),
        )

    else:
        raise ValueError(
            f"Unknown MAGNET_SHAPE={MAGNET_SHAPE}"
        )

    # Rotate local +z into desired spherical direction.
    if abs(theta_deg) > 1e-12:
        phi = np.radians(phi_deg)

        axis = np.array(
            [
                -np.sin(phi),
                np.cos(phi),
                0.0,
            ],
            dtype=float,
        )

        src.rotate_from_angax(
            theta_deg,
            axis=axis,
            anchor=None,
        )

    return src


def exact_response(
    position_mm,
    theta_deg,
    phi_deg,
    sensor_mm,
):
    """Same finite perturbation model, evaluated by Magpylib."""
    e_theta, e_phi = tangent_frame(
        theta_deg,
        phi_deg,
    )

    radial = radial_inward_direction(
        position_mm
    )

    translations = {
        "radial": MAX_RADIAL_DISPLACEMENT_MM * radial,
        "z+": np.array(
            [0.0, 0.0, MAX_Z_DISPLACEMENT_MM]
        ),
        "z-": np.array(
            [0.0, 0.0, -MAX_Z_DISPLACEMENT_MM]
        ),
    }

    rotations = {
        "rot_theta+": (
            MAX_ROTATION_DEG,
            e_theta,
        ),
        "rot_theta-": (
            -MAX_ROTATION_DEG,
            e_theta,
        ),
        "rot_phi+": (
            MAX_ROTATION_DEG,
            e_phi,
        ),
        "rot_phi-": (
            -MAX_ROTATION_DEG,
            e_phi,
        ),
    }

    src0 = make_exact_magnet(
        position_mm,
        theta_deg,
        phi_deg,
    )

    b0 = np.asarray(
        magpy.getB(src0, sensor_mm),
        dtype=float,
    )

    out = {}

    def field_difference(
        position,
        rotation=None,
    ):
        src = make_exact_magnet(
            position,
            theta_deg,
            phi_deg,
        )

        if rotation is not None:
            angle, axis = rotation
            src.rotate_from_angax(
                angle,
                axis=axis,
                anchor=None,
            )

        b = np.asarray(
            magpy.getB(src, sensor_mm),
            dtype=float,
        )

        return b - b0

    for name, disp in translations.items():
        out[name] = field_difference(
            np.asarray(position_mm) + disp
        )

    for name, rotation in rotations.items():
        out[name] = field_difference(
            np.asarray(position_mm),
            rotation,
        )

    if INCLUDE_COMBINED_PERTURBATIONS:
        for tname, disp in translations.items():
            for rname, rotation in rotations.items():
                out[f"{tname}+{rname}"] = (
                    field_difference(
                        np.asarray(position_mm) + disp,
                        rotation,
                    )
                )

    return out


def build_generators_exact(
    layer,
    orientations,
    sensor_mm,
):
    labels = labels_sorted(layer)

    singles = {}

    for label in labels:
        theta, phi = orientations[label]

        singles[label] = exact_response(
            layer[label],
            theta,
            phi,
            sensor_mm,
        )

    generators = {}

    for label in labels:
        for mode, vec in singles[label].items():
            generators[
                f"{label}:{mode}"
            ] = vec

    if INCLUDE_ADJACENT_PAIRS:
        modes = list(singles[labels[0]].keys())

        for i in range(len(labels)):
            a = labels[i]
            b = labels[(i + 1) % len(labels)]

            for mode in modes:
                generators[
                    f"{a}+{b}:{mode}"
                ] = (
                    singles[a][mode]
                    + singles[b][mode]
                )

    return generators


def evaluate_exact_from_fast_result(
    result,
    top_layer,
    bottom_layer,
    sensor_mm,
):
    """Re-evaluate the winning orientation with exact Magpylib."""
    top_generators = build_generators_exact(
        top_layer,
        result["orient_top"],
        sensor_mm,
    )

    bottom_generators = build_generators_exact(
        bottom_layer,
        result["orient_bottom"],
        sensor_mm,
    )

    tb = worst_case_between(
        top_generators,
        bottom_generators,
    )

    tt = worst_case_between(
        top_generators,
        top_generators,
    )

    bb = worst_case_between(
        bottom_generators,
        bottom_generators,
    )

    return {
        "tb_angle_deg": tb["angle_deg"],
        "tb_euclidean_mT": tb["euclidean_mT"],
        "tb_pair": tb["pair"],
        "tt_angle_deg": tt["angle_deg"],
        "tt_euclidean_mT": tt["euclidean_mT"],
        "tt_pair": tt["pair"],
        "bb_angle_deg": bb["angle_deg"],
        "bb_euclidean_mT": bb["euclidean_mT"],
        "bb_pair": bb["pair"],
        "within_angle_deg": min(
            tt["angle_deg"],
            bb["angle_deg"],
        ),
        "within_euclidean_mT": min(
            tt["euclidean_mT"],
            bb["euclidean_mT"],
        ),
        "top_generators": top_generators,
        "bottom_generators": bottom_generators,
    }


# =============================================================================
# SYMMETRY SWEEP
# =============================================================================

def run_symmetry_sweep(
    top_layer,
    bottom_layer,
    sensor_mm,
    output_dir,
):
    """Reduced top/bottom common-theta sweep using the FAST model."""
    labels_top = labels_sorted(top_layer)
    labels_bottom = labels_sorted(bottom_layer)

    grid = np.linspace(
        THETA_RANGE_DEG[0],
        THETA_RANGE_DEG[1],
        SYMMETRY_SWEEP_POINTS,
    )

    rows = []

    for theta_top in grid:
        for theta_bottom in grid:

            top_orient = {
                label: (
                    float(theta_top),
                    SYMMETRY_SWEEP_PHI_TOP_DEG,
                )
                for label in labels_top
            }

            bottom_orient = {
                label: (
                    float(theta_bottom),
                    SYMMETRY_SWEEP_PHI_BOTTOM_DEG,
                )
                for label in labels_bottom
            }

            top_gens = build_generators_fast(
                top_layer,
                top_orient,
                sensor_mm,
            )

            bottom_gens = build_generators_fast(
                bottom_layer,
                bottom_orient,
                sensor_mm,
            )

            tb = worst_case_between(
                top_gens,
                bottom_gens,
            )

            rows.append(
                {
                    "theta_top_deg": float(theta_top),
                    "theta_bottom_deg": float(theta_bottom),
                    "tb_worst_angle_deg": tb["angle_deg"],
                    "tb_worst_euclidean_mT": tb[
                        "euclidean_mT"
                    ],
                    "worst_top_generator": tb["pair"][0],
                    "worst_bottom_generator": tb["pair"][1],
                }
            )

    path = os.path.join(
        output_dir,
        "symmetry_theta_sweep.csv",
    )

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    return path


# =============================================================================
# CSV HELPERS
# =============================================================================

def save_orientation_csv(
    path,
    design,
    orientations_top,
    orientations_bottom,
):
    rows = []

    for label, (theta, phi) in orientations_top.items():
        rows.append(
            {
                "design": design,
                "layer": "top",
                "magnet": label,
                "theta_deg": theta,
                "phi_deg": phi,
            }
        )

    for label, (theta, phi) in orientations_bottom.items():
        rows.append(
            {
                "design": design,
                "layer": "bottom",
                "magnet": label,
                "theta_deg": theta,
                "phi_deg": phi,
            }
        )

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def save_generators_csv(
    path,
    design,
    layer_name,
    generators,
):
    rows = []

    for key, vec in generators.items():
        label_part, mode = key.rsplit(":", 1)

        vec = np.asarray(vec, dtype=float)
        magnitude = float(np.linalg.norm(vec))

        rows.append(
            {
                "design": design,
                "layer": layer_name,
                "generator": key,
                "labels": label_part,
                "is_pair": "+" in label_part,
                "mode": mode,
                "dBx_mT": vec[0],
                "dBy_mT": vec[1],
                "dBz_mT": vec[2],
                "magnitude_mT": magnitude,
            }
        )

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        if f.tell() == 0:
            writer.writeheader()

        writer.writerows(rows)


def save_pairwise_top_bottom_csv(
    path,
    design,
    top_generators,
    bottom_generators,
):
    keys_top, A = generators_to_array(top_generators)
    keys_bottom, B = generators_to_array(bottom_generators)

    angle_matrix = pairwise_sign_sym_angles(A, B)
    euc_matrix = pairwise_sign_sym_euclidean(A, B)

    rows = []

    for i, key_top in enumerate(keys_top):
        for j, key_bottom in enumerate(keys_bottom):
            rows.append(
                {
                    "design": design,
                    "top_generator": key_top,
                    "bottom_generator": key_bottom,
                    "sign_sym_angle_deg": float(
                        angle_matrix[i, j]
                    ),
                    "sign_sym_euclidean_mT": float(
                        euc_matrix[i, j]
                    ),
                    "top_magnitude_mT": float(
                        np.linalg.norm(A[i])
                    ),
                    "bottom_magnitude_mT": float(
                        np.linalg.norm(B[j])
                    ),
                }
            )

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        if f.tell() == 0:
            writer.writeheader()

        writer.writerows(rows)


def save_all_pairwise_csv(
    path,
    design,
    top_generators,
    bottom_generators,
):
    rows = []

    def add_group(
        group,
        keys_a,
        A,
        keys_b,
        B,
        exclude_same=False,
    ):
        angles = pairwise_sign_sym_angles(A, B)
        eucs = pairwise_sign_sym_euclidean(A, B)

        for i, ka in enumerate(keys_a):
            for j, kb in enumerate(keys_b):
                if exclude_same and ka == kb:
                    continue

                rows.append(
                    {
                        "design": design,
                        "group": group,
                        "generator_a": ka,
                        "generator_b": kb,
                        "sign_sym_angle_deg": float(
                            angles[i, j]
                        ),
                        "sign_sym_euclidean_mT": float(
                            eucs[i, j]
                        ),
                    }
                )

    kt, A = generators_to_array(top_generators)
    kb, B = generators_to_array(bottom_generators)

    add_group(
        "top-bottom",
        kt,
        A,
        kb,
        B,
    )

    add_group(
        "top-top",
        kt,
        A,
        kt,
        A,
        exclude_same=True,
    )

    add_group(
        "bottom-bottom",
        kb,
        B,
        kb,
        B,
        exclude_same=True,
    )

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        if f.tell() == 0:
            writer.writeheader()

        writer.writerows(rows)


# =============================================================================
# MAIN
# =============================================================================

def run():
    start_time = time.time()

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    sensor = np.array(
        [X_S, Y_S, Z_S],
        dtype=float,
    )

    # -------------------------------------------------------------------------
    # Build geometry
    # -------------------------------------------------------------------------
    top_layer, target_r = build_layer(
        RADII_TOP,
        C_NOMINAL_MM,
        N_MAGNETS_PER_LAYER,
        equal_sensor_distance=EQUAL_SENSOR_DISTANCE,
        target_sensor_distance_mm=(
            TARGET_SENSOR_DISTANCE_MM
        ),
        xs=X_S,
        ys=Y_S,
    )

    bottom_layer, _ = build_layer(
        RADII_BOTTOM,
        -C_NOMINAL_MM,
        N_MAGNETS_PER_LAYER,
        equal_sensor_distance=EQUAL_SENSOR_DISTANCE,
        target_sensor_distance_mm=target_r,
        xs=X_S,
        ys=Y_S,
    )

    labels_top = labels_sorted(top_layer)
    labels_bottom = labels_sorted(bottom_layer)

    objective, _, _ = make_objective(
        top_layer,
        bottom_layer,
        sensor,
    )

    n_parameters = (
        2
        * (
            len(labels_top)
            + len(labels_bottom)
        )
    )

    bounds = (
        [THETA_RANGE_DEG, PHI_RANGE_DEG]
        * (
            len(labels_top)
            + len(labels_bottom)
        )
    )

    # -------------------------------------------------------------------------
    # Baseline
    # -------------------------------------------------------------------------
    baseline_x = baseline_params(
        labels_top,
        labels_bottom,
    )

    baseline_fast = evaluate_fast(
        baseline_x,
        top_layer,
        bottom_layer,
        sensor,
        include_within=True,
    )

    print()
    print("=" * 78)
    print("FAST MAGNET-ORIENTATION OPTIMIZATION")
    print("=" * 78)
    print(f"Sensor:                  {tuple(sensor)} mm")
    print(f"Magnets/layer:           {N_MAGNETS_PER_LAYER}")
    print(f"Parameters:              {n_parameters}")
    print(f"Ring radius:             {RING_RADIUS_MM:.3f} mm")
    print(f"Nominal layer spacing:   {2*C_NOMINAL_MM:.3f} mm")
    print(f"Equal sensor distance:   {EQUAL_SENSOR_DISTANCE}")
    print(f"Target sensor distance:  {target_r:.6f} mm")
    print()
    print("PERTURBATION MODEL")
    print(f"  radial displacement:   {MAX_RADIAL_DISPLACEMENT_MM:.3f} mm")
    print(f"  z displacement:        +/- {MAX_Z_DISPLACEMENT_MM:.3f} mm")
    print(f"  rotation:              +/- {MAX_ROTATION_DEG:.3f} deg")
    print(f"  combined modes:        {INCLUDE_COMBINED_PERTURBATIONS}")
    print(f"  adjacent pairs:        {INCLUDE_ADJACENT_PAIRS}")
    print()
    print("OBJECTIVE")
    print("  PRIMARY: worst-case TOP-vs-BOTTOM separation")
    print(f"  within-layer bonus:    {WITHIN_LAYER_BONUS}")
    print()
    print("BASELINE (+Z FOR ALL MAGNETS)")
    print(
        f"  TB angle:              "
        f"{baseline_fast['tb_angle_deg']:.6f} deg"
    )
    print(
        f"  TB field separation:   "
        f"{baseline_fast['tb_euclidean_mT']:.6g} mT"
    )
    print(
        f"  within angle:          "
        f"{baseline_fast['within_angle_deg']:.6f} deg"
    )
    print()

    # -------------------------------------------------------------------------
    # Differential evolution over multiple seeds
    # -------------------------------------------------------------------------
    best_global = None
    best_seed = None
    seed_results = []

    convergence_rows = []

    for seed in DE_SEEDS:
        print("-" * 78)
        print(
            f"Running FAST differential evolution "
            f"(seed={seed})..."
        )

        iteration_counter = {"n": 0}

        def callback(xk, convergence):
            iteration_counter["n"] += 1

            result = evaluate_fast(
                xk,
                top_layer,
                bottom_layer,
                sensor,
                include_within=False,
            )

            convergence_rows.append(
                {
                    "seed": seed,
                    "iteration": iteration_counter["n"],
                    "tb_angle_deg": result[
                        "tb_angle_deg"
                    ],
                    "convergence": float(
                        convergence
                    ),
                }
            )

            if (
                iteration_counter["n"] % 5 == 0
            ):
                print(
                    f"  iter {iteration_counter['n']:3d}: "
                    f"TB={result['tb_angle_deg']:.5f} deg"
                )

            return False

        result_de = differential_evolution(
            objective,
            bounds,
            seed=seed,
            popsize=DE_POPSIZE,
            maxiter=DE_MAXITER,
            tol=DE_TOL,
            polish=False,
            updating="immediate",
            workers=1,
            callback=callback,
        )

        x_candidate = np.asarray(
            result_de.x,
            dtype=float,
        )

        # Optional FAST local refinement
        result_nm = None

        if POLISH_WITH_NELDER_MEAD:
            print(
                "  Running FAST Nelder-Mead polish..."
            )

            result_nm = minimize(
                objective,
                x_candidate,
                method="Nelder-Mead",
                options={
                    "xatol": 1e-2,
                    "fatol": 1e-4,
                    "maxiter": NM_MAXITER,
                    "disp": False,
                },
            )

            # Clip because Nelder-Mead itself is not truly bound constrained.
            x_nm = np.clip(
                result_nm.x,
                np.array(
                    [b[0] for b in bounds]
                ),
                np.array(
                    [b[1] for b in bounds]
                ),
            )

            if objective(x_nm) < objective(
                x_candidate
            ):
                x_candidate = x_nm

        evaluated = evaluate_fast(
            x_candidate,
            top_layer,
            bottom_layer,
            sensor,
            include_within=True,
        )

        seed_result = {
            "seed": seed,
            "tb_angle_deg": evaluated[
                "tb_angle_deg"
            ],
            "tb_euclidean_mT": evaluated[
                "tb_euclidean_mT"
            ],
            "within_angle_deg": evaluated[
                "within_angle_deg"
            ],
            "de_nfev": int(result_de.nfev),
            "de_nit": int(result_de.nit),
            "x": x_candidate.tolist(),
        }

        seed_results.append(seed_result)

        print(
            f"  seed {seed}: "
            f"TB={evaluated['tb_angle_deg']:.6f} deg"
        )

        if (
            best_global is None
            or evaluated["tb_angle_deg"]
            > best_global["tb_angle_deg"]
        ):
            best_global = evaluated
            best_global["x"] = x_candidate.copy()
            best_seed = seed

    if best_global is None:
        raise RuntimeError(
            "No optimization result was produced."
        )

    # -------------------------------------------------------------------------
    # Exact Magpylib validation
    # -------------------------------------------------------------------------
    exact_optimized = None
    exact_baseline = None

    if RUN_EXACT_MAGPYLIB_VALIDATION:
        print()
        print("-" * 78)
        print(
            "EXACT MAGPYLIB VALIDATION OF BEST FAST SOLUTION"
        )

        exact_optimized = evaluate_exact_from_fast_result(
            best_global,
            top_layer,
            bottom_layer,
            sensor,
        )

        print(
            f"  FAST TB:   "
            f"{best_global['tb_angle_deg']:.6f} deg"
        )
        print(
            f"  EXACT TB:  "
            f"{exact_optimized['tb_angle_deg']:.6f} deg"
        )
        print(
            f"  EXACT TB dB separation: "
            f"{exact_optimized['tb_euclidean_mT']:.6g} mT"
        )

        exact_baseline_result = evaluate_fast(
            baseline_x,
            top_layer,
            bottom_layer,
            sensor,
            include_within=True,
        )

        exact_baseline = evaluate_exact_from_fast_result(
            exact_baseline_result,
            top_layer,
            bottom_layer,
            sensor,
        )

        print(
            f"  EXACT baseline TB: "
            f"{exact_baseline['tb_angle_deg']:.6f} deg"
        )

    # -------------------------------------------------------------------------
    # Save generator data
    # -------------------------------------------------------------------------
    generators_fast_path = os.path.join(
        OUTPUT_DIR,
        "generators_fast.csv",
    )

    generators_exact_path = os.path.join(
        OUTPUT_DIR,
        "generators_exact.csv",
    )

    for path in [
        generators_fast_path,
        generators_exact_path,
    ]:
        if os.path.exists(path):
            os.remove(path)

    save_generators_csv(
        generators_fast_path,
        "baseline",
        "top",
        baseline_fast["top_generators"],
    )

    save_generators_csv(
        generators_fast_path,
        "baseline",
        "bottom",
        baseline_fast["bottom_generators"],
    )

    save_generators_csv(
        generators_fast_path,
        "optimized_fast",
        "top",
        best_global["top_generators"],
    )

    save_generators_csv(
        generators_fast_path,
        "optimized_fast",
        "bottom",
        best_global["bottom_generators"],
    )

    if exact_optimized is not None:
        save_generators_csv(
            generators_exact_path,
            "optimized_exact",
            "top",
            exact_optimized["top_generators"],
        )

        save_generators_csv(
            generators_exact_path,
            "optimized_exact",
            "bottom",
            exact_optimized["bottom_generators"],
        )

        save_generators_csv(
            generators_exact_path,
            "baseline_exact",
            "top",
            exact_baseline["top_generators"],
        )

        save_generators_csv(
            generators_exact_path,
            "baseline_exact",
            "bottom",
            exact_baseline["bottom_generators"],
        )

    # -------------------------------------------------------------------------
    # Orientations
    # -------------------------------------------------------------------------
    baseline_orient_top, baseline_orient_bottom = (
        orientations_from_params(
            baseline_x,
            labels_top,
            labels_bottom,
        )
    )

    save_orientation_csv(
        os.path.join(
            OUTPUT_DIR,
            "baseline_orientations.csv",
        ),
        "baseline",
        baseline_orient_top,
        baseline_orient_bottom,
    )

    save_orientation_csv(
        os.path.join(
            OUTPUT_DIR,
            "optimized_orientations.csv",
        ),
        "optimized_fast",
        best_global["orient_top"],
        best_global["orient_bottom"],
    )

    # -------------------------------------------------------------------------
    # Pairwise results
    # -------------------------------------------------------------------------
    pairwise_tb_path = os.path.join(
        OUTPUT_DIR,
        "pairwise_top_bottom.csv",
    )

    pairwise_all_path = os.path.join(
        OUTPUT_DIR,
        "pairwise_all.csv",
    )

    for path in [
        pairwise_tb_path,
        pairwise_all_path,
    ]:
        if os.path.exists(path):
            os.remove(path)

    save_pairwise_top_bottom_csv(
        pairwise_tb_path,
        "baseline_fast",
        baseline_fast["top_generators"],
        baseline_fast["bottom_generators"],
    )

    save_pairwise_top_bottom_csv(
        pairwise_tb_path,
        "optimized_fast",
        best_global["top_generators"],
        best_global["bottom_generators"],
    )

    save_all_pairwise_csv(
        pairwise_all_path,
        "baseline_fast",
        baseline_fast["top_generators"],
        baseline_fast["bottom_generators"],
    )

    save_all_pairwise_csv(
        pairwise_all_path,
        "optimized_fast",
        best_global["top_generators"],
        best_global["bottom_generators"],
    )

    if exact_optimized is not None:
        save_pairwise_top_bottom_csv(
            pairwise_tb_path,
            "baseline_exact",
            exact_baseline["top_generators"],
            exact_baseline["bottom_generators"],
        )

        save_pairwise_top_bottom_csv(
            pairwise_tb_path,
            "optimized_exact",
            exact_optimized["top_generators"],
            exact_optimized["bottom_generators"],
        )

    # -------------------------------------------------------------------------
    # Symmetry sweep
    # -------------------------------------------------------------------------
    symmetry_path = None

    if RUN_SYMMETRY_SWEEP:
        print()
        print(
            "Running FAST theta_top / theta_bottom "
            "symmetry sweep..."
        )

        symmetry_path = run_symmetry_sweep(
            top_layer,
            bottom_layer,
            sensor,
            OUTPUT_DIR,
        )

        print(
            f"  saved: {symmetry_path}"
        )

    # -------------------------------------------------------------------------
    # Convergence CSV
    # -------------------------------------------------------------------------
    convergence_path = os.path.join(
        OUTPUT_DIR,
        "de_convergence.csv",
    )

    if convergence_rows:
        with open(
            convergence_path,
            "w",
            newline="",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(
                    convergence_rows[0].keys()
                ),
            )
            writer.writeheader()
            writer.writerows(convergence_rows)

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    elapsed = time.time() - start_time

    exact_summary = None

    if exact_optimized is not None:
        exact_summary = {
            "tb_angle_deg": exact_optimized[
                "tb_angle_deg"
            ],
            "tb_euclidean_mT": exact_optimized[
                "tb_euclidean_mT"
            ],
            "tb_pair": exact_optimized[
                "tb_pair"
            ],
            "tt_angle_deg": exact_optimized[
                "tt_angle_deg"
            ],
            "bb_angle_deg": exact_optimized[
                "bb_angle_deg"
            ],
            "within_angle_deg": exact_optimized[
                "within_angle_deg"
            ],
        }

    summary = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "runtime_seconds": elapsed,

        "sensor_position_mm": sensor.tolist(),

        "geometry": {
            "magnet_shape": MAGNET_SHAPE,
            "cylinder_diameter_mm": CYL_DIAMETER_MM,
            "cylinder_height_mm": CYL_HEIGHT_MM,
            "Br_mT": BR_MT,
            "n_magnets_per_layer": N_MAGNETS_PER_LAYER,
            "ring_radius_mm": RING_RADIUS_MM,
            "nominal_half_layer_spacing_mm": C_NOMINAL_MM,
            "target_sensor_distance_mm": target_r,
            "top_positions_mm": {
                k: v.tolist()
                for k, v in top_layer.items()
            },
            "bottom_positions_mm": {
                k: v.tolist()
                for k, v in bottom_layer.items()
            },
        },

        "perturbation_model": {
            "max_radial_displacement_mm":
                MAX_RADIAL_DISPLACEMENT_MM,
            "max_z_displacement_mm":
                MAX_Z_DISPLACEMENT_MM,
            "max_rotation_deg":
                MAX_ROTATION_DEG,
            "include_combined":
                INCLUDE_COMBINED_PERTURBATIONS,
            "include_adjacent_pairs":
                INCLUDE_ADJACENT_PAIRS,
        },

        "objective": {
            "primary":
                "worst_case_top_vs_bottom_sign_symmetrized_angle",
            "within_layer_bonus":
                WITHIN_LAYER_BONUS,
            "within_layer_weight":
                WITHIN_LAYER_WEIGHT,
            "note":
                "Top-vs-bottom is the core design requirement. "
                "Within-layer distinguishability is secondary.",
        },

        "baseline_fast": {
            "tb_angle_deg":
                baseline_fast["tb_angle_deg"],
            "tb_euclidean_mT":
                baseline_fast["tb_euclidean_mT"],
            "within_angle_deg":
                baseline_fast["within_angle_deg"],
        },

        "optimized_fast": {
            "seed":
                best_seed,
            "tb_angle_deg":
                best_global["tb_angle_deg"],
            "tb_euclidean_mT":
                best_global["tb_euclidean_mT"],
            "within_angle_deg":
                best_global["within_angle_deg"],
            "tt_angle_deg":
                best_global["tt_angle_deg"],
            "bb_angle_deg":
                best_global["bb_angle_deg"],
            "tb_pair":
                best_global["tb_pair"],
            "orient_top":
                best_global["orient_top"],
            "orient_bottom":
                best_global["orient_bottom"],
        },

        "optimized_exact": exact_summary,

        "improvement_fast": {
            "absolute_tb_angle_deg":
                best_global["tb_angle_deg"]
                - baseline_fast["tb_angle_deg"],
            "percent_tb_angle":
                (
                    100.0
                    * (
                        best_global["tb_angle_deg"]
                        - baseline_fast["tb_angle_deg"]
                    )
                    / baseline_fast["tb_angle_deg"]
                    if baseline_fast["tb_angle_deg"]
                    > 1e-12
                    else None
                ),
        },

        "seed_results": seed_results,

        "files": {
            "summary":
                os.path.join(
                    OUTPUT_DIR,
                    "summary.json",
                ),
            "optimized_orientations":
                os.path.join(
                    OUTPUT_DIR,
                    "optimized_orientations.csv",
                ),
            "baseline_orientations":
                os.path.join(
                    OUTPUT_DIR,
                    "baseline_orientations.csv",
                ),
            "generators_fast":
                generators_fast_path,
            "generators_exact":
                generators_exact_path
                if exact_optimized is not None
                else None,
            "pairwise_top_bottom":
                pairwise_tb_path,
            "pairwise_all":
                pairwise_all_path,
            "symmetry":
                symmetry_path,
            "convergence":
                convergence_path
                if convergence_rows
                else None,
        },
    }

    summary_path = os.path.join(
        OUTPUT_DIR,
        "summary.json",
    )

    with open(
        summary_path,
        "w",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
        )

    # -------------------------------------------------------------------------
    # Console report
    # -------------------------------------------------------------------------
    print()
    print("=" * 78)
    print("FINAL RESULTS")
    print("=" * 78)

    print(
        f"Baseline TB separation:   "
        f"{baseline_fast['tb_angle_deg']:.6f} deg"
    )

    print(
        f"Optimized FAST TB:        "
        f"{best_global['tb_angle_deg']:.6f} deg"
    )

    if exact_optimized is not None:
        print(
            f"Optimized EXACT TB:       "
            f"{exact_optimized['tb_angle_deg']:.6f} deg"
        )

    print(
        f"TB improvement:           "
        f"{best_global['tb_angle_deg'] - baseline_fast['tb_angle_deg']:.6f} deg"
    )

    print(
        f"Baseline TB field sep.:   "
        f"{baseline_fast['tb_euclidean_mT']:.6g} mT"
    )

    print(
        f"Optimized FAST field sep.:"
        f" {best_global['tb_euclidean_mT']:.6g} mT"
    )

    if exact_optimized is not None:
        print(
            f"Optimized EXACT field sep.:"
            f" {exact_optimized['tb_euclidean_mT']:.6g} mT"
        )

    print()
    print(
        f"Within TOP:               "
        f"{best_global['tt_angle_deg']:.6f} deg"
    )

    print(
        f"Within BOTTOM:            "
        f"{best_global['bb_angle_deg']:.6f} deg"
    )

    print()
    print("OPTIMIZED TOP ORIENTATIONS")
    for label in labels_top:
        theta, phi = best_global["orient_top"][label]
        print(
            f"  {label:>6s}: "
            f"theta={theta:9.4f} deg, "
            f"phi={phi:9.4f} deg"
        )

    print()
    print("OPTIMIZED BOTTOM ORIENTATIONS")
    for label in labels_bottom:
        theta, phi = best_global["orient_bottom"][label]
        print(
            f"  {label:>6s}: "
            f"theta={theta:9.4f} deg, "
            f"phi={phi:9.4f} deg"
        )

    print()
    print("WORST TOP-vs-BOTTOM PAIR")
    print(
        f"  {best_global['tb_pair']}"
    )

    print()
    print(
        f"Runtime:                  "
        f"{elapsed:.2f} s"
    )

    print()
    print("Saved:")
    print(f"  {summary_path}")
    print(
        f"  {os.path.join(OUTPUT_DIR, 'optimized_orientations.csv')}"
    )
    print(
        f"  {os.path.join(OUTPUT_DIR, 'generators_exact.csv')}"
    )
    print(
        f"  {pairwise_tb_path}"
    )
    print(
        f"  {pairwise_all_path}"
    )

    if symmetry_path:
        print(f"  {symmetry_path}")

    print("=" * 78)

    return summary


if __name__ == "__main__":
    run()
