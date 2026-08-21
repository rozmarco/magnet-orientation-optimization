"""
Publication-oriented optimization of two-layer magnet orientations for
TOP-vs-BOTTOM contact-perturbation distinguishability.

Key design assumptions
----------------------
1. The sensor position is fixed by the physical system.
2. Every magnet is placed at the same 3-D distance R from the sensor.
   This removes nominal distance/magnitude differences as a design cue.
3. The top layer has z > 0 and the bottom layer has z < 0.
4. Magnet orientations are independently optimized.
5. The objective uses ONLY the sign-symmetrized direction of finite
   perturbation response vectors. Response magnitude is reported as a
   diagnostic, not used to reward a design.
6. Perturbations are finite 3-D translations/rotations, including dz and
   combined translation+rotation events.
7. Adjacent-pair events are included as a conservative localized-deformation
   model.

Speed improvement
-----------------
The original implementation rebuilt Magpylib magnets and evaluated the field
for every perturbation during every optimizer evaluation. That is extremely
expensive. Here, the magnetic field is represented by a precomputed 3x3
transfer tensor T(position) such that

    B(position, m) = T(position) @ m

where m is the magnet polarization vector. Because magnetostatic field is
linear in magnetization, all orientation-dependent finite responses can then
be evaluated with NumPy only during optimization.

Outputs
-------
summary.json
orientations.csv
optimized_generators.csv
pairwise_top_bottom.csv
pairwise_all.csv
convergence_seed_*.csv
seed_results.csv

Run this script once locally for a sanity check. For final publication
statistics, run multiple seeds (recommended: 8-10), preferably on Colab or
another machine if you want to parallelize/avoid tying up your workstation.
"""

import csv
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone

import numpy as np
import magpylib as magpy
from scipy.optimize import differential_evolution, minimize


# ============================================================================
# CONFIGURATION
# ============================================================================

# --- Fixed physical sensor position (mm) ---
X_S = 12.0
Y_S = 0.0
SENSOR = np.array([X_S, Y_S, 0.0], dtype=float)

# --- Magnet ---
MAGNET_SHAPE = "cylinder"
CYL_DIAMETER_MM = 5.0
CYL_HEIGHT_MM = 4.5
CUBE_A_MM = 5.0
CUBE_B_MM = 5.0
CUBE_C_MM = 5.0
BR_MT = 1195.0
POLARIZATION_T = BR_MT / 1000.0

# --- Two-layer ring geometry ---
N_MAGNETS_PER_LAYER = 6
RING_RADIUS_MM = 14.0
C_NOMINAL_MM = 10.0  # sign selects top/bottom; equal-R geometry overrides |z|.

# Equal sensor-to-magnet distance.
# IMPORTANT: this is deliberately explicit rather than auto-selected.
# R=30 mm keeps every nominal magnet comfortably away from the sensor while
# preserving exactly equal nominal sensor-to-magnet distance.
EQUAL_SENSOR_DISTANCE = True
TARGET_R_MM = 30.0

# Ring azimuth offsets.
AZIMUTH_OFFSET_TOP_DEG = 0.0
AZIMUTH_OFFSET_BOT_DEG = 0.0

# --- Finite contact perturbation envelope ---
MAX_RADIAL_DISPLACEMENT_MM = 5.0
MAX_Z_DISPLACEMENT_MM = 3.0
MAX_ROTATION_DEG = 45.0

INCLUDE_COMBINED_PERTURBATIONS = False
INCLUDE_ADJACENT_PAIRS = False

# --- Orientation parameterization ---
# Optimize u_z = cos(theta) instead of theta directly. This avoids the
# spherical-coordinate singularity at theta=0/180 degrees.
UZ_RANGE = (-1.0, 1.0)
PHI_RANGE_DEG = (0.0, 360.0)

# --- Objective ---
# The optimization is intentionally direction-only. Equal nominal distance
# removes the most obvious magnitude/distance confound, and magnitude is
# retained only as a diagnostic rather than mixed into the score.
USE_WITHIN_LAYER_BONUS = False
WITHIN_LAYER_WEIGHT = 0.05

# Conservative sign-symmetrization. A and -A are treated as equivalent in the
# primary metric, while raw angles are also reported for transparency.
USE_SIGN_SYMMETRIZATION = True

# --- Differential evolution ---
# These are substantially stronger than the original DE_POPSIZE=3,
# DE_MAXITER=5 development settings.
DE_POPSIZE = 10
DE_MAXITER = 100
DE_TOL = 1e-3
DE_ATOL = 1e-5
DE_POLISH = False

# Local polishing is useful after DE, but it is kept modest because the
# objective is nonsmooth (min over worst-case pairs).
POLISH_WITH_NELDER_MEAD = False
NM_MAXITER = 500
NM_XTOL = 2e-3
NM_FTOL = 1e-5

# --- Multi-seed publication run ---
# For a quick sanity check, set N_SEEDS=1.
# For final optimization statistics, use 8-10 seeds.
N_SEEDS = 1
FIRST_SEED = 0

# --- Baseline ---
# Baselines are intentionally NOT evaluated during the optimization run.
# Run them after selecting the optimized design, as requested.
RUN_BASELINE_AFTER_OPTIMIZATION = False

# --- Optional reduced symmetry diagnostic ---
RUN_SYMMETRY_SWEEP = False
SYMMETRY_SWEEP_POINTS = 25

# --- Output ---
OUTPUT_DIR = "optim_results_publication"


# ============================================================================
# GEOMETRY
# ============================================================================


def build_layer(n, z_sign, azimuth_offset_deg, target_r_mm):
    """Build a layer with identical 3-D sensor-to-magnet distance."""
    azimuths = (
        np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        + np.radians(azimuth_offset_deg)
    )

    layer = {}
    for i, az in enumerate(azimuths):
        x = RING_RADIUS_MM * np.cos(az)
        y = RING_RADIUS_MM * np.sin(az)
        rho = math.hypot(x - X_S, y - Y_S)

        z2 = target_r_mm**2 - rho**2
        if z2 <= 0.0:
            raise ValueError(
                f"TARGET_R_MM={target_r_mm:.3f} is too small for magnet {i}; "
                f"horizontal sensor distance={rho:.3f} mm."
            )

        z = z_sign * math.sqrt(z2)
        label = f"az{int(round(np.degrees(az))) % 360}"
        layer[label] = np.array([x, y, z], dtype=float)

    return layer


def labels_sorted(layer):
    return sorted(layer.keys(), key=lambda k: int(k[2:]))


def validate_geometry(top_layer, bot_layer):
    all_positions = list(top_layer.values()) + list(bot_layer.values())
    distances = np.array([np.linalg.norm(p - SENSOR) for p in all_positions])

    if not np.allclose(distances, TARGET_R_MM, rtol=0.0, atol=1e-10):
        raise RuntimeError(
            "Equal-R geometry validation failed: "
            f"distance range = [{distances.min()}, {distances.max()}] mm"
        )

    if not all(p[2] > 0.0 for p in top_layer.values()):
        raise RuntimeError("Top layer does not have strictly positive z positions.")
    if not all(p[2] < 0.0 for p in bot_layer.values()):
        raise RuntimeError("Bottom layer does not have strictly negative z positions.")


# ============================================================================
# ORIENTATION / ROTATION
# ============================================================================


def orientation_from_uz_phi(uz, phi_deg):
    """Return a unit magnetization direction from cos(theta), phi."""
    uz = float(np.clip(uz, -1.0, 1.0))
    phi = np.radians(phi_deg)
    rxy = math.sqrt(max(0.0, 1.0 - uz * uz))
    return np.array([rxy * np.cos(phi), rxy * np.sin(phi), uz], dtype=float)


def uz_phi_from_orientation(v):
    v = np.asarray(v, dtype=float)
    v = v / np.linalg.norm(v)
    theta = np.degrees(np.arccos(np.clip(v[2], -1.0, 1.0)))
    phi = np.degrees(np.arctan2(v[1], v[0])) % 360.0
    return float(theta), float(phi)


def rodrigues_matrix(axis, angle_deg):
    """Rotation matrix for a right-handed rotation about a unit axis."""
    axis = np.asarray(axis, dtype=float)
    n = np.linalg.norm(axis)
    if n < 1e-15:
        return np.eye(3)
    axis = axis / n

    a = np.radians(angle_deg)
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return np.eye(3) * np.cos(a) + (1.0 - np.cos(a)) * np.outer(axis, axis) + np.sin(a) * K


def tangent_frame(u):
    """Construct two orthonormal tangent vectors for a unit orientation u."""
    u = np.asarray(u, dtype=float)
    # e_phi is undefined at the poles, so choose a stable reference axis.
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(u, ref)) > 0.95:
        ref = np.array([1.0, 0.0, 0.0])

    e1 = np.cross(ref, u)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    e2 /= np.linalg.norm(e2)
    return e1, e2


def radial_inward_direction(position):
    xy = np.asarray(position[:2], dtype=float) - SENSOR[:2]
    n = np.linalg.norm(xy)
    if n < 1e-15:
        return np.zeros(3)
    return np.array([-xy[0] / n, -xy[1] / n, 0.0])


# ============================================================================
# FAST MAGNETIC FIELD MODEL
# ============================================================================


def make_basis_magnet(position, basis):
    """Create a unit-polarization magnet for one field-tensor column."""
    if MAGNET_SHAPE == "cylinder":
        return magpy.magnet.Cylinder(
            polarization=tuple(basis),
            dimension=(CYL_DIAMETER_MM, CYL_HEIGHT_MM),
            position=tuple(position),
        )
    if MAGNET_SHAPE == "cube":
        return magpy.magnet.Cuboid(
            polarization=tuple(basis),
            dimension=(CUBE_A_MM, CUBE_B_MM, CUBE_C_MM),
            position=tuple(position),
        )
    raise ValueError(f"Unknown MAGNET_SHAPE={MAGNET_SHAPE!r}")


def field_tensor(position, sensor):
    """
    Return T such that B = T @ polarization.

    T has units of mT per tesla of polarization for the current Magpylib
    convention. Magnetostatics is linear in magnetization/polarization, so
    orientation-dependent responses can be evaluated without constructing
    Magpylib objects inside the optimizer.
    """
    basis_vectors = np.eye(3)
    columns = []
    for basis in basis_vectors:
        src = make_basis_magnet(position, basis)
        b = np.asarray(magpy.getB(src, sensor), dtype=float)
        columns.append(b)
    return np.column_stack(columns)


def precompute_transfer_tensors(layer):
    """Precompute all field tensors needed by every orientation evaluation."""
    data = {}

    for label in labels_sorted(layer):
        p = layer[label]
        radial = radial_inward_direction(p)
        positions = {
            "nominal": p,
            "radial": p + MAX_RADIAL_DISPLACEMENT_MM * radial,
            "z+": p + np.array([0.0, 0.0, MAX_Z_DISPLACEMENT_MM]),
            "z-": p + np.array([0.0, 0.0, -MAX_Z_DISPLACEMENT_MM]),
        }
        data[label] = {
            name: field_tensor(pos, SENSOR) for name, pos in positions.items()
        }

    return data


def response_for_event(tensors, u, mode):
    """Compute one finite perturbation response using precomputed tensors."""
    nominal = POLARIZATION_T * u
    T0 = tensors["nominal"]

    # ------------------------------------------------------------
    # Pure translation events
    # ------------------------------------------------------------
    if mode == "radial":
        return tensors["radial"] @ nominal - T0 @ nominal

    if mode == "z+":
        return tensors["z+"] @ nominal - T0 @ nominal

    if mode == "z-":
        return tensors["z-"] @ nominal - T0 @ nominal

    # ------------------------------------------------------------
    # Pure rotation events
    # ------------------------------------------------------------
    rotation_modes = {
        "rot_theta+",
        "rot_theta-",
        "rot_phi+",
        "rot_phi-",
    }

    if mode in rotation_modes:
        position_mode = None
        rotation_mode = mode

    else:
        # --------------------------------------------------------
        # Combined translation + rotation events
        #
        # IMPORTANT:
        # Do NOT use mode.split("+", 1), because "z+" and
        # "z-" contain signs that are part of the translation name.
        # --------------------------------------------------------
        translation_modes = ("radial", "z+", "z-")

        position_mode = None
        rotation_mode = None

        for tmode in translation_modes:
            prefix = tmode + "+"

            if mode.startswith(prefix):
                position_mode = tmode
                rotation_mode = mode[len(prefix):]
                break

        if position_mode is None:
            raise ValueError(f"Unknown event mode: {mode}")

        if rotation_mode not in rotation_modes:
            raise ValueError(
                f"Unknown rotation mode: {rotation_mode!r} "
                f"in combined event {mode!r}"
            )

    # ------------------------------------------------------------
    # Rotation axis and angle
    # ------------------------------------------------------------
    e1, e2 = tangent_frame(u)

    if rotation_mode == "rot_theta+":
        axis, angle = e1, MAX_ROTATION_DEG

    elif rotation_mode == "rot_theta-":
        axis, angle = e1, -MAX_ROTATION_DEG

    elif rotation_mode == "rot_phi+":
        axis, angle = e2, MAX_ROTATION_DEG

    elif rotation_mode == "rot_phi-":
        axis, angle = e2, -MAX_ROTATION_DEG

    else:
        raise ValueError(f"Unknown rotation mode: {rotation_mode}")

    # ------------------------------------------------------------
    # Rotate nominal magnetization
    # ------------------------------------------------------------
    R = rodrigues_matrix(axis, angle)
    rotated = POLARIZATION_T * (R @ u)

    # ------------------------------------------------------------
    # Choose perturbed position
    # ------------------------------------------------------------
    if position_mode is None:
        # Pure rotation: position remains nominal.
        Tpos = T0

    elif position_mode == "radial":
        Tpos = tensors["radial"]

    elif position_mode == "z+":
        Tpos = tensors["z+"]

    elif position_mode == "z-":
        Tpos = tensors["z-"]

    else:
        raise ValueError(f"Unknown translation mode: {position_mode}")

    # ------------------------------------------------------------
    # Finite magnetic-field perturbation
    # ------------------------------------------------------------
    return Tpos @ rotated - T0 @ nominal


def event_modes():
    modes = ["radial", "z+", "z-"]
    modes += ["rot_theta+", "rot_theta-", "rot_phi+", "rot_phi-"]

    if INCLUDE_COMBINED_PERTURBATIONS:
        for t in ("radial", "z+", "z-"):
            for r in ("rot_theta+", "rot_theta-", "rot_phi+", "rot_phi-"):
                modes.append(f"{t}+{r}")
    return modes


def build_generators_fast(layer, tensors_by_label, orientations):
    """Build all single-magnet and adjacent-pair response vectors."""
    labels = labels_sorted(layer)
    modes = event_modes()

    singles = {}
    for label in labels:
        u = orientations[label]
        singles[label] = {
            mode: response_for_event(tensors_by_label[label], u, mode)
            for mode in modes
        }

    generators = {}
    for label in labels:
        for mode, vec in singles[label].items():
            generators[f"{label}:{mode}"] = vec

    if INCLUDE_ADJACENT_PAIRS:
        for i, label1 in enumerate(labels):
            label2 = labels[(i + 1) % len(labels)]
            for mode in modes:
                generators[f"{label1}+{label2}:{mode}"] = (
                    singles[label1][mode] + singles[label2][mode]
                )

    return generators


# ============================================================================
# METRICS
# ============================================================================


def angle_deg(u, v):
    nu = np.linalg.norm(u)
    nv = np.linalg.norm(v)
    if nu < 1e-15 or nv < 1e-15:
        return 0.0
    c = np.dot(u, v) / (nu * nv)
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def sign_sym_angle_deg(u, v):
    a = angle_deg(u, v)
    return min(a, 180.0 - a)


def pairwise_metrics(A, B, keys_a, keys_b, exclude_self=False):
    """Vectorized worst-case pairwise metric."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)

    dots = A @ B.T
    na = np.linalg.norm(A, axis=1)
    nb = np.linalg.norm(B, axis=1)
    denom = na[:, None] * nb[None, :]

    valid = denom >= 1e-15
    cosang = np.zeros_like(dots)
    cosang[valid] = np.clip(dots[valid] / denom[valid], -1.0, 1.0)
    raw = np.degrees(np.arccos(cosang))

    if USE_SIGN_SYMMETRIZATION:
        sym = np.minimum(raw, 180.0 - raw)
    else:
        sym = raw

    sym[~valid] = 0.0

    if exclude_self:
        same = np.equal.outer(np.asarray(keys_a, dtype=object), np.asarray(keys_b, dtype=object))
        sym[same] = np.inf

    idx = np.argmin(sym)
    i, j = np.unravel_index(idx, sym.shape)

    if not np.isfinite(sym[i, j]):
        return 180.0, np.inf, None

    va = A[i]
    vb = B[j]
    euclidean = min(np.linalg.norm(va - vb), np.linalg.norm(va + vb))

    return float(sym[i, j]), float(euclidean), (
        keys_a[i],
        keys_b[j],
        float(raw[i, j]),
        float(euclidean),
    )


def evaluate_generators(top_gens, bot_gens):
    top_keys = list(top_gens.keys())
    bot_keys = list(bot_gens.keys())
    top_A = np.asarray([top_gens[k] for k in top_keys])
    bot_A = np.asarray([bot_gens[k] for k in bot_keys])

    tb_ang, tb_euc, tb_pair = pairwise_metrics(top_A, bot_A, top_keys, bot_keys)
    tt_ang, tt_euc, tt_pair = pairwise_metrics(top_A, top_A, top_keys, top_keys, True)
    bb_ang, bb_euc, bb_pair = pairwise_metrics(bot_A, bot_A, bot_keys, bot_keys, True)

    return {
        "score": tb_ang,
        "tb_angle_deg": tb_ang,
        "tb_euclidean_mT": tb_euc,
        "tb_pair": tb_pair,
        "tt_angle_deg": tt_ang,
        "tt_euclidean_mT": tt_euc,
        "tt_pair": tt_pair,
        "bb_angle_deg": bb_ang,
        "bb_euclidean_mT": bb_euc,
        "bb_pair": bb_pair,
        "within_angle_deg": min(tt_ang, bb_ang),
        "within_euclidean_mT": min(tt_euc, bb_euc),
    }


# ============================================================================
# PARAMETER HANDLING / OBJECTIVE
# ============================================================================


def orientations_from_params(params, labels_top, labels_bot):
    orientations_top = {}
    orientations_bot = {}

    n_top = len(labels_top)
    for i, label in enumerate(labels_top):
        uz = params[2 * i]
        phi = params[2 * i + 1]
        orientations_top[label] = orientation_from_uz_phi(uz, phi)

    offset = 2 * n_top
    for i, label in enumerate(labels_bot):
        uz = params[offset + 2 * i]
        phi = params[offset + 2 * i + 1]
        orientations_bot[label] = orientation_from_uz_phi(uz, phi)

    return orientations_top, orientations_bot


def make_objective(top_layer, bot_layer, top_tensors, bot_tensors):
    labels_top = labels_sorted(top_layer)
    labels_bot = labels_sorted(bot_layer)

    cache = {"params": None, "value": None}

    def objective(params):
        # Avoid duplicate evaluation caused by local optimizer bookkeeping.
        p = np.asarray(params, dtype=float)
        if cache["params"] is not None and np.array_equal(p, cache["params"]):
            return cache["value"]

        top_or, bot_or = orientations_from_params(p, labels_top, labels_bot)
        top_gens = build_generators_fast(top_layer, top_tensors, top_or)
        bot_gens = build_generators_fast(bot_layer, bot_tensors, bot_or)
        result = evaluate_generators(top_gens, bot_gens)

        value = -result["score"]
        cache["params"] = p.copy()
        cache["value"] = value
        return value

    return objective, labels_top, labels_bot


# ============================================================================
# OUTPUT HELPERS
# ============================================================================


def json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def save_dict_rows(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_generators(path, design_name, layer_name, gens):
    rows = []
    for key, vec in gens.items():
        vec = np.asarray(vec, dtype=float)
        mag = np.linalg.norm(vec)
        rows.append({
            "design": design_name,
            "layer": layer_name,
            "generator": key,
            "is_pair": "+" in key.rsplit(":", 1)[0],
            "mode": key.rsplit(":", 1)[1],
            "dBx_mT": vec[0],
            "dBy_mT": vec[1],
            "dBz_mT": vec[2],
            "magnitude_mT": mag,
            "angle_from_z_deg": angle_deg(vec, np.array([0.0, 0.0, 1.0])) if mag > 0 else np.nan,
        })
    save_dict_rows(path, rows)


def save_pairwise(path, top_gens, bot_gens, all_groups=False):
    rows = []

    def add(group, A_dict, B_dict, exclude_same=False):
        for ka, va in A_dict.items():
            for kb, vb in B_dict.items():
                if exclude_same and ka == kb:
                    continue
                raw = angle_deg(va, vb)
                sym = sign_sym_angle_deg(va, vb) if USE_SIGN_SYMMETRIZATION else raw
                euc = min(np.linalg.norm(va - vb), np.linalg.norm(va + vb))
                rows.append({
                    "group": group,
                    "generator_a": ka,
                    "generator_b": kb,
                    "raw_angle_deg": raw,
                    "sign_symmetrized_angle_deg": sym,
                    "sign_sym_euclidean_mT": euc,
                    "magnitude_a_mT": np.linalg.norm(va),
                    "magnitude_b_mT": np.linalg.norm(vb),
                })

    add("top-bottom", top_gens, bot_gens)
    if all_groups:
        add("top-top", top_gens, top_gens, True)
        add("bottom-bottom", bot_gens, bot_gens, True)

    save_dict_rows(path, rows)


def save_orientations(path, labels_top, labels_bot, top_or, bot_or):
    rows = []
    for layer, labels, orient in (
        ("top", labels_top, top_or),
        ("bottom", labels_bot, bot_or),
    ):
        for label in labels:
            theta, phi = uz_phi_from_orientation(orient[label])
            rows.append({
                "layer": layer,
                "magnet": label,
                "theta_deg": theta,
                "phi_deg": phi,
                "ux": orient[label][0],
                "uy": orient[label][1],
                "uz": orient[label][2],
            })
    save_dict_rows(path, rows)


# ============================================================================
# MAIN OPTIMIZATION
# ============================================================================


def run_single_seed(seed, top_layer, bot_layer, top_tensors, bot_tensors, output_dir, verbose=True):
    labels_top = labels_sorted(top_layer)
    labels_bot = labels_sorted(bot_layer)
    objective, _, _ = make_objective(top_layer, bot_layer, top_tensors, bot_tensors)

    n_magnets = len(labels_top) + len(labels_bot)
    bounds = [UZ_RANGE, PHI_RANGE_DEG] * n_magnets

    convergence = []
    start = time.perf_counter()

    def callback(xk, convergence_value):
        value = -objective(xk)
        convergence.append({
            "generation": len(convergence) + 1,
            "best_score_deg": float(value),
            "convergence": float(convergence_value),
        })
        return False

    if verbose:
        print(f"\nSeed {seed}: differential evolution")

    de = differential_evolution(
        objective,
        bounds=bounds,
        seed=seed,
        popsize=DE_POPSIZE,
        maxiter=DE_MAXITER,
        tol=DE_TOL,
        atol=DE_ATOL,
        polish=DE_POLISH,
        updating="deferred",
        workers=1,
        callback=callback,
    )

    best_x = np.asarray(de.x, dtype=float)
    nm = None

    if POLISH_WITH_NELDER_MEAD:
        if verbose:
            print(f"Seed {seed}: Nelder-Mead polish")
        nm = minimize(
            objective,
            best_x,
            method="Nelder-Mead",
            bounds=bounds,
            options={
                "xatol": NM_XTOL,
                "fatol": NM_FTOL,
                "maxiter": NM_MAXITER,
                "adaptive": True,
            },
        )
        if nm.fun < de.fun:
            best_x = np.asarray(nm.x, dtype=float)

    top_or, bot_or = orientations_from_params(best_x, labels_top, labels_bot)
    top_gens = build_generators_fast(top_layer, top_tensors, top_or)
    bot_gens = build_generators_fast(bot_layer, bot_tensors, bot_or)
    result = evaluate_generators(top_gens, bot_gens)

    runtime = time.perf_counter() - start

    save_dict_rows(
        os.path.join(output_dir, f"convergence_seed_{seed}.csv"),
        convergence,
    )

    return {
        "seed": seed,
        "x": best_x,
        "result": result,
        "top_or": top_or,
        "bot_or": bot_or,
        "top_gens": top_gens,
        "bot_gens": bot_gens,
        "de_fun": float(de.fun),
        "de_nit": int(de.nit),
        "de_nfev": int(de.nfev),
        "de_success": bool(de.success),
        "de_message": str(de.message),
        "nm_fun": float(nm.fun) if nm is not None else None,
        "nm_nit": int(nm.nit) if nm is not None else None,
        "runtime_s": runtime,
    }




def run():
    """
    FAST azimuth-freedom experiment.

    Cases:
      A. fixed 60-degree azimuths
      B. +/-5-degree azimuth freedom
      C. +/-10-degree azimuth freedom

    Each magnet has an independent 3-D orientation.
    Single-magnet perturbations only; combined and adjacent events are off.

    Performance: transfer tensors are precomputed on a 1-degree azimuth grid
    and linearly interpolated during optimization. This avoids calling
    Magpylib for every differential-evolution evaluation.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    NOISE_NT = 100.0
    NOISE_MT = NOISE_NT * 1e-6
    SEEDS = [0, 1, 2]
    CASES = {"fixed_0deg": 0.0, "azimuth_pm5deg": 5.0, "azimuth_pm10deg": 10.0}
    MIN_GAP_DEG = 40.0
    MAX_GAP_DEG = 80.0
    GRID_STEP_DEG = 1.0

    print("=" * 78)
    print("FAST ORIENTATION + AZIMUTH-FREEDOM OPTIMIZATION")
    print("=" * 78)
    print(f"Sensor:                 ({X_S:.3f}, {Y_S:.3f}, 0.000) mm")
    print(f"Magnets/layer:          {N_MAGNETS_PER_LAYER}")
    print(f"Equal sensor distance:  {TARGET_R_MM:.3f} mm")
    print(f"Ring radius:            {RING_RADIUS_MM:.3f} mm")
    print("Perturbations:          pure translation + pure rotation")
    print(f"Combined events:        {INCLUDE_COMBINED_PERTURBATIONS}")
    print(f"Adjacent-pair events:   {INCLUDE_ADJACENT_PAIRS}")
    print("Objective:              worst-case ORDINARY vector separation")
    print(f"Noise assumption:       {NOISE_NT:.1f} nT")
    print(f"DE seeds:               {SEEDS}")
    print(f"Azimuth gap constraint: [{MIN_GAP_DEG:.1f}, {MAX_GAP_DEG:.1f}] deg")
    print(f"Tensor interpolation grid: {GRID_STEP_DEG:.1f} deg")
    print()

    labels = [f"m{i:02d}" for i in range(N_MAGNETS_PER_LAYER)]
    n_magnets = 2 * N_MAGNETS_PER_LAYER
    n_orientation = 3 * n_magnets
    n_offsets = n_magnets

    def angles_from_offsets(offsets, nominal_offset):
        base = np.arange(N_MAGNETS_PER_LAYER) * (360.0 / N_MAGNETS_PER_LAYER) + nominal_offset
        return (base + np.asarray(offsets)) % 360.0

    def circular_gaps(angles):
        a = np.sort(np.asarray(angles) % 360.0)
        return np.diff(np.r_[a, a[0] + 360.0])

    def coverage_ok(top_angles, bot_angles):
        for a in (top_angles, bot_angles):
            g = circular_gaps(a)
            if np.any(g < MIN_GAP_DEG - 1e-9) or np.any(g > MAX_GAP_DEG + 1e-9):
                return False
        return True

    def position_from_azimuth(az_deg, z_sign):
        az = np.deg2rad(az_deg)
        x = RING_RADIUS_MM * np.cos(az)
        y = RING_RADIUS_MM * np.sin(az)
        rho = np.hypot(x - X_S, y - Y_S)
        if rho > TARGET_R_MM + 1e-10:
            return None
        z = z_sign * np.sqrt(max(TARGET_R_MM**2 - rho**2, 0.0))
        return np.array([x, y, z], dtype=float)

    def build_layer_from_angles(angles, z_sign):
        layer = {}
        for label, az in zip(labels, angles):
            p = position_from_azimuth(az, z_sign)
            if p is None:
                return None
            layer[label] = p
        return layer

    # ------------------------------------------------------------------
    # Precompute tensors on an azimuth grid.
    # ------------------------------------------------------------------
    grid = np.arange(0.0, 360.0, GRID_STEP_DEG)
    ngrid = len(grid)

    print("Precomputing azimuth-grid transfer tensors...")
    t0 = time.perf_counter()

    # grid_tensors[z_sign_index][magnet_index][az_grid_index][position_mode]
    grid_tensors = {+1: [None] * N_MAGNETS_PER_LAYER,
                    -1: [None] * N_MAGNETS_PER_LAYER}

    for z_sign in (+1, -1):
        for mi in range(N_MAGNETS_PER_LAYER):
            arr = []
            for az in grid:
                p = position_from_azimuth(az, z_sign)
                radial = radial_inward_direction(p)
                positions = {
                    "nominal": p,
                    "radial": p + MAX_RADIAL_DISPLACEMENT_MM * radial,
                    "z+": p + np.array([0.0, 0.0, MAX_Z_DISPLACEMENT_MM]),
                    "z-": p + np.array([0.0, 0.0, -MAX_Z_DISPLACEMENT_MM]),
                }
                arr.append({name: field_tensor(pos, SENSOR) for name, pos in positions.items()})
            grid_tensors[z_sign][mi] = arr

    print(f"Tensor-grid precomputation: {time.perf_counter() - t0:.2f} s")

    def interp_tensor(z_sign, mi, az_deg):
        """Periodic linear interpolation of the precomputed tensors."""
        a = float(az_deg) % 360.0
        pos = a / GRID_STEP_DEG
        i0 = int(np.floor(pos)) % ngrid
        i1 = (i0 + 1) % ngrid
        w = pos - np.floor(pos)
        d0 = grid_tensors[z_sign][mi][i0]
        d1 = grid_tensors[z_sign][mi][i1]
        return {k: (1.0 - w) * d0[k] + w * d1[k] for k in d0}

    # ------------------------------------------------------------------
    # Fast generator calculation using interpolated tensors.
    # ------------------------------------------------------------------
    def orientation_from_x(x, offset_top, offset_bot):
        top_or = {}
        bot_or = {}
        k = 0
        for label in labels:
            v = np.asarray(x[k:k+3], dtype=float)
            nv = np.linalg.norm(v)
            top_or[label] = v / nv if nv > 1e-12 else np.array([0.0, 0.0, 1.0])
            k += 3
        for label in labels:
            v = np.asarray(x[k:k+3], dtype=float)
            nv = np.linalg.norm(v)
            bot_or[label] = v / nv if nv > 1e-12 else np.array([0.0, 0.0, 1.0])
            k += 3
        return top_or, bot_or

    def generators_from_interpolated(z_sign, angles, orientations):
        modes = event_modes()
        out = {}
        for mi, label in enumerate(labels):
            tensors = interp_tensor(z_sign, mi, angles[mi])
            u = orientations[label]
            for mode in modes:
                out[f"{label}:{mode}"] = response_for_event(tensors, u, mode)
        return out

    def ordinary_metrics(A_dict, B_dict):
        ka = list(A_dict.keys())
        kb = list(B_dict.keys())
        A = np.asarray([A_dict[k] for k in ka])
        B = np.asarray([B_dict[k] for k in kb])
        D = A[:, None, :] - B[None, :, :]
        E = np.linalg.norm(D, axis=2)
        i, j = np.unravel_index(np.argmin(E), E.shape)
        worst = float(E[i, j])
        na = np.linalg.norm(A, axis=1)
        nb = np.linalg.norm(B, axis=1)
        denom = na[:, None] * nb[None, :]
        dots = np.sum(A[:, None, :] * B[None, :, :], axis=2)
        valid = denom > 1e-15
        c = np.ones_like(E)
        c[valid] = np.clip(dots[valid] / denom[valid], -1.0, 1.0)
        angle = float(np.degrees(np.arccos(c[i, j])))
        return {
            "tb_euclidean_nT": worst * 1e6,
            "tb_snr_100nT": worst / NOISE_MT,
            "tb_angle_deg": angle,
            "worst_pair": (ka[i], kb[j], worst),
        }

    def evaluate(x, freedom):
        off = np.asarray(x[n_orientation:], dtype=float)
        if freedom == 0.0:
            off = np.zeros(n_offsets)
        top_angles = angles_from_offsets(off[:N_MAGNETS_PER_LAYER], AZIMUTH_OFFSET_TOP_DEG)
        bot_angles = angles_from_offsets(off[N_MAGNETS_PER_LAYER:], AZIMUTH_OFFSET_BOT_DEG)
        if not coverage_ok(top_angles, bot_angles):
            return None
        top_or, bot_or = orientation_from_x(x, off[:N_MAGNETS_PER_LAYER], off[N_MAGNETS_PER_LAYER:])
        top_g = generators_from_interpolated(+1, top_angles, top_or)
        bot_g = generators_from_interpolated(-1, bot_angles, bot_or)
        return ordinary_metrics(top_g, bot_g), top_angles, bot_angles, top_or, bot_or

    def objective_factory(freedom):
        def objective(x):
            r = evaluate(x, freedom)
            if r is None:
                return 100.0
            return -r[0]["tb_euclidean_nT"] * 1e-6
        return objective

    results = []
    best_by_case = {}

    for case, freedom in CASES.items():
        print("\n" + "=" * 78)
        print(f"CASE: {case}")
        print("=" * 78)
        bounds = [(-1.0, 1.0)] * n_orientation + [(-freedom, freedom)] * n_offsets
        objective = objective_factory(freedom)
        best = None

        for seed in SEEDS:
            print(f"\n{case} — seed {seed}")
            t1 = time.perf_counter()
            res = differential_evolution(
                objective, bounds=bounds, seed=seed,
                popsize=DE_POPSIZE, maxiter=DE_MAXITER,
                polish=True, updating="immediate", workers=1,
                disp=False, tol=1e-7,
            )
            elapsed = time.perf_counter() - t1
            ev = evaluate(res.x, freedom)
            if ev is None:
                print("  invalid final candidate")
                continue
            m, ta, ba, to, bo = ev
            row = {
                "case": case, "azimuth_freedom_deg": freedom, "seed": seed,
                "tb_separation_nT": m["tb_euclidean_nT"],
                "tb_SNR_100nT": m["tb_snr_100nT"],
                "tb_angle_deg": m["tb_angle_deg"],
                "worst_pair": m["worst_pair"],
                "runtime_s": elapsed, "nfev": res.nfev,
            }
            results.append(row)
            print(f"  TB separation = {m['tb_euclidean_nT']:.3f} nT")
            print(f"  SNR @ 100 nT  = {m['tb_snr_100nT']:.3f}")
            print(f"  TB angle      = {m['tb_angle_deg']:.4f} deg")
            print(f"  runtime       = {elapsed:.1f} s")
            print(f"  evaluations   = {res.nfev}")
            print(f"  worst pair    = {m['worst_pair']}")
            print("  top gaps      = " + ", ".join(f"{g:.2f}" for g in circular_gaps(ta)))
            print("  bottom gaps   = " + ", ".join(f"{g:.2f}" for g in circular_gaps(ba)))
            cand = {"seed": seed, "metrics": m, "top_angles": ta, "bot_angles": ba, "top_or": to, "bot_or": bo}
            if best is None or m["tb_euclidean_nT"] > best["metrics"]["tb_euclidean_nT"]:
                best = cand
        best_by_case[case] = best

    print("\n" + "=" * 78)
    print("FINAL COMPARISON")
    print("=" * 78)
    summary = []
    for case, freedom in CASES.items():
        b = best_by_case[case]
        if b is None: continue
        m = b["metrics"]
        summary.append({"case": case, "azimuth_freedom_deg": freedom, "best_seed": b["seed"],
                        "worst_case_separation_nT": m["tb_euclidean_nT"],
                        "SNR_at_100nT": m["tb_snr_100nT"], "worst_case_angle_deg": m["tb_angle_deg"]})
        print(f"{case:<20s} {m['tb_euclidean_nT']:9.3f} nT   SNR={m['tb_snr_100nT']:6.3f}   angle={m['tb_angle_deg']:8.4f} deg   seed={b['seed']}")

    fixed = best_by_case["fixed_0deg"]["metrics"]["tb_euclidean_nT"]
    for case in ("azimuth_pm5deg", "azimuth_pm10deg"):
        if best_by_case[case] is not None:
            val = best_by_case[case]["metrics"]["tb_euclidean_nT"]
            print(f"Improvement {case} vs fixed: {val / fixed:.3f}x")

    save_dict_rows(os.path.join(OUTPUT_DIR, "azimuth_freedom_FAST_results.csv"), results)
    save_dict_rows(os.path.join(OUTPUT_DIR, "azimuth_freedom_FAST_summary.csv"), summary)

    design_rows = []
    for case, b in best_by_case.items():
        if b is None: continue
        for layer, angles, ors in (("top", b["top_angles"], b["top_or"]), ("bottom", b["bot_angles"], b["bot_or"])):
            for i, label in enumerate(labels):
                u = ors[label]
                design_rows.append({"case": case, "layer": layer, "label": label,
                                    "azimuth_deg": float(angles[i]), "ux": float(u[0]), "uy": float(u[1]), "uz": float(u[2])})
    save_dict_rows(os.path.join(OUTPUT_DIR, "azimuth_freedom_FAST_best_designs.csv"), design_rows)
    with open(os.path.join(OUTPUT_DIR, "azimuth_freedom_FAST_summary.json"), "w") as f:
        json.dump({"noise_nT": NOISE_NT, "min_gap_deg": MIN_GAP_DEG, "max_gap_deg": MAX_GAP_DEG,
                   "grid_step_deg": GRID_STEP_DEG, "seeds": SEEDS, "results": results, "summary": summary}, f, indent=2, default=float)

    print("\nSaved azimuth-freedom FAST results in optim_results_publication/")
    print("Done.")


if __name__ == "__main__":
    run()