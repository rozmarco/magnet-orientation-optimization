"""
Orientation optimization for a two-layer magnetic contact-localization TDCR.

MAIN DESIGN PRIORITY
--------------------
The primary objective is TOP-vs-BOTTOM distinguishability.  Within-layer
(top-vs-top and bottom-vs-bottom) distinguishability is treated only as a
secondary bonus, never as the main objective.

The optimizer uses finite, 3-D contact perturbations rather than an
infinitesimal Jacobian.  Each magnet has an independently optimized dipole
orientation (theta, phi).

Primary metric
--------------
For two finite perturbation-response vectors dB_a and dB_b, the directional
separation is sign-symmetrized because a tri-axis magnetometer can have a
180-degree directional ambiguity under sign reversal:

    d_sym = min(angle(dB_a,dB_b), 180-angle(dB_a,dB_b))

The PRIMARY objective is

    J_TB = min_{top event, bottom event} d_sym

The optional secondary objective is

    J_within = min(J_top-top, J_bottom-bottom)

and the optimizer uses

    score = J_TB + WITHIN_LAYER_WEIGHT * J_within

with a deliberately small default weight (0.05), so top-vs-bottom separation
strongly dominates.  Both metrics are reported separately in the output.

In addition to angular separation, the script reports the sign-symmetrized
Euclidean response separation

    D_sym = min(||dB_a-dB_b||, ||dB_a+dB_b||)

so that an angularly well-separated but extremely small response cannot be
mistaken for a physically useful solution.

Outputs
-------
summary.json
    Geometry, optimizer settings, baseline metrics, optimized metrics,
    orientations, and worst-case pairs.

generators.csv
    Every perturbation-response vector for the optimized design and baseline.

pairwise_angles.csv
    Top-vs-bottom pairwise angular separations for optimized and baseline.

pairwise_all.csv
    All top-top, bottom-bottom, and top-bottom pairwise separations.

symmetry_theta_sweep.csv
    Reduced-model theta_top/theta_bottom sweep for the symmetry diagnostic.

The plotting/visualization code can consume these CSV files directly.
"""

import csv
import json
import math
import os
from datetime import datetime, timezone

import numpy as np
import magpylib as magpy
from scipy.optimize import differential_evolution, minimize

# ============================================================
# CONFIGURATION
# ============================================================

# --- Sensor location (mm) ---
X_S, Y_S = 12.0, 0.0

# --- Magnet ---
MAGNET_SHAPE = "cylinder"
CYL_DIAMETER = 5.0
CYL_HEIGHT = 4.5
CUBE_A, CUBE_B, CUBE_C = 5.0, 5.0, 5.0
BR_MT = 1195.0

# --- Two-layer geometry ---
N_MAGNETS_PER_LAYER = 6
RING_RADIUS_MM = 14.0
RADII_TOP = [RING_RADIUS_MM] * N_MAGNETS_PER_LAYER
RADII_BOT = [RING_RADIUS_MM] * N_MAGNETS_PER_LAYER
C_NOMINAL = 10.0

# Equal sensor-to-magnet distance.  Set TARGET_R=None to auto-select.
EQUAL_R = True
TARGET_R = None

# --- Finite contact perturbation envelope ---
MAX_RADIAL_DISPLACEMENT_MM = 5.0
MAX_Z_DISPLACEMENT_MM = 3.0
MAX_ROTATION_DEG = 45.0

# The perturbation model deliberately includes non-negligible dz.
# Translation modes are radial inward, +z, and -z.
# Rotation modes are +/- about the two tangent directions e_theta/e_phi.
# Combination modes pair each translation with each rotation direction.
INCLUDE_COMBINED_PERTURBATIONS = True

# Pair-contact modes.  Using all single-magnet modes gives a conservative
# top-vs-bottom envelope but can be expensive.  Keep True for final runs.
INCLUDE_ADJACENT_PAIRS = True

# --- Orientation search ---
THETA_RANGE_DEG = (0.0, 180.0)
PHI_RANGE_DEG = (0.0, 360.0)

# --- Objective priority ---
# TOP-vs-BOTTOM is the required/core objective.
# Within-layer separation is only a bonus.
WITHIN_LAYER_BONUS = False
WITHIN_LAYER_WEIGHT = 0.05

# Optional hard tie-break: if two candidates have nearly identical TB
# separation, the within-layer metric gets a little more influence.
TB_TIE_TOL_DEG = 0.25

# --- Optimizer ---
DE_POPSIZE = 3
DE_MAXITER = 5
DE_SEED = 0
POLISH_WITH_NELDER_MEAD = True
NM_MAXITER = 1200

# --- Baseline ---
# "axial_plus": top and bottom magnets all point +z.
# This is the intentionally naive/symmetric baseline.
BASELINE_MODE = "axial_plus"

# --- Reduced symmetry sweep ---
RUN_SYMMETRY_SWEEP = False
SYMMETRY_SWEEP_POINTS = 25
SYMMETRY_SWEEP_PHI_TOP_DEG = 0.0
SYMMETRY_SWEEP_PHI_BOTTOM_DEG = 0.0

# --- Output ---
OUTPUT_DIR = "optim_results"

# ============================================================
# GEOMETRY
# ============================================================


def build_layer(radii, z_nominal, n, equal_r=False, target_r=None, xs=0.0, ys=0.0):
    assert len(radii) == n
    azimuths = np.linspace(0, 2 * np.pi, n, endpoint=False)
    nominal_xy = {
        i: (rad * np.cos(az), rad * np.sin(az))
        for i, (rad, az) in enumerate(zip(radii, azimuths))
    }

    layer = {}
    if equal_r:
        d = {i: np.hypot(px - xs, py - ys) for i, (px, py) in nominal_xy.items()}
        if target_r is None:
            target_r = np.sqrt(max(v**2 for v in d.values()) + z_nominal**2)
        for i, (px, py) in nominal_xy.items():
            r2 = target_r**2 - d[i]**2
            if r2 < 0:
                raise ValueError(
                    f"target_r={target_r:.3f} too small for magnet {i}; "
                    f"horizontal distance={d[i]:.3f} mm"
                )
            ci = np.sqrt(r2)
            sign = np.sign(z_nominal) if z_nominal != 0 else 1.0
            lbl = f"az{int(np.degrees(azimuths[i])) % 360}"
            layer[lbl] = np.array([px, py, sign * ci], dtype=float)
    else:
        for i, (px, py) in nominal_xy.items():
            lbl = f"az{int(np.degrees(azimuths[i])) % 360}"
            layer[lbl] = np.array([px, py, z_nominal], dtype=float)

    return layer, target_r


def labels_sorted(layer):
    return sorted(layer.keys(), key=lambda k: int(k[2:]))


def radial_inward_direction(position):
    rxy = np.asarray(position[:2], dtype=float)
    n = np.linalg.norm(rxy)
    if n < 1e-12:
        return np.zeros(3)
    return np.array([-rxy[0] / n, -rxy[1] / n, 0.0])


def unit_vector(theta_deg, phi_deg):
    t = np.radians(theta_deg)
    p = np.radians(phi_deg)
    return np.array([
        np.sin(t) * np.cos(p),
        np.sin(t) * np.sin(p),
        np.cos(t),
    ])


def tangent_frame(theta_deg, phi_deg):
    t = np.radians(theta_deg)
    p = np.radians(phi_deg)
    e_theta = np.array([
        np.cos(t) * np.cos(p),
        np.cos(t) * np.sin(p),
        -np.sin(t),
    ])
    e_phi = np.array([-np.sin(p), np.cos(p), 0.0])
    return e_theta, e_phi

# ============================================================
# MAGNET MODEL
# ============================================================


def make_magnet(position, theta_deg, phi_deg, extra_rotations=None):
    if MAGNET_SHAPE == "cylinder":
        src = magpy.magnet.Cylinder(
            polarization=(0.0, 0.0, BR_MT / 1000.0),
            dimension=(CYL_DIAMETER, CYL_HEIGHT),
            position=tuple(position),
        )
    elif MAGNET_SHAPE == "cube":
        src = magpy.magnet.Cuboid(
            polarization=(0.0, 0.0, BR_MT / 1000.0),
            dimension=(CUBE_A, CUBE_B, CUBE_C),
            position=tuple(position),
        )
    else:
        raise ValueError(f"Unknown MAGNET_SHAPE: {MAGNET_SHAPE!r}")

    # Rotate local +z to the requested spherical direction.
    if abs(theta_deg) > 1e-12:
        p = np.radians(phi_deg)
        rot_axis = np.array([-np.sin(p), np.cos(p), 0.0])
        src.rotate_from_angax(theta_deg, axis=rot_axis, anchor=None)

    if extra_rotations:
        for ang, axis in extra_rotations:
            src.rotate_from_angax(ang, axis=axis, anchor=None)

    return src


def field_of_single_magnet(position, theta_deg, phi_deg, sensor):
    src = make_magnet(position, theta_deg, phi_deg)
    return np.asarray(magpy.getB(src, sensor), dtype=float)

# ============================================================
# FINITE CONTACT PERTURBATION MODEL
# ============================================================


def contact_response_vectors(position, theta_deg, phi_deg, sensor):
    """
    Finite perturbation response set for ONE magnet.

    Translation:
        radial inward, +z, -z

    Rotation:
        +/- MAX_ROTATION about e_theta
        +/- MAX_ROTATION about e_phi

    Combined:
        each of the 3 translations combined with each of the 4 rotations.

    The actual response is always computed from the full finite Magpylib
    field difference B_perturbed - B_nominal.
    """
    e_theta, e_phi = tangent_frame(theta_deg, phi_deg)
    radial = radial_inward_direction(position)

    translations = {
        "radial": MAX_RADIAL_DISPLACEMENT_MM * radial,
        "z+": np.array([0.0, 0.0, MAX_Z_DISPLACEMENT_MM]),
        "z-": np.array([0.0, 0.0, -MAX_Z_DISPLACEMENT_MM]),
    }

    rotations = {
        "rot_theta+": (MAX_ROTATION_DEG, e_theta),
        "rot_theta-": (-MAX_ROTATION_DEG, e_theta),
        "rot_phi+": (MAX_ROTATION_DEG, e_phi),
        "rot_phi-": (-MAX_ROTATION_DEG, e_phi),
    }

    src0 = make_magnet(position, theta_deg, phi_deg)
    b0 = np.asarray(magpy.getB(src0, sensor), dtype=float)

    out = {}

    def delta(pos, rotation=None):
        src = make_magnet(position=pos, theta_deg=theta_deg, phi_deg=phi_deg,
                          extra_rotations=None if rotation is None else [rotation])
        b = np.asarray(magpy.getB(src, sensor), dtype=float)
        return b - b0

    for name, disp in translations.items():
        out[name] = delta(position + disp)

    for name, rotation in rotations.items():
        out[name] = delta(position, rotation)

    if INCLUDE_COMBINED_PERTURBATIONS:
        for tname, disp in translations.items():
            for rname, rotation in rotations.items():
                out[f"{tname}+{rname}"] = delta(position + disp, rotation)

    return out


def build_generators(layer, orientations, sensor):
    """Build single-magnet and adjacent-pair finite perturbation responses."""
    labels = labels_sorted(layer)

    singles = {
        lbl: contact_response_vectors(layer[lbl], *orientations[lbl], sensor)
        for lbl in labels
    }

    gens = {}
    for lbl in labels:
        for mode, vec in singles[lbl].items():
            gens[f"{lbl}:{mode}"] = vec

    if INCLUDE_ADJACENT_PAIRS:
        # Pairing the same perturbation mode on both magnets represents a
        # shared/localized deformation affecting adjacent embedded magnets.
        n = len(labels)
        common_modes = list(next(iter(singles.values())).keys())
        for i in range(n):
            l1, l2 = labels[i], labels[(i + 1) % n]
            for mode in common_modes:
                gens[f"{l1}+{l2}:{mode}"] = singles[l1][mode] + singles[l2][mode]

    return gens

# ============================================================
# SEPARATION METRICS
# ============================================================


def angle_deg(u, v):
    nu = np.linalg.norm(u)
    nv = np.linalg.norm(v)
    if nu < 1e-15 or nv < 1e-15:
        return 0.0
    cos_a = np.dot(u, v) / (nu * nv)
    return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))


def sign_sym_angle_deg(u, v):
    a = angle_deg(u, v)
    return min(a, 180.0 - a)


def sign_sym_euclidean(u, v):
    """Distance allowing for a sign ambiguity: min(||u-v||, ||u+v||)."""
    return float(min(np.linalg.norm(u - v), np.linalg.norm(u + v)))


def worst_case_separation(gens_a, gens_b, exclude_self=False):
    worst_ang = 180.0
    worst_euc = np.inf
    worst_pair = None

    for ka, ga in gens_a.items():
        for kb, gb in gens_b.items():
            if exclude_self and ka == kb:
                continue
            a = sign_sym_angle_deg(ga, gb)
            d = sign_sym_euclidean(ga, gb)
            if a < worst_ang:
                worst_ang = a
                worst_euc = d
                worst_pair = (ka, kb, angle_deg(ga, gb), d)

    return worst_ang, worst_euc, worst_pair


def orientations_from_params(params, labels_top, labels_bot):
    n_top = len(labels_top)
    top_flat = params[:2 * n_top]
    bot_flat = params[2 * n_top:2 * (n_top + len(labels_bot))]

    orient_top = {
        lbl: (float(top_flat[2 * i]), float(top_flat[2 * i + 1]))
        for i, lbl in enumerate(labels_top)
    }
    orient_bot = {
        lbl: (float(bot_flat[2 * i]), float(bot_flat[2 * i + 1]))
        for i, lbl in enumerate(labels_bot)
    }
    return orient_top, orient_bot

# ============================================================
# OBJECTIVE
# ============================================================


def evaluate_configuration(params, top_layer, bot_layer, sensor):
    labels_top = labels_sorted(top_layer)
    labels_bot = labels_sorted(bot_layer)
    orient_top, orient_bot = orientations_from_params(params, labels_top, labels_bot)

    top_gens = build_generators(top_layer, orient_top, sensor)
    bot_gens = build_generators(bot_layer, orient_bot, sensor)

    tb_ang, tb_euc, tb_pair = worst_case_separation(top_gens, bot_gens)
    tt_ang, tt_euc, tt_pair = worst_case_separation(
        top_gens, top_gens, exclude_self=True
    )
    bb_ang, bb_euc, bb_pair = worst_case_separation(
        bot_gens, bot_gens, exclude_self=True
    )

    within_ang = min(tt_ang, bb_ang)
    within_euc = min(tt_euc, bb_euc)

    if WITHIN_LAYER_BONUS:
        # Small bonus: the top-bottom term dominates strongly.
        score = tb_ang + WITHIN_LAYER_WEIGHT * within_ang
    else:
        score = tb_ang

    return {
        "score": float(score),
        "tb_angle_deg": float(tb_ang),
        "tb_euclidean": float(tb_euc),
        "tb_pair": tb_pair,
        "tt_angle_deg": float(tt_ang),
        "tt_euclidean": float(tt_euc),
        "tt_pair": tt_pair,
        "bb_angle_deg": float(bb_ang),
        "bb_euclidean": float(bb_euc),
        "bb_pair": bb_pair,
        "within_angle_deg": float(within_ang),
        "within_euclidean": float(within_euc),
        "orient_top": orient_top,
        "orient_bot": orient_bot,
        "top_gens": top_gens,
        "bot_gens": bot_gens,
    }


def make_objective(top_layer, bot_layer, sensor):
    labels_top = labels_sorted(top_layer)
    labels_bot = labels_sorted(bot_layer)

    def objective(params):
        result = evaluate_configuration(params, top_layer, bot_layer, sensor)
        return -result["score"]

    return objective, labels_top, labels_bot

# ============================================================
# BASELINE
# ============================================================


def baseline_params(labels_top, labels_bot):
    vals = []
    if BASELINE_MODE == "axial_plus":
        for _ in labels_top + labels_bot:
            vals.extend([0.0, 0.0])
    elif BASELINE_MODE == "axial_opposed":
        for _ in labels_top:
            vals.extend([0.0, 0.0])
        for _ in labels_bot:
            vals.extend([180.0, 0.0])
    else:
        raise ValueError(f"Unknown BASELINE_MODE={BASELINE_MODE!r}")
    return np.asarray(vals, dtype=float)

# ============================================================
# CSV / JSON OUTPUT
# ============================================================


def json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def save_generators_csv(path, design_name, layer_name, gens):
    rows = []
    for key, vec in gens.items():
        label_part, mode = key.rsplit(":", 1)
        vec = np.asarray(vec, dtype=float)
        mag = float(np.linalg.norm(vec))
        rows.append({
            "design": design_name,
            "layer": layer_name,
            "generator": key,
            "labels": label_part,
            "is_pair": "+" in label_part,
            "mode": mode,
            "dBx": vec[0],
            "dBy": vec[1],
            "dBz": vec[2],
            "magnitude": mag,
            "angle_from_z_deg": angle_deg(vec, np.array([0.0, 0.0, 1.0])) if mag > 0 else np.nan,
        })

    if not rows:
        return
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def save_pairwise_csv(path, design_name, top_gens, bot_gens):
    rows = []
    for ka, ga in top_gens.items():
        for kb, gb in bot_gens.items():
            rows.append({
                "design": design_name,
                "top_generator": ka,
                "bottom_generator": kb,
                "raw_angle_deg": angle_deg(ga, gb),
                "sign_symmetrized_separation_deg": sign_sym_angle_deg(ga, gb),
                "sign_sym_euclidean_separation": sign_sym_euclidean(ga, gb),
                "top_magnitude": np.linalg.norm(ga),
                "bottom_magnitude": np.linalg.norm(gb),
            })

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if os.path.getsize(path) == 0:
            writer.writeheader()
        writer.writerows(rows)


def save_all_pairwise_csv(path, design_name, top_gens, bot_gens):
    rows = []

    def add_group(group, ga_dict, gb_dict, exclude_same=False):
        for ka, ga in ga_dict.items():
            for kb, gb in gb_dict.items():
                if exclude_same and ka == kb:
                    continue
                rows.append({
                    "design": design_name,
                    "group": group,
                    "generator_a": ka,
                    "generator_b": kb,
                    "raw_angle_deg": angle_deg(ga, gb),
                    "sign_symmetrized_separation_deg": sign_sym_angle_deg(ga, gb),
                    "sign_sym_euclidean_separation": sign_sym_euclidean(ga, gb),
                })

    add_group("top-bottom", top_gens, bot_gens)
    add_group("top-top", top_gens, top_gens, exclude_same=True)
    add_group("bottom-bottom", bot_gens, bot_gens, exclude_same=True)

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if os.path.getsize(path) == 0:
            writer.writeheader()
        writer.writerows(rows)


def save_symmetry_sweep(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

# ============================================================
# SYMMETRY DIAGNOSTIC
# ============================================================


def run_symmetry_sweep(top_layer, bot_layer, sensor, output_dir):
    """
    Reduced diagnostic: every top magnet gets the same theta_top/phi_top and
    every bottom magnet gets the same theta_bottom/phi_bottom.  We sweep the
    common top/bottom theta values and evaluate the same primary top-vs-bottom
    objective used by the full optimizer.
    """
    labels_top = labels_sorted(top_layer)
    labels_bot = labels_sorted(bot_layer)
    grid = np.linspace(THETA_RANGE_DEG[0], THETA_RANGE_DEG[1], SYMMETRY_SWEEP_POINTS)
    rows = []

    for th_top in grid:
        for th_bot in grid:
            top_or = {lbl: (float(th_top), SYMMETRY_SWEEP_PHI_TOP_DEG) for lbl in labels_top}
            bot_or = {lbl: (float(th_bot), SYMMETRY_SWEEP_PHI_BOTTOM_DEG) for lbl in labels_bot}
            top_gens = build_generators(top_layer, top_or, sensor)
            bot_gens = build_generators(bot_layer, bot_or, sensor)
            tb_ang, tb_euc, pair = worst_case_separation(top_gens, bot_gens)
            rows.append({
                "theta_top_deg": float(th_top),
                "theta_bottom_deg": float(th_bot),
                "top_bottom_worst_angle_deg": float(tb_ang),
                "top_bottom_worst_euclidean": float(tb_euc),
                "worst_top_generator": pair[0] if pair else "",
                "worst_bottom_generator": pair[1] if pair else "",
            })

    save_symmetry_sweep(os.path.join(output_dir, "symmetry_theta_sweep.csv"), rows)
    return rows

# ============================================================
# MAIN RUN
# ============================================================


def run(
    radii_top=RADII_TOP,
    radii_bot=RADII_BOT,
    n=N_MAGNETS_PER_LAYER,
    c_nominal=C_NOMINAL,
    xs=X_S,
    ys=Y_S,
    equal_r=EQUAL_R,
    target_r=TARGET_R,
    theta_range_deg=THETA_RANGE_DEG,
    phi_range_deg=PHI_RANGE_DEG,
    output_dir=OUTPUT_DIR,
    verbose=True,
):
    os.makedirs(output_dir, exist_ok=True)

    sensor = (xs, ys, 0.0)

    top_layer, r_used = build_layer(
        radii_top, c_nominal, n, equal_r=equal_r,
        target_r=target_r, xs=xs, ys=ys
    )
    bot_layer, _ = build_layer(
        radii_bot, -c_nominal, n, equal_r=equal_r,
        target_r=r_used, xs=xs, ys=ys
    )

    objective, labels_top, labels_bot = make_objective(top_layer, bot_layer, sensor)
    n_params = 2 * (len(labels_top) + len(labels_bot))
    bounds = [theta_range_deg, phi_range_deg] * (len(labels_top) + len(labels_bot))

    # --------------------------------------------------------
    # Baseline
    # --------------------------------------------------------
    base_x = baseline_params(labels_top, labels_bot)
    baseline = evaluate_configuration(base_x, top_layer, bot_layer, sensor)

    # --------------------------------------------------------
    # Full optimization
    # --------------------------------------------------------
    if verbose:
        print("=" * 72)
        print("FULL MAGNET-ORIENTATION OPTIMIZATION")
        print("=" * 72)
        print(f"Parameters:             {n_params}")
        print(f"Primary objective:      TOP-vs-BOTTOM worst-case separation")
        print(f"Within-layer bonus:     {WITHIN_LAYER_BONUS}")
        print(f"Within-layer weight:    {WITHIN_LAYER_WEIGHT}")
        print(f"Perturbations:          finite 3-D displacement + rotation")
        print(f"Adjacent-pair events:   {INCLUDE_ADJACENT_PAIRS}")
        print()
        print("BASELINE")
        print(f"  TB angular separation: {baseline['tb_angle_deg']:.4f} deg")
        print(f"  TB field separation:   {baseline['tb_euclidean']:.6g} mT")
        print(f"  within-layer angle:    {baseline['within_angle_deg']:.4f} deg")
        print()
        print("Running differential evolution...")

    de_result = differential_evolution(
        objective,
        bounds,
        seed=DE_SEED,
        popsize=DE_POPSIZE,
        maxiter=DE_MAXITER,
        tol=1e-3,
        polish=False,
        updating="deferred",
        workers=1,
    )

    best_x = np.asarray(de_result.x, dtype=float)
    nm_result = None

    if POLISH_WITH_NELDER_MEAD:
        nm_result = minimize(
            objective,
            best_x,
            method="Nelder-Mead",
            bounds=bounds,
            options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": NM_MAXITER},
        )
        if nm_result.fun < de_result.fun:
            best_x = np.asarray(nm_result.x, dtype=float)

    optimized = evaluate_configuration(best_x, top_layer, bot_layer, sensor)

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------
    generators_path = os.path.join(output_dir, "generators.csv")
    pairwise_path = os.path.join(output_dir, "pairwise_angles.csv")
    all_pairwise_path = os.path.join(output_dir, "pairwise_all.csv")

    for path in [generators_path, pairwise_path, all_pairwise_path]:
        if os.path.exists(path):
            os.remove(path)

    save_generators_csv(generators_path, "baseline", "top", baseline["top_gens"])
    save_generators_csv(generators_path, "baseline", "bottom", baseline["bot_gens"])
    save_generators_csv(generators_path, "optimized", "top", optimized["top_gens"])
    save_generators_csv(generators_path, "optimized", "bottom", optimized["bot_gens"])

    save_pairwise_csv(pairwise_path, "baseline", baseline["top_gens"], baseline["bot_gens"])
    save_pairwise_csv(pairwise_path, "optimized", optimized["top_gens"], optimized["bot_gens"])

    save_all_pairwise_csv(all_pairwise_path, "baseline", baseline["top_gens"], baseline["bot_gens"])
    save_all_pairwise_csv(all_pairwise_path, "optimized", optimized["top_gens"], optimized["bot_gens"])

    symmetry_rows = None
    if RUN_SYMMETRY_SWEEP:
        if verbose:
            print("Running reduced top/bottom theta symmetry sweep...")
        symmetry_rows = run_symmetry_sweep(top_layer, bot_layer, sensor, output_dir)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sensor_position_mm": list(sensor),
        "geometry": {
            "magnet_shape": MAGNET_SHAPE,
            "cyl_diameter_mm": CYL_DIAMETER,
            "cyl_height_mm": CYL_HEIGHT,
            "cube_dimensions_mm": [CUBE_A, CUBE_B, CUBE_C],
            "Br_mT": BR_MT,
            "n_magnets_per_layer": n,
            "ring_radius_mm": RING_RADIUS_MM,
            "c_nominal_mm": c_nominal,
            "equal_r": equal_r,
            "target_r": r_used,
        },
        "perturbation_model": {
            "max_radial_displacement_mm": MAX_RADIAL_DISPLACEMENT_MM,
            "max_z_displacement_mm": MAX_Z_DISPLACEMENT_MM,
            "max_rotation_deg": MAX_ROTATION_DEG,
            "include_combined": INCLUDE_COMBINED_PERTURBATIONS,
            "include_adjacent_pairs": INCLUDE_ADJACENT_PAIRS,
        },
        "objective": {
            "primary": "top_bottom_worst_case_sign_symmetrized_angular_separation",
            "within_layer_bonus": WITHIN_LAYER_BONUS,
            "within_layer_weight": WITHIN_LAYER_WEIGHT,
            "tb_tie_tolerance_deg": TB_TIE_TOL_DEG,
            "note": "Top-vs-bottom is the core objective; within-layer separation is secondary only.",
        },
        "baseline_mode": BASELINE_MODE,
        "baseline": {
            "score": baseline["score"],
            "tb_angle_deg": baseline["tb_angle_deg"],
            "tb_euclidean_mT": baseline["tb_euclidean"],
            "tb_worst_pair": baseline["tb_pair"],
            "tt_angle_deg": baseline["tt_angle_deg"],
            "bb_angle_deg": baseline["bb_angle_deg"],
            "within_angle_deg": baseline["within_angle_deg"],
            "within_euclidean_mT": baseline["within_euclidean"],
        },
        "optimized": {
            "score": optimized["score"],
            "tb_angle_deg": optimized["tb_angle_deg"],
            "tb_euclidean_mT": optimized["tb_euclidean"],
            "tb_worst_pair": optimized["tb_pair"],
            "tt_angle_deg": optimized["tt_angle_deg"],
            "bb_angle_deg": optimized["bb_angle_deg"],
            "within_angle_deg": optimized["within_angle_deg"],
            "within_euclidean_mT": optimized["within_euclidean"],
            "orientation_top_deg": optimized["orient_top"],
            "orientation_bottom_deg": optimized["orient_bot"],
        },
        "improvement": {
            "tb_angle_absolute_deg": optimized["tb_angle_deg"] - baseline["tb_angle_deg"],
            "tb_angle_percent": (
                100.0 * (optimized["tb_angle_deg"] - baseline["tb_angle_deg"]) /
                baseline["tb_angle_deg"] if baseline["tb_angle_deg"] > 1e-12 else None
            ),
            "within_angle_absolute_deg": optimized["within_angle_deg"] - baseline["within_angle_deg"],
        },
        "optimizer": {
            "de_seed": DE_SEED,
            "de_popsize": DE_POPSIZE,
            "de_maxiter": DE_MAXITER,
            "de_fun": float(de_result.fun),
            "de_nit": int(de_result.nit),
            "de_nfev": int(de_result.nfev),
            "nelder_mead_used": nm_result is not None,
            "nm_fun": float(nm_result.fun) if nm_result is not None else None,
            "nm_nit": int(nm_result.nit) if nm_result is not None else None,
        },
        "paths": {
            "generators_csv": generators_path,
            "pairwise_angles_csv": pairwise_path,
            "pairwise_all_csv": all_pairwise_path,
            "symmetry_theta_sweep_csv": os.path.join(output_dir, "symmetry_theta_sweep.csv") if symmetry_rows is not None else None,
        },
    }

    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=json_default)

    if verbose:
        print()
        print("RESULTS")
        print("-" * 72)
        print(f"Baseline TB separation:   {baseline['tb_angle_deg']:.4f} deg")
        print(f"Optimized TB separation:  {optimized['tb_angle_deg']:.4f} deg")
        print(f"TB improvement:           {optimized['tb_angle_deg'] - baseline['tb_angle_deg']:.4f} deg")
        print(f"Baseline TB field sep.:   {baseline['tb_euclidean']:.6g} mT")
        print(f"Optimized TB field sep.:  {optimized['tb_euclidean']:.6g} mT")
        print(f"Baseline within angle:    {baseline['within_angle_deg']:.4f} deg")
        print(f"Optimized within angle:   {optimized['within_angle_deg']:.4f} deg")
        print()
        print("Optimized top orientations:")
        for lbl in labels_top:
            th, ph = optimized["orient_top"][lbl]
            print(f"  {lbl:>8s}: theta={th:8.3f} deg, phi={ph:8.3f} deg")
        print("Optimized bottom orientations:")
        for lbl in labels_bot:
            th, ph = optimized["orient_bot"][lbl]
            print(f"  {lbl:>8s}: theta={th:8.3f} deg, phi={ph:8.3f} deg")
        print()
        print("Worst top-vs-bottom pair:")
        print(f"  {optimized['tb_pair']}")
        print()
        print("Saved:")
        print(f"  {summary_path}")
        print(f"  {generators_path}")
        print(f"  {pairwise_path}")
        print(f"  {all_pairwise_path}")
        if symmetry_rows is not None:
            print(f"  {os.path.join(output_dir, 'symmetry_theta_sweep.csv')}")

    return {
        "baseline": baseline,
        "optimized": optimized,
        "de_result": de_result,
        "nm_result": nm_result,
        "R_used": r_used,
        "top_layer": top_layer,
        "bot_layer": bot_layer,
        "summary_path": summary_path,
    }


if __name__ == "__main__":
    run()
