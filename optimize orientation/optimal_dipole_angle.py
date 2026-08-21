"""
Co-optimized, FULLY FREE per-magnet dipole orientations for a two-layer
ring magnet arrangement (default: 6 magnets/ring), using magpylib.

Design parameters
------------------
Every magnet (top ring AND bottom ring) has a FIXED center position and a
COMPLETELY FREE dipole orientation -- anywhere from purely axial (+/-z) to
purely in-plane (XY), and anything in between -- parameterized as spherical
angles (theta from 0 to 180 deg off +z, phi 0-360 deg azimuthal), with NO
constraint tying the tilt to that magnet's own radial ring position. Each
of the 12 magnets (6 top + 6 bottom, by default) gets its own independent
(theta, phi): 24 free parameters total.

Physically, the magnet BODY is rotated (not just an abstract moment
vector), since a real magnet's magnetization is fixed in its own body
frame along one axis.

Perturbation model
-------------------
Rather than an infinitesimal finite-difference derivative, this models
REALISTIC contact-scale perturbations directly. A contact event (an
estimated 1-3 N force on the surrounding TPU 85A lattice) is assumed to
displace a magnet by up to MAX_DISPLACEMENT_MM -- IN THE X-Y PLANE, ONLY
TOWARD THE RING'S CENTRAL AXIS (never away from it, never out of plane;
the compressible lattice can be pushed in, not pulled out or lifted) --
and/or tilt its dipole away from nominal by up to MAX_ROTATION_DEG -- not
an infinitesimal step. For each magnet a small representative SET of perturbation-extreme field-change
vectors is built (translate-only, tilt-only in two independent directions,
combined translate+tilt in two directions), each the actual delta-B for
that finite perturbation. Adjoining-pair contact events combine both
magnets' translate/combined cases.

This means the optimizer has to keep every top-layer contact signature
(single magnet OR adjoining pair) well clear of every bottom-layer one
across the *whole envelope* of plausible contact outcomes -- not just one
linearized direction.

Objective
---------
Maximize the worst-case (most confusable) angular separation, at a fixed
tri-axis sensor, between every top-layer perturbation-response vector and
every bottom-layer perturbation-response vector.

Outputs (NEW)
-------------
run() now saves everything needed to plot afterward, into an output
directory (default: ./optim_results):
  - summary.json       : orientations, worst-case separation/pair, config,
                          magnet positions, run metadata (JSON, plot-agnostic)
  - generators.csv      : one row per perturbation-response vector (top AND
                          bottom layers), with its dB=(x,y,z) components,
                          magnitude, and angle-from-+z -- the natural table
                          for scatter/quiver/histogram plotting
  - pairwise_angles.csv : one row per (top generator, bottom generator)
                          pair with the angular separation used by the
                          objective -- handy for a confusion-matrix/heatmap
                          plot, and for re-finding the worst-case pair

Run:
    python optimal_dipole_angle_magpylib.py
"""

import csv
import json
import os
from datetime import datetime, timezone

import numpy as np
import magpylib as magpy
from scipy.optimize import differential_evolution, minimize

# ============================================================
# CONFIG -- edit this section for your own geometry/shape
# ============================================================

# --- Sensor location (mm, must lie in the z=0 sensing plane) ---
X_S, Y_S = 12, 0

# --- Magnet shape: 'cylinder' or 'cube' ---
MAGNET_SHAPE = "cylinder"

# Cylinder dimensions (mm): diameter, height -- from datasheet, Phi5mm x 4.5mm disc
CYL_DIAMETER = 5.0
CYL_HEIGHT = 4.5

# Cube dimensions (mm), if MAGNET_SHAPE == 'cube'
CUBE_A, CUBE_B, CUBE_C = 5.0, 5.0, 5.0

# Magnetization magnitude along the magnet's own axis (mT), i.e. remanence
# Br. Datasheet gives Br = 1170-1220 mT for this N35 part; using the midpoint.
BR_MT = 1195.0

# --- Magnet layer geometry ---
N_MAGNETS_PER_LAYER = 4             # ring magnet count PER LAYER
RING_RADIUS_MM = 9.0                # PLACEHOLDER -- set to your real embedding radius (mm)
RADII_TOP = [RING_RADIUS_MM] * N_MAGNETS_PER_LAYER
RADII_BOT = [RING_RADIUS_MM] * N_MAGNETS_PER_LAYER
C_NOMINAL = 10.0                    # nominal |z| depth of each layer (mm) -- PLACEHOLDER

# --- Equal-r (constant sensor distance) placement ---
EQUAL_R = True
TARGET_R = 31                     # None => auto (largest R that keeps every c_i real)

# --- Contact perturbation model ---
# Under contact, a magnet is assumed to be pushed IN THE X-Y PLANE, toward
# the ring's central axis only -- never away from it, never out of plane
# (it's embedded in the TPU lattice, which can be compressed toward the
# center but can't pull the magnet outward or lift it in z). The actual
# per-magnet direction is derived from that magnet's own (x, y) position,
# see radial_inward_direction() below.
MAX_DISPLACEMENT_MM = 5.0           # max magnet displacement from a 1-3N contact
MAX_ROTATION_DEG = 45.0             # max dipole tilt away from nominal from a 1-3N contact

# --- Free orientation search range per magnet (deg) ---
THETA_RANGE_DEG = (0.0, 180.0)      # 0 = +z axial, 90 = fully in-plane, 180 = -z axial
PHI_RANGE_DEG = (0.0, 360.0)        # azimuthal direction of the tilt, fully free

# --- Whether to ALSO penalize confusability between two events within the
#     SAME layer (e.g. two different top-layer contacts looking alike). ---
INCLUDE_WITHIN_LAYER_CONFUSION = False

# --- Global optimizer settings (24 free params by default -- this is a
#     much bigger search than the single-cant-angle version. One objective
#     evaluation takes ~0.1s on this machine; with popsize*maxiter members
#     evaluated per generation set, the defaults below take on the order
#     of 15-20 minutes end to end (DE + Nelder-Mead polish). Drop both
#     values for fast iteration while tuning the rest of the config (e.g.
#     DE_POPSIZE=4, DE_MAXITER=15 runs in ~1-2 min), then raise them for
#     the real search, or run this file in the background/overnight. If
#     you need it faster, the biggest win is vectorizing the getB() calls
#     (batch magpylib calls across all perturbations/magnets via paths
#     instead of rebuilding one Python source object per finite
#     perturbation, one at a time) -- happy to do that pass on request. ---
DE_POPSIZE = 8
DE_MAXITER = 60
DE_SEED = 0
POLISH_WITH_NELDER_MEAD = True

# --- Output ---
OUTPUT_DIR = "optim_results"        # where summary.json / generators.csv / pairwise_angles.csv go

# ============================================================
# CORE MODEL -- shouldn't need to edit below this line
# ============================================================


def build_layer(radii, z_nominal, n, equal_r=False, target_r=None, xs=0.0, ys=0.0):
    """
    Returns (layer, R_used).
    layer: dict {label: position (3,) array}, evenly spaced in azimuth.
    label encodes azimuth (e.g. 'az90') purely for bookkeeping / pair
    adjacency -- it does NOT constrain that magnet's dipole orientation.
    """
    assert len(radii) == n
    azimuths = np.linspace(0, 2 * np.pi, n, endpoint=False)
    nominal = {i: (rad * np.cos(az), rad * np.sin(az)) for i, (rad, az) in enumerate(zip(radii, azimuths))}

    layer = {}
    if equal_r:
        d = {i: np.hypot(px - xs, py - ys) for i, (px, py) in nominal.items()}
        if target_r is None:
            target_r = np.sqrt(max(v ** 2 for v in d.values()) + z_nominal ** 2)
        for i, (px, py) in nominal.items():
            r2 = target_r ** 2 - d[i] ** 2
            if r2 < 0:
                raise ValueError(
                    f"target_r={target_r:.3f} too small for magnet {i} "
                    f"(horizontal distance {d[i]:.3f} exceeds target_r)."
                )
            ci = np.sqrt(r2)
            sign = np.sign(z_nominal) if z_nominal != 0 else 1.0
            lbl = f"az{int(np.degrees(azimuths[i])) % 360}"
            layer[lbl] = np.array([px, py, sign * ci])
    else:
        for i, (px, py) in nominal.items():
            lbl = f"az{int(np.degrees(azimuths[i])) % 360}"
            layer[lbl] = np.array([px, py, z_nominal])

    return layer, target_r


def radial_inward_direction(position):
    """Unit vector in the X-Y plane pointing from this magnet's (x, y)
    position toward the ring's central axis (0, 0) -- the only direction a
    contact-displaced magnet is assumed able to move (embedded in a
    compressible TPU lattice: can be pushed toward center, never pulled
    outward or lifted out of plane). Returns zero if the magnet sits on
    the axis already."""
    rxy = np.array([position[0], position[1]])
    n = np.linalg.norm(rxy)
    if n < 1e-9:
        return np.zeros(3)
    return np.array([-rxy[0] / n, -rxy[1] / n, 0.0])


def unit_vector(theta_deg, phi_deg):
    t, p = np.radians(theta_deg), np.radians(phi_deg)
    return np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])


def tangent_frame(theta_deg, phi_deg):
    """Orthonormal basis (e_theta, e_phi) spanning the tangent plane to the
    unit sphere at direction (theta, phi); together with unit_vector() this
    forms a right-handed frame. Used to build 'tilt away from nominal by X
    degrees' perturbations in two independent directions."""
    t, p = np.radians(theta_deg), np.radians(phi_deg)
    e_theta = np.array([np.cos(t) * np.cos(p), np.cos(t) * np.sin(p), -np.sin(t)])
    e_phi = np.array([-np.sin(p), np.cos(p), 0.0])
    return e_theta, e_phi


def make_magnet(position, theta_deg, phi_deg, extra_rotations=None):
    """Build a magpylib source at `position`, magnetized BR_MT along its own
    local axis, physically rotated (body + magnetization together) so its
    local +z points along (theta_deg, phi_deg) in the global frame.
    extra_rotations: optional list of (angle_deg, axis) rotations applied
    AFTER the nominal orientation (composed in order) -- used to build
    perturbed poses on top of the nominal one without re-deriving angles."""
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

    # Nominal orientation: rotating local zhat by `theta_deg` about the
    # tangential axis at azimuth `phi_deg` lands exactly on
    # unit_vector(theta_deg, phi_deg) (verified: angle between zhat and the
    # target IS theta_deg for this axis choice, for any phi).
    if theta_deg != 0.0:
        rot_axis = np.array([-np.sin(np.radians(phi_deg)), np.cos(np.radians(phi_deg)), 0.0])
        src.rotate_from_angax(theta_deg, axis=rot_axis, anchor=None)

    if extra_rotations:
        for ang, axis in extra_rotations:
            src.rotate_from_angax(ang, axis=axis, anchor=None)

    return src


def contact_response_vectors(position, theta_deg, phi_deg, s0):
    """Actual (non-infinitesimal) delta-B vectors at s0 for a set of
    representative worst-case contact perturbations of ONE magnet at its
    nominal (theta_deg, phi_deg) orientation:
      - 'translate' : displaced MAX_DISPLACEMENT_MM, orientation unchanged
      - 'rot+'/'rot-': orientation tilted +/- MAX_ROTATION_DEG (about e_phi,
                        i.e. sweeping mainly in the theta/"canting" sense),
                        position unchanged
      - 'combo+'/'combo-': both displaced AND tilted together
    """
    e_theta, e_phi = tangent_frame(theta_deg, phi_deg)

    src0 = make_magnet(position, theta_deg, phi_deg)
    b0 = np.asarray(magpy.getB(src0, s0), dtype=float)

    disp = MAX_DISPLACEMENT_MM * radial_inward_direction(position)

    def delta(pos, extra_rot):
        src = make_magnet(pos, theta_deg, phi_deg, extra_rotations=extra_rot)
        b = np.asarray(magpy.getB(src, s0), dtype=float)
        return b - b0

    return {
        "translate": delta(position + disp, None),
        "rot+": delta(position, [(MAX_ROTATION_DEG, e_phi)]),
        "rot-": delta(position, [(-MAX_ROTATION_DEG, e_phi)]),
        "combo+": delta(position + disp, [(MAX_ROTATION_DEG, e_phi)]),
        "combo-": delta(position + disp, [(-MAX_ROTATION_DEG, e_phi)]),
    }


def build_generators(layer, orientations, s0):
    """
    layer: dict {label: position}.
    orientations: dict {label: (theta_deg, phi_deg)} -- one free orientation
    per magnet.
    Returns dict of ALL representative perturbation-response vectors: every
    magnet's single-magnet modes, plus every azimuthally-adjoining pair's
    combined modes (ring topology, wraps around).
    """
    labels = sorted(layer.keys(), key=lambda k: int(k[2:]))
    singles = {
        lbl: contact_response_vectors(layer[lbl], *orientations[lbl], s0)
        for lbl in labels
    }

    gens = {}
    for lbl in labels:
        for mode, vec in singles[lbl].items():
            gens[f"{lbl}:{mode}"] = vec

    pair_modes = ["translate", "combo+", "combo-"]
    n = len(labels)
    for i in range(n):
        l1, l2 = labels[i], labels[(i + 1) % n]
        for pm in pair_modes:
            gens[f"{l1}+{l2}:{pm}"] = singles[l1][pm] + singles[l2][pm]

    return gens


def angle_deg(u, v):
    cos_a = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))


def worst_case_separation(gens_a, gens_b, exclude_self_pair=False):
    """Minimum, over all gens_a x gens_b pairs, of the sign-symmetrized
    angular separation (0 deg and 180 deg both = 'confusable')."""
    worst = 180.0
    worst_pair = None
    for ka, ga in gens_a.items():
        for kb, gb in gens_b.items():
            if exclude_self_pair and ka == kb:
                continue
            a = angle_deg(ga, gb)
            sep = min(a, 180.0 - a)
            if sep < worst:
                worst, worst_pair = sep, (ka, kb, a)
    return worst, worst_pair


def orientations_from_params(params, labels_top, labels_bot):
    n_top, n_bot = len(labels_top), len(labels_bot)
    top_flat = params[: 2 * n_top]
    bot_flat = params[2 * n_top: 2 * n_top + 2 * n_bot]
    orient_top = {lbl: (top_flat[2 * i], top_flat[2 * i + 1]) for i, lbl in enumerate(labels_top)}
    orient_bot = {lbl: (bot_flat[2 * i], bot_flat[2 * i + 1]) for i, lbl in enumerate(labels_bot)}
    return orient_top, orient_bot


def make_objective(top_layer, bot_layer, s0):
    labels_top = sorted(top_layer.keys(), key=lambda k: int(k[2:]))
    labels_bot = sorted(bot_layer.keys(), key=lambda k: int(k[2:]))

    def objective(params):
        orient_top, orient_bot = orientations_from_params(params, labels_top, labels_bot)
        top_gens = build_generators(top_layer, orient_top, s0)
        bot_gens = build_generators(bot_layer, orient_bot, s0)
        worst, _ = worst_case_separation(top_gens, bot_gens)

        if INCLUDE_WITHIN_LAYER_CONFUSION:
            worst_top, _ = worst_case_separation(top_gens, top_gens, exclude_self_pair=True)
            worst_bot, _ = worst_case_separation(bot_gens, bot_gens, exclude_self_pair=True)
            worst = min(worst, worst_top, worst_bot)

        return -worst  # minimize negative = maximize worst-case separation

    return objective, labels_top, labels_bot


# ============================================================
# OUTPUT / SAVING -- new
# ============================================================


def _json_default(o):
    """json.dump default= hook so numpy scalars/arrays serialize cleanly."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(f"Object of type {type(o)} is not JSON serializable")


def save_generators_csv(path, layer_name, layer, orient, gens):
    """One row per perturbation-response vector: which magnet/pair+mode it
    came from, its position(s), the dB vector components, magnitude, and
    angle off +z -- everything needed for a scatter/quiver/histogram plot."""
    rows = []
    for key, vec in gens.items():
        label_part, mode = key.rsplit(":", 1)
        is_pair = "+" in label_part
        vec = np.asarray(vec, dtype=float)
        mag = float(np.linalg.norm(vec))
        theta_from_z = float(angle_deg(vec, np.array([0.0, 0.0, 1.0]))) if mag > 0 else float("nan")
        rows.append({
            "layer": layer_name,
            "generator": key,
            "labels": label_part,
            "is_pair": is_pair,
            "mode": mode,
            "dBx": vec[0], "dBy": vec[1], "dBz": vec[2],
            "magnitude": mag,
            "angle_from_z_deg": theta_from_z,
        })

    file_exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def save_pairwise_angles_csv(path, top_gens, bot_gens):
    """One row per (top generator, bottom generator) pair: the raw and
    sign-symmetrized angular separation used by the objective. Sort by
    separation ascending to eyeball the worst offenders, or pivot into a
    heatmap of top-label x bottom-label."""
    rows = []
    for ka, ga in top_gens.items():
        for kb, gb in bot_gens.items():
            a = angle_deg(ga, gb)
            sep = min(a, 180.0 - a)
            rows.append({
                "top_generator": ka,
                "bottom_generator": kb,
                "raw_angle_deg": a,
                "sign_symmetrized_separation_deg": sep,
            })
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_results(output_dir, *, s0, config, top_layer, bot_layer, orient_top, orient_bot,
                  top_gens, bot_gens, worst_case_deg, worst_pair, R_used,
                  de_result, nm_result):
    os.makedirs(output_dir, exist_ok=True)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sensor_position": list(s0),
        "config": config,
        "R_used": R_used,
        "worst_case_separation_deg": worst_case_deg,
        "worst_case_pair": {
            "top_generator": worst_pair[0],
            "bottom_generator": worst_pair[1],
            "raw_angle_deg": worst_pair[2],
        } if worst_pair is not None else None,
        "top_layer": {
            "positions_mm": {lbl: pos.tolist() for lbl, pos in top_layer.items()},
            "orientation_deg": {lbl: {"theta": th, "phi": ph} for lbl, (th, ph) in orient_top.items()},
        },
        "bottom_layer": {
            "positions_mm": {lbl: pos.tolist() for lbl, pos in bot_layer.items()},
            "orientation_deg": {lbl: {"theta": th, "phi": ph} for lbl, (th, ph) in orient_bot.items()},
        },
        "optimizer": {
            "de_fun": float(de_result.fun),
            "de_nit": int(de_result.nit),
            "de_nfev": int(de_result.nfev),
            "nm_fun": float(nm_result.fun) if nm_result is not None else None,
            "nm_nit": int(nm_result.nit) if nm_result is not None else None,
            "used_nelder_mead_result": bool(nm_result is not None and nm_result.fun <= de_result.fun),
        },
    }

    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=_json_default)

    generators_path = os.path.join(output_dir, "generators.csv")
    if os.path.exists(generators_path):
        os.remove(generators_path)  # start fresh each run rather than appending across runs
    save_generators_csv(generators_path, "top", top_layer, orient_top, top_gens)
    save_generators_csv(generators_path, "bottom", bot_layer, orient_bot, bot_gens)

    pairwise_path = os.path.join(output_dir, "pairwise_angles.csv")
    save_pairwise_angles_csv(pairwise_path, top_gens, bot_gens)

    return {
        "summary_json": summary_path,
        "generators_csv": generators_path,
        "pairwise_angles_csv": pairwise_path,
    }


def run(radii_top=RADII_TOP, radii_bot=RADII_BOT, n=N_MAGNETS_PER_LAYER,
        c_nominal=C_NOMINAL, xs=X_S, ys=Y_S, equal_r=EQUAL_R, target_r=TARGET_R,
        theta_range_deg=THETA_RANGE_DEG, phi_range_deg=PHI_RANGE_DEG,
        output_dir=OUTPUT_DIR, verbose=True):

    s0 = (xs, ys, 0.0)

    top_layer, R_used = build_layer(radii_top, c_nominal, n, equal_r=equal_r,
                                     target_r=target_r, xs=xs, ys=ys)
    bot_layer, _ = build_layer(radii_bot, -c_nominal, n, equal_r=equal_r,
                                target_r=R_used, xs=xs, ys=ys)

    objective, labels_top, labels_bot = make_objective(top_layer, bot_layer, s0)
    n_top, n_bot = len(labels_top), len(labels_bot)
    bounds = [theta_range_deg, phi_range_deg] * (n_top + n_bot)

    de_result = differential_evolution(
        objective, bounds, seed=DE_SEED, popsize=DE_POPSIZE,
        maxiter=DE_MAXITER, tol=1e-3, polish=False, updating="deferred",
    )
    best_x = de_result.x

    nm_result = None
    if POLISH_WITH_NELDER_MEAD:
        nm_result = minimize(objective, best_x, method="Nelder-Mead", bounds=bounds,
                              options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 1000})
        if nm_result.fun <= de_result.fun:
            best_x = nm_result.x

    orient_top, orient_bot = orientations_from_params(best_x, labels_top, labels_bot)
    top_gens = build_generators(top_layer, orient_top, s0)
    bot_gens = build_generators(bot_layer, orient_bot, s0)
    worst_case_deg, worst_pair = worst_case_separation(top_gens, bot_gens)

    config = {
        "magnet_shape": MAGNET_SHAPE,
        "cyl_diameter_mm": CYL_DIAMETER, "cyl_height_mm": CYL_HEIGHT,
        "cube_dims_mm": [CUBE_A, CUBE_B, CUBE_C],
        "br_mt": BR_MT,
        "n_magnets_per_layer": n,
        "c_nominal_mm": c_nominal,
        "equal_r": equal_r,
        "max_displacement_mm": MAX_DISPLACEMENT_MM,
        "max_rotation_deg": MAX_ROTATION_DEG,
        "theta_range_deg": list(theta_range_deg),
        "phi_range_deg": list(phi_range_deg),
        "include_within_layer_confusion": INCLUDE_WITHIN_LAYER_CONFUSION,
        "de_popsize": DE_POPSIZE, "de_maxiter": DE_MAXITER, "de_seed": DE_SEED,
        "polish_with_nelder_mead": POLISH_WITH_NELDER_MEAD,
    }

    saved_paths = save_results(
        output_dir, s0=s0, config=config, top_layer=top_layer, bot_layer=bot_layer,
        orient_top=orient_top, orient_bot=orient_bot, top_gens=top_gens, bot_gens=bot_gens,
        worst_case_deg=worst_case_deg, worst_pair=worst_pair, R_used=R_used,
        de_result=de_result, nm_result=nm_result,
    )

    if verbose:
        print(f"Sensor:            {s0}")
        print(f"Magnet shape:      {MAGNET_SHAPE}"
              + (f" (d={CYL_DIAMETER}, h={CYL_HEIGHT} mm)" if MAGNET_SHAPE == "cylinder"
                 else f" ({CUBE_A}x{CUBE_B}x{CUBE_C} mm)"))
        print(f"Magnets/layer:     {n},  radii_top={radii_top},  radii_bot={radii_bot},  c_nominal={c_nominal}")
        print(f"Equal-r placement: {equal_r}" + (f"  (R={R_used:.4f})" if equal_r else ""))
        print(f"Contact model:     up to {MAX_DISPLACEMENT_MM} mm displacement, up to {MAX_ROTATION_DEG} deg tilt")
        print()
        print("Top layer orientation (theta, phi) deg:")
        for lbl in labels_top:
            th, ph = orient_top[lbl]
            print(f"  {lbl:>8s}: theta={th:7.3f}  phi={ph:7.3f}")
        print("Bottom layer orientation (theta, phi) deg:")
        for lbl in labels_bot:
            th, ph = orient_bot[lbl]
            print(f"  {lbl:>8s}: theta={th:7.3f}  phi={ph:7.3f}")
        print()
        print(f"Worst-case separation: {worst_case_deg:.3f} deg")
        print(f"Most confusable generator pair: {worst_pair}")
        print()
        print("Saved:")
        for k, p in saved_paths.items():
            print(f"  {k}: {p}")

    return {
        "orient_top": orient_top,
        "orient_bot": orient_bot,
        "worst_case_deg": worst_case_deg,
        "worst_pair": worst_pair,
        "R_used": R_used,
        "top_layer": top_layer,
        "bot_layer": bot_layer,
        "saved_paths": saved_paths,
    }


if __name__ == "__main__":
    run()