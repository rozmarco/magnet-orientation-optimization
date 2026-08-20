"""
Evaluate STANDARD (non-optimized) magnet dipole orientation schemes against
the SAME worst-case-separation metric used by optimal_dipole_angle_magpylib.py
-- for a set of magnet-per-layer counts that you choose -- so you can see
how much the co-optimization actually buys you over simple, "obvious"
layouts.

This imports optimal_dipole_angle_magpylib.py directly (must sit in the same
folder) rather than re-implementing the field model, so the physics/contact
perturbation model is guaranteed identical to what the optimizer scores.

Standard configs evaluated by default:
  1. all_axial              -- every magnet (top AND bottom) points +z
  2. all_axial_opposed      -- top layer +z, bottom layer -z (opposing stack)
  3. all_radial_outward     -- every magnet lies flat in-plane, pointing
                                straight out away from the ring's center
  4. top_axial_bot_radial   -- top layer vertical (+z), bottom layer flat
                                and radially outward

Add/remove entries in CONFIGS below to try other standard schemes (e.g.
alternating radial in/out, tangential, etc.) -- each is just a function
that returns (orient_top, orient_bot) dicts of {label: (theta_deg, phi_deg)}.

Run:
    python standard_orientations_eval.py
"""

import csv
import json
import os

import optimal_dipole_angle as opt

# ============================================================
# CONFIG -- edit this section
# ============================================================

N_LIST = [4]          # magnet counts PER LAYER to sweep over

# Geometry/sensor/contact-model params reused from the optimizer script so
# comparisons are apples-to-apples. Override here if you want the sweep to
# use different values than optimal_dipole_angle_magpylib.py's current CONFIG.
RING_RADIUS_MM = opt.RING_RADIUS_MM
C_NOMINAL = opt.C_NOMINAL
X_S, Y_S = opt.X_S, opt.Y_S
EQUAL_R = opt.EQUAL_R

OUTPUT_DIR = "standard_orientations_results"

# Where to look for a previous optimizer run to include as a reference row
# (set to None to skip). Only included for n's that match its saved config.
OPTIMIZED_SUMMARY_PATH = "optim_results/summary.json"


# ============================================================
# STANDARD ORIENTATION SCHEMES
# ============================================================

def azimuth_from_label(lbl):
    """label like 'az90' -> 90.0 (the magnet's own azimuthal position)."""
    return float(lbl[2:])


def orient_all_axial(layer, pointing="+z"):
    """Every magnet in `layer` axial (theta=0 for +z, theta=180 for -z).
    phi is irrelevant when theta=0/180, kept at 0.0 for tidiness."""
    theta = 0.0 if pointing == "+z" else 180.0
    return {lbl: (theta, 0.0) for lbl in layer}


def orient_all_radial_outward(layer):
    """Every magnet flat in-plane (theta=90), pointing straight away from
    the ring's central axis -- phi set to that magnet's own azimuth."""
    return {lbl: (90.0, azimuth_from_label(lbl)) for lbl in layer}


def orient_all_radial_inward(layer):
    """Every magnet flat in-plane (theta=90), pointing straight toward the
    ring's central axis -- phi = azimuth + 180."""
    return {lbl: (90.0, (azimuth_from_label(lbl) + 180.0) % 360.0) for lbl in layer}


CONFIGS = {
    "all_axial (+z/+z)": lambda top, bot: (
        orient_all_axial(top, "+z"), orient_all_axial(bot, "+z")),
    "all_axial_opposed (+z/-z)": lambda top, bot: (
        orient_all_axial(top, "+z"), orient_all_axial(bot, "-z")),
    "all_radial_outward": lambda top, bot: (
        orient_all_radial_outward(top), orient_all_radial_outward(bot)),
    "top_axial_bot_radial": lambda top, bot: (
        orient_all_axial(top, "+z"), orient_all_radial_outward(bot)),
}


# ============================================================
# EVALUATION
# ============================================================

def evaluate_config(n, config_name, config_fn, s0):
    top_layer, R_used = opt.build_layer(
        [RING_RADIUS_MM] * n, C_NOMINAL, n,
        equal_r=EQUAL_R, target_r=None, xs=X_S, ys=Y_S,
    )
    bot_layer, _ = opt.build_layer(
        [RING_RADIUS_MM] * n, -C_NOMINAL, n,
        equal_r=EQUAL_R, target_r=R_used, xs=X_S, ys=Y_S,
    )

    orient_top, orient_bot = config_fn(top_layer, bot_layer)

    top_gens = opt.build_generators(top_layer, orient_top, s0)
    bot_gens = opt.build_generators(bot_layer, orient_bot, s0)
    worst_deg, worst_pair = opt.worst_case_separation(top_gens, bot_gens)

    return {
        "n_magnets_per_layer": n,
        "config": config_name,
        "worst_case_separation_deg": worst_deg,
        "worst_pair_top_generator": worst_pair[0] if worst_pair else None,
        "worst_pair_bottom_generator": worst_pair[1] if worst_pair else None,
        "R_used_mm": R_used,
    }


def load_optimized_reference(path):
    """Pull a comparison row out of a previous optimizer run's summary.json,
    if present. Returns None if the file doesn't exist."""
    if not path or not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    n = data["config"]["n_magnets_per_layer"]
    wp = data.get("worst_case_pair")
    return {
        "n_magnets_per_layer": n,
        "config": "optimized (co-designed, from optim_results/)",
        "worst_case_separation_deg": data["worst_case_separation_deg"],
        "worst_pair_top_generator": wp["top_generator"] if wp else None,
        "worst_pair_bottom_generator": wp["bottom_generator"] if wp else None,
        "R_used_mm": data["R_used"],
    }


def run(n_list=N_LIST, output_dir=OUTPUT_DIR, verbose=True):
    s0 = (X_S, Y_S, 0.0)
    os.makedirs(output_dir, exist_ok=True)
    results = []

    for n in n_list:
        for config_name, config_fn in CONFIGS.items():
            res = evaluate_config(n, config_name, config_fn, s0)
            results.append(res)
            if verbose:
                print(f"n={n:2d}  {config_name:28s}  "
                      f"worst-case sep = {res['worst_case_separation_deg']:7.3f} deg")

    opt_ref = load_optimized_reference(OPTIMIZED_SUMMARY_PATH)
    if opt_ref is not None and opt_ref["n_magnets_per_layer"] in n_list:
        results.append(opt_ref)
        if verbose:
            print(f"n={opt_ref['n_magnets_per_layer']:2d}  {opt_ref['config']:28s}  "
                  f"worst-case sep = {opt_ref['worst_case_separation_deg']:7.3f} deg  "
                  f"[from {OPTIMIZED_SUMMARY_PATH}]")

    csv_path = os.path.join(output_dir, "standard_orientations_comparison.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    json_path = os.path.join(output_dir, "standard_orientations_comparison.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    if verbose:
        print()
        print("Saved:")
        print(f"  csv:  {csv_path}")
        print(f"  json: {json_path}")

    return results


if __name__ == "__main__":
    run()