"""
classify_design_optimize.py

Outer optimization loop: search over magnet-above / magnet-below
design variables (position + orientation) to maximize classification
separability of contact-above vs. contact-below events at the sensor.

Run:
    python classify_design_optimize.py --n-samples 500 --f-min 0.3 \
        --objective fisher --iters 200

Requires: numpy, scipy, magpylib, scikit-learn
"""

import argparse
import numpy as np
from scipy.optimize import differential_evolution

from field_model import compute_field_batch
from sampling import generate_class_samples, bump_deform_magnet
from classification_objective import fisher_ratio, svm_margin


def unpack_design(x, n_above, n_below):
    """
    Unpack a flat design vector into per-magnet nominal configs.
    Each magnet: 3 position params + 2 orientation params (polar,
    azimuthal — magnitude is fixed by the magnet choice).

    Adjust the parametrization/bounds to match your geometry.py
    constraints (ID/OD/wall clearances, edge-distance-from-face
    limits, etc).
    """
    idx = 0
    magnets_above = []
    for _ in range(n_above):
        pos = x[idx:idx + 3]; idx += 3
        orient = x[idx:idx + 2]; idx += 2
        magnets_above.append({'pos': pos, 'orient': orient})
    magnets_below = []
    for _ in range(n_below):
        pos = x[idx:idx + 3]; idx += 3
        orient = x[idx:idx + 2]; idx += 2
        magnets_below.append({'pos': pos, 'orient': orient})
    return magnets_above, magnets_below


def objective(x, n_above, n_below, n_samples, f_min, f_max,
              above_z_range, below_z_range, sensor_pos, objective_name):
    magnets_above, magnets_below = unpack_design(x, n_above, n_below)

    class_a, class_b = generate_class_samples(
        magnets_above, magnets_below, n_samples,
        f_min, f_max, above_z_range, below_z_range, bump_deform_magnet)

    B_a = compute_field_batch(class_a, sensor_pos)
    B_b = compute_field_batch(class_b, sensor_pos)

    if objective_name == 'fisher':
        score = fisher_ratio(B_a, B_b)
    elif objective_name == 'svm':
        margin, acc, _ = svm_margin(B_a, B_b)
        score = margin * acc  # penalize any residual misclassification
    else:
        raise ValueError(objective_name)

    return -score  # scipy minimizes


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-samples', type=int, default=500)
    p.add_argument('--f-min', type=float, default=0.3,
                    help="excludes near-zero-force contacts")
    p.add_argument('--f-max', type=float, default=3.0)
    p.add_argument('--iters', type=int, default=200)
    p.add_argument('--objective', choices=['fisher', 'svm'], default='fisher')
    args = p.parse_args()

    # --- fill these in from your real geometry constraints ---
    n_above, n_below = 1, 1
    above_z_range = (30, 48)   # axial band above the sensor
    below_z_range = (2, 20)    # axial band below the sensor
    sensor_pos = np.array([12, 0, 0])
    n_params_per_magnet = 5  # 3 pos + 2 orient
    bounds = [(-20, 20)] * (n_params_per_magnet * (n_above + n_below))
    # ^ tighten these to your actual ID/OD/wall-clearance bounds per axis

    result = differential_evolution(
        objective, bounds,
        args=(n_above, n_below, args.n_samples, args.f_min, args.f_max,
              above_z_range, below_z_range, sensor_pos, args.objective),
        maxiter=args.iters, workers=-1, polish=True, seed=0)

    print("Best score:", -result.fun)
    print("Best design vector:", result.x)
    np.save("best_design.npy", result.x)


if __name__ == '__main__':
    main()
