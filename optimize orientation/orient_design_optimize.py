"""
orient_design_optimize.py

Optimize magnet dipole orientations for a fixed 8-magnet layout that has four
magnets above the sensor and four below the sensor.

This script treats the eight magnet positions as fixed and searches for the
best continuous orientation parameters (theta, phi) that maximize separability
between perturbations to above magnets and perturbations to below magnets.
"""

import argparse
import numpy as np
from scipy.optimize import differential_evolution

from field_model import compute_field_batch
from sampling import generate_class_samples, bump_deform_magnet
from classification_objective import fisher_ratio, svm_margin

FIXED_MAGNET_POSITIONS_ABOVE = [
    np.array([20.0, 0.0, 25.0]),
    np.array([-20.0, 0.0, 25.0]),
    np.array([0.0, 20.0, 25.0]),
    np.array([0.0, -20.0, 25.0]),
]

FIXED_MAGNET_POSITIONS_BELOW = [
    np.array([20.0, 0.0, -25.0]),
    np.array([-20.0, 0.0, -25.0]),
    np.array([0.0, 20.0, -25.0]),
    np.array([0.0, -20.0, -25.0]),
]


def unpack_design(x):
    """Return fixed-pos magnet configs from a flat theta/phi design vector."""
    n_above = len(FIXED_MAGNET_POSITIONS_ABOVE)
    n_below = len(FIXED_MAGNET_POSITIONS_BELOW)
    idx = 0
    magnets_above = []
    for pos in FIXED_MAGNET_POSITIONS_ABOVE:
        orient = x[idx:idx + 2]
        idx += 2
        magnets_above.append({'pos': pos.copy(), 'orient': np.asarray(orient, dtype=float)})
    magnets_below = []
    for pos in FIXED_MAGNET_POSITIONS_BELOW:
        orient = x[idx:idx + 2]
        idx += 2
        magnets_below.append({'pos': pos.copy(), 'orient': np.asarray(orient, dtype=float)})
    return magnets_above, magnets_below


def objective(x, n_samples, f_min, f_max, above_z_range, below_z_range,
              sensor_pos, objective_name):
    magnets_above, magnets_below = unpack_design(x)

    class_a, class_b = generate_class_samples(
        magnets_above, magnets_below, n_samples,
        f_min, f_max, above_z_range, below_z_range, bump_deform_magnet,
    )

    B_a = compute_field_batch(class_a, sensor_pos)
    B_b = compute_field_batch(class_b, sensor_pos)

    if objective_name == 'fisher':
        score = fisher_ratio(B_a, B_b)
    elif objective_name == 'svm':
        margin, acc, _ = svm_margin(B_a, B_b)
        score = margin * acc
    else:
        raise ValueError(objective_name)
    return -score


def print_summary(x, sensor_pos, n_samples, f_min, f_max, above_z_range,
                  below_z_range):
    magnets_above, magnets_below = unpack_design(x)
    class_a, class_b = generate_class_samples(
        magnets_above, magnets_below, n_samples,
        f_min, f_max, above_z_range, below_z_range, bump_deform_magnet,
    )
    B_a = compute_field_batch(class_a, sensor_pos)
    B_b = compute_field_batch(class_b, sensor_pos)
    margin, acc, clf = svm_margin(B_a, B_b)
    print(f"Held-out SVM accuracy: {acc:.4f}")
    print(f"Held-out SVM margin: {margin:.6f}")
    print(f"Final fisher ratio: {fisher_ratio(B_a, B_b):.6g}")
    print("Decision boundary weights:", clf.coef_[0])
    print("Decision boundary bias:", clf.intercept_[0])


def main():
    parser = argparse.ArgumentParser(description='Optimize fixed 8-magnet orientations.')
    parser.add_argument('--n-samples', type=int, default=200,
                        help='Training samples per class')
    parser.add_argument('--f-min', type=float, default=0.3)
    parser.add_argument('--f-max', type=float, default=3.0)
    parser.add_argument('--iters', type=int, default=40)
    parser.add_argument('--objective', choices=['fisher', 'svm'], default='fisher')
    parser.add_argument('--save', default='best_orient_design.npy',
                        help='Output path for the orientation design vector')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed for differential evolution')
    args = parser.parse_args()

    sensor_pos = np.array([10.0, 0.0, 0.0])
    above_z_range = (30.0, 48.0)
    below_z_range = (2.0, 20.0)

    n_magnets = len(FIXED_MAGNET_POSITIONS_ABOVE) + len(FIXED_MAGNET_POSITIONS_BELOW)
    bounds = [(0.0, np.pi), (-np.pi, np.pi)] * n_magnets

    result = differential_evolution(
        objective,
        bounds=bounds,
        args=(args.n_samples, args.f_min, args.f_max,
              above_z_range, below_z_range, sensor_pos, args.objective),
        maxiter=args.iters,
        popsize=15,
        polish=True,
        workers=1,
        seed=args.seed,
    )

    x = result.x
    print("Best score:", -result.fun)
    print("Best orientation vector:", x)
    np.save(args.save, x)
    print_summary(x, sensor_pos, args.n_samples, args.f_min, args.f_max,
                  above_z_range, below_z_range)


if __name__ == '__main__':
    main()
