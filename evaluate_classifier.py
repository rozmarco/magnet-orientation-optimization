"""
evaluate_classifier.py

Loads a design produced by classify_design_optimize.py, regenerates a
fresh held-out sample set, fits/evaluates the SVM classifier, and
reports accuracy + margin.

Run:
    python evaluate_classifier.py --design best_design.npy \
        --n-samples 2000 --f-min 0.3
"""

import argparse
import numpy as np

from sampling import generate_class_samples, bump_deform_magnet
from classification_objective import svm_margin
from classify_design_optimize import unpack_design, compute_field_batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--design', default='best_design.npy')
    p.add_argument('--n-samples', type=int, default=2000)
    p.add_argument('--f-min', type=float, default=0.3)
    p.add_argument('--f-max', type=float, default=3.0)
    args = p.parse_args()

    x = np.load(args.design)
    n_above, n_below = 1, 1  # must match what you used during optimization
    magnets_above, magnets_below = unpack_design(x, n_above, n_below)

    above_z_range = (30, 48)
    below_z_range = (2, 20)
    sensor_pos = np.array([12, 0, 0])

    class_a, class_b = generate_class_samples(
        magnets_above, magnets_below, args.n_samples,
        args.f_min, args.f_max, above_z_range, below_z_range,
        bump_deform_magnet)

    B_a = compute_field_batch(class_a, sensor_pos)
    B_b = compute_field_batch(class_b, sensor_pos)

    margin, acc, clf = svm_margin(B_a, B_b)
    print(f"Held-out accuracy: {acc:.4f}")
    print(f"SVM margin: {margin:.6f} (field units, e.g. mT)")
    print(f"Decision boundary weights: {clf.coef_[0]}, bias: {clf.intercept_[0]}")


if __name__ == '__main__':
    main()
