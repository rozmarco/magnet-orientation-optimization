"""
compare_orient_designs.py

Compare the optimized 8-magnet orientation design against a few fixed
reference orientation designs using held-out SVM and Fisher separability.
"""

import numpy as np
from field_model import orientation_to_vector
from sampling import generate_class_samples, bump_deform_magnet
from classification_objective import svm_margin, fisher_ratio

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

SENSOR_POS = np.array([10.0, 0.0, 0.0])
ABOVE_Z_RANGE = (30.0, 48.0)
BELOW_Z_RANGE = (2.0, 20.0)


def make_fixed_design(theta_above, phi_above, theta_below, phi_below):
    orientations = []
    for _ in FIXED_MAGNET_POSITIONS_ABOVE:
        orientations.extend([theta_above, phi_above])
    for _ in FIXED_MAGNET_POSITIONS_BELOW:
        orientations.extend([theta_below, phi_below])
    return np.array(orientations, dtype=float)


def make_outward_xy_design():
    orientations = []
    # above magnets: radial outward in XY plane
    for pos in FIXED_MAGNET_POSITIONS_ABOVE:
        theta = np.pi / 2.0
        phi = np.arctan2(pos[1], pos[0])
        orientations.extend([theta, phi])
    # below magnets: radial outward in XY plane
    for pos in FIXED_MAGNET_POSITIONS_BELOW:
        theta = np.pi / 2.0
        phi = np.arctan2(pos[1], pos[0])
        orientations.extend([theta, phi])
    return np.array(orientations, dtype=float)


def make_above_pos_z_below_out_xy_design():
    orientations = []
    # above magnets: +Z
    for _ in FIXED_MAGNET_POSITIONS_ABOVE:
        orientations.extend([0.0, 0.0])
    # below magnets: radial outward in XY plane
    for pos in FIXED_MAGNET_POSITIONS_BELOW:
        theta = np.pi / 2.0
        phi = np.arctan2(pos[1], pos[0])
        orientations.extend([theta, phi])
    return np.array(orientations, dtype=float)


def unpack_design(x):
    magnets_above = []
    magnets_below = []
    idx = 0
    for pos in FIXED_MAGNET_POSITIONS_ABOVE:
        magnets_above.append({'pos': pos.copy(), 'orient': np.asarray(x[idx:idx + 2], dtype=float)})
        idx += 2
    for pos in FIXED_MAGNET_POSITIONS_BELOW:
        magnets_below.append({'pos': pos.copy(), 'orient': np.asarray(x[idx:idx + 2], dtype=float)})
        idx += 2
    return magnets_above, magnets_below


def evaluate_design(x, n_samples=200, f_min=0.3, f_max=3.0):
    magnets_above, magnets_below = unpack_design(x)
    class_a, class_b = generate_class_samples(
        magnets_above, magnets_below, n_samples,
        f_min, f_max, ABOVE_Z_RANGE, BELOW_Z_RANGE, bump_deform_magnet,
    )
    B_a = __import__('field_model').compute_field_batch(class_a, SENSOR_POS)
    B_b = __import__('field_model').compute_field_batch(class_b, SENSOR_POS)
    margin, acc, clf = svm_margin(B_a, B_b)
    fisher = fisher_ratio(B_a, B_b)
    return {
        'accuracy': acc,
        'margin': margin,
        'fisher': fisher,
        'weights': clf.coef_[0],
        'bias': clf.intercept_[0],
    }


def format_metrics(metrics):
    return (
        f"accuracy={metrics['accuracy']:.4f}, "
        f"margin={metrics['margin']:.6f}, "
        f"fisher={metrics['fisher']:.6g}"
    )


def main():
    optimized = np.load('best_orient_design.npy')
    all_pos_z = make_fixed_design(0.0, 0.0, 0.0, 0.0)
    all_outward_xy = make_outward_xy_design()
    above_pos_z_below_neg_z = make_fixed_design(0.0, 0.0, np.pi, 0.0)
    above_pos_z_below_out_xy = make_above_pos_z_below_out_xy_design()

    designs = [
        ('optimized', optimized),
        ('all_positive_z', all_pos_z),
        ('all_outward_xy', all_outward_xy),
        ('above_pos_z_below_neg_z', above_pos_z_below_neg_z),
        ('above_pos_z_below_out_xy', above_pos_z_below_out_xy),
    ]

    print('Design comparison metrics using', 200, 'samples per class')
    print('-' * 64)
    for name, x in designs:
        metrics = evaluate_design(x, n_samples=200)
        print(f'{name:28}: {format_metrics(metrics)}')
    print('-' * 64)
    print('Note: higher margin and higher fisher ratio are better.')


if __name__ == '__main__':
    main()
