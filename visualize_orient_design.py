"""
visualize_orient_design.py

Print and optionally plot the fixed 8-magnet orientation design from
orient_design_optimize.py.
"""

import argparse
import numpy as np

from field_model import orientation_to_vector
from sampling import generate_class_samples, bump_deform_magnet
from classification_objective import svm_margin, fisher_ratio

try:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
except ImportError:
    plt = None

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


def unpack_orient_design(x):
    if len(x) != 16:
        raise ValueError("Expected 16 orientation parameters for the fixed 8-magnet layout.")

    magnets_above = []
    magnets_below = []
    idx = 0
    for pos in FIXED_MAGNET_POSITIONS_ABOVE:
        orient = x[idx:idx + 2]
        idx += 2
        magnets_above.append({'pos': pos.copy(), 'orient': np.asarray(orient, dtype=float)})
    for pos in FIXED_MAGNET_POSITIONS_BELOW:
        orient = x[idx:idx + 2]
        idx += 2
        magnets_below.append({'pos': pos.copy(), 'orient': np.asarray(orient, dtype=float)})
    return magnets_above, magnets_below


def print_design(magnets_above, magnets_below, sensor_pos):
    sensor_pos = np.asarray(sensor_pos, dtype=float)
    print("Sensor position:", sensor_pos.tolist())
    print("")
    for label, magnets in [('above', magnets_above), ('below', magnets_below)]:
        for i, magnet in enumerate(magnets, start=1):
            pos = np.asarray(magnet['pos'], dtype=float)
            orient = np.asarray(magnet['orient'], dtype=float)
            moment = orientation_to_vector(orient)
            print(f"Magnet {label} #{i}:")
            print(f"  pos = [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}]")
            print(f"  orient (theta, phi) = [{orient[0]:.4f}, {orient[1]:.4f}]")
            print(f"  moment = [{moment[0]:.4f}, {moment[1]:.4f}, {moment[2]:.4f}]")
            print(f"  distance to sensor = {np.linalg.norm(sensor_pos - pos):.4f}")
            print("")


def plot_design(magnets_above, magnets_below, sensor_pos, save_path=None):
    if plt is None:
        raise ImportError("matplotlib is not installed.")

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    sensor_pos = np.asarray(sensor_pos, dtype=float)
    ax.scatter([sensor_pos[0]], [sensor_pos[1]], [sensor_pos[2]], c='black', s=80, label='sensor')
    ax.text(sensor_pos[0], sensor_pos[1], sensor_pos[2], ' sensor', color='black')

    def plot_magnets(magnets, color, label_prefix):
        for i, magnet in enumerate(magnets, start=1):
            pos = np.asarray(magnet['pos'], dtype=float)
            orient = np.asarray(magnet['orient'], dtype=float)
            moment = orientation_to_vector(orient)
            ax.scatter([pos[0]], [pos[1]], [pos[2]], c=color, s=60)
            ax.quiver(
                pos[0], pos[1], pos[2],
                moment[0], moment[1], moment[2],
                length=12.0, normalize=True, color=color,
                arrow_length_ratio=0.2,
            )
            ax.text(pos[0], pos[1], pos[2], f' {label_prefix}{i}', color=color)

    plot_magnets(magnets_above, 'tab:blue', 'A')
    plot_magnets(magnets_below, 'tab:red', 'B')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Fixed 8-magnet orientation design')
    ax.legend()
    ax.grid(True)

    all_positions = np.vstack(
        [sensor_pos] +
        [np.asarray(m['pos'], dtype=float) for m in magnets_above + magnets_below]
    )
    min_corner = all_positions.min(axis=0) - 5
    max_corner = all_positions.max(axis=0) + 5
    ax.set_xlim(min_corner[0], max_corner[0])
    ax.set_ylim(min_corner[1], max_corner[1])
    ax.set_zlim(min_corner[2], max_corner[2])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved design plot to {save_path}")
    else:
        plt.show()


def plot_projected_design(magnets_above, magnets_below, sensor_pos, save_prefix=None):
    if plt is None:
        raise ImportError("matplotlib is not installed.")

    projections = [
        ('XY', 0, 1),
        ('XZ', 0, 2),
        ('YZ', 1, 2),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    sensor_pos = np.asarray(sensor_pos, dtype=float)

    def plot_plane(ax, plane_name, i, j):
        ax.scatter([sensor_pos[i]], [sensor_pos[j]], c='black', s=80, label='sensor')
        ax.text(sensor_pos[i], sensor_pos[j], ' sensor', color='black')
        for magnets, color, prefix in [
            (magnets_above, 'tab:blue', 'A'),
            (magnets_below, 'tab:red', 'B'),
        ]:
            for idx, magnet in enumerate(magnets, start=1):
                pos = np.asarray(magnet['pos'], dtype=float)
                moment = orientation_to_vector(np.asarray(magnet['orient'], dtype=float))
                ax.scatter([pos[i]], [pos[j]], c=color, s=60)
                ax.arrow(
                    pos[i], pos[j], moment[i] * 6.0, moment[j] * 6.0,
                    head_width=1.5, head_length=2.0, fc=color, ec=color,
                )
                ax.text(pos[i], pos[j], f' {prefix}{idx}', color=color)
        ax.set_xlabel('XYZ'[i])
        ax.set_ylabel('XYZ'[j])
        ax.set_title(f'{plane_name} view')
        ax.grid(True)
        ax.axis('equal')

    for ax, (name, i, j) in zip(axs, projections):
        plot_plane(ax, name, i, j)

    if save_prefix:
        for name in ['XY', 'XZ', 'YZ']:
            filename = f"{save_prefix}_{name}.png"
            fig.savefig(filename, dpi=150, bbox_inches='tight')
            print(f"Saved projection plot to {filename}")
    else:
        plt.show()


def print_projected_positions(magnets_above, magnets_below, sensor_pos):
    planes = [
        ('XY', 0, 1),
        ('XZ', 0, 2),
        ('YZ', 1, 2),
    ]
    for plane, i, j in planes:
        print(f"{plane} projection:")
        print("  sensor:", [float(sensor_pos[i]), float(sensor_pos[j])])
        for label, magnets in [('above', magnets_above), ('below', magnets_below)]:
            for idx, magnet in enumerate(magnets, start=1):
                pos = np.asarray(magnet['pos'], dtype=float)
                moment = orientation_to_vector(np.asarray(magnet['orient'], dtype=float))
                print(
                    f"    {label}{idx}: pos=[{pos[i]:.2f}, {pos[j]:.2f}], "
                    f"dir=[{moment[i]:.3f}, {moment[j]:.3f}]"
                )
        print("")


def compute_metrics(magnets_above, magnets_below, sensor_pos, n_samples, f_min, f_max, above_z_range, below_z_range):
    class_a, class_b = generate_class_samples(
        magnets_above, magnets_below, n_samples,
        f_min, f_max, above_z_range, below_z_range, bump_deform_magnet,
    )
    B_a = __import__('field_model').compute_field_batch(class_a, sensor_pos)
    B_b = __import__('field_model').compute_field_batch(class_b, sensor_pos)
    margin, acc, clf = svm_margin(B_a, B_b)
    return margin, acc, fisher_ratio(B_a, B_b), clf


def main():
    parser = argparse.ArgumentParser(description='Inspect the fixed 8-magnet orientation result.')
    parser.add_argument('--design', default='best_orient_design.npy', help='Orientation design vector file')
    parser.add_argument('--sensor', nargs=3, type=float, default=[10.0, 0.0, 0.0],
                        help='Sensor position x y z')
    parser.add_argument('--save', default=None, help='Optional path to save the plot image')
    parser.add_argument('--metrics', action='store_true', help='Compute held-out SVM metrics for this design')
    parser.add_argument('--n-samples', type=int, default=200, help='Samples per class for metrics')
    parser.add_argument('--f-min', type=float, default=0.3)
    parser.add_argument('--f-max', type=float, default=3.0)
    args = parser.parse_args()

    x = np.load(args.design)
    magnets_above, magnets_below = unpack_orient_design(x)
    sensor_pos = np.asarray(args.sensor, dtype=float)

    print_design(magnets_above, magnets_below, sensor_pos)

    if args.metrics:
        margin, acc, fisher, clf = compute_metrics(
            magnets_above, magnets_below, sensor_pos,
            args.n_samples, args.f_min, args.f_max,
            (30.0, 48.0), (2.0, 20.0),
        )
        print(f"Held-out SVM accuracy: {acc:.4f}")
        print(f"Held-out SVM margin: {margin:.6f}")
        print(f"Held-out fisher ratio: {fisher:.6g}")
        print(f"Decision boundary weights: {clf.coef_[0]}")
        print(f"Decision boundary bias: {clf.intercept_[0]}")

    if args.save:
        if plt is None:
            print("matplotlib is not installed, so the plot cannot be saved.")
            print("Install matplotlib in your .venv and rerun this script.")
        else:
            plot_design(magnets_above, magnets_below, sensor_pos, save_path=args.save)
            plot_projected_design(magnets_above, magnets_below, sensor_pos, save_prefix=args.save.replace('.png', ''))
    print_projected_positions(magnets_above, magnets_below, sensor_pos)


if __name__ == '__main__':
    main()
