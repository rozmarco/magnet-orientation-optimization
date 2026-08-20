"""
visualize_design.py

Print and visualize a saved magnet design from classify_design_optimize.py.
If matplotlib is installed, this script can plot the sensor position, magnet
positions, and dipole orientation vectors in 3D.
"""

import argparse
import numpy as np

from classify_design_optimize import unpack_design
from field_model import orientation_to_vector

try:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
except ImportError:
    plt = None


def print_design(magnets_above, magnets_below, sensor_pos):
    print("Sensor position:", np.asarray(sensor_pos, dtype=float))
    print("")
    for label, magnets in [('above', magnets_above), ('below', magnets_below)]:
        for i, magnet in enumerate(magnets, start=1):
            pos = np.asarray(magnet['pos'], dtype=float)
            orient = np.asarray(magnet['orient'], dtype=float)
            moment = orientation_to_vector(orient)
            print(f"Magnet {label} #{i}:")
            print(f"  pos  = [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}]")
            print(f"  orient (theta, phi) = [{orient[0]:.4f}, {orient[1]:.4f}]")
            print(f"  moment unit vector = [{moment[0]:.4f}, {moment[1]:.4f}, {moment[2]:.4f}]")
            print(f"  distance to sensor = {np.linalg.norm(sensor_pos - pos):.4f}")
            print("")


def plot_design(magnets_above, magnets_below, sensor_pos, save_path=None):
    if plt is None:
        raise ImportError(
            "matplotlib is not installed. Install it in your environment or use the printed design output."
        )

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    sensor_pos = np.asarray(sensor_pos, dtype=float)
    ax.scatter([sensor_pos[0]], [sensor_pos[1]], [sensor_pos[2]], c='black', s=80, label='sensor')
    ax.text(sensor_pos[0], sensor_pos[1], sensor_pos[2], ' sensor', color='black')

    def plot_magnets(magnets, color, label):
        for i, magnet in enumerate(magnets, start=1):
            pos = np.asarray(magnet['pos'], dtype=float)
            orient = np.asarray(magnet['orient'], dtype=float)
            moment = orientation_to_vector(orient)
            ax.scatter([pos[0]], [pos[1]], [pos[2]], c=color, s=60)
            ax.quiver(
                pos[0], pos[1], pos[2],
                moment[0], moment[1], moment[2],
                length=10.0, normalize=True, color=color,
                arrow_length_ratio=0.2,
            )
            ax.text(pos[0], pos[1], pos[2], f' {label}{i}', color=color)

    plot_magnets(magnets_above, 'tab:blue', 'A')
    plot_magnets(magnets_below, 'tab:red', 'B')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Magnet layout with sensor and dipole orientations')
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


def main():
    parser = argparse.ArgumentParser(description='Visualize a saved magnet design.')
    parser.add_argument('--design', default='best_design.npy', help='Design vector file')
    parser.add_argument('--sensor', nargs=3, type=float, default=[12.0, 0.0, 0.0],
                        help='Sensor position x y z')
    parser.add_argument('--save', default=None,
                        help='Optional path to save the plot image')
    args = parser.parse_args()

    x = np.load(args.design)
    n_above, n_below = 1, 1
    magnets_above, magnets_below = unpack_design(x, n_above, n_below)

    print_design(magnets_above, magnets_below, np.array(args.sensor, dtype=float))
    if plt is not None:
        plot_design(magnets_above, magnets_below, np.array(args.sensor, dtype=float), save_path=args.save)
    else:
        print("\nmatplotlib is not installed in this environment, so no plot can be shown.")
        print("Install matplotlib in your .venv and rerun this script to get a figure.")


if __name__ == '__main__':
    main()
