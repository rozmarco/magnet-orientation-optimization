"""
export_orient_angles.py

Export the optimized 8-magnet orientation design as CAD-friendly angular
offsets in degrees for X/Y/Z alignment.
"""

import numpy as np
from field_model import orientation_to_vector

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


def orient_to_xyz_angles(orient):
    theta, phi = orient
    m = orientation_to_vector(orient)
    # convert unit vector to Euler-like tilt angles around X, Y, Z axes
    x_angle = np.degrees(np.arctan2(m[1], m[2]))
    y_angle = np.degrees(np.arctan2(m[0], m[2]))
    z_angle = np.degrees(np.arctan2(m[1], m[0]))
    return x_angle, y_angle, z_angle, m


def main():
    x = np.load('best_orient_design.npy')
    magnets_above, magnets_below = unpack_design(x)

    print('Magnet, position, theta_deg, phi_deg, x_angle_deg, y_angle_deg, z_angle_deg, unit_vector')
    for label, magnets in [('above', magnets_above), ('below', magnets_below)]:
        for idx, magnet in enumerate(magnets, start=1):
            theta_deg = np.degrees(magnet['orient'][0])
            phi_deg = np.degrees(magnet['orient'][1])
            x_ang, y_ang, z_ang, m = orient_to_xyz_angles(magnet['orient'])
            pos = magnet['pos']
            print(f"{label}{idx}, {pos.tolist()}, {theta_deg:.2f}, {phi_deg:.2f}, {x_ang:.2f}, {y_ang:.2f}, {z_ang:.2f}, [{m[0]:.4f}, {m[1]:.4f}, {m[2]:.4f}]")


if __name__ == '__main__':
    main()
