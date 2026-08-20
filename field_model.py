"""
field_model.py

Simple demonstrator: compute magnetic field at one sensor from a small set
of dipole magnets. The model is deliberately lightweight and meant to help
you explore above-vs-below disturbance classification without waiting for a
full magpylib integration.
"""

import numpy as np

MU0_OVER_4PI = 1.0


def orientation_to_vector(orient):
    """Convert polar/azimuth orientation to a unit magnetic moment vector."""
    theta, phi = orient
    return np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta),
    ])


def dipole_field_at_point(magnet_pos, magnet_orient, sensor_pos, moment=1.0):
    """Compute the 3D dipole magnetic field at the sensor from one magnet."""
    r = sensor_pos - magnet_pos
    r_norm = np.linalg.norm(r)
    if r_norm < 1e-8:
        return np.zeros(3)
    r_hat = r / r_norm
    m = orientation_to_vector(magnet_orient) * moment
    dot = np.dot(m, r_hat)
    return MU0_OVER_4PI * (3.0 * dot * r_hat - m) / (r_norm**3 + 1e-12)


def compute_field_batch(configs, sensor_pos):
    """Compute B for a batch of configurations at a single sensor location."""
    B = np.zeros((len(configs), 3))
    for idx, (above_list, below_list) in enumerate(configs):
        for magnet in above_list + below_list:
            B[idx] += dipole_field_at_point(
                np.asarray(magnet['pos'], dtype=float),
                np.asarray(magnet['orient'], dtype=float),
                np.asarray(sensor_pos, dtype=float),
            )
    return B
