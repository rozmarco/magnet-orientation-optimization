import numpy as np


def calculate_magnet_z(x_s, y_s, magnet_xy, target_distance, z_sign=1):
    """
    Calculate magnet z-coordinates so every magnet is the same 3D
    distance from a sensor at (x_s, y_s, 0).

    All distances must use the same units (e.g. mm).

    Parameters
    ----------
    x_s, y_s : float
        Sensor x and y coordinates.

    magnet_xy : array-like, shape (N, 2)
        Magnet (x, y) coordinates.

    target_distance : float
        Desired 3D distance from sensor to every magnet.

    z_sign : int
        +1 for top layer.
        -1 for bottom layer.

    Returns
    -------
    z : numpy.ndarray
        Required z-coordinate for each magnet.
    """

    magnet_xy = np.asarray(magnet_xy, dtype=float)

    dx = magnet_xy[:, 0] - x_s
    dy = magnet_xy[:, 1] - y_s

    horizontal_distance_sq = dx**2 + dy**2

    z_sq = target_distance**2 - horizontal_distance_sq

    if np.any(z_sq < 0):
        bad = np.where(z_sq < 0)[0]

        raise ValueError(
            f"Target distance of {target_distance:.3f} is too small "
            f"for magnet(s): {bad.tolist()}. "
            f"The target distance must be at least as large as the "
            f"largest horizontal sensor-to-magnet distance."
        )

    z = z_sign * np.sqrt(z_sq)

    return z


# ============================================================
# USER INPUTS
# ============================================================

# Sensor position
x_s = 1.5
y_s = 2.0

# Desired common sensor-to-magnet distance
TARGET_DISTANCE = 10.0  # mm

# Magnet x,y positions
magnet_xy = np.array([
    [9.0, 0.0],
    [4.5, 7.794],
    [-4.5, 7.794],
    [-9.0, 0.0],
    [-4.5, -7.794],
    [4.5, -7.794],
])


# ============================================================
# CALCULATE Z
# ============================================================

z_top = calculate_magnet_z(
    x_s,
    y_s,
    magnet_xy,
    TARGET_DISTANCE,
    z_sign=+1
)

z_bottom = calculate_magnet_z(
    x_s,
    y_s,
    magnet_xy,
    TARGET_DISTANCE,
    z_sign=-1
)


# ============================================================
# PRINT RESULTS
# ============================================================

print(f"Sensor position: ({x_s}, {y_s}, 0)")
print(f"Target distance: {TARGET_DISTANCE:.3f} mm")

print("\nTop layer:")
for i, ((x, y), z) in enumerate(zip(magnet_xy, z_top)):
    distance = np.sqrt(
        (x - x_s)**2 +
        (y - y_s)**2 +
        z**2
    )

    print(
        f"Magnet {i}: "
        f"x={x:8.3f}, "
        f"y={y:8.3f}, "
        f"z={z:8.3f}, "
        f"distance={distance:8.3f} mm"
    )

print("\nBottom layer:")
for i, ((x, y), z) in enumerate(zip(magnet_xy, z_bottom)):
    distance = np.sqrt(
        (x - x_s)**2 +
        (y - y_s)**2 +
        z**2
    )

    print(
        f"Magnet {i}: "
        f"x={x:8.3f}, "
        f"y={y:8.3f}, "
        f"z={z:8.3f}, "
        f"distance={distance:8.3f} mm"
    )