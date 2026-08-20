import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# ============================================================
# RESULTS FROM OPTIMIZATION
# ============================================================

sensor = np.array([1.5, 2.0, 0.0])

# Magnet positions
n = 6
radius = 9.0

azimuths_deg = np.array([0, 60, 120, 180, 240, 300])
azimuths = np.radians(azimuths_deg)

x = radius * np.cos(azimuths)
y = radius * np.sin(azimuths)

# Equal-r distance reported by optimizer
R = 15.2291

# Calculate z positions for equal distance from sensor
horizontal_sq = (x - sensor[0])**2 + (y - sensor[1])**2

z_mag = np.sqrt(R**2 - horizontal_sq)

z_top = +z_mag
z_bottom = -z_mag


# ============================================================
# OPTIMIZED ORIENTATIONS
# ============================================================

top_theta = np.array([
    20.475,
    25.016,
    81.928,
    173.321,
    119.737,
    113.494,
])

top_phi = np.array([
    218.207,
    92.204,
    323.050,
    304.211,
    359.661,
    143.736,
])

bottom_theta = np.array([
    157.642,
    173.241,
    134.819,
    99.259,
    104.742,
    132.794,
])

bottom_phi = np.array([
    337.255,
    282.314,
    199.898,
    311.892,
    41.809,
    324.162,
])


# ============================================================
# SPHERICAL -> CARTESIAN
# ============================================================

def spherical_to_cartesian(theta_deg, phi_deg):
    """
    Convert spherical angles to a unit Cartesian vector.

    theta:
        Polar angle measured from +Z.

    phi:
        Azimuthal angle measured from +X toward +Y.
    """

    theta = np.radians(theta_deg)
    phi = np.radians(phi_deg)

    return np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta),
    ])


# Calculate dipole direction vectors
top_dirs = np.array([
    spherical_to_cartesian(t, p)
    for t, p in zip(top_theta, top_phi)
])

bottom_dirs = np.array([
    spherical_to_cartesian(t, p)
    for t, p in zip(bottom_theta, bottom_phi)
])


# ============================================================
# PRINT CONFIGURATION
# ============================================================

print()
print("=" * 70)
print("OPTIMIZED MAGNET CONFIGURATION")
print("=" * 70)

print(f"Sensor position: {sensor}")
print(f"Magnet radius:   {radius:.4f} mm")
print(f"Equal distance R: {R:.4f} mm")
print()

print("MAGNET POSITIONS AND ORIENTATIONS")
print("-" * 70)

for i in range(n):

    print(f"\nMagnet {i+1}  |  Azimuth = {azimuths_deg[i]}°")

    print(
        f"  Top position:    "
        f"({x[i]:8.3f}, {y[i]:8.3f}, {z_top[i]:8.3f}) mm"
    )

    print(
        f"  Top orientation: "
        f"theta={top_theta[i]:8.3f}°, "
        f"phi={top_phi[i]:8.3f}°"
    )

    print(
        f"  Top direction:   "
        f"({top_dirs[i,0]: .4f}, "
        f"{top_dirs[i,1]: .4f}, "
        f"{top_dirs[i,2]: .4f})"
    )

    print(
        f"  Bottom position: "
        f"({x[i]:8.3f}, {y[i]:8.3f}, {z_bottom[i]:8.3f}) mm"
    )

    print(
        f"  Bottom orientation: "
        f"theta={bottom_theta[i]:8.3f}°, "
        f"phi={bottom_phi[i]:8.3f}°"
    )

    print(
        f"  Bottom direction:   "
        f"({bottom_dirs[i,0]: .4f}, "
        f"{bottom_dirs[i,1]: .4f}, "
        f"{bottom_dirs[i,2]: .4f})"
    )

print()
print("=" * 70)


# ============================================================
# PLOT SETTINGS
# ============================================================

ARROW_LENGTH = 4.0

XY_LIMIT = 15
XZ_LIMIT = 17
YZ_LIMIT = 17


# ============================================================
# HELPER FUNCTION: 2D PROJECTION
# ============================================================

def plot_2d_magnets(
    ax,
    top_h1,
    top_h2,
    bottom_h1,
    bottom_h2,
    top_dir1,
    top_dir2,
    bottom_dir1,
    bottom_dir2,
    sensor_h1,
    sensor_h2,
    xlabel,
    ylabel,
    title,
    limit_x,
    limit_y
):
    """
    Plot a 2D projection of the magnet configuration.

    The dipole vectors are projected into the selected plane.

    For example:

        XY:
            vector = (dx, dy)

        XZ:
            vector = (dx, dz)

        YZ:
            vector = (dy, dz)
    """

    # --------------------------------------------------------
    # Top magnets
    # --------------------------------------------------------

    ax.scatter(
        top_h1,
        top_h2,
        s=100,
        label="Top magnets"
    )

    # --------------------------------------------------------
    # Bottom magnets
    # --------------------------------------------------------

    ax.scatter(
        bottom_h1,
        bottom_h2,
        s=100,
        label="Bottom magnets"
    )

    # --------------------------------------------------------
    # Sensor
    # --------------------------------------------------------

    ax.scatter(
        sensor_h1,
        sensor_h2,
        s=180,
        marker="*",
        label="Sensor"
    )

    # --------------------------------------------------------
    # Dipole arrows
    #
    # IMPORTANT:
    # Matplotlib's 2D quiver does NOT support
    # arrow_length_ratio.
    # --------------------------------------------------------

    for i in range(n):

        # ----------------------------------------------------
        # Top dipole
        # ----------------------------------------------------

        ax.quiver(
            top_h1[i],
            top_h2[i],
            ARROW_LENGTH * top_dir1[i],
            ARROW_LENGTH * top_dir2[i],
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.006,
            color="C0"
        )

        # ----------------------------------------------------
        # Bottom dipole
        # ----------------------------------------------------

        ax.quiver(
            bottom_h1[i],
            bottom_h2[i],
            ARROW_LENGTH * bottom_dir1[i],
            ARROW_LENGTH * bottom_dir2[i],
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.006,
            color="C1"
        )

        # ----------------------------------------------------
        # Labels
        # ----------------------------------------------------

        ax.text(
            top_h1[i] + 0.5,
            top_h2[i] + 0.5,
            f"T{i+1}",
            fontsize=8
        )

        ax.text(
            bottom_h1[i] + 0.5,
            bottom_h2[i] - 0.8,
            f"B{i+1}",
            fontsize=8
        )

    # --------------------------------------------------------
    # Reference axes
    # --------------------------------------------------------

    ax.axhline(
        0,
        linestyle="--",
        alpha=0.25
    )

    ax.axvline(
        0,
        linestyle="--",
        alpha=0.25
    )

    # --------------------------------------------------------
    # Formatting
    # --------------------------------------------------------

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    ax.set_title(title)

    ax.set_xlim(-limit_x, limit_x)
    ax.set_ylim(-limit_y, limit_y)

    ax.set_aspect("equal", adjustable="box")

    ax.grid(alpha=0.25)


# ============================================================
# CREATE FIGURE
# ============================================================

fig = plt.figure(figsize=(16, 12))


# ============================================================
# 1. 3D VIEW
# ============================================================

ax3d = fig.add_subplot(
    221,
    projection="3d"
)


# ------------------------------------------------------------
# Top magnets
# ------------------------------------------------------------

ax3d.scatter(
    x,
    y,
    z_top,
    s=100,
    label="Top magnets"
)


# ------------------------------------------------------------
# Bottom magnets
# ------------------------------------------------------------

ax3d.scatter(
    x,
    y,
    z_bottom,
    s=100,
    label="Bottom magnets"
)


# ------------------------------------------------------------
# Sensor
# ------------------------------------------------------------

ax3d.scatter(
    sensor[0],
    sensor[1],
    sensor[2],
    s=180,
    marker="*",
    label="Sensor"
)


# ------------------------------------------------------------
# Dipole arrows
# ------------------------------------------------------------

for i in range(n):

    # Top dipole
    ax3d.quiver(
        x[i],
        y[i],
        z_top[i],
        *(ARROW_LENGTH * top_dirs[i]),
        arrow_length_ratio=0.2
    )

    # Bottom dipole
    ax3d.quiver(
        x[i],
        y[i],
        z_bottom[i],
        *(ARROW_LENGTH * bottom_dirs[i]),
        arrow_length_ratio=0.2
    )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    ax3d.text(
        x[i],
        y[i],
        z_top[i] + 0.8,
        f"T{i+1}",
        fontsize=8
    )

    ax3d.text(
        x[i],
        y[i],
        z_bottom[i] - 0.8,
        f"B{i+1}",
        fontsize=8
    )


# ------------------------------------------------------------
# Sensor vertical axis
# ------------------------------------------------------------

ax3d.plot(
    [sensor[0], sensor[0]],
    [sensor[1], sensor[1]],
    [-17, 17],
    linestyle="--",
    alpha=0.5
)


# ------------------------------------------------------------
# 3D formatting
# ------------------------------------------------------------

ax3d.set_xlabel("X (mm)")
ax3d.set_ylabel("Y (mm)")
ax3d.set_zlabel("Z (mm)")

ax3d.set_title("3D View")

ax3d.legend(fontsize=8)

ax3d.set_box_aspect([1, 1, 1])


# ============================================================
# 2. XY VIEW
# ============================================================

ax_xy = fig.add_subplot(222)

plot_2d_magnets(

    ax=ax_xy,

    # --------------------------------------------------------
    # Positions
    # --------------------------------------------------------

    top_h1=x,
    top_h2=y,

    bottom_h1=x,
    bottom_h2=y,

    # --------------------------------------------------------
    # Projected dipoles
    #
    # XY -> (dx, dy)
    # --------------------------------------------------------

    top_dir1=top_dirs[:, 0],
    top_dir2=top_dirs[:, 1],

    bottom_dir1=bottom_dirs[:, 0],
    bottom_dir2=bottom_dirs[:, 1],

    # --------------------------------------------------------
    # Sensor
    # --------------------------------------------------------

    sensor_h1=sensor[0],
    sensor_h2=sensor[1],

    xlabel="X (mm)",
    ylabel="Y (mm)",

    title="XY View (looking along +Z)",

    limit_x=XY_LIMIT,
    limit_y=XY_LIMIT
)


# ============================================================
# 3. XZ VIEW
# ============================================================

ax_xz = fig.add_subplot(223)

plot_2d_magnets(

    ax=ax_xz,

    # --------------------------------------------------------
    # Positions
    # --------------------------------------------------------

    top_h1=x,
    top_h2=z_top,

    bottom_h1=x,
    bottom_h2=z_bottom,

    # --------------------------------------------------------
    # Projected dipoles
    #
    # XZ -> (dx, dz)
    # --------------------------------------------------------

    top_dir1=top_dirs[:, 0],
    top_dir2=top_dirs[:, 2],

    bottom_dir1=bottom_dirs[:, 0],
    bottom_dir2=bottom_dirs[:, 2],

    # --------------------------------------------------------
    # Sensor
    # --------------------------------------------------------

    sensor_h1=sensor[0],
    sensor_h2=sensor[2],

    xlabel="X (mm)",
    ylabel="Z (mm)",

    title="XZ View (looking along +Y)",

    limit_x=XZ_LIMIT,
    limit_y=XZ_LIMIT
)


# ============================================================
# 4. YZ VIEW
# ============================================================

ax_yz = fig.add_subplot(224)

plot_2d_magnets(

    ax=ax_yz,

    # --------------------------------------------------------
    # Positions
    # --------------------------------------------------------

    top_h1=y,
    top_h2=z_top,

    bottom_h1=y,
    bottom_h2=z_bottom,

    # --------------------------------------------------------
    # Projected dipoles
    #
    # YZ -> (dy, dz)
    # --------------------------------------------------------

    top_dir1=top_dirs[:, 1],
    top_dir2=top_dirs[:, 2],

    bottom_dir1=bottom_dirs[:, 1],
    bottom_dir2=bottom_dirs[:, 2],

    # --------------------------------------------------------
    # Sensor
    # --------------------------------------------------------

    sensor_h1=sensor[1],
    sensor_h2=sensor[2],

    xlabel="Y (mm)",
    ylabel="Z (mm)",

    title="YZ View (looking along +X)",

    limit_x=YZ_LIMIT,
    limit_y=YZ_LIMIT
)


# ============================================================
# LEGEND
# ============================================================

ax_xy.legend(
    fontsize=8,
    loc="upper right"
)


# ============================================================
# OVERALL TITLE
# ============================================================

fig.suptitle(
    "Optimized Magnet Dipole Orientations\n"
    "Equal-Distance Two-Layer Configuration (6 Magnets)",
    fontsize=15
)


# ============================================================
# LAYOUT
# ============================================================

plt.tight_layout(
    rect=[0, 0, 1, 0.95]
)


# ============================================================
# SAVE FIGURE
# ============================================================

output_file = "optimized_dipole_orientations_6magnets_all_views.png"

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)


# ============================================================
# SHOW
# ============================================================

plt.show()


# ============================================================
# DONE
# ============================================================

print()
print("=" * 70)
print(f"Saved figure to:")
print(output_file)
print("=" * 70)