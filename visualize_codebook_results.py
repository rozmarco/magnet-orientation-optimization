import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# =============================================================================
# SETTINGS
# =============================================================================

RESULTS_DIR = "codebook_optimization_4_magnets"

RESPONSE_FILE = os.path.join(
    RESULTS_DIR,
    "response_vectors.csv",
)

TARGET_FILE = os.path.join(
    RESULTS_DIR,
    "codebook_targets.csv",
)

ORIENTATION_FILE = os.path.join(
    RESULTS_DIR,
    "optimized_orientations.csv",
)


# =============================================================================
# COLOR SCHEME
# =============================================================================
#
# IMPORTANT:
#   TEAL   = above deformation / top layer
#   PURPLE = below deformation / bottom layer
#
# Keep this convention consistent across ALL figures.
#

TOP_COLOR = "#008C95"       # teal
BOTTOM_COLOR = "#7B4BA3"    # purple

TOP_LIGHT = "#66C7CC"
BOTTOM_LIGHT = "#B38BC7"

TARGET_TOP_COLOR = TOP_LIGHT
TARGET_BOTTOM_COLOR = BOTTOM_LIGHT

GRID_ALPHA = 0.25


# =============================================================================
# HELPERS
# =============================================================================

def layer_color(layer):
    """
    Return the main color associated with a physical layer.
    """

    layer = str(layer).lower()

    if layer == "top":
        return TOP_COLOR

    if layer == "bottom":
        return BOTTOM_COLOR

    raise ValueError(
        f"Unknown layer: {layer}"
    )


def target_color(layer):
    """
    Return the lighter target color associated with a physical layer.
    """

    layer = str(layer).lower()

    if layer == "top":
        return TARGET_TOP_COLOR

    if layer == "bottom":
        return TARGET_BOTTOM_COLOR

    raise ValueError(
        f"Unknown layer: {layer}"
    )


def normalize(v):
    v = np.asarray(v, dtype=float)

    if v.ndim == 1:

        n = np.linalg.norm(v)

        return v / max(n, 1e-15)

    n = np.linalg.norm(
        v,
        axis=1,
        keepdims=True,
    )

    return v / np.maximum(
        n,
        1e-15,
    )


def angle_deg(a, b):

    a = normalize(a)
    b = normalize(b)

    dots = np.sum(
        a * b,
        axis=1,
    )

    dots = np.clip(
        dots,
        -1.0,
        1.0,
    )

    return np.degrees(
        np.arccos(dots)
    )


def event_label(row):
    """
    Human-readable label for a perturbation event.
    """

    return (
        f"{str(row['layer'])[0].upper()}"
        f"{int(row['azimuth_deg'])}°\n"
        f"{row['mode']}"
    )


# =============================================================================
# LOAD DATA
# =============================================================================

print()
print("=" * 80)
print("CODEBOOK OPTIMIZATION VISUALIZATION")
print("=" * 80)


responses = pd.read_csv(
    RESPONSE_FILE
)

targets = pd.read_csv(
    TARGET_FILE
)

orientations = pd.read_csv(
    ORIENTATION_FILE
)


# =============================================================================
# PRINT INFORMATION
# =============================================================================

print()
print("=" * 80)
print("RESPONSE VECTORS")
print("=" * 80)

print("Columns:")

for c in responses.columns:
    print(f"  {c}")

print()
print(responses.head())


print()
print("=" * 80)
print("CODEBOOK TARGETS")
print("=" * 80)

print("Columns:")

for c in targets.columns:
    print(f"  {c}")

print()
print(targets.head())


print()
print("=" * 80)
print("OPTIMIZED ORIENTATIONS")
print("=" * 80)

print("Columns:")

for c in orientations.columns:
    print(f"  {c}")

print()
print(orientations.head())


# =============================================================================
# EXTRACT ACTUAL MAGNETIC RESPONSE VECTORS
# =============================================================================

response_xyz = responses[
    [
        "dBx_mT",
        "dBy_mT",
        "dBz_mT",
    ]
].to_numpy(dtype=float)


# mT -> nT
response_xyz_nT = (
    response_xyz * 1e6
)


response_magnitude_nT = np.linalg.norm(
    response_xyz_nT,
    axis=1,
)


response_direction = normalize(
    response_xyz_nT
)


# =============================================================================
# EXTRACT TARGET DIRECTIONS
# =============================================================================

target_xyz = targets[
    [
        "target_dx",
        "target_dy",
        "target_dz",
    ]
].to_numpy(dtype=float)


target_direction = normalize(
    target_xyz
)


# =============================================================================
# MATCH TARGET TO RESPONSE
# =============================================================================

target_lookup = {}

for _, row in targets.iterrows():

    key = (
        row["layer"],
        row["azimuth_deg"],
    )

    target_lookup[key] = np.array(
        [
            row["target_dx"],
            row["target_dy"],
            row["target_dz"],
        ],
        dtype=float,
    )


matched_targets = []

for _, row in responses.iterrows():

    key = (
        row["layer"],
        row["azimuth_deg"],
    )

    matched_targets.append(
        target_lookup[key]
    )


matched_targets = np.asarray(
    matched_targets,
    dtype=float,
)


# =============================================================================
# ANGULAR ERROR
# =============================================================================

direction_errors = angle_deg(
    matched_targets,
    response_direction,
)


print()
print("=" * 80)
print("DIRECTIONAL PERFORMANCE")
print("=" * 80)

print(
    f"Number of perturbation responses: "
    f"{len(response_direction)}"
)

print(
    f"Mean direction error: "
    f"{np.mean(direction_errors):.3f} deg"
)

print(
    f"Maximum direction error: "
    f"{np.max(direction_errors):.3f} deg"
)

print(
    f"Minimum direction error: "
    f"{np.min(direction_errors):.3f} deg"
)


# =============================================================================
# RESPONSE MAGNITUDE
# =============================================================================

print()
print("=" * 80)
print("RESPONSE MAGNITUDE")
print("=" * 80)

print(
    f"Minimum |Delta B|: "
    f"{np.min(response_magnitude_nT):.3f} nT"
)

print(
    f"Mean |Delta B|: "
    f"{np.mean(response_magnitude_nT):.3f} nT"
)

print(
    f"Maximum |Delta B|: "
    f"{np.max(response_magnitude_nT):.3f} nT"
)


# =============================================================================
# FIGURE 1
# TARGET VS ACTUAL DIRECTIONS
# =============================================================================
#
# Teal   = top / above deformation
# Purple = bottom / below deformation
#

fig = plt.figure(
    figsize=(11, 9)
)

ax = fig.add_subplot(
    111,
    projection="3d",
)


# -------------------------------------------------------------------------
# Unit sphere
# -------------------------------------------------------------------------

u = np.linspace(
    0,
    2 * np.pi,
    60,
)

v = np.linspace(
    0,
    np.pi,
    30,
)

xs = np.outer(
    np.cos(u),
    np.sin(v),
)

ys = np.outer(
    np.sin(u),
    np.sin(v),
)

zs = np.outer(
    np.ones_like(u),
    np.cos(v),
)


ax.plot_surface(
    xs,
    ys,
    zs,
    alpha=0.08,
    linewidth=0,
)


# -------------------------------------------------------------------------
# Plot target + actual directions
# -------------------------------------------------------------------------

top_target_label_used = False
bottom_target_label_used = False

top_actual_label_used = False
bottom_actual_label_used = False

for i in range(
    len(response_direction)
):

    layer = responses.iloc[i]["layer"]

    color = layer_color(layer)
    tcolor = target_color(layer)

    # -------------------------------------------------------------
    # Target
    # -------------------------------------------------------------

    if layer == "top":
        target_label = (
            "Target — above / top layer"
            if not top_target_label_used
            else None
        )

        top_target_label_used = True

    else:
        target_label = (
            "Target — below / bottom layer"
            if not bottom_target_label_used
            else None
        )

        bottom_target_label_used = True

    ax.scatter(
        matched_targets[i, 0],
        matched_targets[i, 1],
        matched_targets[i, 2],
        s=85,
        marker="o",
        color=tcolor,
        label=target_label,
    )

    # -------------------------------------------------------------
    # Actual
    # -------------------------------------------------------------

    if layer == "top":
        actual_label = (
            "Actual ΔB — above / top layer"
            if not top_actual_label_used
            else None
        )

        top_actual_label_used = True

    else:
        actual_label = (
            "Actual ΔB — below / bottom layer"
            if not bottom_actual_label_used
            else None
        )

        bottom_actual_label_used = True

    ax.scatter(
        response_direction[i, 0],
        response_direction[i, 1],
        response_direction[i, 2],
        s=70,
        marker="^",
        color=color,
        label=actual_label,
    )

    # -------------------------------------------------------------
    # Target -> actual error line
    # -------------------------------------------------------------

    ax.plot(
        [
            matched_targets[i, 0],
            response_direction[i, 0],
        ],
        [
            matched_targets[i, 1],
            response_direction[i, 1],
        ],
        [
            matched_targets[i, 2],
            response_direction[i, 2],
        ],
        color=color,
        linewidth=1,
        alpha=0.35,
    )


ax.set_xlabel(
    "ΔBx direction"
)

ax.set_ylabel(
    "ΔBy direction"
)

ax.set_zlabel(
    "ΔBz direction"
)

ax.set_title(
    "Target vs Actual Perturbation-Induced Magnetic Field Directions"
)

ax.legend(
    loc="upper left",
    fontsize=9,
)

ax.set_box_aspect(
    [1, 1, 1]
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "visual_target_vs_actual_directions.png",
    ),
    dpi=300,
)

plt.show()


# =============================================================================
# FIGURE 2
# DIRECTION ERROR BY PERTURBATION
# =============================================================================
#
# Bars are colored according to physical layer.
#

fig = plt.figure(
    figsize=(15, 7)
)

events = np.arange(
    len(direction_errors)
)

bar_colors = [
    layer_color(layer)
    for layer in responses["layer"]
]


bars = plt.bar(
    events,
    direction_errors,
    color=bar_colors,
)


plt.axhline(
    np.mean(direction_errors),
    linestyle="--",
    label=(
        f"Overall mean error = "
        f"{np.mean(direction_errors):.1f}°"
    ),
)


plt.axhline(
    53.130,
    linestyle=":",
    label="53.13° codebook-state separation",
)


plt.xticks(
    events,
    [
        event_label(row)
        for _, row in responses.iterrows()
    ],
    fontsize=7,
)


plt.xlabel(
    "Magnet / perturbation"
)

plt.ylabel(
    "Direction error (deg)"
)

plt.title(
    "Target-to-Actual Magnetic Response Direction Error"
)


# -------------------------------------------------------------------------
# Legend for layer colors
# -------------------------------------------------------------------------

from matplotlib.patches import Patch

legend_elements = [
    Patch(
        facecolor=TOP_COLOR,
        label="Above deformation / top layer",
    ),
    Patch(
        facecolor=BOTTOM_COLOR,
        label="Below deformation / bottom layer",
    ),
]

line_handles, line_labels = plt.gca().get_legend_handles_labels()

plt.legend(
    handles=legend_elements + line_handles,
    fontsize=8,
    ncol=2,
)


plt.grid(
    axis="y",
    alpha=GRID_ALPHA,
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "visual_direction_error.png",
    ),
    dpi=300,
)

plt.show()


# =============================================================================
# FIGURE 3
# RESPONSE MAGNITUDE
# =============================================================================

fig = plt.figure(
    figsize=(15, 7)
)

bars = plt.bar(
    events,
    response_magnitude_nT,
    color=bar_colors,
)


plt.axhline(
    1000,
    linestyle="--",
    label="Required ΔB = 1000 nT",
)

plt.axhline(
    100,
    linestyle=":",
    label="Sensor noise = 100 nT",
)


plt.xticks(
    events,
    [
        event_label(row)
        for _, row in responses.iterrows()
    ],
    fontsize=7,
)


plt.xlabel(
    "Magnet / perturbation"
)

plt.ylabel(
    "|ΔB| (nT)"
)

plt.title(
    "Perturbation-Induced Magnetic Response Magnitude"
)

plt.yscale(
    "log"
)


legend_elements = [
    Patch(
        facecolor=TOP_COLOR,
        label="Above deformation / top layer",
    ),
    Patch(
        facecolor=BOTTOM_COLOR,
        label="Below deformation / bottom layer",
    ),
]

line_handles, line_labels = plt.gca().get_legend_handles_labels()

plt.legend(
    handles=legend_elements + line_handles,
    fontsize=8,
    ncol=2,
)


plt.grid(
    axis="y",
    alpha=GRID_ALPHA,
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "visual_response_magnitude.png",
    ),
    dpi=300,
)

plt.show()


# =============================================================================
# FIGURE 4
# ACTUAL RESPONSE VECTORS
# =============================================================================

fig = plt.figure(
    figsize=(11, 9)
)

ax = fig.add_subplot(
    111,
    projection="3d",
)


top_label_used = False
bottom_label_used = False


for i in range(
    len(response_direction)
):

    v = response_direction[i]

    layer = responses.iloc[i]["layer"]

    color = layer_color(layer)

    if layer == "top":

        label = (
            "Above deformation / top layer"
            if not top_label_used
            else None
        )

        top_label_used = True

    else:

        label = (
            "Below deformation / bottom layer"
            if not bottom_label_used
            else None
        )

        bottom_label_used = True


    ax.quiver(
        0,
        0,
        0,
        v[0],
        v[1],
        v[2],
        length=1.0,
        normalize=True,
        arrow_length_ratio=0.08,
        color=color,
        alpha=0.65,
        label=label,
    )


    ax.text(
        v[0],
        v[1],
        v[2],
        str(i),
        fontsize=8,
        color=color,
    )


ax.set_xlim(
    [-1, 1]
)

ax.set_ylim(
    [-1, 1]
)

ax.set_zlim(
    [-1, 1]
)

ax.set_xlabel(
    "ΔBx"
)

ax.set_ylabel(
    "ΔBy"
)

ax.set_zlabel(
    "ΔBz"
)

ax.set_title(
    "Actual Perturbation Response Directions"
)

ax.set_box_aspect(
    [1, 1, 1]
)

ax.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "visual_response_vectors_3d.png",
    ),
    dpi=300,
)

plt.show()


# =============================================================================
# FIGURE 5
# MAGNET ORIENTATIONS
# =============================================================================

theta = orientations[
    "theta_deg"
].to_numpy(dtype=float)

phi = orientations[
    "phi_deg"
].to_numpy(dtype=float)


theta_rad = np.radians(
    theta
)

phi_rad = np.radians(
    phi
)


mx = (
    np.sin(theta_rad)
    * np.cos(phi_rad)
)

my = (
    np.sin(theta_rad)
    * np.sin(phi_rad)
)

mz = np.cos(theta_rad)


fig = plt.figure(
    figsize=(11, 9)
)

ax = fig.add_subplot(
    111,
    projection="3d",
)


top_label_used = False
bottom_label_used = False


for i in range(
    len(mx)
):

    layer = orientations.iloc[i]["layer"]

    color = layer_color(layer)

    if layer == "top":

        label = (
            "Above deformation / top layer"
            if not top_label_used
            else None
        )

        top_label_used = True

    else:

        label = (
            "Below deformation / bottom layer"
            if not bottom_label_used
            else None
        )

        bottom_label_used = True


    ax.quiver(
        0,
        0,
        0,
        mx[i],
        my[i],
        mz[i],
        length=1.0,
        normalize=True,
        arrow_length_ratio=0.08,
        linewidth=2,
        color=color,
        label=label,
    )


    ax.text(
        mx[i],
        my[i],
        mz[i],
        str(i),
        fontsize=9,
        color=color,
    )


ax.set_xlim(
    [-1, 1]
)

ax.set_ylim(
    [-1, 1]
)

ax.set_zlim(
    [-1, 1]
)

ax.set_xlabel(
    "Mx"
)

ax.set_ylabel(
    "My"
)

ax.set_zlabel(
    "Mz"
)

ax.set_title(
    "Optimized Magnet Dipole Orientations"
)

ax.set_box_aspect(
    [1, 1, 1]
)

ax.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "visual_magnet_orientations.png",
    ),
    dpi=300,
)

plt.show()


# =============================================================================
# SAVE EVENT SUMMARY
# =============================================================================

summary = responses[
    [
        "index",
        "layer",
        "azimuth_deg",
        "mode",
    ]
].copy()


summary[
    "magnitude_nT"
] = response_magnitude_nT


summary[
    "direction_error_deg"
] = direction_errors


summary[
    "snr"
] = response_magnitude_nT / 100.0


summary.to_csv(
    os.path.join(
        RESULTS_DIR,
        "visualization_event_summary.csv",
    ),
    index=False,
)


# =============================================================================
# FIGURE 6
# PHYSICAL MAGNET + SENSOR GEOMETRY
# =============================================================================

print()
print("=" * 80)
print("PHYSICAL MAGNET GEOMETRY")
print("=" * 80)


# -------------------------------------------------------------------------
# Geometry
# -------------------------------------------------------------------------

SENSOR_X = 12.0
SENSOR_Y = 0.0
SENSOR_Z = 0.0

RING_RADIUS = 18.5

TOP_Z = 25.0
BOTTOM_Z = -25.0

TUBE_ID = 25.4
TUBE_OD = 48.0

# -------------------------------------------------------------------------
# Magnet positions
# -------------------------------------------------------------------------

magnet_x = orientations[
    "x_mm"
].to_numpy(dtype=float)

magnet_y = orientations[
    "y_mm"
].to_numpy(dtype=float)

magnet_z = orientations[
    "z_mm"
].to_numpy(dtype=float)

layers = orientations[
    "layer"
].to_numpy()

azimuths = orientations[
    "azimuth_deg"
].to_numpy(dtype=float)


# -------------------------------------------------------------------------
# Dipole orientations
# -------------------------------------------------------------------------

theta = np.radians(
    orientations[
        "theta_deg"
    ].to_numpy(dtype=float)
)

phi = np.radians(
    orientations[
        "phi_deg"
    ].to_numpy(dtype=float)
)


dipole_x = (
    np.sin(theta)
    * np.cos(phi)
)

dipole_y = (
    np.sin(theta)
    * np.sin(phi)
)

dipole_z = np.cos(theta)


# -------------------------------------------------------------------------
# Create figure
# -------------------------------------------------------------------------

fig = plt.figure(
    figsize=(12, 10)
)

ax = fig.add_subplot(
    111,
    projection="3d"
)


# -------------------------------------------------------------------------
# Draw tube reference rings
# -------------------------------------------------------------------------

circle = np.linspace(
    0,
    2 * np.pi,
    200
)


outer_r = TUBE_OD / 2.0

outer_x = (
    outer_r
    * np.cos(circle)
)

outer_y = (
    outer_r
    * np.sin(circle)
)


ax.plot(
    outer_x,
    outer_y,
    np.full_like(
        circle,
        TOP_Z,
    ),
    linestyle="--",
    linewidth=1,
    alpha=0.35,
)


ax.plot(
    outer_x,
    outer_y,
    np.full_like(
        circle,
        BOTTOM_Z,
    ),
    linestyle="--",
    linewidth=1,
    alpha=0.35,
)


# -------------------------------------------------------------------------
# Inner diameter
# -------------------------------------------------------------------------

inner_r = TUBE_ID / 2.0

inner_x = (
    inner_r
    * np.cos(circle)
)

inner_y = (
    inner_r
    * np.sin(circle)
)


ax.plot(
    inner_x,
    inner_y,
    np.full_like(
        circle,
        TOP_Z,
    ),
    linestyle="--",
    linewidth=1,
    alpha=0.35,
)


ax.plot(
    inner_x,
    inner_y,
    np.full_like(
        circle,
        BOTTOM_Z,
    ),
    linestyle="--",
    linewidth=1,
    alpha=0.35,
)


# -------------------------------------------------------------------------
# Draw ACTUAL magnet ring locations
# -------------------------------------------------------------------------
#
# IMPORTANT:
# This optimizer uses 4 magnets/layer:
#
#   45°, 135°, 225°, 315°
#
# Do NOT use the old 6-magnet 60° ring here.
#

unique_azimuths = np.sort(
    np.unique(azimuths)
)


ring_x = (
    RING_RADIUS
    * np.cos(
        np.radians(
            unique_azimuths
        )
    )
)

ring_y = (
    RING_RADIUS
    * np.sin(
        np.radians(
            unique_azimuths
        )
    )
)


ax.plot(
    ring_x,
    ring_y,
    np.full_like(
        ring_x,
        TOP_Z,
    ),
    linestyle=":",
    linewidth=1.5,
    color=TOP_COLOR,
    alpha=0.65,
)


ax.plot(
    ring_x,
    ring_y,
    np.full_like(
        ring_x,
        BOTTOM_Z,
    ),
    linestyle=":",
    linewidth=1.5,
    color=BOTTOM_COLOR,
    alpha=0.65,
)


# -------------------------------------------------------------------------
# Plot sensor
# -------------------------------------------------------------------------

ax.scatter(
    [SENSOR_X],
    [SENSOR_Y],
    [SENSOR_Z],
    s=250,
    marker="*",
    color="black",
    label="3-axis magnetic sensor",
    zorder=10,
)


ax.text(
    SENSOR_X,
    SENSOR_Y,
    SENSOR_Z,
    "  SENSOR",
    fontsize=10,
)


# -------------------------------------------------------------------------
# Plot magnets and dipole arrows
# -------------------------------------------------------------------------

top_label_used = False
bottom_label_used = False


for i in range(
    len(magnet_x)
):

    layer = str(
        layers[i]
    ).lower()

    color = layer_color(
        layer
    )


    if layer == "top":

        label = (
            "Above deformation / top layer"
            if not top_label_used
            else None
        )

        top_label_used = True

    else:

        label = (
            "Below deformation / bottom layer"
            if not bottom_label_used
            else None
        )

        bottom_label_used = True


    # Magnet center
    ax.scatter(
        [magnet_x[i]],
        [magnet_y[i]],
        [magnet_z[i]],
        s=120,
        marker="o",
        color=color,
        zorder=5,
        label=label,
    )


    # Dipole direction
    arrow_length = 8.0


    ax.quiver(
        magnet_x[i],
        magnet_y[i],
        magnet_z[i],
        dipole_x[i],
        dipole_y[i],
        dipole_z[i],
        length=arrow_length,
        normalize=True,
        arrow_length_ratio=0.20,
        linewidth=2,
        color=color,
    )


    # Label
    ax.text(
        magnet_x[i],
        magnet_y[i],
        magnet_z[i],
        f"  {layer} "
        f"{int(azimuths[i])}°",
        fontsize=8,
        color=color,
    )


# -------------------------------------------------------------------------
# Draw sensor-to-magnet lines
# -------------------------------------------------------------------------

for i in range(
    len(magnet_x)
):

    color = layer_color(
        layers[i]
    )


    ax.plot(
        [
            SENSOR_X,
            magnet_x[i],
        ],
        [
            SENSOR_Y,
            magnet_y[i],
        ],
        [
            SENSOR_Z,
            magnet_z[i],
        ],
        linestyle=":",
        linewidth=0.7,
        color=color,
        alpha=0.25,
    )


# -------------------------------------------------------------------------
# Draw z = 0 sensor plane
# -------------------------------------------------------------------------

plane_r = outer_r


plane_x = np.linspace(
    -plane_r,
    plane_r,
    20
)

plane_y = np.linspace(
    -plane_r,
    plane_r,
    20
)


PX, PY = np.meshgrid(
    plane_x,
    plane_y
)

PZ = np.zeros_like(
    PX
)


ax.plot_surface(
    PX,
    PY,
    PZ,
    alpha=0.04,
    linewidth=0,
)


# -------------------------------------------------------------------------
# Coordinate axes
# -------------------------------------------------------------------------

axis_length = 30.0


ax.quiver(
    SENSOR_X,
    SENSOR_Y,
    SENSOR_Z,
    axis_length,
    0,
    0,
    linewidth=1.5,
    color="black",
)


ax.quiver(
    SENSOR_X,
    SENSOR_Y,
    SENSOR_Z,
    0,
    axis_length,
    0,
    linewidth=1.5,
    color="black",
)


ax.quiver(
    SENSOR_X,
    SENSOR_Y,
    SENSOR_Z,
    0,
    0,
    axis_length,
    linewidth=1.5,
    color="black",
)


ax.text(
    SENSOR_X + axis_length,
    SENSOR_Y,
    SENSOR_Z,
    "X",
)


ax.text(
    SENSOR_X,
    SENSOR_Y + axis_length,
    SENSOR_Z,
    "Y",
)


ax.text(
    SENSOR_X,
    SENSOR_Y,
    SENSOR_Z + axis_length,
    "Z",
)


# -------------------------------------------------------------------------
# Labels / limits
# -------------------------------------------------------------------------

ax.set_xlabel(
    "X (mm)"
)

ax.set_ylabel(
    "Y (mm)"
)

ax.set_zlabel(
    "Z (mm)"
)


ax.set_title(
    "Physical Magnet Geometry and Optimized Dipole Orientations"
)


ax.set_xlim(
    SENSOR_X - 35,
    SENSOR_X + 35
)

ax.set_ylim(
    -35,
    35
)

ax.set_zlim(
    -35,
    35
)


ax.set_box_aspect(
    [70, 70, 70]
)


ax.legend(
    fontsize=8,
)


plt.tight_layout()


plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "visual_physical_magnet_geometry.png",
    ),
    dpi=300,
)


plt.show()


# =============================================================================
# FINAL SUMMARY
# =============================================================================

print()
print("=" * 80)
print("VISUALIZATION COMPLETE")
print("=" * 80)

print()
print("Color convention:")
print(
    f"  TEAL   = above deformation / top layer"
)

print(
    f"  PURPLE = below deformation / bottom layer"
)

print()
print("Generated:")

for filename in [
    "visual_target_vs_actual_directions.png",
    "visual_direction_error.png",
    "visual_response_magnitude.png",
    "visual_response_vectors_3d.png",
    "visual_magnet_orientations.png",
    "visual_physical_magnet_geometry.png",
    "visualization_event_summary.csv",
]:

    print(
        "  "
        + os.path.join(
            RESULTS_DIR,
            filename,
        )
    )

print()
print("Done.")