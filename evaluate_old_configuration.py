import numpy as np
import magpylib as magpy


# ============================================================
# CONFIGURATION
# ============================================================

# Sensor
X_S = 1.5
Y_S = 2.0
SENSOR = np.array([X_S, Y_S, 0.0])

# Magnet geometry
N_MAGNETS = 6
RING_RADIUS_MM = 9.0

# Equal-distance configuration
TARGET_R = 15.2291

# Magnet
MAGNET_DIAMETER = 5.0
MAGNET_HEIGHT = 4.5

# Remanence / polarization
BR_MT = 1195.0

# Contact perturbation model
MAX_DISPLACEMENT_MM = 5.0
MAX_ROTATION_DEG = 45.0


# ============================================================
# MAGNET POSITIONS
# ============================================================

azimuths_deg = np.array([0, 60, 120, 180, 240, 300])
azimuths = np.radians(azimuths_deg)

x = RING_RADIUS_MM * np.cos(azimuths)
y = RING_RADIUS_MM * np.sin(azimuths)

horizontal_distance_sq = (
    (x - X_S)**2 +
    (y - Y_S)**2
)

z_mag = np.sqrt(
    TARGET_R**2 - horizontal_distance_sq
)

z_top = +z_mag
z_bottom = -z_mag

top_positions = np.column_stack((x, y, z_top))
bottom_positions = np.column_stack((x, y, z_bottom))


# ============================================================
# OLD DIPOLE CONFIGURATION
# ============================================================
#
# TOP:
#   all dipoles point +Z
#
# BOTTOM:
#   dipoles point radially outward in XY plane
#
# ============================================================

top_orientations = {}

bottom_orientations = {}

for i, az in enumerate(azimuths_deg):

    label = f"az{az}"

    # Top: +Z
    top_orientations[label] = (0.0, 0.0)

    # Bottom: radial outward
    #
    # theta = 90 deg -> entirely in XY plane
    # phi = magnet's azimuth
    bottom_orientations[label] = (0.0, 0.0)


# ============================================================
# VECTOR UTILITIES
# ============================================================

def unit_vector(theta_deg, phi_deg):
    theta = np.radians(theta_deg)
    phi = np.radians(phi_deg)

    return np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta)
    ])


def tangent_frame(theta_deg, phi_deg):
    theta = np.radians(theta_deg)
    phi = np.radians(phi_deg)

    e_theta = np.array([
        np.cos(theta) * np.cos(phi),
        np.cos(theta) * np.sin(phi),
        -np.sin(theta)
    ])

    e_phi = np.array([
        -np.sin(phi),
        np.cos(phi),
        0.0
    ])

    return e_theta, e_phi


def radial_inward_direction(position):
    rxy = np.array([position[0], position[1]])

    n = np.linalg.norm(rxy)

    if n < 1e-9:
        return np.zeros(3)

    return np.array([
        -rxy[0] / n,
        -rxy[1] / n,
        0.0
    ])


# ============================================================
# MAGNET CREATION
# ============================================================

def make_magnet(position, theta_deg, phi_deg,
                 extra_rotations=None):

    src = magpy.magnet.Cylinder(
        polarization=(0.0, 0.0, BR_MT / 1000.0),
        dimension=(MAGNET_DIAMETER, MAGNET_HEIGHT),
        position=tuple(position),
    )

    # Rotate local +Z into desired dipole direction
    if theta_deg != 0.0:

        phi_rad = np.radians(phi_deg)

        rot_axis = np.array([
            -np.sin(phi_rad),
            np.cos(phi_rad),
            0.0
        ])

        src.rotate_from_angax(
            theta_deg,
            axis=rot_axis,
            anchor=None
        )

    # Apply contact-induced rotation
    if extra_rotations:

        for angle_deg, axis in extra_rotations:

            src.rotate_from_angax(
                angle_deg,
                axis=axis,
                anchor=None
            )

    return src


# ============================================================
# CONTACT RESPONSE VECTORS
# ============================================================

def contact_response_vectors(
    position,
    theta_deg,
    phi_deg
):

    e_theta, e_phi = tangent_frame(
        theta_deg,
        phi_deg
    )

    # Nominal magnet
    src0 = make_magnet(
        position,
        theta_deg,
        phi_deg
    )

    b0 = np.asarray(
        magpy.getB(src0, SENSOR),
        dtype=float
    )

    # Inward displacement
    disp = (
        MAX_DISPLACEMENT_MM *
        radial_inward_direction(position)
    )

    def delta(pos, extra_rot):

        src = make_magnet(
            pos,
            theta_deg,
            phi_deg,
            extra_rotations=extra_rot
        )

        b = np.asarray(
            magpy.getB(src, SENSOR),
            dtype=float
        )

        return b - b0

    return {

        "translate":
            delta(position + disp, None),

        "rot+":
            delta(
                position,
                [(MAX_ROTATION_DEG, e_phi)]
            ),

        "rot-":
            delta(
                position,
                [(-MAX_ROTATION_DEG, e_phi)]
            ),

        "combo+":
            delta(
                position + disp,
                [(MAX_ROTATION_DEG, e_phi)]
            ),

        "combo-":
            delta(
                position + disp,
                [(-MAX_ROTATION_DEG, e_phi)]
            ),
    }


# ============================================================
# BUILD ALL CONTACT GENERATORS
# ============================================================

def build_generators(
    positions,
    orientations
):

    labels = [
        f"az{az}"
        for az in azimuths_deg
    ]

    singles = {}

    for i, label in enumerate(labels):

        singles[label] = contact_response_vectors(
            positions[i],
            *orientations[label]
        )

    generators = {}

    # Single-magnet events
    for label in labels:

        for mode, vec in singles[label].items():

            generators[
                f"{label}:{mode}"
            ] = vec

    # Adjoining-pair events
    pair_modes = [
        "translate",
        "combo+",
        "combo-"
    ]

    for i in range(N_MAGNETS):

        label1 = labels[i]
        label2 = labels[
            (i + 1) % N_MAGNETS
        ]

        for mode in pair_modes:

            generators[
                f"{label1}+{label2}:{mode}"
            ] = (
                singles[label1][mode] +
                singles[label2][mode]
            )

    return generators


# ============================================================
# ANGULAR SEPARATION
# ============================================================

def angle_deg(u, v):

    denominator = (
        np.linalg.norm(u) *
        np.linalg.norm(v)
    )

    if denominator < 1e-15:
        return np.nan

    cosine = np.dot(u, v) / denominator

    return np.degrees(
        np.arccos(
            np.clip(cosine, -1.0, 1.0)
        )
    )


def worst_case_separation(
    gens_top,
    gens_bottom
):

    worst = 180.0
    worst_pair = None

    for key_top, vec_top in gens_top.items():

        for key_bottom, vec_bottom in gens_bottom.items():

            angle = angle_deg(
                vec_top,
                vec_bottom
            )

            # Treat vectors pointing in opposite directions
            # as equally confusable.
            separation = min(
                angle,
                180.0 - angle
            )

            if separation < worst:

                worst = separation

                worst_pair = (
                    key_top,
                    key_bottom,
                    angle
                )

    return worst, worst_pair


# ============================================================
# RUN EVALUATION
# ============================================================

top_generators = build_generators(
    top_positions,
    top_orientations
)

bottom_generators = build_generators(
    bottom_positions,
    bottom_orientations
)

worst_case_deg, worst_pair = (
    worst_case_separation(
        top_generators,
        bottom_generators
    )
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("=" * 65)
print("OLD DIPOLE CONFIGURATION EVALUATION")
print("=" * 65)

print()

print(f"Sensor:            {tuple(SENSOR)}")
print(f"Target distance:   {TARGET_R:.4f} mm")
print(f"Magnet shape:      cylinder")
print(
    f"Magnet dimensions: "
    f"{MAGNET_DIAMETER} x {MAGNET_HEIGHT} mm"
)

print()

print("Contact model:")
print(
    f"  Displacement: {MAX_DISPLACEMENT_MM} mm"
)
print(
    f"  Rotation:     {MAX_ROTATION_DEG} deg"
)

print()

print("TOP configuration:")
print("  All dipoles: +Z")

for label in top_orientations:
    print(
        f"  {label}: "
        f"theta={top_orientations[label][0]:.1f}, "
        f"phi={top_orientations[label][1]:.1f}"
    )

print()

print("BOTTOM configuration:")
print("  Dipoles: radial outward in XY plane")

for label in bottom_orientations:
    print(
        f"  {label}: "
        f"theta={bottom_orientations[label][0]:.1f}, "
        f"phi={bottom_orientations[label][1]:.1f}"
    )

print()
print("-" * 65)

print(
    f"Worst-case separation: "
    f"{worst_case_deg:.3f} deg"
)

print(
    "Most confusable generator pair:"
)

print(
    f"  TOP:    {worst_pair[0]}"
)

print(
    f"  BOTTOM: {worst_pair[1]}"
)

print(
    f"  Raw angle: {worst_pair[2]:.3f} deg"
)

print()
print("=" * 65)