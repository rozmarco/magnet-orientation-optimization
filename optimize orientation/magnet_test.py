#!/usr/bin/env python3

"""
Gaussian deformation model for above-vs-below magnetic discrimination.

============================================================

PURPOSE
============================================================

Analyze whether magnetic sensing can distinguish contact/deformation
occurring in a deformable subsegment ABOVE vs BELOW a sensor.

The sensor is located at:

    (0, 0, 0)

Two corresponding magnet rings are used:

    upper: z = +Z
    lower: z = -Z

A contact produces a localized Gaussian deformation along the
deformable structure.

The deformation affects multiple nearby magnets, with the largest
effect near the contact center.

The code allows:

    - x displacement
    - y displacement
    - z displacement
    - magnet rotation
    - arbitrary dipole orientation
    - arbitrary contact location
    - arbitrary Gaussian width
    - arbitrary deformation magnitude

The upper and lower contacts are separate experiments.

Only the contacted subsegment is perturbed.

============================================================
"""

import numpy as np
import matplotlib.pyplot as plt

from scipy.spatial import cKDTree


# ============================================================
# USER PARAMETERS
# ============================================================

MU0_OVER_4PI = 1e-7


# ============================================================
# SENSOR
# ============================================================

SENSOR_POSITION = np.array([
    0.0,
    0.0,
    0.0
])


# ============================================================
# MAGNET GEOMETRY
# ============================================================

# Number of magnets in each deformable subsegment

N_MAGNETS = 9


# Distance between neighboring magnets along the structure

MAGNET_SPACING_MM = 3.0


# Radius of the magnet ring around the center axis

RING_RADIUS_MM = 5.0


# Distance from sensor to the center of each subsegment

Z_MAGNET_MM = 15.0


# ============================================================
# DIPOLE MOMENT
# ============================================================

# Absolute value is not important for the normalized
# discrimination analysis.

DIPOLE_MOMENT = 1.0


# ============================================================
# MAGNET ORIENTATION
# ============================================================

# The code sweeps the orientation over the entire sphere.
#
# theta:
#   0 deg   = +z
#   90 deg  = xy plane
#   180 deg = -z
#
# phi:
#   0 deg   = +x
#   90 deg  = +y


N_THETA = 19
N_PHI = 36


# ============================================================
# GAUSSIAN CONTACT MODEL
# ============================================================

# Contact magnitude.

# Think of this as the maximum radial displacement of
# the magnet closest to the contact.

CONTACT_AMPLITUDE_MM = 1.0


# Gaussian width along the subsegment.

GAUSSIAN_SIGMA_MM = 4.0


# Contact locations to test.
#
# These are positions along the subsegment.

CONTACT_LOCATIONS_MM = np.linspace(
    -10.0,
    10.0,
    9
)


# ============================================================
# DEFORMATION DIRECTION
# ============================================================

# Radial deformation:
#
# The magnet moves inward toward the central axis.
#
# The radial direction is calculated individually for each magnet.

INCLUDE_RADIAL_DISPLACEMENT = True


# Axial deformation.
#
# This scales the radial Gaussian displacement into a z displacement.
#
# Example:
#
#     Z_DISPLACEMENT_RATIO = 0.2
#
# means maximum z displacement is 20% of maximum radial displacement.

INCLUDE_Z_DISPLACEMENT = True

Z_DISPLACEMENT_RATIO = 0.20


# ============================================================
# ROTATION MODEL
# ============================================================

INCLUDE_ROTATION = True


# Converts deformation gradient into rotation.
#
# Units:
#
#     rotation [rad]
#     displacement gradient is dimensionless
#
# This coefficient is therefore dimensionless.

ROTATION_GAIN = 1.0


# Rotation axis.
#
# Example:
#
#     [0, 1, 0]
#
# means deformation gradient produces rotation about y.

ROTATION_AXIS = np.array([
    0.0,
    1.0,
    0.0
])


# ============================================================
# NUMERICAL PARAMETERS
# ============================================================

# Sensor tolerance.
#
# Two magnetic changes closer than this are considered
# indistinguishable.

B_TOLERANCE = 1e-8


# ============================================================
# VECTOR UTILITIES
# ============================================================

def skew(v):

    x, y, z = v

    return np.array([
        [0.0, -z, y],
        [z, 0.0, -x],
        [-y, x, 0.0]
    ])


def rotation_matrix_from_rotvec(rotvec):

    angle = np.linalg.norm(rotvec)

    if angle < 1e-12:
        return np.eye(3)

    axis = rotvec / angle

    K = skew(axis)

    return (
        np.eye(3)
        + np.sin(angle) * K
        + (1.0 - np.cos(angle)) * (K @ K)
    )


# ============================================================
# DIPLOE ORIENTATION
# ============================================================

def dipole_from_spherical(theta_deg, phi_deg):

    theta = np.deg2rad(theta_deg)
    phi = np.deg2rad(phi_deg)

    return DIPOLE_MOMENT * np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta)
    ])


# ============================================================
# DIPOLE FIELD
# ============================================================

def dipole_field(
    sensor_position,
    magnet_position,
    dipole_moment
):

    r = sensor_position - magnet_position

    distance = np.linalg.norm(r)

    if distance < 1e-12:
        raise ValueError(
            "Magnet and sensor cannot occupy same position."
        )

    return MU0_OVER_4PI * (
        3.0
        * r
        * np.dot(dipole_moment, r)
        / distance**5
        -
        dipole_moment
        / distance**3
    )


# ============================================================
# MAGNET POSITIONS
# ============================================================

def create_magnet_ring(z_position):

    """
    Create magnets distributed along a ring-shaped
    deformable structure.

    Each axial position gets one magnet.

    For each magnet:

        position = (x, y, z)

    where x,y lie on a circular ring.
    """

    positions = []

    # Axial positions

    s_values = (
        np.arange(N_MAGNETS)
        - (N_MAGNETS - 1) / 2
    ) * MAGNET_SPACING_MM

    # Give every magnet a fixed angular position
    # around the ring.

    ring_angles = np.linspace(
        0.0,
        2.0 * np.pi,
        N_MAGNETS,
        endpoint=False
    )

    for s, angle in zip(
        s_values,
        ring_angles
    ):

        x = RING_RADIUS_MM * np.cos(angle)
        y = RING_RADIUS_MM * np.sin(angle)

        positions.append([
            x,
            y,
            z_position + s
        ])

    return np.array(positions), s_values


# ============================================================
# GAUSSIAN DEFORMATION
# ============================================================

def gaussian_deformation(
    s,
    contact_location
):

    """
    Gaussian displacement amplitude.

        u(s)
        =
        A exp[-(s-sc)^2/(2 sigma^2)]
    """

    return (
        CONTACT_AMPLITUDE_MM
        *
        np.exp(
            -(s - contact_location)**2
            /
            (2.0 * GAUSSIAN_SIGMA_MM**2)
        )
    )


def gaussian_gradient(
    s,
    contact_location
):

    """
    Derivative of Gaussian deformation:

        du/ds
        =
        -(s-sc)/sigma^2 * u
    """

    u = gaussian_deformation(
        s,
        contact_location
    )

    return (
        -(s - contact_location)
        /
        GAUSSIAN_SIGMA_MM**2
        *
        u
    )


# ============================================================
# MAGNET PERTURBATIONS
# ============================================================

def calculate_magnet_perturbations(
    positions,
    s_values,
    contact_location
):

    """
    Calculate position and orientation perturbation
    for every magnet.

    Returns:

        displacement [N x 3]
        rotation_vectors [N x 3]
    """

    displacement = np.zeros_like(
        positions
    )

    rotation_vectors = np.zeros_like(
        positions
    )

    for i, (position, s) in enumerate(
        zip(positions, s_values)
    ):

        # --------------------------------------------
        # Gaussian displacement magnitude
        # --------------------------------------------

        u = gaussian_deformation(
            s,
            contact_location
        )

        # --------------------------------------------
        # Radial inward direction
        # --------------------------------------------

        radial_xy = np.array([
            position[0],
            position[1],
            0.0
        ])

        radial_norm = np.linalg.norm(
            radial_xy
        )

        if radial_norm > 1e-12:

            radial_direction = (
                radial_xy / radial_norm
            )

        else:

            radial_direction = np.array([
                1.0,
                0.0,
                0.0
            ])

        # Inward = negative radial direction

        if INCLUDE_RADIAL_DISPLACEMENT:

            displacement[i] += (
                -u * radial_direction
            )

        # --------------------------------------------
        # Axial displacement
        # --------------------------------------------

        if INCLUDE_Z_DISPLACEMENT:

            displacement[i, 2] += (
                Z_DISPLACEMENT_RATIO * u
            )

        # --------------------------------------------
        # Rotation
        # --------------------------------------------

        if INCLUDE_ROTATION:

            du_ds = gaussian_gradient(
                s,
                contact_location
            )

            rotation_magnitude = (
                ROTATION_GAIN * du_ds
            )

            axis = ROTATION_AXIS.copy()

            axis_norm = np.linalg.norm(axis)

            if axis_norm > 1e-12:

                axis /= axis_norm

            rotation_vectors[i] = (
                rotation_magnitude * axis
            )

    return displacement, rotation_vectors


# ============================================================
# CALCULATE RESPONSE OF ONE MAGNET
# ============================================================

def perturbed_magnet_field(
    nominal_position,
    nominal_dipole,
    displacement,
    rotation_vector
):

    """
    Apply perturbation and calculate new magnetic field.
    """

    new_position = (
        nominal_position
        + displacement
    )

    R = rotation_matrix_from_rotvec(
        rotation_vector
    )

    new_dipole = R @ nominal_dipole

    return dipole_field(
        SENSOR_POSITION,
        new_position,
        new_dipole
    )


# ============================================================
# TOTAL SENSOR RESPONSE
# ============================================================

def calculate_total_delta_B(
    nominal_positions,
    nominal_dipoles,
    displacements,
    rotations
):

    """
    Calculate total sensor-field change caused by
    all perturbed magnets.
    """

    B_nominal = np.zeros(3)
    B_perturbed = np.zeros(3)

    for i in range(
        len(nominal_positions)
    ):

        position = nominal_positions[i]

        dipole = nominal_dipoles[i]

        # Nominal field

        B_nominal += dipole_field(
            SENSOR_POSITION,
            position,
            dipole
        )

        # Perturbed field

        B_perturbed += perturbed_magnet_field(
            position,
            dipole,
            displacements[i],
            rotations[i]
        )

    return B_perturbed - B_nominal


# ============================================================
# ONE CONTACT EXPERIMENT
# ============================================================

def simulate_contact(
    z_sign,
    theta_deg,
    phi_deg,
    contact_location
):

    """
    Simulate one contact experiment.

    z_sign:

        +1 -> upper subsegment
        -1 -> lower subsegment

    Only that subsegment is perturbed.

    The other subsegment is assumed sufficiently far away
    that it remains nominal.
    """

    z = z_sign * Z_MAGNET_MM

    positions, s_values = create_magnet_ring(
        z
    )

    dipole = dipole_from_spherical(
        theta_deg,
        phi_deg
    )

    # Same magnet orientation for every magnet
    # in this initial analysis.

    dipoles = np.tile(
        dipole,
        (N_MAGNETS, 1)
    )

    # Calculate Gaussian deformation

    displacements, rotations = (
        calculate_magnet_perturbations(
            positions,
            s_values,
            contact_location
        )
    )

    # Total response

    delta_B = calculate_total_delta_B(
        positions,
        dipoles,
        displacements,
        rotations
    )

    return delta_B, displacements, rotations


# ============================================================
# RESPONSE SET
# ============================================================

def generate_response_set(
    theta_deg,
    phi_deg
):

    """
    Generate all sensor responses for:

        +z contacts
        -z contacts

    across all contact locations.
    """

    responses_plus = []

    responses_minus = []

    metadata_plus = []

    metadata_minus = []

    for contact_location in (
        CONTACT_LOCATIONS_MM
    ):

        # +z

        delta_B_plus, dp_plus, da_plus = (
            simulate_contact(
                +1,
                theta_deg,
                phi_deg,
                contact_location
            )
        )

        responses_plus.append(
            delta_B_plus
        )

        metadata_plus.append({
            "contact_location": contact_location,
            "displacement": dp_plus,
            "rotation": da_plus
        })

        # -z

        delta_B_minus, dp_minus, da_minus = (
            simulate_contact(
                -1,
                theta_deg,
                phi_deg,
                contact_location
            )
        )

        responses_minus.append(
            delta_B_minus
        )

        metadata_minus.append({
            "contact_location": contact_location,
            "displacement": dp_minus,
            "rotation": da_minus
        })

    return (
        np.array(responses_plus),
        np.array(responses_minus),
        metadata_plus,
        metadata_minus
    )


# ============================================================
# CROSS-CLASS AMBIGUITY
# ============================================================

def calculate_ambiguity(
    responses_plus,
    responses_minus
):

    """
    Find closest +z / -z response pair.
    """

    tree = cKDTree(
        responses_minus
    )

    distances, indices = tree.query(
        responses_plus,
        k=1
    )

    min_index = np.argmin(
        distances
    )

    return (
        distances[min_index],
        min_index,
        indices[min_index],
        distances
    )


# ============================================================
# ORIENTATION SWEEP
# ============================================================

def orientation_sweep():

    """
    Sweep full spherical orientation space.

    For each orientation:

        1. Generate +z responses
        2. Generate -z responses
        3. Find minimum cross-class distance

    Returns:

        theta_grid
        phi_grid
        minimum_distance
    """

    theta_values = np.linspace(
        0.0,
        180.0,
        N_THETA
    )

    phi_values = np.linspace(
        0.0,
        360.0,
        N_PHI,
        endpoint=False
    )

    minimum_distance = np.zeros(
        (N_THETA, N_PHI)
    )

    print("\nStarting orientation sweep...")

    for i, theta in enumerate(
        theta_values
    ):

        print(
            f"  theta = {theta:.1f} deg "
            f"({i+1}/{len(theta_values)})"
        )

        for j, phi in enumerate(
            phi_values
        ):

            responses_plus, responses_minus, _, _ = (
                generate_response_set(
                    theta,
                    phi
                )
            )

            d_min, _, _, _ = (
                calculate_ambiguity(
                    responses_plus,
                    responses_minus
                )
            )

            minimum_distance[i, j] = d_min

    return (
        theta_values,
        phi_values,
        minimum_distance
    )


# ============================================================
# FIND BEST / WORST ORIENTATIONS
# ============================================================

def report_orientation_results(
    theta_values,
    phi_values,
    minimum_distance
):

    best_index = np.unravel_index(
        np.argmax(minimum_distance),
        minimum_distance.shape
    )

    worst_index = np.unravel_index(
        np.argmin(minimum_distance),
        minimum_distance.shape
    )

    best_theta = theta_values[
        best_index[0]
    ]

    best_phi = phi_values[
        best_index[1]
    ]

    worst_theta = theta_values[
        worst_index[0]
    ]

    worst_phi = phi_values[
        worst_index[1]
    ]

    print("\n")
    print("=" * 70)
    print("ORIENTATION OPTIMIZATION RESULT")
    print("=" * 70)

    print("\nBEST ORIENTATION")
    print(
        f"theta = {best_theta:.2f} deg"
    )
    print(
        f"phi   = {best_phi:.2f} deg"
    )
    print(
        f"minimum cross-class separation = "
        f"{minimum_distance[best_index]:.6e}"
    )

    print("\nWORST ORIENTATION")
    print(
        f"theta = {worst_theta:.2f} deg"
    )
    print(
        f"phi   = {worst_phi:.2f} deg"
    )
    print(
        f"minimum cross-class separation = "
        f"{minimum_distance[worst_index]:.6e}"
    )

    return (
        best_theta,
        best_phi,
        worst_theta,
        worst_phi
    )


# ============================================================
# PLOT SPHERICAL ORIENTATION MAP
# ============================================================

def plot_orientation_map(
    theta_values,
    phi_values,
    minimum_distance
):

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    # Log scale is useful because separations can span
    # many orders of magnitude.

    safe_values = np.maximum(
        minimum_distance,
        1e-30
    )

    image = ax.imshow(
        np.log10(safe_values),
        extent=[
            phi_values[0],
            phi_values[-1],
            theta_values[-1],
            theta_values[0]
        ],
        aspect="auto"
    )

    ax.set_xlabel(
        r"$\phi$ (deg)"
    )

    ax.set_ylabel(
        r"$\theta$ (deg)"
    )

    ax.set_title(
        "Minimum +z / -z magnetic-response separation"
    )

    cbar = fig.colorbar(
        image,
        ax=ax
    )

    cbar.set_label(
        r"$\log_{10}(d_{\min})$"
    )

    plt.tight_layout()

    plt.show()


# ============================================================
# PLOT RESPONSE CLOUDS
# ============================================================

def plot_response_clouds(
    responses_plus,
    responses_minus,
    theta,
    phi
):

    fig = plt.figure(
        figsize=(9, 8)
    )

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    ax.scatter(
        responses_plus[:, 0],
        responses_plus[:, 1],
        responses_plus[:, 2],
        s=50,
        alpha=0.7,
        label="+z contact"
    )

    ax.scatter(
        responses_minus[:, 0],
        responses_minus[:, 1],
        responses_minus[:, 2],
        s=50,
        alpha=0.7,
        label="-z contact"
    )

    ax.set_xlabel(
        r"$\Delta B_x$"
    )

    ax.set_ylabel(
        r"$\Delta B_y$"
    )

    ax.set_zlabel(
        r"$\Delta B_z$"
    )

    ax.set_title(
        f"Magnetic response space\n"
        f"theta={theta:.1f}°, phi={phi:.1f}°"
    )

    ax.legend()

    plt.tight_layout()

    plt.show()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("GAUSSIAN CONTACT ABOVE / BELOW DISCRIMINATION")
    print("=" * 70)

    print("\nGeometry:")
    print(
        f"  Ring radius = "
        f"{RING_RADIUS_MM} mm"
    )

    print(
        f"  Upper ring = "
        f"+{Z_MAGNET_MM} mm"
    )

    print(
        f"  Lower ring = "
        f"-{Z_MAGNET_MM} mm"
    )

    print(
        f"  Number of magnets = "
        f"{N_MAGNETS}"
    )

    print("\nGaussian deformation:")
    print(
        f"  amplitude = "
        f"{CONTACT_AMPLITUDE_MM} mm"
    )

    print(
        f"  sigma = "
        f"{GAUSSIAN_SIGMA_MM} mm"
    )

    print(
        f"  z displacement ratio = "
        f"{Z_DISPLACEMENT_RATIO}"
    )

    print(
        f"  rotation gain = "
        f"{ROTATION_GAIN}"
    )

    # --------------------------------------------------------
    # Orientation sweep
    # --------------------------------------------------------

    (
        theta_values,
        phi_values,
        minimum_distance
    ) = orientation_sweep()

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    (
        best_theta,
        best_phi,
        worst_theta,
        worst_phi
    ) = report_orientation_results(
        theta_values,
        phi_values,
        minimum_distance
    )

    # --------------------------------------------------------
    # Plot orientation map
    # --------------------------------------------------------

    plot_orientation_map(
        theta_values,
        phi_values,
        minimum_distance
    )

    # --------------------------------------------------------
    # Best orientation response clouds
    # --------------------------------------------------------

    (
        responses_plus,
        responses_minus,
        metadata_plus,
        metadata_minus
    ) = generate_response_set(
        best_theta,
        best_phi
    )

    plot_response_clouds(
        responses_plus,
        responses_minus,
        best_theta,
        best_phi
    )

    # --------------------------------------------------------
    # Worst orientation
    # --------------------------------------------------------

    (
        responses_plus_worst,
        responses_minus_worst,
        metadata_plus_worst,
        metadata_minus_worst
    ) = generate_response_set(
        worst_theta,
        worst_phi
    )

    (
        d_min,
        index_plus,
        index_minus,
        distances
    ) = calculate_ambiguity(
        responses_plus_worst,
        responses_minus_worst
    )

    print("\n")
    print("=" * 70)
    print("MOST AMBIGUOUS CASE")
    print("=" * 70)

    print(
        f"\nOrientation:"
    )

    print(
        f"  theta = {worst_theta:.2f} deg"
    )

    print(
        f"  phi = {worst_phi:.2f} deg"
    )

    print(
        f"\nMinimum separation:"
    )

    print(
        f"  {d_min:.6e}"
    )

    print(
        "\n+z contact:"
    )

    print(
        f"  contact location = "
        f"{CONTACT_LOCATIONS_MM[index_plus]:.3f} mm"
    )

    print(
        "  Delta B = "
        f"{responses_plus_worst[index_plus]}"
    )

    print(
        "\n-z contact:"
    )

    print(
        f"  contact location = "
        f"{CONTACT_LOCATIONS_MM[index_minus]:.3f} mm"
    )

    print(
        "  Delta B = "
        f"{responses_minus_worst[index_minus]}"
    )

    # --------------------------------------------------------
    # Final interpretation
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    if d_min <= B_TOLERANCE:

        print(
            "\nAMBIGUITY FOUND."
        )

        print(
            "At least one sampled upper-contact response "
            "is indistinguishable from a lower-contact "
            "response under the current tolerance."
        )

    else:

        print(
            "\nNO SAMPLED AMBIGUITY."
        )

        print(
            "The sampled +z and -z contact responses "
            "were separated by more than the specified "
            "tolerance."
        )

    print(
        "\nIMPORTANT:"
    )

    print(
        "This is a model-based result."
    )

    print(
        "The usefulness of the conclusion depends on "
        "whether the Gaussian deformation model accurately "
        "represents your physical continuum deformation."
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()