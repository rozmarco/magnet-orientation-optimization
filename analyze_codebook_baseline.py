"""
ANALYZE BASELINE MAGNETIC RESPONSE FOR MEASUREMENT-SPACE CODEBOOK DESIGN

Reads:
    response_sweep_results.csv
    response_sweep_metrics.csv

The goal is NOT to optimize magnet orientations yet.

Instead, this script asks:

    "What structure already exists in measurement space
     for the naive all-+Z magnetization?"

We analyze:
    - response magnitude
    - normalized response direction
    - azimuthal alignment
    - top/bottom separation
    - angular separation between neighboring magnets
    - 3D response-space geometry

Outputs:
    - printed numerical summary
    - codebook_baseline_summary.csv
    - codebook_direction_data.csv
    - several plots
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# CONFIGURATION
# =============================================================================

RESULTS_FILE = "response_sweep_results.csv"
METRICS_FILE = "response_sweep_metrics.csv"

# Conditions we want to inspect.
# Set to None to analyze all conditions.
SELECTED_DISPLACEMENTS = [1.0, 2.0, 3.0, 4.0, 5.0]

SELECTED_TILTS = [0.0, 10.0, 20.0, 30.0, 45.0]

# We will analyze these perturbation modes separately.
MODES = [
    "inward",
    "toward_axis",
    "away_from_axis",
]

# Small number to avoid division by zero.
EPS = 1e-15


# =============================================================================
# VECTOR UTILITIES
# =============================================================================

def normalize_vectors(vectors):
    """
    Normalize Nx3 array of vectors.
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)

    normalized = np.zeros_like(vectors, dtype=float)

    valid = norms[:, 0] > EPS

    normalized[valid] = vectors[valid] / norms[valid]

    return normalized


def angle_between_vectors_deg(a, b):
    """
    Angle between two vectors in degrees.
    """
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)

    if a_norm < EPS or b_norm < EPS:
        return np.nan

    cosine = np.dot(a, b) / (a_norm * b_norm)

    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


def spherical_angles_deg(vectors):
    """
    Convert normalized/3D vectors to:

        azimuth = atan2(By, Bx)
        elevation = atan2(Bz, sqrt(Bx^2 + By^2))

    Returns two arrays in degrees.
    """

    x = vectors[:, 0]
    y = vectors[:, 1]
    z = vectors[:, 2]

    azimuth = np.degrees(np.arctan2(y, x))
    azimuth = (azimuth + 360.0) % 360.0

    radial_xy = np.sqrt(x**2 + y**2)

    elevation = np.degrees(
        np.arctan2(z, radial_xy)
    )

    return azimuth, elevation


# =============================================================================
# LOAD DATA
# =============================================================================

print("=" * 80)
print("BASELINE MEASUREMENT-SPACE / CODEBOOK ANALYSIS")
print("=" * 80)

print()
print("Loading data...")

df = pd.read_csv(RESULTS_FILE)
metrics_df = pd.read_csv(METRICS_FILE)

print(f"Response records: {len(df):,}")
print(f"Metric records:   {len(metrics_df):,}")

print()
print("Columns:")
print(df.columns.tolist())


# =============================================================================
# CREATE VECTOR REPRESENTATION
# =============================================================================

df["response_magnitude"] = np.sqrt(
    df["delta_Bx"]**2
    + df["delta_By"]**2
    + df["delta_Bz"]**2
)

vectors = df[
    ["delta_Bx", "delta_By", "delta_Bz"]
].to_numpy()

unit_vectors = normalize_vectors(vectors)

df["ux"] = unit_vectors[:, 0]
df["uy"] = unit_vectors[:, 1]
df["uz"] = unit_vectors[:, 2]

response_azimuth, response_elevation = spherical_angles_deg(
    unit_vectors
)

df["response_azimuth_deg"] = response_azimuth
df["response_elevation_deg"] = response_elevation


# =============================================================================
# PHYSICAL AZIMUTH BASIS
# =============================================================================

# Physical radial direction of the magnet.
#
# e_r =
#   [cos(phi), sin(phi), 0]
#
# Tangential direction:
#
#   e_phi =
#   [-sin(phi), cos(phi), 0]
#
# Vertical direction:
#
#   e_z =
#   [0, 0, 1]

phi_rad = np.radians(df["azimuth_deg"].to_numpy())

er = np.column_stack([
    np.cos(phi_rad),
    np.sin(phi_rad),
    np.zeros(len(df)),
])

ephi = np.column_stack([
    -np.sin(phi_rad),
    np.cos(phi_rad),
    np.zeros(len(df)),
])

ez = np.column_stack([
    np.zeros(len(df)),
    np.zeros(len(df)),
    np.ones(len(df)),
])


# Project normalized magnetic response onto local physical axes.

df["response_radial"] = np.sum(
    unit_vectors * er,
    axis=1,
)

df["response_tangential"] = np.sum(
    unit_vectors * ephi,
    axis=1,
)

df["response_vertical"] = np.sum(
    unit_vectors * ez,
    axis=1,
)


# Also calculate the same projections using the raw delta-B vector.

df["deltaB_radial"] = np.sum(
    vectors * er,
    axis=1,
)

df["deltaB_tangential"] = np.sum(
    vectors * ephi,
    axis=1,
)

df["deltaB_vertical"] = np.sum(
    vectors * ez,
    axis=1,
)


# =============================================================================
# BASIC SUMMARY
# =============================================================================

print()
print("=" * 80)
print("DATA OVERVIEW")
print("=" * 80)

print()
print("Layers:")
print(df["layer"].value_counts())

print()
print("Modes:")
print(df["mode"].value_counts())

print()
print("Displacements:")
print(sorted(df["displacement_mm"].unique()))

print()
print("Tilts:")
print(sorted(df["tilt_deg"].unique()))


# =============================================================================
# FUNCTION: ANALYZE ONE CONDITION
# =============================================================================

summary_rows = []


def analyze_condition(condition_df):

    displacement = condition_df["displacement_mm"].iloc[0]
    tilt = condition_df["tilt_deg"].iloc[0]
    mode = condition_df["mode"].iloc[0]

    for layer in ["top", "bottom"]:

        layer_df = condition_df[
            condition_df["layer"] == layer
        ].copy()

        if len(layer_df) == 0:
            continue

        # ---------------------------------------------------------
        # Sort by physical azimuth.
        # ---------------------------------------------------------

        layer_df = layer_df.sort_values(
            "azimuth_deg"
        )

        layer_vectors = layer_df[
            ["ux", "uy", "uz"]
        ].to_numpy()

        azimuths = layer_df[
            "azimuth_deg"
        ].to_numpy()

        magnitudes = layer_df[
            "response_magnitude"
        ].to_numpy()

        # ---------------------------------------------------------
        # Neighbor angular separations
        # ---------------------------------------------------------

        neighbor_angles = []

        for i in range(len(layer_vectors)):

            j = (i + 1) % len(layer_vectors)

            angle = angle_between_vectors_deg(
                layer_vectors[i],
                layer_vectors[j],
            )

            neighbor_angles.append(angle)

        neighbor_angles = np.array(
            neighbor_angles
        )

        # ---------------------------------------------------------
        # Opposite-magnet angular separations
        #
        # For 6 magnets:
        #
        # 0 <-> 180
        # 60 <-> 240
        # 120 <-> 300
        # ---------------------------------------------------------

        opposite_angles = []

        n = len(layer_vectors)

        if n >= 4:

            half = n // 2

            for i in range(half):

                j = i + half

                angle = angle_between_vectors_deg(
                    layer_vectors[i],
                    layer_vectors[j],
                )

                opposite_angles.append(angle)

        # ---------------------------------------------------------
        # How much does response direction track physical azimuth?
        #
        # We compare response azimuth to physical azimuth.
        # Because angles wrap around 360 degrees, calculate
        # circular error.
        # ---------------------------------------------------------

        response_az = layer_df[
            "response_azimuth_deg"
        ].to_numpy()

        physical_az = azimuths

        angular_error = np.abs(
            (
                response_az
                - physical_az
                + 180.0
            ) % 360.0
            - 180.0
        )

        # ---------------------------------------------------------
        # Local-coordinate statistics
        # ---------------------------------------------------------

        radial = layer_df[
            "response_radial"
        ].to_numpy()

        tangential = layer_df[
            "response_tangential"
        ].to_numpy()

        vertical = layer_df[
            "response_vertical"
        ].to_numpy()

        summary_rows.append({

            "mode": mode,
            "displacement_mm": displacement,
            "tilt_deg": tilt,
            "layer": layer,

            "mean_response_magnitude":
                np.mean(magnitudes),

            "min_response_magnitude":
                np.min(magnitudes),

            "max_response_magnitude":
                np.max(magnitudes),

            "mean_neighbor_angle_deg":
                np.mean(neighbor_angles),

            "min_neighbor_angle_deg":
                np.min(neighbor_angles),

            "max_neighbor_angle_deg":
                np.max(neighbor_angles),

            "std_neighbor_angle_deg":
                np.std(neighbor_angles),

            "mean_opposite_angle_deg":
                np.mean(opposite_angles)
                if opposite_angles
                else np.nan,

            "min_opposite_angle_deg":
                np.min(opposite_angles)
                if opposite_angles
                else np.nan,

            "mean_azimuth_tracking_error_deg":
                np.mean(angular_error),

            "max_azimuth_tracking_error_deg":
                np.max(angular_error),

            "mean_radial_component":
                np.mean(radial),

            "mean_tangential_component":
                np.mean(tangential),

            "mean_vertical_component":
                np.mean(vertical),

            "std_radial_component":
                np.std(radial),

            "std_tangential_component":
                np.std(tangential),

            "std_vertical_component":
                np.std(vertical),
        })


# =============================================================================
# RUN CONDITION ANALYSIS
# =============================================================================

print()
print("=" * 80)
print("ANALYZING RESPONSE GEOMETRY")
print("=" * 80)

filtered_df = df[
    df["displacement_mm"].isin(
        SELECTED_DISPLACEMENTS
    )
    &
    df["tilt_deg"].isin(
        SELECTED_TILTS
    )
    &
    df["mode"].isin(MODES)
].copy()


group_columns = [
    "mode",
    "displacement_mm",
    "tilt_deg",
]

for _, condition_df in filtered_df.groupby(
    group_columns,
    sort=True,
):

    analyze_condition(condition_df)


summary_df = pd.DataFrame(
    summary_rows
)


# =============================================================================
# PRINT MOST INTERESTING CONDITIONS
# =============================================================================

print()
print("=" * 80)
print("MOST INTERESTING CONDITIONS")
print("=" * 80)


# ---------------------------------------------------------
# Best neighboring separation
# ---------------------------------------------------------

best_neighbor = summary_df.loc[
    summary_df[
        "min_neighbor_angle_deg"
    ].idxmax()
]

print()
print("BEST MINIMUM NEIGHBOR ANGLE")
print("---------------------------")

print(
    f"Mode:          {best_neighbor['mode']}"
)

print(
    f"Displacement:  "
    f"{best_neighbor['displacement_mm']:g} mm"
)

print(
    f"Tilt:          "
    f"{best_neighbor['tilt_deg']:g}°"
)

print(
    f"Layer:         "
    f"{best_neighbor['layer']}"
)

print(
    f"Minimum angle: "
    f"{best_neighbor['min_neighbor_angle_deg']:.3f}°"
)

print(
    f"Mean angle:    "
    f"{best_neighbor['mean_neighbor_angle_deg']:.3f}°"
)


# ---------------------------------------------------------
# Best azimuth tracking
# ---------------------------------------------------------

best_tracking = summary_df.loc[
    summary_df[
        "mean_azimuth_tracking_error_deg"
    ].idxmin()
]

print()
print("BEST AZIMUTHAL TRACKING")
print("-----------------------")

print(
    f"Mode:          {best_tracking['mode']}"
)

print(
    f"Displacement:  "
    f"{best_tracking['displacement_mm']:g} mm"
)

print(
    f"Tilt:          "
    f"{best_tracking['tilt_deg']:g}°"
)

print(
    f"Layer:         "
    f"{best_tracking['layer']}"
)

print(
    f"Mean angular error: "
    f"{best_tracking['mean_azimuth_tracking_error_deg']:.3f}°"
)


# ---------------------------------------------------------
# Highest response magnitude
# ---------------------------------------------------------

best_magnitude = summary_df.loc[
    summary_df[
        "mean_response_magnitude"
    ].idxmax()
]

print()
print("HIGHEST RESPONSE MAGNITUDE")
print("--------------------------")

print(
    f"Mode:          {best_magnitude['mode']}"
)

print(
    f"Displacement:  "
    f"{best_magnitude['displacement_mm']:g} mm"
)

print(
    f"Tilt:          "
    f"{best_magnitude['tilt_deg']:g}°"
)

print(
    f"Layer:         "
    f"{best_magnitude['layer']}"
)

print(
    f"Mean |ΔB|:     "
    f"{best_magnitude['mean_response_magnitude']:.6e}"
)


# =============================================================================
# TOP VS BOTTOM COMPARISON
# =============================================================================

print()
print("=" * 80)
print("TOP VS BOTTOM RESPONSE DIRECTIONS")
print("=" * 80)

top_bottom_rows = []

for mode in MODES:

    for displacement in SELECTED_DISPLACEMENTS:

        for tilt in SELECTED_TILTS:

            condition = filtered_df[
                (filtered_df["mode"] == mode)
                &
                (
                    filtered_df["displacement_mm"]
                    == displacement
                )
                &
                (
                    filtered_df["tilt_deg"]
                    == tilt
                )
            ]

            top = condition[
                condition["layer"] == "top"
            ].sort_values("azimuth_deg")

            bottom = condition[
                condition["layer"] == "bottom"
            ].sort_values("azimuth_deg")

            if len(top) == 0 or len(bottom) == 0:
                continue

            top_vectors = top[
                ["ux", "uy", "uz"]
            ].to_numpy()

            bottom_vectors = bottom[
                ["ux", "uy", "uz"]
            ].to_numpy()

            # Same-azimuth top/bottom angular differences.

            same_az_angles = []

            for i in range(
                min(
                    len(top_vectors),
                    len(bottom_vectors)
                )
            ):

                same_az_angles.append(
                    angle_between_vectors_deg(
                        top_vectors[i],
                        bottom_vectors[i],
                    )
                )

            # Difference in mean vertical response.

            top_mean_z = np.mean(
                top["uz"]
            )

            bottom_mean_z = np.mean(
                bottom["uz"]
            )

            top_bottom_rows.append({

                "mode": mode,
                "displacement_mm": displacement,
                "tilt_deg": tilt,

                "mean_top_bottom_angle_deg":
                    np.mean(same_az_angles),

                "min_top_bottom_angle_deg":
                    np.min(same_az_angles),

                "max_top_bottom_angle_deg":
                    np.max(same_az_angles),

                "top_mean_uz":
                    top_mean_z,

                "bottom_mean_uz":
                    bottom_mean_z,

                "top_bottom_vertical_difference":
                    top_mean_z - bottom_mean_z,
            })


top_bottom_df = pd.DataFrame(
    top_bottom_rows
)

if len(top_bottom_df) > 0:

    best_top_bottom = top_bottom_df.loc[
        top_bottom_df[
            "mean_top_bottom_angle_deg"
        ].idxmax()
    ]

    print()
    print("LARGEST TOP/BOTTOM DIRECTIONAL SEPARATION")
    print("-----------------------------------------")

    print(
        f"Mode:          {best_top_bottom['mode']}"
    )

    print(
        f"Displacement:  "
        f"{best_top_bottom['displacement_mm']:g} mm"
    )

    print(
        f"Tilt:          "
        f"{best_top_bottom['tilt_deg']:g}°"
    )

    print(
        f"Mean angle:    "
        f"{best_top_bottom['mean_top_bottom_angle_deg']:.3f}°"
    )

    print(
        f"Minimum angle: "
        f"{best_top_bottom['min_top_bottom_angle_deg']:.3f}°"
    )

    print(
        f"Top mean uz:   "
        f"{best_top_bottom['top_mean_uz']:.5f}"
    )

    print(
        f"Bottom mean uz:"
        f" {best_top_bottom['bottom_mean_uz']:.5f}"
    )


# =============================================================================
# PRINT RAW CODEBOOK CANDIDATES
# =============================================================================

print()
print("=" * 80)
print("CANDIDATE RESPONSE DIRECTIONS")
print("=" * 80)

print()
print(
    "The following table shows normalized ΔB vectors "
    "for selected conditions."
)

# Choose one representative condition:
#
# 2 mm displacement
# 20 degree tilt
#
# We can change this later after seeing the results.

REP_DISPLACEMENT = 2.0
REP_TILT = 20.0

for mode in MODES:

    representative = df[
        (df["mode"] == mode)
        &
        (
            df["displacement_mm"]
            == REP_DISPLACEMENT
        )
        &
        (
            df["tilt_deg"]
            == REP_TILT
        )
    ].copy()

    if len(representative) == 0:
        continue

    print()
    print(
        f"MODE = {mode} | "
        f"displacement = {REP_DISPLACEMENT:g} mm | "
        f"tilt = {REP_TILT:g}°"
    )

    print("-" * 80)

    representative = representative.sort_values(
        ["layer", "azimuth_deg"]
    )

    print(
        f"{'Layer':<8}"
        f"{'Azimuth':>10}"
        f"{'|ΔB|':>15}"
        f"{'ux':>12}"
        f"{'uy':>12}"
        f"{'uz':>12}"
        f"{'RespAz':>12}"
        f"{'Elev':>12}"
    )

    for _, row in representative.iterrows():

        print(
            f"{row['layer']:<8}"
            f"{row['azimuth_deg']:>10.1f}"
            f"{row['response_magnitude']:>15.5e}"
            f"{row['ux']:>12.5f}"
            f"{row['uy']:>12.5f}"
            f"{row['uz']:>12.5f}"
            f"{row['response_azimuth_deg']:>12.2f}"
            f"{row['response_elevation_deg']:>12.2f}"
        )


# =============================================================================
# SAVE RESULTS
# =============================================================================

summary_filename = (
    "codebook_baseline_summary.csv"
)

direction_filename = (
    "codebook_direction_data.csv"
)

summary_df.to_csv(
    summary_filename,
    index=False,
)

df.to_csv(
    direction_filename,
    index=False,
)

print()
print("=" * 80)
print("FILES SAVED")
print("=" * 80)

print()
print(summary_filename)

print(direction_filename)


# =============================================================================
# PLOT 1 — 3D RESPONSE DIRECTIONS
# =============================================================================

fig = plt.figure(
    figsize=(10, 8)
)

ax = fig.add_subplot(
    111,
    projection="3d"
)

plot_df = df[
    (df["displacement_mm"] == REP_DISPLACEMENT)
    &
    (df["tilt_deg"] == REP_TILT)
]

for layer in ["top", "bottom"]:

    layer_df = plot_df[
        plot_df["layer"] == layer
    ]

    ax.quiver(
        np.zeros(len(layer_df)),
        np.zeros(len(layer_df)),
        np.zeros(len(layer_df)),
        layer_df["ux"],
        layer_df["uy"],
        layer_df["uz"],
        length=1.0,
        normalize=False,
        label=layer,
    )

    for _, row in layer_df.iterrows():

        ax.text(
            row["ux"],
            row["uy"],
            row["uz"],
            f"{row['azimuth_deg']:.0f}°",
            fontsize=8,
        )

ax.set_xlabel("ΔBx direction")
ax.set_ylabel("ΔBy direction")
ax.set_zlabel("ΔBz direction")

ax.set_title(
    f"Normalized ΔB Directions\n"
    f"{REP_DISPLACEMENT:g} mm, {REP_TILT:g}°"
)

ax.legend()

ax.set_xlim(-1, 1)
ax.set_ylim(-1, 1)
ax.set_zlim(-1, 1)

plt.tight_layout()

plt.savefig(
    "codebook_3d_response_directions.png",
    dpi=200,
)

plt.show()


# =============================================================================
# PLOT 2 — RESPONSE DIRECTION AZIMUTH VS PHYSICAL AZIMUTH
# =============================================================================

fig = plt.figure(
    figsize=(10, 7)
)

plot_df = df[
    (df["displacement_mm"] == REP_DISPLACEMENT)
    &
    (df["tilt_deg"] == REP_TILT)
]

for layer in ["top", "bottom"]:

    layer_df = plot_df[
        plot_df["layer"] == layer
    ].sort_values("azimuth_deg")

    for mode in MODES:

        mode_df = layer_df[
            layer_df["mode"] == mode
        ]

        if len(mode_df) == 0:
            continue

        plt.plot(
            mode_df["azimuth_deg"],
            mode_df["response_azimuth_deg"],
            marker="o",
            label=f"{layer} / {mode}",
        )

plt.plot(
    [0, 360],
    [0, 360],
    linestyle="--",
    label="ideal 1:1",
)

plt.xlabel("Physical magnet azimuth (deg)")
plt.ylabel("ΔB azimuth in measurement space (deg)")

plt.title(
    "Physical Azimuth vs Measurement-Space Azimuth"
)

plt.xlim(0, 360)
plt.ylim(0, 360)

plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig(
    "codebook_azimuth_tracking.png",
    dpi=200,
)

plt.show()


# =============================================================================
# PLOT 3 — LOCAL RESPONSE COMPONENTS
# =============================================================================

fig = plt.figure(
    figsize=(10, 7)
)

plot_df = df[
    (df["displacement_mm"] == REP_DISPLACEMENT)
    &
    (df["tilt_deg"] == REP_TILT)
]

for layer in ["top", "bottom"]:

    layer_df = plot_df[
        plot_df["layer"] == layer
    ].sort_values("azimuth_deg")

    plt.plot(
        layer_df["azimuth_deg"],
        layer_df["response_radial"],
        marker="o",
        label=f"{layer} radial",
    )

    plt.plot(
        layer_df["azimuth_deg"],
        layer_df["response_tangential"],
        marker="s",
        label=f"{layer} tangential",
    )

    plt.plot(
        layer_df["azimuth_deg"],
        layer_df["response_vertical"],
        marker="^",
        label=f"{layer} vertical",
    )

plt.axhline(
    0,
    linestyle="--",
)

plt.xlabel("Physical magnet azimuth (deg)")
plt.ylabel("Normalized ΔB component")

plt.title(
    "Response Direction in Local Magnet Coordinates"
)

plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig(
    "codebook_local_components.png",
    dpi=200,
)

plt.show()


# =============================================================================
# PLOT 4 — RESPONSE MAGNITUDE VS AZIMUTH
# =============================================================================

fig = plt.figure(
    figsize=(10, 7)
)

plot_df = df[
    (df["displacement_mm"] == REP_DISPLACEMENT)
    &
    (df["tilt_deg"] == REP_TILT)
]

for layer in ["top", "bottom"]:

    layer_df = plot_df[
        plot_df["layer"] == layer
    ].sort_values("azimuth_deg")

    plt.plot(
        layer_df["azimuth_deg"],
        layer_df["response_magnitude"],
        marker="o",
        label=layer,
    )

plt.xlabel("Physical magnet azimuth (deg)")
plt.ylabel("|ΔB|")

plt.title(
    f"Response Magnitude vs Azimuth\n"
    f"{REP_DISPLACEMENT:g} mm, {REP_TILT:g}°"
)

plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig(
    "codebook_response_magnitude.png",
    dpi=200,
)

plt.show()


print()
print("=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)

print()
print("Send me:")
print()
print("  1. The terminal output from this script")
print("  2. codebook_baseline_summary.csv")
print("  3. codebook_3d_response_directions.png")
print("  4. codebook_azimuth_tracking.png")
print("  5. codebook_local_components.png")
print()
print(
    "Then we can define the measurement-space codebook "
    "from the actual baseline physics."
)