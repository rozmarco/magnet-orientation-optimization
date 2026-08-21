"""
Analyze candidate 12-state measurement-space codebooks.

The codebook encodes:
    azimuth phi  -> direction in the Bx-By plane
    layer s      -> elevation above/below the Bx-By plane

Codebook:

    d(phi, s; alpha)
        = [cos(phi), sin(phi), s*alpha] / sqrt(1 + alpha^2)

where:
    phi = 0, 60, ..., 300 deg
    s   = +1 (top), -1 (bottom)

The goal is to determine a principled alpha that balances:
    1. azimuthal distinguishability
    2. top/bottom distinguishability
    3. overall minimum angular separation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PARAMETERS
# ============================================================

AZIMUTHS_DEG = np.arange(0, 360, 60)

# Positive = top, negative = bottom
LAYERS = {
    "top": +1,
    "bottom": -1,
}

ALPHAS = np.arange(0.05, 2.01, 0.05)


# ============================================================
# CODEBOOK GENERATION
# ============================================================

def generate_codebook(alpha):
    """
    Generate the 12 normalized codebook vectors.

    Returns
    -------
    records : list of dict
    """

    records = []

    normalization = np.sqrt(1.0 + alpha**2)

    for layer_name, s in LAYERS.items():

        for phi_deg in AZIMUTHS_DEG:

            phi = np.deg2rad(phi_deg)

            d = np.array([
                np.cos(phi),
                np.sin(phi),
                s * alpha
            ]) / normalization

            records.append({
                "layer": layer_name,
                "layer_sign": s,
                "azimuth_deg": phi_deg,
                "dx": d[0],
                "dy": d[1],
                "dz": d[2],
                "elevation_deg": np.rad2deg(
                    np.arcsin(d[2])
                ),
            })

    return records


# ============================================================
# ANGLE BETWEEN UNIT VECTORS
# ============================================================

def angular_distance_deg(a, b):
    """
    Angular distance between two unit vectors.
    """

    dot = np.clip(np.dot(a, b), -1.0, 1.0)

    return np.rad2deg(np.arccos(dot))


# ============================================================
# CODEBOOK METRICS
# ============================================================

def analyze_codebook(alpha):

    records = generate_codebook(alpha)

    vectors = np.array([
        [r["dx"], r["dy"], r["dz"]]
        for r in records
    ])

    # --------------------------------------------------------
    # Pairwise angular distances
    # --------------------------------------------------------

    n = len(records)

    angles = np.zeros((n, n))

    for i in range(n):
        for j in range(n):

            angles[i, j] = angular_distance_deg(
                vectors[i],
                vectors[j]
            )

    # Ignore diagonal
    angles_no_diag = angles.copy()
    np.fill_diagonal(angles_no_diag, np.inf)

    min_all = np.min(angles_no_diag)

    # --------------------------------------------------------
    # Same-layer azimuth separation
    # --------------------------------------------------------

    same_layer_angles = []

    for i in range(n):

        for j in range(i + 1, n):

            if records[i]["layer"] == records[j]["layer"]:

                same_layer_angles.append(
                    angles[i, j]
                )

    # --------------------------------------------------------
    # Same-azimuth top/bottom separation
    # --------------------------------------------------------

    top_bottom_same_az = []

    for phi in AZIMUTHS_DEG:

        top_idx = next(
            i for i, r in enumerate(records)
            if r["layer"] == "top"
            and r["azimuth_deg"] == phi
        )

        bottom_idx = next(
            i for i, r in enumerate(records)
            if r["layer"] == "bottom"
            and r["azimuth_deg"] == phi
        )

        top_bottom_same_az.append(
            angles[top_idx, bottom_idx]
        )

    # --------------------------------------------------------
    # Cross-layer / different-azimuth separation
    # --------------------------------------------------------

    cross_layer_different_az = []

    for i in range(n):

        for j in range(i + 1, n):

            if records[i]["layer"] != records[j]["layer"]:

                if records[i]["azimuth_deg"] != records[j]["azimuth_deg"]:

                    cross_layer_different_az.append(
                        angles[i, j]
                    )

    # --------------------------------------------------------
    # Minimum neighboring azimuth separation
    #
    # Same layer, adjacent azimuths:
    # 0 -> 60 -> 120 -> ...
    # --------------------------------------------------------

    neighboring_azimuth_angles = []

    for layer in LAYERS:

        layer_records = [
            (i, r)
            for i, r in enumerate(records)
            if r["layer"] == layer
        ]

        for i, r_i in layer_records:

            next_phi = (
                r_i["azimuth_deg"] + 60
            ) % 360

            j, r_j = next(
                (j, r)
                for j, r in layer_records
                if r["azimuth_deg"] == next_phi
            )

            neighboring_azimuth_angles.append(
                angles[i, j]
            )

    return {
        "alpha": alpha,

        "min_all_deg": min_all,

        "mean_all_deg": np.mean(
            angles_no_diag[
                np.isfinite(angles_no_diag)
            ]
        ),

        "min_same_layer_deg": np.min(
            same_layer_angles
        ),

        "mean_same_layer_deg": np.mean(
            same_layer_angles
        ),

        "top_bottom_same_az_deg": np.mean(
            top_bottom_same_az
        ),

        "min_top_bottom_same_az_deg": np.min(
            top_bottom_same_az
        ),

        "min_neighbor_az_deg": np.min(
            neighboring_azimuth_angles
        ),

        "mean_neighbor_az_deg": np.mean(
            neighboring_azimuth_angles
        ),

        "min_cross_layer_different_az_deg": np.min(
            cross_layer_different_az
        ),

        "mean_cross_layer_different_az_deg": np.mean(
            cross_layer_different_az
        ),
    }


# ============================================================
# ANALYZE ALL ALPHAS
# ============================================================

results = []

for alpha in ALPHAS:

    results.append(
        analyze_codebook(alpha)
    )

df = pd.DataFrame(results)


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 80)
print("CANDIDATE MEASUREMENT-SPACE CODEBOOK ANALYSIS")
print("=" * 80)

print()
print("Codebook:")
print()
print("d(phi,s;alpha) =")
print("    [cos(phi), sin(phi), s*alpha]")
print("    -----------------------------")
print("         sqrt(1 + alpha^2)")
print()

print("Azimuths:", AZIMUTHS_DEG)
print("Number of states:", 12)

print()
print("=" * 80)
print("BEST CODEBOOKS")
print("=" * 80)


# Best minimum overall separation
best = df.loc[
    df["min_all_deg"].idxmax()
]

print()
print("BEST MINIMUM OVERALL SEPARATION")
print("--------------------------------")
print(f"alpha:              {best['alpha']:.2f}")
print(f"minimum angle:      {best['min_all_deg']:.3f} deg")
print(f"neighbor azimuth:   {best['min_neighbor_az_deg']:.3f} deg")
print(
    f"top/bottom same az: "
    f"{best['top_bottom_same_az_deg']:.3f} deg"
)


# Best balanced criterion
#
# We want the smallest of:
#   - neighboring azimuth separation
#   - top/bottom same-azimuth separation
#
df["balanced_min_deg"] = np.minimum(
    df["min_neighbor_az_deg"],
    df["min_top_bottom_same_az_deg"]
)

best_balanced = df.loc[
    df["balanced_min_deg"].idxmax()
]

print()
print("BEST BALANCED CODEBOOK")
print("----------------------")
print(
    f"alpha:                    "
    f"{best_balanced['alpha']:.2f}"
)
print(
    f"minimum balanced angle:   "
    f"{best_balanced['balanced_min_deg']:.3f} deg"
)
print(
    f"neighbor azimuth angle:   "
    f"{best_balanced['min_neighbor_az_deg']:.3f} deg"
)
print(
    f"top/bottom same az angle: "
    f"{best_balanced['min_top_bottom_same_az_deg']:.3f} deg"
)


# ============================================================
# PRINT SELECTED ALPHAS
# ============================================================

print()
print("=" * 80)
print("SELECTED CODEBOOKS")
print("=" * 80)

selected_alphas = [
    0.10,
    0.25,
    0.50,
    0.75,
    1.00,
    1.50,
    2.00,
]

selected = df[
    df["alpha"].isin(selected_alphas)
]

print()

print(
    selected[
        [
            "alpha",
            "min_all_deg",
            "min_neighbor_az_deg",
            "top_bottom_same_az_deg",
            "balanced_min_deg",
        ]
    ].to_string(index=False)
)


# ============================================================
# SAVE CSV
# ============================================================

df.to_csv(
    "candidate_codebook_metrics.csv",
    index=False
)

print()
print("Saved:")
print("  candidate_codebook_metrics.csv")


# ============================================================
# PLOT 1:
# MINIMUM ANGULAR SEPARATION VS ALPHA
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    df["alpha"],
    df["min_all_deg"],
    marker="o",
    label="Minimum overall separation"
)

plt.plot(
    df["alpha"],
    df["min_neighbor_az_deg"],
    marker="s",
    label="Minimum neighboring azimuth separation"
)

plt.plot(
    df["alpha"],
    df["min_top_bottom_same_az_deg"],
    marker="^",
    label="Top/bottom same-azimuth separation"
)

plt.xlabel(r"$\alpha$")
plt.ylabel("Angular separation (deg)")
plt.title(
    "Candidate Measurement-Space Codebook Geometry"
)

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "codebook_alpha_tradeoff.png",
    dpi=300
)

plt.show()


# ============================================================
# PLOT 2:
# BALANCED OBJECTIVE
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    df["alpha"],
    df["balanced_min_deg"],
    marker="o"
)

best_alpha = best_balanced["alpha"]

plt.axvline(
    best_alpha,
    linestyle="--",
    label=f"Best alpha = {best_alpha:.2f}"
)

plt.xlabel(r"$\alpha$")
plt.ylabel("Worst-case encoded-state separation (deg)")
plt.title(
    "Balanced Codebook Objective"
)

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "codebook_balanced_objective.png",
    dpi=300
)

plt.show()


# ============================================================
# PLOT 3:
# 3D CODEBOOK FOR BEST BALANCED ALPHA
# ============================================================

best_alpha = best_balanced["alpha"]

records = generate_codebook(best_alpha)

fig = plt.figure(figsize=(8, 8))

ax = fig.add_subplot(
    111,
    projection="3d"
)

for r in records:

    ax.quiver(
        0, 0, 0,
        r["dx"],
        r["dy"],
        r["dz"],
        arrow_length_ratio=0.08
    )

    ax.text(
        r["dx"],
        r["dy"],
        r["dz"],
        f'{r["layer"][0].upper()} {r["azimuth_deg"]:.0f}°',
        fontsize=8
    )


# Unit sphere wireframe

u = np.linspace(0, 2 * np.pi, 40)
v = np.linspace(0, np.pi, 20)

x = np.outer(np.cos(u), np.sin(v))
y = np.outer(np.sin(u), np.sin(v))
z = np.outer(np.ones_like(u), np.cos(v))

ax.plot_wireframe(
    x, y, z,
    alpha=0.10,
    linewidth=0.5
)

ax.set_xlabel(r"$\Delta B_x$")
ax.set_ylabel(r"$\Delta B_y$")
ax.set_zlabel(r"$\Delta B_z$")

ax.set_title(
    f"12-State Measurement-Space Codebook "
    f"(alpha = {best_alpha:.2f})"
)

ax.set_box_aspect([1, 1, 1])

plt.tight_layout()

plt.savefig(
    "candidate_codebook_3d.png",
    dpi=300
)

plt.show()


# ============================================================
# PRINT ACTUAL CODEBOOK VECTORS
# ============================================================

print()
print("=" * 80)
print(
    f"CODEBOOK VECTORS FOR BEST BALANCED ALPHA = "
    f"{best_alpha:.2f}"
)
print("=" * 80)

for r in records:

    print(
        f"{r['layer']:6s} "
        f"{r['azimuth_deg']:6.1f}°  "
        f"["
        f"{r['dx']:+.5f}, "
        f"{r['dy']:+.5f}, "
        f"{r['dz']:+.5f}"
        f"]"
    )

print()
print("Analysis complete.")