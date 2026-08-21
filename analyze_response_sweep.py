import pandas as pd
import numpy as np

RFILE = "response_sweep_results.csv"
MFILE = "response_sweep_metrics.csv"

R = pd.read_csv(RFILE)
M = pd.read_csv(MFILE)

print("=" * 80)
print("COMPACT MAGNETIC RESPONSE DIAGNOSTIC")
print("=" * 80)

# ------------------------------------------------------------
# 1. GLOBAL BEST/WORST CONDITIONS
# ------------------------------------------------------------

print("\n[1] BEST / WORST CONDITIONS")

for col, name in [
    ("minimum_cross_side_gap", "MINIMUM CROSS-SIDE GAP"),
    ("centroid_separation", "CENTROID SEPARATION"),
    ("separation_to_spread", "SEPARATION / SPREAD"),
]:

    best = M.loc[M[col].idxmax()]
    worst = M.loc[M[col].idxmin()]

    print(
        f"{name}\n"
        f"  BEST : d={best.displacement_mm:g} mm, "
        f"tilt={best.tilt_deg:g}°, value={best[col]:.4e}\n"
        f"  WORST: d={worst.displacement_mm:g} mm, "
        f"tilt={worst.tilt_deg:g}°, value={worst[col]:.4e}"
    )

# ------------------------------------------------------------
# 2. METRIC TABLES
# ------------------------------------------------------------

print("\n[2] MINIMUM CROSS-SIDE GAP")
print(
    M.pivot(
        index="displacement_mm",
        columns="tilt_deg",
        values="minimum_cross_side_gap"
    ).to_string(float_format=lambda x: f"{x:.2e}")
)

print("\n[3] SEPARATION / SPREAD")
print(
    M.pivot(
        index="displacement_mm",
        columns="tilt_deg",
        values="separation_to_spread"
    ).to_string(float_format=lambda x: f"{x:.3f}")
)

# ------------------------------------------------------------
# 3. SIDE CENTROIDS AT SELECTED CONDITIONS
# ------------------------------------------------------------

print("\n[4] TOP/BOTTOM CENTROIDS")

for d, t in [(0.5, 0), (2, 0), (2, 15), (5, 0), (5, 20), (5, 45)]:

    row = M[
        (M.displacement_mm == d) &
        (M.tilt_deg == t)
    ].iloc[0]

    top = np.array([
        row.top_centroid_x,
        row.top_centroid_y,
        row.top_centroid_z
    ])

    bottom = np.array([
        row.bottom_centroid_x,
        row.bottom_centroid_y,
        row.bottom_centroid_z
    ])

    print(
        f"d={d:g} mm, tilt={t:g}° | "
        f"TOP={top} | BOTTOM={bottom} | "
        f"sep={row.centroid_separation:.3e}"
    )

# ------------------------------------------------------------
# 4. RESPONSE MAGNITUDE BY MODE
# ------------------------------------------------------------

print("\n[5] RESPONSE MAGNITUDE BY MODE")

mode_table = (
    R.groupby(["layer", "mode"])["delta_B_mag"]
    .mean()
    .unstack()
)

print(
    mode_table.to_string(
        float_format=lambda x: f"{x:.3e}"
    )
)

# ------------------------------------------------------------
# 5. TOP/BOTTOM MIRROR SYMMETRY
# ------------------------------------------------------------

print("\n[6] TOP/BOTTOM MIRROR SYMMETRY")

print("Testing Bottom ≈ [-Top_x, -Top_y, Top_z]")

for d, t in [(0.5, 0), (2, 0), (2, 15), (5, 0), (5, 20), (5, 45)]:

    S = R[
        (R.displacement_mm == d) &
        (R.tilt_deg == t)
    ]

    top = S[S.layer == "top"]
    bottom = S[S.layer == "bottom"]

    residuals = []

    for _, tr in top.iterrows():

        candidates = bottom[
            (bottom.azimuth_deg == tr.azimuth_deg) &
            (bottom.mode == tr.mode)
        ]

        if len(candidates) == 0:
            continue

        br = candidates.iloc[0]

        tv = np.array([
            tr.delta_Bx,
            tr.delta_By,
            tr.delta_Bz
        ])

        bv = np.array([
            br.delta_Bx,
            br.delta_By,
            br.delta_Bz
        ])

        predicted = np.array([
            -tv[0],
            -tv[1],
            tv[2]
        ])

        residuals.append(np.linalg.norm(bv - predicted))

    print(
        f"d={d:g}, tilt={t:g}° | "
        f"mean residual={np.mean(residuals):.3e} T | "
        f"max={np.max(residuals):.3e} T"
    )

# ------------------------------------------------------------
# 6. ANGULAR SEPARATION
# ------------------------------------------------------------

print("\n[7] TOP/BOTTOM DIRECTIONAL SEPARATION")

for d, t in [(0.5, 0), (2, 0), (2, 15), (5, 0), (5, 20), (5, 45)]:

    S = R[
        (R.displacement_mm == d) &
        (R.tilt_deg == t)
    ]

    T = S[S.layer == "top"][
        ["delta_Bx", "delta_By", "delta_Bz"]
    ].values

    B = S[S.layer == "bottom"][
        ["delta_Bx", "delta_By", "delta_Bz"]
    ].values

    T /= np.linalg.norm(T, axis=1, keepdims=True)
    B /= np.linalg.norm(B, axis=1, keepdims=True)

    angles = np.degrees(
        np.arccos(
            np.clip(T @ B.T, -1, 1)
        )
    )

    print(
        f"d={d:g}, tilt={t:g}° | "
        f"min angle={angles.min():.2f}° | "
        f"mean={angles.mean():.2f}° | "
        f"max={angles.max():.2f}°"
    )

# ------------------------------------------------------------
# 7. CLOSEST TOP/BOTTOM PAIR
# ------------------------------------------------------------

print("\n[8] CLOSEST TOP/BOTTOM RESPONSE PAIRS")

rows = []

for d, t in zip(R.displacement_mm, R.tilt_deg):

    pass

for d in R.displacement_mm.unique():
    for t in R.tilt_deg.unique():

        S = R[
            (R.displacement_mm == d) &
            (R.tilt_deg == t)
        ]

        T = S[S.layer == "top"]
        B = S[S.layer == "bottom"]

        best = None

        for _, tr in T.iterrows():

            tv = np.array([
                tr.delta_Bx,
                tr.delta_By,
                tr.delta_Bz
            ])

            for _, br in B.iterrows():

                bv = np.array([
                    br.delta_Bx,
                    br.delta_By,
                    br.delta_Bz
                ])

                dist = np.linalg.norm(tv - bv)

                if best is None or dist < best[0]:
                    best = (
                        dist,
                        tr.magnet_id,
                        tr.mode,
                        br.magnet_id,
                        br.mode
                    )

        rows.append((d, t, *best))

closest = pd.DataFrame(
    rows,
    columns=[
        "d", "tilt", "gap",
        "top_magnet", "top_mode",
        "bottom_magnet", "bottom_mode"
    ]
)

print(
    closest.sort_values("gap")
    .head(8)
    .to_string(
        index=False,
        float_format=lambda x: f"{x:.3e}"
    )
)

# ------------------------------------------------------------
# 8. RESPONSE MAGNITUDE TREND
# ------------------------------------------------------------

print("\n[9] MEAN RESPONSE MAGNITUDE")

for t in [0, 15, 30, 45]:

    vals = []

    for d in sorted(R.displacement_mm.unique()):

        S = R[
            (R.displacement_mm == d) &
            (R.tilt_deg == t)
        ]

        vals.append(
            (d, S.delta_B_mag.mean())
        )

    print(
        f"tilt={t:2g}° : " +
        ", ".join(
            f"{d:g}mm={v:.2e}"
            for d, v in vals
        )
    )

print("\n" + "=" * 80)
print("END")
print("=" * 80)