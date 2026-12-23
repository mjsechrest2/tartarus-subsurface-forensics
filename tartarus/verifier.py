import numpy as np


def box_stats(zc, box, xlen, ylen, max_depth_m):
    """Measure peak & mean normalized sigma inside an anomaly's exact 3D bounding box."""
    ny, nx, nz = zc.shape
    ix0 = max(0, int(np.floor(box["x_min"] / xlen * (nx - 1))))
    ix1 = min(nx, int(np.ceil(box["x_max"] / xlen * (nx - 1))) + 1)
    iy0 = max(0, int(np.floor(box["y_min"] / ylen * (ny - 1))))
    iy1 = min(ny, int(np.ceil(box["y_max"] / ylen * (ny - 1))) + 1)
    iz0 = max(0, int(np.floor(box["z_min"] / max_depth_m * (nz - 1))))
    iz1 = min(nz, int(np.ceil(box["z_max"] / max_depth_m * (nz - 1))) + 1)
    patch = zc[iy0:iy1, ix0:ix1, iz0:iz1]
    if patch.size == 0:
        return {"peak_sigma": 0.0, "p95_sigma": 0.0, "mean_sigma": 0.0}
    return {
        "peak_sigma": round(float(patch.max()), 2),
        "p95_sigma": round(float(np.percentile(patch, 95)), 2),
        "mean_sigma": round(float(patch.mean()), 2),
    }


def blind_verify_targets(targets, zc_ortho, zc_lowfreq, xlen, ylen, max_depth_m,
                         edge_margin_m=0.35, ortho_pass_sigma=2.0, lowfreq_pass_sigma=1.8):
    """
    Honest multi-gate blind falsification:
    - Gate 1: Edge-coupling check (flags anomalies clinging solely to survey border).
    - Gate 2: Orthogonal 90-degree cross-pass reproduction (Dir1).
    - Gate 3: Independent lower-frequency antenna reproduction (250 MHz).
    """
    verified = []
    for i, t in enumerate(targets, 1):
        tid = f"TAR-HS-{i:03d}"
        o_st = box_stats(zc_ortho, t, xlen, ylen, max_depth_m)
        l_st = box_stats(zc_lowfreq, t, xlen, ylen, max_depth_m)
        ortho_ok = o_st["peak_sigma"] >= ortho_pass_sigma
        lowfreq_ok = l_st["peak_sigma"] >= lowfreq_pass_sigma

        near_edge = (t["x_m"] < edge_margin_m or t["x_m"] > xlen - edge_margin_m or
                     t["y_m"] < edge_margin_m or t["y_m"] > ylen - edge_margin_m)

        if ortho_ok and lowfreq_ok and not near_edge:
            tier = "TIER_1_CONFIRMED"
        elif (ortho_ok or lowfreq_ok) and not near_edge:
            tier = "TIER_2_REPRODUCED"
        elif near_edge and not (ortho_ok and lowfreq_ok):
            tier = "KILLED_EDGE_ARTIFACT"
        else:
            tier = "SINGLE_PASS_LEAD"

        rec = dict(t)
        rec.update({
            "id": tid,
            "tier": tier,
            "near_edge": bool(near_edge),
            "ortho_dir1_peak_sigma": o_st["peak_sigma"],
            "ortho_dir1_p95_sigma": o_st["p95_sigma"],
            "ortho_dir1_pass": bool(ortho_ok),
            "freq250_peak_sigma": l_st["peak_sigma"],
            "freq250_p95_sigma": l_st["p95_sigma"],
            "freq250_pass": bool(lowfreq_ok),
            "geological_confirmation": False,
        })
        verified.append(rec)
    return verified
