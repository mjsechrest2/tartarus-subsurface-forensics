import numpy as np
from scipy.ndimage import gaussian_filter, label
from .dsp import normalize_cube_log_z, process_bscan


def build_volume(lines, axis, xlen, ylen, nx=76, ny=144, nz=64, max_depth_m=2.6, v_mns=0.09):
    """
    Assemble parallel processed 2D radar profiles into a uniform 3D cube (ny, nx, nz).
    axis='y': profiles run along X, stepped along Y (Dir2 in Hillside Plot HE).
    axis='x': profiles run along Y, stepped along X (Dir1 in Hillside Plot HE).
    """
    cube = np.zeros((ny, nx, nz), dtype=np.float32)
    cnt = np.zeros((ny, nx, nz), dtype=np.float32)
    for ln in lines:
        env, _t0, dt_ns = process_bscan(ln["data"], ln["tw_ns"], ln["freq_mhz"])
        if ln["flip"]:
            env = env[::-1, :]
        n_tr, n_s = env.shape
        max_s = int(min(n_s, (2.0 * max_depth_m / v_mns) / dt_ns))
        if max_s < 16:
            continue
        zi = np.linspace(0, max_s - 1, nz).astype(int)
        if axis == "y":
            xi = np.linspace(0, n_tr - 1, nx).astype(int)
            sl = env[np.ix_(xi, zi)]
            yi = int(np.clip(round((ln["pos_m"] / ylen) * (ny - 1)), 0, ny - 1))
            for dy in (-2, -1, 0, 1, 2):
                yy = yi + dy
                if 0 <= yy < ny:
                    w = float(np.exp(-0.5 * (dy / 1.1) ** 2))
                    cube[yy] += sl * w
                    cnt[yy] += w
        else:
            yi = np.linspace(0, n_tr - 1, ny).astype(int)
            sl = env[np.ix_(yi, zi)]
            xi_pos = int(np.clip(round((ln["pos_m"] / xlen) * (nx - 1)), 0, nx - 1))
            for dx in (-2, -1, 0, 1, 2):
                xx = xi_pos + dx
                if 0 <= xx < nx:
                    w = float(np.exp(-0.5 * (dx / 1.1) ** 2))
                    cube[:, xx, :] += sl * w
                    cnt[:, xx, :] += w
    cube = cube / np.maximum(cnt, 1e-6)
    zc = normalize_cube_log_z(cube)
    return gaussian_filter(zc, sigma=(1.0, 0.9, 0.8))


def extract_anomalies(zc, xlen, ylen, max_depth_m=2.6, z_min_m=0.45, z_max_m=1.85, pct=95.5, min_vox=45):
    """Extract 3D connected subsurface anomalies with geometric classification."""
    ny, nx, nz = zc.shape
    z0 = int(z_min_m / max_depth_m * nz)
    z1 = int(z_max_m / max_depth_m * nz)
    sub = zc[:, :, z0:z1]
    thr = float(np.percentile(sub, pct))
    lbl, n_comp = label(sub > thr)
    results = []
    voxel_vol_m3 = (xlen / nx) * (ylen / ny) * (max_depth_m / nz)

    for oid in range(1, n_comp + 1):
        pts = np.argwhere(lbl == oid)
        if len(pts) < min_vox:
            continue
        ym, xm, zm = pts.mean(axis=0)
        x_m = float(xm / (nx - 1) * xlen)
        y_m = float(ym / (ny - 1) * ylen)
        z_m = float((zm + z0) / (nz - 1) * max_depth_m)
        dx = float((pts[:, 1].max() - pts[:, 1].min() + 1) / nx * xlen)
        dy = float((pts[:, 0].max() - pts[:, 0].min() + 1) / ny * ylen)
        dz = float((pts[:, 2].max() - pts[:, 2].min() + 1) / nz * max_depth_m)
        pk = float(sub[lbl == oid].max())
        mn = float(sub[lbl == oid].mean())
        aspect = max(dx, dy) / max(min(dx, dy), 0.1)
        morph = "LINEAR_STRUCTURE" if aspect >= 2.3 and max(dx, dy) >= 3.0 else "COMPACT_MASS"
        results.append({
            "voxel_count": int(len(pts)),
            "volume_m3": round(float(len(pts) * voxel_vol_m3), 2),
            "x_m": round(x_m, 2),
            "y_m": round(y_m, 2),
            "depth_m": round(z_m, 2),
            "dx_m": round(dx, 2),
            "dy_m": round(dy, 2),
            "dz_m": round(dz, 2),
            "x_min": round(float(pts[:, 1].min() / (nx - 1) * xlen), 2),
            "x_max": round(float(pts[:, 1].max() / (nx - 1) * xlen), 2),
            "y_min": round(float(pts[:, 0].min() / (ny - 1) * ylen), 2),
            "y_max": round(float(pts[:, 0].max() / (ny - 1) * ylen), 2),
            "z_min": round(float((pts[:, 2].min() + z0) / (nz - 1) * max_depth_m), 2),
            "z_max": round(float((pts[:, 2].max() + z0) / (nz - 1) * max_depth_m), 2),
            "peak_sigma": round(pk, 2),
            "mean_sigma": round(mn, 2),
            "aspect_ratio": round(float(aspect), 2),
            "morphology": morph,
        })
    results.sort(key=lambda r: (r["peak_sigma"], r["voxel_count"]), reverse=True)
    return results, thr, (z0, z1)
