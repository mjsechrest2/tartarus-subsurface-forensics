import csv
import json
import os
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from tartarus.io_rd3 import load_lines_from_zip
from tartarus.cube import build_volume, extract_anomalies
from tartarus.verifier import box_stats
from tartarus.ci_gate import check_catalog

ZIP_PATH = "../data/hillside/hillside.zip"
MAX_DEPTH = 2.6

# Exact surveyed geometry from Hillside GPR file structure and description.pdf
PLOTS = [
    {
        "code": "HA", "xlen": 7.6, "ylen": 12.8, "nx": 76, "ny": 100, "nz": 64,
        "bng": [347289.47, 461931.93], "elev_m": 32.09,
        "primary": ("HA(500)/Dir1/", 13, "y", 12.8),
        "ortho":   ("HA(500)/Dir2/", 46, "x", 7.6),
        "multifreq": None,
    },
    {
        "code": "HB", "xlen": 12.8, "ylen": 4.0, "nx": 100, "ny": 48, "nz": 64,
        "bng": [347282.72, 461930.81], "elev_m": 31.15,
        "primary": ("HB(500)/Dir2/", 76, "x", 12.8),
        "ortho":   ("HB(500)/Dir1/", 66, "y", 4.0),
        "multifreq": None,
    },
    {
        "code": "HC", "xlen": 5.2, "ylen": 17.2, "nx": 56, "ny": 128, "nz": 64,
        "bng": [347275.07, 461935.80], "elev_m": 30.00,
        "primary": ("HC(500)/Dir2/", 16, "y", 17.2),
        "ortho":   ("HC(500)/Dir1/", 1, "x", 5.2),
        "multifreq": None,
    },
    {
        "code": "HD", "xlen": 2.8, "ylen": 8.4, "nx": 40, "ny": 84, "nz": 64,
        "bng": [347277.55, 461930.13], "elev_m": 30.28,
        "primary": ("HD(500)/Dir2/", 68, "y", 8.4),
        "ortho":   ("HD(500)/Dir1/", 61, "x", 2.8),
        "multifreq": None,
    },
    {
        "code": "HE", "xlen": 7.6, "ylen": 24.0, "nx": 76, "ny": 144, "nz": 64,
        "bng": [347278.47, 461916.16], "elev_m": 30.87,
        "primary": ("HE(500)/Dir2/", 21, "y", 24.0),
        "ortho":   ("HE(500)/Dir1/", 1, "x", 7.6),
        "multifreq": ("HE(250)/Dir1/", 109, "x", 7.6, "250 MHz"),
    },
    {
        "code": "HF", "xlen": 8.0, "ylen": 2.4, "nx": 80, "ny": 36, "nz": 64,
        "bng": [347280.71, 461918.66], "elev_m": 31.21,
        "primary": ("HF(800)/Dir1/", 89, "y", 2.4),
        "ortho":   ("HF(500)/Dir1/", 82, "y", 2.4),
        "multifreq": ("HF(250)/Dir1/", 102, "y", 2.4, "250 MHz"),
    },
]

os.makedirs("docs/plates", exist_ok=True)
os.makedirs("docs/data", exist_ok=True)

all_records = []
plot_summaries = []
total_profiles = 0
he_voxels_export = None

for cfg in PLOTS:
    code = cfg["code"]
    xlen, ylen, nx, ny, nz = cfg["xlen"], cfg["ylen"], cfg["nx"], cfg["ny"], cfg["nz"]
    p_pref, p_start, p_axis, p_max = cfg["primary"]
    o_pref, o_start, o_axis, o_max = cfg["ortho"]

    sp_p = 0.2 if code == "HF" else 0.4
    sp_o = 0.4
    l_p = load_lines_from_zip(ZIP_PATH, p_pref, p_start, line_spacing=sp_p, max_len_m=p_max)
    l_o = load_lines_from_zip(ZIP_PATH, o_pref, o_start, line_spacing=sp_o, max_len_m=o_max)
    n_mf = 0
    zc_mf = None
    mf_label = "N/A"
    if cfg["multifreq"] is not None:
        m_pref, m_start, m_axis, m_max, mf_label = cfg["multifreq"]
        l_m = load_lines_from_zip(ZIP_PATH, m_pref, m_start, line_spacing=0.4, max_len_m=m_max)
        n_mf = len(l_m)
        if n_mf:
            zc_mf = build_volume(l_m, axis=m_axis, xlen=xlen, ylen=ylen, nx=nx, ny=ny, nz=nz, max_depth_m=MAX_DEPTH)

    zc_p = build_volume(l_p, axis=p_axis, xlen=xlen, ylen=ylen, nx=nx, ny=ny, nz=nz, max_depth_m=MAX_DEPTH)
    zc_o = build_volume(l_o, axis=o_axis, xlen=xlen, ylen=ylen, nx=nx, ny=ny, nz=nz, max_depth_m=MAX_DEPTH)

    n_plot_lines = len(l_p) + len(l_o) + n_mf
    total_profiles += n_plot_lines

    min_v = 30 if (xlen * ylen) < 35 else 50
    raw_targets, thr_s, (z0, z1) = extract_anomalies(zc_p, xlen, ylen, MAX_DEPTH, z_min_m=0.40, z_max_m=1.85, pct=95.5, min_vox=min_v)

    plot_recs = []
    for idx_t, t in enumerate(raw_targets[:12], 1):
        tid = f"TAR-{code}-{idx_t:03d}"
        o_st = box_stats(zc_o, t, xlen, ylen, MAX_DEPTH)
        ortho_ok = o_st["peak_sigma"] >= 2.0
        if zc_mf is not None:
            m_st = box_stats(zc_mf, t, xlen, ylen, MAX_DEPTH)
            mf_ok = m_st["peak_sigma"] >= 1.8
            mf_peak = m_st["peak_sigma"]
        else:
            mf_ok = False
            mf_peak = 0.0

        edge_m = 0.30 if (xlen < 4 or ylen < 4) else 0.35
        near_edge = (t["x_m"] < edge_m or t["x_m"] > xlen - edge_m or t["y_m"] < edge_m or t["y_m"] > ylen - edge_m)

        if zc_mf is not None and ortho_ok and mf_ok and not near_edge:
            tier = "TIER_1_CONFIRMED"
        elif (ortho_ok or mf_ok) and not near_edge:
            tier = "TIER_2_REPRODUCED"
        elif near_edge and not (ortho_ok and mf_ok):
            tier = "KILLED_EDGE_ARTIFACT"
        else:
            tier = "SINGLE_PASS_LEAD"

        rec = dict(t)
        rec.update({
            "id": tid,
            "plot": code,
            "tier": tier,
            "near_edge": bool(near_edge),
            "ortho_dir1_peak_sigma": o_st["peak_sigma"],
            "ortho_dir1_pass": bool(ortho_ok),
            "freq250_peak_sigma": mf_peak,
            "freq250_pass": bool(mf_ok),
            "has_multifreq": zc_mf is not None,
            "geological_confirmation": False,
        })
        plot_recs.append(rec)
        all_records.append(rec)

    # Save flagship visual plate for top 2 targets per plot (and top 3 for HE)
    keep_n = 4 if code == "HE" else 2
    for rec in sorted(plot_recs, key=lambda r: ({"TIER_1_CONFIRMED":3,"TIER_2_REPRODUCED":2,"SINGLE_PASS_LEAD":1,"KILLED_EDGE_ARTIFACT":0}[r["tier"]], r["peak_sigma"]), reverse=True)[:keep_n]:
        zi = int(np.clip(round(rec["depth_m"] / MAX_DEPTH * (nz - 1)), 0, nz - 1))
        ncols = 3 if zc_mf is not None else 2
        fig, axes = plt.subplots(1, ncols, figsize=(3.2 * ncols, 4.8), facecolor="#080a0d")
        if ncols == 2:
            axes = list(axes)
        panels = [
            (zc_p[:, :, zi], f"{code} Primary\n{rec['peak_sigma']:.2f}σ", "#f59e0b"),
            (zc_o[:, :, zi], f"{'500 MHz Cross' if code=='HF' else '90° Ortho'}\n{rec['ortho_dir1_peak_sigma']:.2f}σ [{'PASS' if rec['ortho_dir1_pass'] else 'FAIL'}]", "#34d399" if rec["ortho_dir1_pass"] else "#fb7185"),
        ]
        if zc_mf is not None:
            panels.append((zc_mf[:, :, zi], f"{mf_label} Multi-Freq\n{rec['freq250_peak_sigma']:.2f}σ [{'PASS' if rec['freq250_pass'] else 'FAIL'}]", "#34d399" if rec["freq250_pass"] else "#fb7185"))
        for ax, (sl, title, col) in zip(axes, panels):
            ax.imshow(sl, origin="lower", extent=[0, xlen, 0, ylen], cmap="inferno", vmin=0.4, vmax=3.8, aspect="auto")
            ax.add_patch(patches.Rectangle((rec["x_min"], rec["y_min"]), rec["dx_m"], rec["dy_m"], linewidth=1.8, edgecolor=col, facecolor="none"))
            ax.set_title(title, color=col, fontsize=9.5, fontweight="bold", pad=7)
            ax.tick_params(colors="#64748b", labelsize=7)
            for sp in ax.spines.values():
                sp.set_edgecolor("#1e293b")
        fig.suptitle(f"{rec['id']} · {rec['tier']} · {rec['depth_m']:.2f} m ({rec['dx_m']}×{rec['dy_m']} m)", color="#f8fafc", fontsize=10.5, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        plt.savefig(f"docs/plates/{rec['id']}.png", dpi=110, facecolor="#080a0d")
        plt.close()

    if code == "HE":
        sub = zc_p[:, :, z0:z1]
        vt = float(np.percentile(sub, 95.8))
        ix = np.argwhere(sub > vt)
        vs = sub[ix[:, 0], ix[:, 1], ix[:, 2]]
        if len(vs) > 6500:
            tk = np.argsort(vs)[-6500:]
            ix = ix[tk]; vs = vs[tk]
        he_voxels_export = {
            "xlen": xlen, "ylen": ylen,
            "pts": [[round(float((a[1]/(nx-1)-0.5)*xlen),2), round(float(-((a[2]+z0)/(nz-1)*MAX_DEPTH)*3.0),2), round(float((a[0]/(ny-1)-0.5)*ylen),2), round(float(v),2)] for a, v in zip(ix, vs)]
        }

    pc = dict(Counter(r["tier"] for r in plot_recs))
    plot_summaries.append({
        "code": code, "size_m": f"{xlen} × {ylen}", "area_m2": round(xlen * ylen, 1),
        "profiles": n_plot_lines, "bng_origin": cfg["bng"], "elev_m": cfg["elev_m"],
        "has_multifreq": zc_mf is not None, "records": len(plot_recs), "tiers": pc,
    })
    print(f"Plot {code} ({xlen}×{ylen}m): {n_plot_lines:3d} profiles -> {len(plot_recs):2d} records | {pc}")

# Sort global catalog: Tier-1 first, then Tier-2, then Single-Pass, then Killed
rank = {"TIER_1_CONFIRMED": 0, "TIER_2_REPRODUCED": 1, "SINGLE_PASS_LEAD": 2, "KILLED_EDGE_ARTIFACT": 3}
all_records.sort(key=lambda r: (rank[r["tier"]], -r["peak_sigma"]))
tier_counts = dict(Counter(r["tier"] for r in all_records))
plates_list = sorted(f for f in os.listdir("docs/plates") if f.endswith(".png"))

catalog = {
    "program": "TARTARUS",
    "version": "1.0.0",
    "site": "Hillside, Lancaster, UK (BNG SD 472 619)",
    "source_doi": "10.5281/zenodo.8253179",
    "total_profiles": total_profiles,
    "total_area_m2": round(sum(p["area_m2"] for p in plot_summaries), 1),
    "plots": plot_summaries,
    "tier_counts": tier_counts,
    "plates": plates_list,
    "records": all_records,
}

with open("docs/data/tartarus_catalog.json", "w") as f:
    json.dump(catalog, f, indent=2)
with open("docs/data/tartarus_voxels.json", "w") as f:
    json.dump(he_voxels_export, f, separators=(",", ":"))

cols = ["id", "plot", "tier", "morphology", "x_m", "y_m", "depth_m", "dx_m", "dy_m", "dz_m", "volume_m3",
        "peak_sigma", "ortho_dir1_peak_sigma", "ortho_dir1_pass", "freq250_peak_sigma", "freq250_pass"]
with open("docs/data/tartarus_targets.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in all_records:
        w.writerow({k: r[k] for k in cols})

print(f"\n=== ALL 6 HILLSIDE PLOTS COMPLETE: {total_profiles} PROFILES | {len(all_records)} RECORDS | {len(plates_list)} PLATES ===")
print("Tier counts:", tier_counts)
check_catalog("docs/data/tartarus_catalog.json")
