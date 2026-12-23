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
from tartarus.verifier import blind_verify_targets
from tartarus.ci_gate import check_catalog

ZIP_PATH = "../data/hillside/hillside.zip"
XLEN, YLEN, MAX_DEPTH = 7.6, 24.0, 2.6
NX, NY, NZ = 76, 144, 64

# 1. Stream all 3 independent radar surveys directly from Zenodo archive
print("Loading HE(500)/Dir2 (61 primary profiles)...")
l_dir2 = load_lines_from_zip(ZIP_PATH, "HE(500)/Dir2/", line_start=21, line_spacing=0.4, max_len_m=YLEN)
print("Loading HE(500)/Dir1 (20 orthogonal 90° profiles)...")
l_dir1 = load_lines_from_zip(ZIP_PATH, "HE(500)/Dir1/", line_start=1, line_spacing=0.4, max_len_m=XLEN)
print("Loading HE(250)/Dir1 (20 independent 250 MHz profiles)...")
l_f250 = load_lines_from_zip(ZIP_PATH, "HE(250)/Dir1/", line_start=109, line_spacing=0.4, max_len_m=XLEN)
print(f"Loaded: Dir2={len(l_dir2)}, Dir1={len(l_dir1)}, 250MHz={len(l_f250)} (Total={len(l_dir2)+len(l_dir1)+len(l_f250)} profiles)")

# 2. Reconstruct 3 independent normalized 3D voxel cubes
zc_dir2 = build_volume(l_dir2, axis="y", xlen=XLEN, ylen=YLEN, nx=NX, ny=NY, nz=NZ, max_depth_m=MAX_DEPTH)
zc_dir1 = build_volume(l_dir1, axis="x", xlen=XLEN, ylen=YLEN, nx=NX, ny=NY, nz=NZ, max_depth_m=MAX_DEPTH)
zc_f250 = build_volume(l_f250, axis="x", xlen=XLEN, ylen=YLEN, nx=NX, ny=NY, nz=NZ, max_depth_m=MAX_DEPTH)

# 3. Extract anomalies from primary Dir2 cube (0.45m .. 1.85m soil zone)
raw_targets, thr_sig, (z0, z1) = extract_anomalies(zc_dir2, XLEN, YLEN, MAX_DEPTH, z_min_m=0.45, z_max_m=1.85, pct=95.5, min_vox=55)

# 4. Run blind orthogonal + multi-frequency falsification across all 3 channels
verified = blind_verify_targets(raw_targets[:18], zc_dir1, zc_f250, XLEN, YLEN, MAX_DEPTH)

# 5. Render 3-panel visual falsification plates for top 10 targets
os.makedirs("docs/plates", exist_ok=True)
for rec in verified[:10]:
    zi = int(np.clip(round(rec["depth_m"] / MAX_DEPTH * (NZ - 1)), 0, NZ - 1))
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 5.2), facecolor="#05080f")
    panels = [
        (zc_dir2[:, :, zi], f"500 MHz Dir2 (Primary)\nPeak {rec['peak_sigma']:.2f}σ", "#38bdf8"),
        (zc_dir1[:, :, zi], f"500 MHz Dir1 (90° Ortho)\nPeak {rec['ortho_dir1_peak_sigma']:.2f}σ  [{'PASS' if rec['ortho_dir1_pass'] else 'FAIL'}]", "#34d399" if rec["ortho_dir1_pass"] else "#fb7185"),
        (zc_f250[:, :, zi], f"250 MHz (Multi-Freq)\nPeak {rec['freq250_peak_sigma']:.2f}σ  [{'PASS' if rec['freq250_pass'] else 'FAIL'}]", "#34d399" if rec["freq250_pass"] else "#fb7185"),
    ]
    for ax, (sl, title, col) in zip(axes, panels):
        ax.imshow(sl, origin="lower", extent=[0, XLEN, 0, YLEN], cmap="inferno", vmin=0.4, vmax=3.8, aspect="auto")
        rect = patches.Rectangle((rec["x_min"], rec["y_min"]), rec["dx_m"], rec["dy_m"],
                                 linewidth=1.8, edgecolor=col, facecolor="none")
        ax.add_patch(rect)
        ax.set_title(title, color=col, fontsize=10, fontweight="bold", pad=8)
        ax.tick_params(colors="#64748b", labelsize=7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#1e293b")
    fig.suptitle(f"{rec['id']}  ·  {rec['tier']}  ·  {rec['morphology']}  ·  Depth {rec['depth_m']:.2f} m ({rec['dx_m']}×{rec['dy_m']}×{rec['dz_m']} m)",
                 color="#f8fafc", fontsize=11, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(f"docs/plates/{rec['id']}.png", dpi=115, facecolor="#05080f")
    plt.close()

# 6. Export voxel payload for embedded Three.js 3D portal viewer
sub = zc_dir2[:, :, z0:z1]
v_thr = float(np.percentile(sub, 95.8))
idx = np.argwhere(sub > v_thr)
vals = sub[idx[:, 0], idx[:, 1], idx[:, 2]]
if len(vals) > 6500:
    tk = np.argsort(vals)[-6500:]
    idx = idx[tk]; vals = vals[tk]
voxels = []
for (yi, xi, zi), v in zip(idx, vals):
    voxels.append([
        round(float((xi / (NX - 1) - 0.5) * XLEN), 2),
        round(float(-((zi + z0) / (NZ - 1) * MAX_DEPTH) * 3.0), 2),
        round(float((yi / (NY - 1) - 0.5) * YLEN), 2),
        round(float(v), 2),
    ])

tier_counts = dict(Counter(r["tier"] for r in verified))
catalog = {
    "program": "TARTARUS",
    "version": "1.0.0",
    "site": "Hillside Plot HE (Lancaster, UK — BNG SD 472 619)",
    "source_doi": "10.5281/zenodo.8253179",
    "survey_dimensions_m": [XLEN, YLEN, MAX_DEPTH],
    "total_profiles": len(l_dir2) + len(l_dir1) + len(l_f250),
    "channels": {
        "dir2_500mhz_lines": len(l_dir2),
        "dir1_500mhz_ortho_lines": len(l_dir1),
        "dir1_250mhz_lines": len(l_f250),
    },
    "tier_counts": tier_counts,
    "records": verified,
}

with open("docs/data/tartarus_catalog.json", "w") as f:
    json.dump(catalog, f, indent=2)

with open("docs/data/tartarus_voxels.json", "w") as f:
    json.dump({"xlen": XLEN, "ylen": YLEN, "pts": voxels}, f, separators=(",", ":"))

# GeoJSON (local meters CRS documented)
geojson = {
    "type": "FeatureCollection",
    "properties": {"site": catalog["site"], "source_doi": catalog["source_doi"], "crs_note": "Local Plot HE meters (HE(1)=347278.47E,461916.16N BNG)"},
    "features": [
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [r["x_m"], r["y_m"], -r["depth_m"]]},
            "properties": {k: v for k, v in r.items() if k not in ("x_min","x_max","y_min","y_max","z_min","z_max")},
        }
        for r in verified
    ],
}
with open("docs/data/tartarus_targets.geojson", "w") as f:
    json.dump(geojson, f, indent=2)

# CSV export
cols = ["id", "tier", "morphology", "x_m", "y_m", "depth_m", "dx_m", "dy_m", "dz_m", "volume_m3",
        "peak_sigma", "ortho_dir1_peak_sigma", "ortho_dir1_pass", "freq250_peak_sigma", "freq250_pass"]
with open("docs/data/tartarus_targets.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in verified:
        w.writerow({k: r[k] for k in cols})

print("\n=== TARTARUS v1.0 BLIND 3-CHANNEL VERIFICATION ===")
print("Tier counts:", tier_counts)
for r in verified[:10]:
    print(f"  {r['id']} | {r['tier']:20s} | {r['morphology']:16s} | ({r['x_m']:4.1f},{r['y_m']:4.1f},z={r['depth_m']:.2f}m) | D2={r['peak_sigma']:.2f}σ | D1={r['ortho_dir1_peak_sigma']:.2f}σ({'P' if r['ortho_dir1_pass'] else 'F'}) | 250={r['freq250_peak_sigma']:.2f}σ({'P' if r['freq250_pass'] else 'F'})")

check_catalog("docs/data/tartarus_catalog.json")
