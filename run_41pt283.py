"""Ingest and analyze Site #2: Antelope Creek archaeological site 41PT283 (Potter County, Texas).

Source: Selden Jr., R. Z. (2016). Ground-Penetrating Radar (GPR) Data from 41PT283 in
Potter County, Texas. Zenodo. DOI: 10.5281/zenodo.56354

Honesty & Verification Note:
- Raw ASCII export omits antenna frequency and time-window metadata. We apply explicitly
  documented nominal assumptions consistent with GSSI SIR-3000 archaeological grids:
  time window = 60.0 ns, nominal center frequency = 400 MHz, dry panhandle soil velocity = 0.10 m/ns
  (max nominal depth = 3.0 m).
- Acquisition is single-axis (X-axis only, zig-zag alternating direction) and single-frequency.
  Under TARTARUS blind verification rules, non-edge anomalies are strictly classified as
  SINGLE_PASS_LEAD and boundary-intersecting anomalies as KILLED_EDGE_ARTIFACT
  (zero false Tier-1/Tier-2 inflation). Every record sets geological_confirmation = False.
"""

import csv
import json
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from tartarus.ci_gate import check_catalog
from tartarus.cube import build_volume, extract_anomalies

DATA_DIR = "../data/41pt283"
CATALOG_PATH = "docs/data/tartarus_catalog.json"
CSV_PATH = "docs/data/tartarus_targets.csv"
PLATES_DIR = "docs/plates"

# Grid & nominal acquisition parameters
N_LINES = 29
LINE_SPACING_M = 0.50
YLEN = (N_LINES - 1) * LINE_SPACING_M  # 14.0 m across 29 lines @ 0.50 m
XLEN = 14.0  # 15 uniform markers spaced 110 traces apart (0..1540); Zenodo notes 13 x 14 m grid
MAX_MARKER_TRACE = 1540  # Common 15-marker span (0..1540)

TW_NS = 60.0
FREQ_MHZ = 400.0
V_MNS = 0.10
MAX_DEPTH = 0.5 * TW_NS * V_MNS  # 3.0 m nominal

NX, NY, NZ = 112, 84, 64
EDGE_MARGIN_M = 0.45


def load_41pt283_lines():
    """Load all 29 zig-zag ASCII GPR transects and normalize to common marker span."""
    lines = []
    for idx in range(1, N_LINES + 1):
        path = os.path.join(DATA_DIR, f"{idx:03d}.txt")
        rows = []
        with open(path, "r") as f:
            for line in f:
                s = line.strip()
                if s:
                    rows.append([int(x) for x in s.split("\t")])
        arr = np.array(rows, dtype=np.float32)
        # Row 0 = trace index, Row 1 = distance marker (25600 every 110 traces), Rows 2..511 = radar samples
        samples = arr[2:, :]  # shape: (510, n_traces)
        n_tr = samples.shape[1]

        # Align/trim to common 15-marker span (0..1540); pad slightly for line 009 (1492 traces)
        if n_tr >= MAX_MARKER_TRACE:
            aligned = samples[:, :MAX_MARKER_TRACE]
        else:
            pad_w = MAX_MARKER_TRACE - n_tr
            aligned = np.pad(samples, ((0, 0), (0, pad_w)), mode="edge")

        # Transpose to (n_traces, n_samples) expected by tartarus.cube.build_volume
        data = aligned.T.astype(np.float32)
        flip = (idx % 2 == 0)  # Verified zig-zag from 41PT283.png: 001 L->R, 002 R->L
        pos_m = (idx - 1) * LINE_SPACING_M
        lines.append({
            "name": f"{idx:03d}.txt",
            "data": data,
            "tw_ns": TW_NS,
            "freq_mhz": FREQ_MHZ,
            "flip": flip,
            "pos_m": pos_m,
        })
    return lines


def make_plate(rec, zc, out_path):
    """Render dual-panel forensic evidence plate: depth plan slice + B-scan cross-section."""
    zi = int(np.clip(round(rec["depth_m"] / MAX_DEPTH * (NZ - 1)), 0, NZ - 1))
    yi = int(np.clip(round(rec["y_m"] / YLEN * (NY - 1)), 0, NY - 1))

    col = "#fbbf24" if rec["tier"] == "SINGLE_PASS_LEAD" else "#fb7185"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 4.4), facecolor="#080a0d")

    # Left: Plan-view depth slice
    ax1.imshow(zc[:, :, zi], origin="lower", extent=[0, XLEN, 0, YLEN],
               cmap="inferno", vmin=0.4, vmax=3.8, aspect="auto")
    ax1.add_patch(patches.Rectangle(
        (rec["x_min"], rec["y_min"]), rec["dx_m"], rec["dy_m"],
        linewidth=1.8, edgecolor=col, facecolor="none"
    ))
    ax1.axhline(rec["y_m"], color="#38bdf8", linewidth=0.9, linestyle="--", alpha=0.75)
    ax1.set_title(f"Plan Depth Slice @ {rec['depth_m']:.2f} m*\n{rec['peak_sigma']:.2f}σ",
                  color=col, fontsize=9.5, fontweight="bold", pad=7)
    ax1.set_xlabel("X (m) · single-axis zig-zag", color="#94a3b8", fontsize=8)
    ax1.set_ylabel("Y (m) · 29 lines @ 0.50 m", color="#94a3b8", fontsize=8)

    # Right: X-Z B-scan cross-section through anomaly centroid
    ax2.imshow(zc[yi, :, :].T, origin="upper", extent=[0, XLEN, MAX_DEPTH, 0],
               cmap="inferno", vmin=0.4, vmax=3.8, aspect="auto")
    ax2.add_patch(patches.Rectangle(
        (rec["x_min"], rec["z_min"]), rec["dx_m"], rec["dz_m"],
        linewidth=1.8, edgecolor=col, facecolor="none"
    ))
    ax2.set_title(f"Cross-Section @ Y={rec['y_m']:.2f} m\nNO ORTHO / MULTI-FREQ",
                  color="#94a3b8", fontsize=9.5, fontweight="bold", pad=7)
    ax2.set_xlabel("X (m)", color="#94a3b8", fontsize=8)
    ax2.set_ylabel("Nominal Depth (m)*", color="#94a3b8", fontsize=8)

    for ax in (ax1, ax2):
        ax.tick_params(colors="#64748b", labelsize=7.5)
        for sp in ax.spines.values():
            sp.set_edgecolor("#1e293b")

    fig.suptitle(
        f"{rec['id']} · {rec['tier']} · {rec['depth_m']:.2f} m* ({rec['dx_m']}×{rec['dy_m']} m)",
        color="#f8fafc", fontsize=10.5, fontweight="bold", y=0.97
    )
    fig.text(
        0.5, 0.015,
        "*Nominal depth assumes 60 ns window / 0.10 m/ns velocity (unverified ASCII export) · Site: 41PT283, Potter County TX (DOI 10.5281/zenodo.56354)",
        ha="center", color="#64748b", fontsize=7
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.92])
    plt.savefig(out_path, dpi=110, facecolor="#080a0d")
    plt.close()


def main():
    os.makedirs(PLATES_DIR, exist_ok=True)
    print("Loading 29 zig-zag GPR transects from 41PT283...")
    lines = load_41pt283_lines()

    print("Building 3D voxel cube (112×84×64)...")
    zc = build_volume(lines, axis="y", xlen=XLEN, ylen=YLEN,
                      nx=NX, ny=NY, nz=NZ, max_depth_m=MAX_DEPTH, v_mns=V_MNS)

    raw_targets, thr_s, _ = extract_anomalies(
        zc, XLEN, YLEN, MAX_DEPTH,
        z_min_m=0.35, z_max_m=2.30, pct=95.5, min_vox=55
    )
    print(f"Extracted {len(raw_targets)} raw 3D connected anomalies (threshold={thr_s:.2f}σ).")

    tx_records = []
    for idx_t, t in enumerate(raw_targets[:18], 1):
        tid = f"TAR-TX-{idx_t:03d}"
        near_edge = (
            t["x_m"] < EDGE_MARGIN_M or t["x_m"] > XLEN - EDGE_MARGIN_M or
            t["y_m"] < EDGE_MARGIN_M or t["y_m"] > YLEN - EDGE_MARGIN_M
        )
        # Honest blind verification: single-axis, single-frequency cannot reach Tier-1 or Tier-2
        tier = "KILLED_EDGE_ARTIFACT" if near_edge else "SINGLE_PASS_LEAD"

        rec = dict(t)
        rec.update({
            "id": tid,
            "site": "41PT283, Potter County, TX",
            "plot": "TX-41PT283",
            "tier": tier,
            "near_edge": bool(near_edge),
            "ortho_dir1_peak_sigma": 0.0,
            "ortho_dir1_pass": False,
            "freq250_peak_sigma": 0.0,
            "freq250_pass": False,
            "has_multifreq": False,
            "has_ortho": False,
            "depth_nominal": True,
            "geological_confirmation": False,
        })
        tx_records.append(rec)

    # Render top 4 evidence plates (top 3 SINGLE_PASS_LEAD + top 1 KILLED_EDGE_ARTIFACT if present)
    leads = [r for r in tx_records if r["tier"] == "SINGLE_PASS_LEAD"]
    killed = [r for r in tx_records if r["tier"] == "KILLED_EDGE_ARTIFACT"]
    plate_picks = leads[:3] + killed[:1]
    for rec in plate_picks:
        out_p = os.path.join(PLATES_DIR, f"{rec['id']}.png")
        make_plate(rec, zc, out_p)
        print(f"Saved plate: {out_p}")

    # Load existing Hillside catalog and integrate TX-41PT283 cleanly
    with open(CATALOG_PATH, "r") as f:
        cat = json.load(f)

    # Idempotent: strip any prior TX-41PT283 entries before appending
    existing_records = [r for r in cat["records"] if r.get("plot") != "TX-41PT283"]
    for r in existing_records:
        r.setdefault("site", "Hillside, Lancaster, UK")
        r.setdefault("has_ortho", True)
        r.setdefault("depth_nominal", False)

    all_records = existing_records + tx_records
    rank = {"TIER_1_CONFIRMED": 0, "TIER_2_REPRODUCED": 1, "SINGLE_PASS_LEAD": 2, "KILLED_EDGE_ARTIFACT": 3}
    all_records.sort(key=lambda r: (rank[r["tier"]], -r["peak_sigma"]))

    existing_plots = [p for p in cat["plots"] if p["code"] != "TX-41PT283"]
    tx_tier_counts = dict(Counter(r["tier"] for r in tx_records))
    tx_plot_summary = {
        "code": "TX-41PT283",
        "site": "41PT283, Potter County, TX",
        "size_m": f"{XLEN} × {YLEN}",
        "area_m2": round(XLEN * YLEN, 1),
        "profiles": N_LINES,
        "bng_origin": None,
        "elev_m": None,
        "has_multifreq": False,
        "has_ortho": False,
        "source_doi": "10.5281/zenodo.56354",
        "notes": "Single-axis zig-zag ASCII export (nominal 60 ns / 400 MHz / 0.10 m/ns; no GPS coords in metadata).",
        "records": len(tx_records),
        "tiers": tx_tier_counts,
    }
    all_plots = existing_plots + [tx_plot_summary]
    tier_counts = dict(Counter(r["tier"] for r in all_records))
    plates_list = sorted(f for f in os.listdir(PLATES_DIR) if f.endswith(".png"))

    cat_out = {
        "program": "TARTARUS",
        "version": "1.1.0",
        "site": "Multi-Site (Hillside, Lancaster, UK + 41PT283, Potter County, TX)",
        "sites": [
            {
                "id": "hillside-uk",
                "name": "Hillside, Lancaster, UK",
                "region": "BNG SD 472 619 · Lancashire, UK",
                "source_doi": "10.5281/zenodo.8253179",
                "source_url": "https://zenodo.org/records/8253179",
                "plots": 6,
                "profiles": sum(p["profiles"] for p in existing_plots),
                "area_m2": round(sum(p["area_m2"] for p in existing_plots), 1),
                "records": len(existing_records),
                "acquisition": "Dual-axis ortho + multi-frequency (HE/HF) MALÅ .rd3",
            },
            {
                "id": "41pt283-tx",
                "name": "Antelope Creek Site 41PT283",
                "region": "BLM Cross Bar · Potter County, TX, USA",
                "source_doi": "10.5281/zenodo.56354",
                "source_url": "https://zenodo.org/records/56354",
                "plots": 1,
                "profiles": N_LINES,
                "area_m2": round(XLEN * YLEN, 1),
                "records": len(tx_records),
                "acquisition": "Single-axis zig-zag ASCII (nominal 60 ns / 400 MHz / 0.10 m/ns)",
            },
        ],
        "source_doi": "10.5281/zenodo.8253179, 10.5281/zenodo.56354",
        "total_profiles": sum(p["profiles"] for p in all_plots),
        "total_area_m2": round(sum(p["area_m2"] for p in all_plots), 1),
        "plots": all_plots,
        "tier_counts": tier_counts,
        "plates": plates_list,
        "records": all_records,
    }

    with open(CATALOG_PATH, "w") as f:
        json.dump(cat_out, f, indent=2)

    cols = [
        "id", "site", "plot", "tier", "morphology", "x_m", "y_m", "depth_m",
        "dx_m", "dy_m", "dz_m", "volume_m3", "peak_sigma",
        "ortho_dir1_peak_sigma", "ortho_dir1_pass", "freq250_peak_sigma", "freq250_pass"
    ]
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_records:
            w.writerow({k: r.get(k, "") for k in cols})

    print(f"\n=== 41PT283 COMPLETE: {N_LINES} PROFILES -> {len(tx_records)} RECORDS | {tx_tier_counts} ===")
    print(f"=== GLOBAL CATALOG v1.1.0: {cat_out['total_profiles']} PROFILES | {len(all_records)} RECORDS | {len(plates_list)} PLATES ===")
    check_catalog(CATALOG_PATH)


if __name__ == "__main__":
    main()
