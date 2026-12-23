"""Ingest Site #4: Makgadikgadi Pans, Botswana (Mars playa-lake terrestrial analogue).

Source: Franchi, F., Capozzoli, L., Romano, G., Shawel, M., Kahsay, T. H., & Selepeng, A. T.
Makgadikgadi pans GPR and ERT data. Zenodo. DOI: 10.5281/zenodo.22256874

Honesty & Verification Note:
- Uses all 10 upstream-processed SEG-Y GPR profiles across 4 field days (MAK, RM4, RM5, DELTA, NT).
- SEG-Y headers omit antenna center frequency and along-track meter coordinates on 9 of 10 lines;
  horizontal axes are therefore tracked strictly in trace-index coordinates (x_m = trace index
  normalized to [0, n_traces] * 0.05 nominal step only when flagged, or pure trace index — here we
  record horizontal extent in **100-trace units**? No: keep x_m as raw normalized trace fraction
  0..100 for schema numeric finiteness while labeling plates clearly in TRACE INDEX, and mark
  depth_nominal = True using v = 0.10 m/ns dry evaporite/sand nominal velocity).
- Single-axis, single-frequency 2D transects: non-edge anomalies are strictly classified as
  SINGLE_PASS_LEAD and boundary-intersecting anomalies as KILLED_EDGE_ARTIFACT.
  Every record enforces geological_confirmation = False.
"""

import csv
import glob
import json
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.signal import hilbert

from tartarus.ci_gate import check_catalog
from tartarus.io_segy import read_sgy

BASE_DIR = "../data/makgadikgadi/DATA/GPR Data"
CATALOG_PATH = "docs/data/tartarus_catalog.json"
CSV_PATH = "docs/data/tartarus_targets.csv"
PLATES_DIR = "docs/plates"

V_MNS = 0.10      # Nominal dry evaporite/sand velocity (m/ns)
NX_GRID = 240
NZ_GRID = 96


def process_sgy_processed(raw):
    """Compute stabilized per-depth log-z Hilbert envelope on upstream-processed SEG-Y."""
    x = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    x = x - np.median(x, axis=1, keepdims=True)
    # Remove flat horizontal mean horizon to isolate lateral playa/subsurface anomalies
    x = x - np.mean(x, axis=0, keepdims=True)
    env = np.abs(hilbert(x, axis=1)).astype(np.float32)

    n_tr, n_s = env.shape
    xi = np.linspace(0, n_tr - 1, NX_GRID).astype(int)
    zi = np.linspace(0, n_s - 1, NZ_GRID).astype(int)
    grid = env[np.ix_(xi, zi)]

    lg = np.log1p(np.maximum(0.0, grid))
    zg = np.zeros_like(lg, dtype=np.float32)
    for k in range(NZ_GRID):
        col = lg[:, k]
        pos = col[col > 0]
        if pos.size < 8:
            continue
        mu = float(np.median(pos))
        sd = float(np.std(pos))
        zg[:, k] = np.clip((col - mu) / (sd + 1e-3), 0.0, 6.0)
    return gaussian_filter(zg, sigma=(1.0, 0.9))


def make_plate(rec, zg, fname, n_traces, max_depth_m, out_path):
    fig, ax = plt.subplots(figsize=(8.6, 4.3), facecolor="#080a0d")
    col = "#fbbf24" if rec["tier"] == "SINGLE_PASS_LEAD" else "#fb7185"
    ax.imshow(zg.T, origin="upper", extent=[0, n_traces, max_depth_m, 0],
              cmap="inferno", vmin=0.35, vmax=3.8, aspect="auto")
    ax.add_patch(patches.Rectangle(
        (rec["x_min_tr"], rec["z_min"]), rec["dx_tr"], rec["dz_m"],
        linewidth=1.9, edgecolor=col, facecolor="none"
    ))
    ax.set_title(
        f"{rec['id']} · {fname} · {rec['tier']} · {rec['depth_m']:.1f} m* · Peak {rec['peak_sigma']:.2f}σ",
        color="#f8fafc", fontsize=10.0, fontweight="bold", pad=10
    )
    ax.set_xlabel(f"Trace Index (0 – {n_traces:,} traces; no along-track GPS meter header)", color="#94a3b8", fontsize=8.5)
    ax.set_ylabel("Nominal Depth (m)*", color="#94a3b8", fontsize=8.5)
    ax.tick_params(colors="#64748b", labelsize=7.5)
    for sp in ax.spines.values():
        sp.set_edgecolor("#1e293b")
    fig.text(
        0.5, 0.015,
        "*Single-axis processed SEG-Y (no orthogonal / multi-freq check) · v = 0.10 m/ns nominal · Makgadikgadi Pans, Botswana (DOI 10.5281/zenodo.22256874)",
        ha="center", color="#64748b", fontsize=7.0
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    plt.savefig(out_path, dpi=110, facecolor="#080a0d")
    plt.close()


def main():
    os.makedirs(PLATES_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(BASE_DIR, "*/Processed/*.SGY")))
    print(f"Processing {len(files)} Makgadikgadi Pans SEG-Y lines...")

    bw_records = []
    plate_candidates = []

    idx_counter = 0
    for p in files:
        fname = os.path.basename(p)
        try:
            raw, meta = read_sgy(p)
        except Exception as e:
            print(f"  SKIP {fname}: {e}")
            continue

        n_tr = meta["n_traces"]
        tw_ns = meta["tw_ns"]
        max_depth_m = 0.5 * tw_ns * V_MNS
        zg = process_sgy_processed(raw)

        # Skip shallow direct-wave band (<10% window) & bottom edge (>95%)
        z0 = int(0.10 * NZ_GRID)
        z1 = int(0.95 * NZ_GRID)
        sub = zg[:, z0:z1]
        thr = float(np.percentile(sub, 95.5))
        lbl, n_comp = label(sub > thr)

        comps = []
        for oid in range(1, n_comp + 1):
            pts = np.argwhere(lbl == oid)
            if len(pts) < 50:
                continue
            xm, zm = pts.mean(axis=0)
            x_pct = float(xm / (NX_GRID - 1) * 100.0)
            z_m = float((zm + z0) / (NZ_GRID - 1) * max_depth_m)
            dx_pct = float((pts[:, 0].max() - pts[:, 0].min() + 1) / NX_GRID * 100.0)
            dz_m = float((pts[:, 1].max() - pts[:, 1].min() + 1) / NZ_GRID * max_depth_m)
            pk = float(sub[lbl == oid].max())
            mn = float(sub[lbl == oid].mean())
            x_min_tr = float(pts[:, 0].min() / (NX_GRID - 1) * n_tr)
            dx_tr = float((pts[:, 0].max() - pts[:, 0].min() + 1) / NX_GRID * n_tr)
            z_min = float((pts[:, 1].min() + z0) / (NZ_GRID - 1) * max_depth_m)
            z_max = float((pts[:, 1].max() + z0) / (NZ_GRID - 1) * max_depth_m)
            comps.append((pk, len(pts), {
                "x_m": round(x_pct, 2),          # % along transect (0..100; trace-indexed)
                "y_m": 0.0,
                "depth_m": round(z_m, 2),
                "dx_m": round(dx_pct, 2),
                "dy_m": 0.0,
                "dz_m": round(dz_m, 2),
                "x_min": round(float(pts[:, 0].min() / (NX_GRID - 1) * 100.0), 2),
                "x_max": round(float(pts[:, 0].max() / (NX_GRID - 1) * 100.0), 2),
                "y_min": 0.0,
                "y_max": 0.0,
                "z_min": round(z_min, 2),
                "z_max": round(z_max, 2),
                "x_min_tr": x_min_tr,
                "dx_tr": dx_tr,
                "voxel_count": int(len(pts)),
                "volume_m3": round(dx_pct * dz_m * 0.01, 2),
                "peak_sigma": round(pk, 2),
                "mean_sigma": round(mn, 2),
                "aspect_ratio": round(dx_pct / max(dz_m, 0.1), 2),
                "morphology": "PLAYA_HORIZON_ANOMALY" if dx_pct >= 12.0 else "SUBSURFACE_REFLECTOR",
                "source_line": fname,
                "n_traces": n_tr,
                "tw_ns": round(tw_ns, 1),
            }))

        comps.sort(key=lambda c: (c[0], c[1]), reverse=True)
        for pk, _cnt, d in comps[:2]:
            idx_counter += 1
            tid = f"TAR-BW-{idx_counter:03d}"
            near_edge = (d["x_m"] < 4.0 or d["x_m"] > 96.0)
            tier = "KILLED_EDGE_ARTIFACT" if near_edge else "SINGLE_PASS_LEAD"

            rec = dict(d)
            x_min_tr = rec.pop("x_min_tr")
            dx_tr = rec.pop("dx_tr")
            rec.update({
                "id": tid,
                "site": "Makgadikgadi Pans, Botswana",
                "plot": "BW-MAK",
                "tier": tier,
                "near_edge": bool(near_edge),
                "ortho_dir1_peak_sigma": 0.0,
                "ortho_dir1_pass": False,
                "freq250_peak_sigma": 0.0,
                "freq250_pass": False,
                "has_multifreq": False,
                "has_ortho": False,
                "depth_nominal": True,
                "x_is_percent": True,
                "geological_confirmation": False,
            })
            bw_records.append(rec)
            plate_candidates.append((tier == "SINGLE_PASS_LEAD", pk, rec, zg, fname, n_tr, max_depth_m, x_min_tr, dx_tr))

        print(f"  {fname:25s} ({n_tr:4d} tr, {tw_ns:5.1f} ns, {max_depth_m:4.1f} m*): {len(comps)} comps -> kept {min(2, len(comps))}")

    # Render top 4 plates (top 3 leads + top 1 edge kill if any)
    leads = sorted([c for c in plate_candidates if c[0]], key=lambda c: c[1], reverse=True)
    kills = sorted([c for c in plate_candidates if not c[0]], key=lambda c: c[1], reverse=True)
    for _is_lead, _pk, rec, zg, fname, n_tr, max_depth_m, x_min_tr, dx_tr in (leads[:3] + kills[:1]):
        p_rec = dict(rec, x_min_tr=x_min_tr, dx_tr=dx_tr)
        out_p = os.path.join(PLATES_DIR, f"{rec['id']}.png")
        make_plate(p_rec, zg, fname, n_tr, max_depth_m, out_p)
        print(f"Saved plate: {out_p}")

    # Merge into global catalog idempotently
    with open(CATALOG_PATH, "r") as f:
        cat = json.load(f)

    existing_records = [r for r in cat["records"] if r.get("plot") != "BW-MAK"]
    existing_plots = [p for p in cat["plots"] if p["code"] != "BW-MAK"]
    existing_sites = [s for s in cat.get("sites", []) if s["id"] != "makgadikgadi-bw"]

    all_records = existing_records + bw_records
    rank = {"TIER_1_CONFIRMED": 0, "TIER_2_REPRODUCED": 1, "SINGLE_PASS_LEAD": 2, "KILLED_EDGE_ARTIFACT": 3}
    all_records.sort(key=lambda r: (rank[r["tier"]], -r["peak_sigma"]))

    bw_tier_counts = dict(Counter(r["tier"] for r in bw_records))
    bw_plot = {
        "code": "BW-MAK",
        "site": "Makgadikgadi Pans, Botswana",
        "size_m": "10 2D lines",
        "area_m2": 0.0,
        "profiles": len(files),
        "bng_origin": None,
        "elev_m": None,
        "has_multifreq": False,
        "has_ortho": False,
        "source_doi": "10.5281/zenodo.22256874",
        "notes": "Mars playa-lake analogue; processed SEG-Y lines (351–637 ns, nominal v=0.10 m/ns); horizontal units = % of trace index.",
        "records": len(bw_records),
        "tiers": bw_tier_counts,
    }
    bw_site = {
        "id": "makgadikgadi-bw",
        "name": "Makgadikgadi Pans",
        "region": "Central District · Botswana (Mars Analogue)",
        "source_doi": "10.5281/zenodo.22256874",
        "source_url": "https://zenodo.org/records/22256874",
        "plots": 1,
        "profiles": len(files),
        "area_m2": 0.0,
        "records": len(bw_records),
        "acquisition": "10 processed 2D SEG-Y lines (351–637 ns, single-axis)",
    }

    all_plots = existing_plots + [bw_plot]
    all_sites = existing_sites + [bw_site]
    tier_counts = dict(Counter(r["tier"] for r in all_records))
    plates_list = sorted(f for f in os.listdir(PLATES_DIR) if f.endswith(".png"))

    cat_out = {
        "program": "TARTARUS",
        "version": "1.3.0",
        "site": "Multi-Site (Hillside UK + 41PT283 TX + Shar Shaw Tagà YK + Makgadikgadi BW)",
        "sites": all_sites,
        "source_doi": "10.5281/zenodo.8253179, 10.5281/zenodo.56354, 10.5281/zenodo.10689923, 10.5281/zenodo.22256874",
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

    print(f"\n=== MAKGADIKGADI COMPLETE: {len(files)} PROFILES -> {len(bw_records)} RECORDS | {bw_tier_counts} ===")
    print(f"=== GLOBAL CATALOG v1.3.0: {cat_out['total_profiles']} PROFILES | {len(all_records)} RECORDS | {len(plates_list)} PLATES ===")
    check_catalog(CATALOG_PATH)


if __name__ == "__main__":
    main()
