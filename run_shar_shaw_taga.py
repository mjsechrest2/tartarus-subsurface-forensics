"""Ingest and blind-verify Site #3: Shar Shaw Tagà (Kluane First Nation territory, Yukon, Canada).

Source: Baraer, M. (2024). GPR data collected at Shar Shaw Tagà in June 2023. Zenodo.
DOI: 10.5281/zenodo.10689923

Honesty & Verification Note:
- Uses the two co-located multi-frequency Manual Bistatic Transects (MBT-1: 20.0 m,
  MBT-2: 41.0 m) acquired across 3 independent antennas: 200 MHz (primary), 100 MHz, and 50 MHz.
  Note upstream filename typo: MBP-200-1.sgy is the 200 MHz pass for MBT-1.
- Depth conversion assumes v = 0.12 m/ns (typical dry/frozen subarctic glacial sediment;
  nominal max depth analyzed = 10.0 m). All records carry depth_nominal = True.
- Because MBT-1 and MBT-2 are 2D multi-frequency lines (no orthogonal 90° cross-pass),
  ortho_dir1_pass is strictly False and targets are capped at TIER_2_REPRODUCED
  (never promoted to TIER_1_CONFIRMED). Every record enforces geological_confirmation = False.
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
from scipy.ndimage import gaussian_filter, label

from tartarus.ci_gate import check_catalog
from tartarus.dsp import process_bscan
from tartarus.io_segy import read_sgy

DATA_DIR = "../data/shar_shaw_taga"
CATALOG_PATH = "docs/data/tartarus_catalog.json"
CSV_PATH = "docs/data/tartarus_targets.csv"
PLATES_DIR = "docs/plates"

V_MNS = 0.12          # Nominal subarctic/permafrost sediment velocity (m/ns)
MAX_DEPTH_M = 10.0    # Analyzed depth window (common to 200/100/50 MHz)
NX_GRID = 180         # Uniform horizontal bins for MBT-1 (up to 360 for MBT-2)
NZ_GRID = 96

TRANSECTS = [
    {
        "code": "YK-MBT1",
        "label": "MBT-1 (20 m)",
        "xlen": 20.0,
        "nx": 160,
        "files": {
            "200": ("MBP-200-1.sgy", 200.0),
            "100": ("MBT-100-1.sgy", 100.0),
            "050": ("MBT-050-1.sgy", 50.0),
        },
    },
    {
        "code": "YK-MBT2",
        "label": "MBT-2 (41 m)",
        "xlen": 41.0,
        "nx": 240,
        "files": {
            "200": ("MBT-200-2.sgy", 200.0),
            "100": ("MBT-100-2.sgy", 100.0),
            "050": ("MBT-050-2.sgy", 50.0),
        },
    },
]


def load_2d_grid(path, freq_mhz, xlen, nx, nz=NZ_GRID, max_depth_m=MAX_DEPTH_M, v_mns=V_MNS):
    """Load a SEG-Y transect, run TARTARUS DSP, map to uniform (nx, nz) depth grid, and log-z normalize."""
    raw, meta = read_sgy(path)
    env, _t0, dt_ns = process_bscan(raw, meta["tw_ns"], freq_mhz=freq_mhz)
    n_tr, n_s = env.shape

    max_s = int(min(n_s, (2.0 * max_depth_m / v_mns) / dt_ns))
    sx = meta["src_x"]
    x_valid = sx - sx[0]
    span = float(x_valid[-1]) if x_valid[-1] > 0.1 else xlen
    x_pos = np.clip(x_valid / span * xlen, 0.0, xlen)

    # Bin traces into uniform horizontal grid
    grid = np.zeros((nx, nz), dtype=np.float32)
    zi = np.linspace(0, max_s - 1, nz).astype(int)
    env_z = env[:, zi]
    xi_grid = np.linspace(0.0, xlen, nx)
    for k in range(nz):
        grid[:, k] = np.interp(xi_grid, x_pos, env_z[:, k])

    # Stabilized per-depth log-z normalization
    lg = np.log1p(np.maximum(0.0, grid))
    zg = np.zeros_like(lg, dtype=np.float32)
    for k in range(nz):
        col = lg[:, k]
        pos = col[col > 0]
        if pos.size < 8:
            continue
        mu = float(np.median(pos))
        sd = float(np.std(pos))
        zg[:, k] = np.clip((col - mu) / (sd + 1e-3), 0.0, 6.0)
    return gaussian_filter(zg, sigma=(1.0, 0.9)), meta


def extract_2d_anomalies(zg, xlen, max_depth_m=MAX_DEPTH_M, z_min_m=1.2, z_max_m=9.2, pct=95.0, min_px=45):
    nx, nz = zg.shape
    z0 = int(z_min_m / max_depth_m * nz)
    z1 = int(z_max_m / max_depth_m * nz)
    sub = zg[:, z0:z1]
    thr = float(np.percentile(sub, pct))
    lbl, n_comp = label(sub > thr)

    out = []
    for oid in range(1, n_comp + 1):
        pts = np.argwhere(lbl == oid)
        if len(pts) < min_px:
            continue
        xm, zm = pts.mean(axis=0)
        x_m = float(xm / (nx - 1) * xlen)
        z_m = float((zm + z0) / (nz - 1) * max_depth_m)
        dx = float((pts[:, 0].max() - pts[:, 0].min() + 1) / nx * xlen)
        dz = float((pts[:, 1].max() - pts[:, 1].min() + 1) / nz * max_depth_m)
        pk = float(sub[lbl == oid].max())
        mn = float(sub[lbl == oid].mean())
        out.append({
            "voxel_count": int(len(pts)),
            "volume_m3": round(dx * dz * 1.0, 2),  # 2D cross-sectional area proxy (m² per unit m)
            "x_m": round(x_m, 2),
            "y_m": 0.0,
            "depth_m": round(z_m, 2),
            "dx_m": round(dx, 2),
            "dy_m": 0.0,
            "dz_m": round(dz, 2),
            "x_min": round(float(pts[:, 0].min() / (nx - 1) * xlen), 2),
            "x_max": round(float(pts[:, 0].max() / (nx - 1) * xlen), 2),
            "y_min": 0.0,
            "y_max": 0.0,
            "z_min": round(float((pts[:, 1].min() + z0) / (nz - 1) * max_depth_m), 2),
            "z_max": round(float((pts[:, 1].max() + z0) / (nz - 1) * max_depth_m), 2),
            "peak_sigma": round(pk, 2),
            "mean_sigma": round(mn, 2),
            "aspect_ratio": round(dx / max(dz, 0.1), 2),
            "morphology": "LINEAR_HORIZON_SEG" if dx >= 4.0 and dx / max(dz, 0.1) >= 2.2 else "COMPACT_REFLECTOR",
        })
    out.sort(key=lambda r: (r["peak_sigma"], r["voxel_count"]), reverse=True)
    return out, thr


def box_2d_peak(zg, rec, xlen, max_depth_m=MAX_DEPTH_M):
    nx, nz = zg.shape
    ix0 = max(0, int(np.floor(rec["x_min"] / xlen * (nx - 1))))
    ix1 = min(nx, int(np.ceil(rec["x_max"] / xlen * (nx - 1))) + 1)
    iz0 = max(0, int(np.floor(rec["z_min"] / max_depth_m * (nz - 1))))
    iz1 = min(nz, int(np.ceil(rec["z_max"] / max_depth_m * (nz - 1))) + 1)
    patch = zg[ix0:ix1, iz0:iz1]
    return round(float(patch.max()), 2) if patch.size else 0.0


def make_3panel_plate(rec, grids, xlen, label_str, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.3), facecolor="#080a0d")
    panels = [
        (grids["200"], f"200 MHz Primary\n{rec['peak_sigma']:.2f}σ", "#f59e0b"),
        (grids["100"], f"100 MHz Cross-Freq\n{rec['freq100_peak_sigma']:.2f}σ [{'PASS' if rec['freq100_pass'] else 'FAIL'}]",
         "#34d399" if rec["freq100_pass"] else "#fb7185"),
        (grids["050"], f"50 MHz Deep Check\n{rec['freq050_peak_sigma']:.2f}σ [{'PASS' if rec['freq050_pass'] else 'FAIL'}]",
         "#34d399" if rec["freq050_pass"] else "#fb7185"),
    ]
    for ax, (zg, title, col) in zip(axes, panels):
        ax.imshow(zg.T, origin="upper", extent=[0, xlen, MAX_DEPTH_M, 0],
                  cmap="inferno", vmin=0.35, vmax=3.8, aspect="auto")
        ax.add_patch(patches.Rectangle(
            (rec["x_min"], rec["z_min"]), rec["dx_m"], rec["dz_m"],
            linewidth=1.8, edgecolor=col, facecolor="none"
        ))
        ax.set_title(title, color=col, fontsize=9.2, fontweight="bold", pad=7)
        ax.set_xlabel("Distance (m)", color="#94a3b8", fontsize=8)
        ax.tick_params(colors="#64748b", labelsize=7.2)
        for sp in ax.spines.values():
            sp.set_edgecolor("#1e293b")
    axes[0].set_ylabel("Nominal Depth (m)*", color="#94a3b8", fontsize=8)
    fig.suptitle(
        f"{rec['id']} · {label_str} · {rec['tier']} · {rec['depth_m']:.2f} m* ({rec['dx_m']}×{rec['dz_m']} m)",
        color="#f8fafc", fontsize=10.2, fontweight="bold", y=0.97
    )
    fig.text(
        0.5, 0.015,
        "*2D multi-frequency transect (no orthogonal 90° pass -> capped at TIER_2_REPRODUCED) · v = 0.12 m/ns nominal · Shar Shaw Tagà, Yukon (DOI 10.5281/zenodo.10689923)",
        ha="center", color="#64748b", fontsize=6.9
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.92])
    plt.savefig(out_path, dpi=110, facecolor="#080a0d")
    plt.close()


def main():
    os.makedirs(PLATES_DIR, exist_ok=True)
    yk_records = []
    yk_plots = []

    for tr in TRANSECTS:
        code = tr["code"]
        xlen = tr["xlen"]
        nx = tr["nx"]
        print(f"Processing {code} ({tr['label']}) across 200 / 100 / 50 MHz...")

        grids = {}
        for fkey, (fname, fmhz) in tr["files"].items():
            zg, _meta = load_2d_grid(os.path.join(DATA_DIR, fname), fmhz, xlen, nx)
            grids[fkey] = zg

        raw_t, thr = extract_2d_anomalies(grids["200"], xlen, min_px=45 if xlen < 25 else 55)
        print(f"  {code}: {len(raw_t)} raw 2D anomalies (threshold={thr:.2f}σ)")

        t_recs = []
        edge_m = 0.75
        for idx_t, t in enumerate(raw_t[:8], 1):
            tid = f"TAR-{code.replace('YK-', '')}-{idx_t:03d}"
            pk100 = box_2d_peak(grids["100"], t, xlen)
            pk050 = box_2d_peak(grids["050"], t, xlen)
            ok100 = pk100 >= 1.8
            ok050 = pk050 >= 1.8
            near_edge = (t["x_m"] < edge_m or t["x_m"] > xlen - edge_m)

            # Honest blind verification: 2D line has NO orthogonal 90° pass -> cap at TIER_2_REPRODUCED
            if (ok100 or ok050) and not near_edge:
                tier = "TIER_2_REPRODUCED"
            elif near_edge and not (ok100 and ok050):
                tier = "KILLED_EDGE_ARTIFACT"
            else:
                tier = "SINGLE_PASS_LEAD"

            rec = dict(t)
            rec.update({
                "id": tid,
                "site": "Shar Shaw Tagà, Yukon, Canada",
                "plot": code,
                "tier": tier,
                "near_edge": bool(near_edge),
                "ortho_dir1_peak_sigma": 0.0,
                "ortho_dir1_pass": False,
                "freq250_peak_sigma": max(pk100, pk050),
                "freq250_pass": bool(ok100 or ok050),
                "freq100_peak_sigma": pk100,
                "freq100_pass": bool(ok100),
                "freq050_peak_sigma": pk050,
                "freq050_pass": bool(ok050),
                "has_multifreq": True,
                "has_ortho": False,
                "depth_nominal": True,
                "geological_confirmation": False,
            })
            t_recs.append(rec)
            yk_records.append(rec)

        # Save top 2 multi-frequency plates per transect
        picks = sorted(
            t_recs,
            key=lambda r: ({"TIER_2_REPRODUCED": 2, "SINGLE_PASS_LEAD": 1, "KILLED_EDGE_ARTIFACT": 0}[r["tier"]],
                           r["freq250_peak_sigma"], r["peak_sigma"]),
            reverse=True
        )[:2]
        for rec in picks:
            out_p = os.path.join(PLATES_DIR, f"{rec['id']}.png")
            make_3panel_plate(rec, grids, xlen, tr["label"], out_p)
            print(f"  Saved plate: {out_p}")

        yk_plots.append({
            "code": code,
            "site": "Shar Shaw Tagà, Yukon, Canada",
            "size_m": f"{xlen} m (2D)",
            "area_m2": 0.0,
            "profiles": 3,
            "bng_origin": None,
            "elev_m": None,
            "has_multifreq": True,
            "has_ortho": False,
            "source_doi": "10.5281/zenodo.10689923",
            "notes": f"Co-located 200/100/50 MHz SEG-Y line ({tr['label']}); nominal v=0.12 m/ns; no orthogonal pass.",
            "records": len(t_recs),
            "tiers": dict(Counter(r["tier"] for r in t_recs)),
        })

    # Merge into existing catalog idempotently
    with open(CATALOG_PATH, "r") as f:
        cat = json.load(f)

    yk_codes = {t["code"] for t in TRANSECTS}
    existing_records = [r for r in cat["records"] if r.get("plot") not in yk_codes]
    existing_plots = [p for p in cat["plots"] if p["code"] not in yk_codes]

    all_records = existing_records + yk_records
    rank = {"TIER_1_CONFIRMED": 0, "TIER_2_REPRODUCED": 1, "SINGLE_PASS_LEAD": 2, "KILLED_EDGE_ARTIFACT": 3}
    all_records.sort(key=lambda r: (rank[r["tier"]], -r["peak_sigma"]))
    all_plots = existing_plots + yk_plots

    # Update sites list idempotently
    existing_sites = [s for s in cat.get("sites", []) if s["id"] != "shar-shaw-taga-yk"]
    yk_site = {
        "id": "shar-shaw-taga-yk",
        "name": "Shar Shaw Tagà",
        "region": "Kluane First Nation · Yukon, Canada",
        "source_doi": "10.5281/zenodo.10689923",
        "source_url": "https://zenodo.org/records/10689923",
        "plots": 2,
        "profiles": 6,
        "area_m2": 0.0,
        "records": len(yk_records),
        "acquisition": "2D multi-frequency (200/100/50 MHz) Prism2 SEG-Y lines",
    }
    all_sites = existing_sites + [yk_site]

    tier_counts = dict(Counter(r["tier"] for r in all_records))
    plates_list = sorted(f for f in os.listdir(PLATES_DIR) if f.endswith(".png"))

    cat_out = {
        "program": "TARTARUS",
        "version": "1.2.0",
        "site": "Multi-Site (Hillside UK + 41PT283 TX + Shar Shaw Tagà YK)",
        "sites": all_sites,
        "source_doi": "10.5281/zenodo.8253179, 10.5281/zenodo.56354, 10.5281/zenodo.10689923",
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

    print(f"\n=== SHAR SHAW TAGÀ COMPLETE: 6 PROFILES -> {len(yk_records)} RECORDS | {dict(Counter(r['tier'] for r in yk_records))} ===")
    print(f"=== GLOBAL CATALOG v1.2.0: {cat_out['total_profiles']} PROFILES | {len(all_records)} RECORDS | {len(plates_list)} PLATES ===")
    check_catalog(CATALOG_PATH)


if __name__ == "__main__":
    main()
