"""Render multi-physics ERT cross-sections for Makgadikgadi Pans, Botswana (DOI 10.5281/zenodo.22256874).

Source: Franchi, F., Capozzoli, L., Romano, G., Shawel, M., Kahsay, T. H., & Selepeng, A. T.
Adds deep (~100 m) inverted Electrical Resistivity Tomography (Line A & Line B) as independent
multi-physics context alongside the 10 shallow GPR lines in Site #4 (BW-MAK).
"""

import json
import os
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata

from tartarus.ci_gate import check_catalog

ZIP_PATH = "../data/makgadikgadi/DATA.zip"
CATALOG_PATH = "docs/data/tartarus_catalog.json"
OUT_PLATE = "docs/plates/TAR-BW-ERT.png"


def load_ert(zf, member, encoding):
    txt = zf.read(member).decode(encoding, errors="replace")
    xs, zs, lr = [], [], []
    for line in txt.splitlines()[1:]:
        s = line.strip()
        if not s:
            continue
        parts = s.split(",")
        if len(parts) < 3:
            continue
        try:
            xs.append(float(parts[0]))
            zs.append(float(parts[1]))
            lr.append(float(parts[2]))
        except ValueError:
            continue
    return np.array(xs), np.array(zs), np.array(lr)


def main():
    os.makedirs("docs/plates", exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        xa, za, ra = load_ert(zf, "DATA/ERT Data/Line A_xyz.dat", "utf-16")
        xb, zb, rb = load_ert(zf, "DATA/ERT Data/Line B_xyz.dat", "utf-8-sig")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.4, 6.2), facecolor="#080a0d")
    panels = [
        (ax1, xa, za, ra, f"ERT Line A · 1,165 m × 104 m depth · {len(xa):,} inverted cells · ρ = {10**ra.min():.2f}–{10**ra.max():.1f} Ω·m"),
        (ax2, xb, zb, rb, f"ERT Line B · 1,160 m × 99 m depth · {len(xb):,} inverted cells · ρ = {10**rb.min():.2f}–{10**rb.max():.1f} Ω·m"),
    ]
    im_last = None
    for ax, x, z, r, title in panels:
        xi = np.linspace(x.min(), x.max(), 260)
        zi = np.linspace(z.min(), z.max(), 90)
        Xg, Zg = np.meshgrid(xi, zi)
        Rg = griddata((x, z), r, (Xg, Zg), method="linear")
        im_last = ax.pcolormesh(Xg, Zg, Rg, cmap="turbo_r", vmin=-0.95, vmax=0.75, shading="auto")
        ax.set_title(title, color="#f8fafc", fontsize=9.3, fontweight="bold", pad=6, loc="left")
        ax.set_ylabel("Depth (m)", color="#94a3b8", fontsize=8.5)
        ax.tick_params(colors="#64748b", labelsize=7.5)
        for sp in ax.spines.values():
            sp.set_edgecolor("#1e293b")
        ax.set_facecolor("#080a0d")

    ax2.set_xlabel("Profile Distance (m)", color="#94a3b8", fontsize=8.5)
    cbar = fig.colorbar(im_last, ax=[ax1, ax2], fraction=0.025, pad=0.02)
    cbar.set_label("log₁₀(ρ)  [Ω·m]  ← Hypersaline brine | Less conductive sediment →", color="#cbd5e1", fontsize=8.0)
    cbar.ax.tick_params(colors="#94a3b8", labelsize=7.5)

    fig.suptitle(
        "TAR-BW-ERT · Makgadikgadi Pans Multi-Physics Context (Inverted 2D ERT)",
        color="#f59e0b", fontsize=11.0, fontweight="bold", y=0.975
    )
    fig.text(
        0.46, 0.015,
        "Sub-0.5 Ω·m conductive core explains shallow GPR attenuation across pan margins · Source: Franchi et al. (DOI 10.5281/zenodo.22256874)",
        ha="center", color="#64748b", fontsize=7.0
    )
    plt.subplots_adjust(left=0.08, right=0.87, top=0.91, bottom=0.10, hspace=0.32)
    plt.savefig(OUT_PLATE, dpi=115, facecolor="#080a0d")
    plt.close()
    print(f"Saved plate: {OUT_PLATE} ({os.path.getsize(OUT_PLATE)} bytes)")

    # Attach multi-physics ERT summary to catalog & bump v1.4.0
    with open(CATALOG_PATH) as f:
        cat = json.load(f)

    cat["version"] = "1.4.0"
    cat["multiphysics_ert"] = [
        {
            "id": "TAR-BW-ERT-A",
            "site": "Makgadikgadi Pans, Botswana",
            "source_file": "Line A_xyz.dat",
            "source_doi": "10.5281/zenodo.22256874",
            "cells": int(len(xa)),
            "length_m": round(float(xa.max() - xa.min()), 1),
            "max_depth_m": round(float(abs(za.min())), 1),
            "rho_min_ohm_m": round(float(10 ** ra.min()), 2),
            "rho_max_ohm_m": round(float(10 ** ra.max()), 2),
            "plate": "TAR-BW-ERT.png",
        },
        {
            "id": "TAR-BW-ERT-B",
            "site": "Makgadikgadi Pans, Botswana",
            "source_file": "Line B_xyz.dat",
            "source_doi": "10.5281/zenodo.22256874",
            "cells": int(len(xb)),
            "length_m": round(float(xb.max() - xb.min()), 1),
            "max_depth_m": round(float(abs(zb.min())), 1),
            "rho_min_ohm_m": round(float(10 ** rb.min()), 2),
            "rho_max_ohm_m": round(float(10 ** rb.max()), 2),
            "plate": "TAR-BW-ERT.png",
        },
    ]
    cat["plates"] = sorted(f for f in os.listdir("docs/plates") if f.endswith(".png"))

    with open(CATALOG_PATH, "w") as f:
        json.dump(cat, f, indent=2)

    check_catalog(CATALOG_PATH)
    print(f"Catalog v1.4.0 updated | total plates={len(cat['plates'])}")


if __name__ == "__main__":
    main()
