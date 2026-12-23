# TARTARUS v1.1 — Subsurface 3D Forensics

Reproducible 3D ground-penetrating radar (GPR) anomaly detection and blind falsification archive by **Pelagos Research**.

**Live Portal:** https://mjsechrest2.github.io/tartarus-subsurface-forensics/

## Surveyed Sites (341 Profiles · 659.0 m² · 89 Targets)

| Site | Region | Source DOI | Grids | Profiles | Area (m²) | Targets | Acquisition |
|---|---|---|---:|---:|---:|---:|---|
| **Hillside, Lancaster, UK** | BNG SD 472 619 | `10.5281/zenodo.8253179` | 6 (`HA`–`HF`) | 312 | 463.0 | 71 | Dual-axis ortho + multi-frequency (HE/HF) MALÅ `.rd3` |
| **Antelope Creek 41PT283** | Potter County, TX | `10.5281/zenodo.56354` | 1 (`TX-41PT283`) | 29 | 196.0 | 18 | Single-axis zig-zag ASCII (nominal 60 ns / 400 MHz / 0.10 m/ns) |

## Verification Tiers (Global Catalog `v1.1.0`)

- `TIER_1_CONFIRMED`: **2** (orthogonal + multi-frequency verified, non-edge)
- `TIER_2_REPRODUCED`: **18** (orthogonal or multi-frequency verified, non-edge)
- `SINGLE_PASS_LEAD`: **51** (35 Hillside + 16 Texas `41PT283` single-axis leads)
- `KILLED_EDGE_ARTIFACT`: **18** (16 Hillside + 2 Texas `41PT283` boundary kills)

Every catalog record enforces `geological_confirmation: false` via automated CI gate (`tartarus/ci_gate.py`). Unverified single-axis, single-frequency datasets cannot reach Tier-1 or Tier-2.

## Data Honesty Notes

- **Hillside (`10.5281/zenodo.8253179`)**: Binley, A. (2023). Exact BNG origins transformed to WGS84 via OSGB36 Airy 1830 → WGS84 Helmert transform in `docs/data/tartarus_targets.geojson`.
- **41PT283 (`10.5281/zenodo.56354`)**: Selden Jr., R. Z. (2016). Raw ASCII export omits antenna time window, center frequency, and GPS coordinates. Depth values carry `depth_nominal: true` (assuming 60 ns window / 400 MHz / 0.10 m/ns dry panhandle soil velocity). Even-numbered transects (`002`–`028`) are reversed to match the documented zig-zag acquisition (`41PT283.png`) and aligned to the uniform 15-marker span (`0..1540` traces, 110 traces/interval).

## Run Locally

```bash
python3 -m unittest discover -s tests -v
python3 -m tartarus.ci_gate docs/data/tartarus_catalog.json
python3 run_41pt283.py
```
