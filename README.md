# TARTARUS v1.3 — Subsurface 3D Forensics

Reproducible 3D/2D ground-penetrating radar (GPR) anomaly detection and blind falsification archive by **Pelagos Research**.

**Live Portal:** https://mjsechrest2.github.io/tartarus-subsurface-forensics/

## Surveyed Sites (357 Profiles · 4 Sites · 117 Targets · 26 Plates)

| Site | Region | Source DOI | Grids / Lines | Profiles | Extent | Targets | Acquisition |
|---|---|---|---:|---:|---:|---:|---|
| **Hillside, Lancaster, UK** | BNG SD 472 619 | `10.5281/zenodo.8253179` | 6 (`HA`–`HF`) | 312 | 463.0 m² | 71 | Dual-axis ortho + multi-frequency (HE/HF) MALÅ `.rd3` |
| **Antelope Creek 41PT283** | Potter County, TX | `10.5281/zenodo.56354` | 1 (`TX-41PT283`) | 29 | 196.0 m² | 18 | Single-axis zig-zag ASCII (nominal 60 ns / 400 MHz / 0.10 m/ns) |
| **Shar Shaw Tagà** | Kluane First Nation, Yukon | `10.5281/zenodo.10689923` | 2 (`YK-MBT1`, `YK-MBT2`) | 6 | 61.0 m (2D) | 8 | Co-located 200 / 100 / 50 MHz Prism2 SEG-Y lines |
| **Makgadikgadi Pans** | Central District, Botswana | `10.5281/zenodo.22256874` | 1 (`BW-MAK`, 10 lines) | 10 | trace-indexed | 20 | Mars-analogue processed SEG-Y (351–637 ns, nominal v=0.10 m/ns) |

## Verification Tiers (Global Catalog `v1.3.0`)

- `TIER_1_CONFIRMED`: **2** (orthogonal + multi-frequency verified, non-edge)
- `TIER_2_REPRODUCED`: **18** (orthogonal or multi-frequency verified, non-edge)
- `SINGLE_PASS_LEAD`: **70** (35 Hillside + 16 Texas + 8 Yukon + 11 Botswana)
- `KILLED_EDGE_ARTIFACT`: **27** (16 Hillside + 2 Texas + 9 Botswana incl. 2 `TOPO_STATIC_SHIFT_ARTIFACT` catches on `RM5_GPR1_DAT_0001p.SGY`)

Every catalog record enforces `geological_confirmation: false` via automated CI gate (`tartarus/ci_gate.py`). Only Hillside UK records are exported to `docs/data/tartarus_targets.geojson` (no fabricated GPS coordinates for sites lacking coordinates in source metadata).

## Run Locally

```bash
python3 -m unittest discover -s tests -v
python3 -m tartarus.ci_gate docs/data/tartarus_catalog.json
python3 run_41pt283.py
python3 run_shar_shaw_taga.py
python3 run_makgadikgadi.py
```
