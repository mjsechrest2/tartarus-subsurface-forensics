# TARTARUS v1.2 — Subsurface 3D Forensics

Reproducible 3D/2D ground-penetrating radar (GPR) anomaly detection and blind falsification archive by **Pelagos Research**.

**Live Portal:** https://mjsechrest2.github.io/tartarus-subsurface-forensics/

## Surveyed Sites (347 Profiles · 659.0 m² Grids + 61 m 2D Lines · 97 Targets)

| Site | Region | Source DOI | Grids / Lines | Profiles | Area / Length | Targets | Acquisition |
|---|---|---|---:|---:|---:|---:|---|
| **Hillside, Lancaster, UK** | BNG SD 472 619 | `10.5281/zenodo.8253179` | 6 (`HA`–`HF`) | 312 | 463.0 m² | 71 | Dual-axis ortho + multi-frequency (HE/HF) MALÅ `.rd3` |
| **Antelope Creek 41PT283** | Potter County, TX | `10.5281/zenodo.56354` | 1 (`TX-41PT283`) | 29 | 196.0 m² | 18 | Single-axis zig-zag ASCII (nominal 60 ns / 400 MHz / 0.10 m/ns) |
| **Shar Shaw Tagà** | Kluane First Nation, Yukon | `10.5281/zenodo.10689923` | 2 (`YK-MBT1`, `YK-MBT2`) | 6 | 61.0 m (2D) | 8 | Co-located 200 / 100 / 50 MHz Prism2 SEG-Y lines |

## Verification Tiers (Global Catalog `v1.2.0`)

- `TIER_1_CONFIRMED`: **2** (orthogonal + multi-frequency verified, non-edge)
- `TIER_2_REPRODUCED`: **18** (orthogonal or multi-frequency verified, non-edge)
- `SINGLE_PASS_LEAD`: **59** (35 Hillside + 16 Texas `41PT283` + 8 Yukon `Shar Shaw Tagà`)
- `KILLED_EDGE_ARTIFACT`: **18** (16 Hillside + 2 Texas `41PT283` boundary kills)

Every catalog record enforces `geological_confirmation: false` via automated CI gate (`tartarus/ci_gate.py`).

## Run Locally

```bash
python3 -m unittest discover -s tests -v
python3 -m tartarus.ci_gate docs/data/tartarus_catalog.json
python3 run_41pt283.py
python3 run_shar_shaw_taga.py
```
