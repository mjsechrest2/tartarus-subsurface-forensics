# TARTARUS v1.0 — Subsurface 3D Forensics

**Pelagos Research** program for reproducible, blind-verified 3D Ground-Penetrating Radar (GPR) anomaly detection and falsification.

- **Live Portal:** [https://mjsechrest2.github.io/tartarus-subsurface-forensics/](https://mjsechrest2.github.io/tartarus-subsurface-forensics/)
- **Source Dataset:** Binley, A. (2023). *Hillside GPR dataset*. Zenodo. DOI: [`10.5281/zenodo.8253179`](https://zenodo.org/records/8253179)
- **Site:** Hillside, Lancaster, UK (`SD 472 619`, adjacent to Priory Church of St. Mary)

## Archive Summary (v1.0.0)

| Metric | Value |
| --- | ---: |
| Surveyed Plots | 6 (`HA`, `HB`, `HC`, `HD`, `HE`, `HF`) |
| MALÅ `.rd3` Profiles Processed | 312 |
| Total Surveyed Area | 463.0 m² |
| Cataloged Subsurface Targets | 71 |
| `TIER_1_CONFIRMED` (3-channel pass) | 2 |
| `TIER_2_REPRODUCED` (orthogonal pass) | 18 |
| `SINGLE_PASS_LEAD` | 35 |
| `KILLED_EDGE_ARTIFACT` | 16 |
| Evidence Plates | 14 PNGs (`docs/plates/`) |

## Honest Verification Standard

Every catalog record carries `geological_confirmation: false`. GPR measures **dielectric contrast**, not material identity. Depths assume a uniform soil propagation velocity of `0.09 m/ns`. Edge-clipping anomalies are systematically killed rather than promoted.

## Repository Layout

```text
tartarus/
  io_rd3.py       # Stream MALÅ .rd3/.rad profiles directly from zip archives
  dsp.py          # Time-zero alignment, background removal, log-z normalization
  cube.py         # 3D voxelization & connected-component extraction
  verifier.py     # Blind 3-channel cross-frequency/orthogonal falsification
  ci_gate.py      # Schema, integrity, and honest-kill CI gate
tests/
  test_tartarus.py
run_all_hillside.py
docs/
  index.html      # Mobile-first static portal + interactive 3D X-ray viewer
  plates/         # 14 PNG evidence plates
  data/           # tartarus_catalog.json, tartarus_voxels.json, .csv, .geojson
```

## Run Locally

```bash
python3 -m unittest discover -s tests -v
```
