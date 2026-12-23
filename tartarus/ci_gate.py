import json
import sys
import math


REQUIRED_FIELDS = {
    "id", "tier", "x_m", "y_m", "depth_m", "dx_m", "dy_m", "dz_m",
    "peak_sigma", "ortho_dir1_peak_sigma", "freq250_peak_sigma", "geological_confirmation"
}
VALID_TIERS = {"TIER_1_CONFIRMED", "TIER_2_REPRODUCED", "SINGLE_PASS_LEAD", "KILLED_EDGE_ARTIFACT"}


def check_catalog(path):
    with open(path) as f:
        doc = json.load(f)
    records = doc.get("records", [])
    assert records, "Catalog contains zero records"
    seen_ids = set()
    for r in records:
        missing = REQUIRED_FIELDS - set(r.keys())
        assert not missing, f"{r.get('id')} missing fields: {missing}"
        assert r["id"] not in seen_ids, f"Duplicate id: {r['id']}"
        seen_ids.add(r["id"])
        assert r["tier"] in VALID_TIERS, f"Invalid tier: {r['tier']}"
        for k in ("x_m", "y_m", "depth_m", "peak_sigma", "ortho_dir1_peak_sigma", "freq250_peak_sigma"):
            v = r[k]
            assert isinstance(v, (int, float)) and math.isfinite(v), f"Non-finite {k} in {r['id']}"
        assert r["geological_confirmation"] is False, "Never claim unexcavated geological confirmation"
    print(f"[CI GATE OK] {len(records)} records validated | tiers={doc.get('tier_counts')}")


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "docs/data/tartarus_catalog.json"
    check_catalog(p)
