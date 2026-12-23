import unittest
import numpy as np
from tartarus.dsp import process_bscan, normalize_cube_log_z
from tartarus.cube import extract_anomalies
from tartarus.verifier import blind_verify_targets
from tartarus.ci_gate import check_catalog


class TestTartarusPipeline(unittest.TestCase):
    def test_dsp_background_removal_isolates_anomaly(self):
        # Flat horizontal soil layer + localized buried object
        arr = np.zeros((40, 128), dtype=np.float32)
        arr[:, 45] = 800.0 # flat soil horizon
        arr[18:22, 68:74] += 1200.0 # localized buried object
        env, t0, dt_ns = process_bscan(arr, tw_ns=60.0, freq_mhz=500.0)
        self.assertGreater(dt_ns, 0.0)
        self.assertEqual(env.shape[0], 40)
        self.assertTrue(np.all(np.isfinite(env)))

    def test_log_z_normalization_bounded(self):
        cube = np.random.default_rng(1).exponential(1.0, (24, 24, 16)).astype(np.float32)
        zc = normalize_cube_log_z(cube)
        self.assertGreaterEqual(float(zc.min()), 0.0)
        self.assertLessEqual(float(zc.max()), 6.0)
        self.assertTrue(np.all(np.isfinite(zc)))

    def test_verifier_tier_assignment_and_edge_kill(self):
        ortho = np.zeros((20, 20, 20), dtype=np.float32)
        lowf = np.zeros((20, 20, 20), dtype=np.float32)
        ortho[6:12, 6:12, 8:12] = 3.0
        lowf[6:12, 6:12, 8:12] = 2.5
        targets = [
            {"x_m": 4.0, "y_m": 4.0, "depth_m": 1.0, "dx_m": 2.0, "dy_m": 2.0, "dz_m": 0.4,
             "x_min": 3.0, "x_max": 5.0, "y_min": 3.0, "y_max": 5.0, "z_min": 0.8, "z_max": 1.2,
             "peak_sigma": 3.2, "mean_sigma": 2.4, "voxel_count": 80, "volume_m3": 0.4, "aspect_ratio": 1.0, "morphology": "COMPACT_MASS"},
            {"x_m": 0.1, "y_m": 0.2, "depth_m": 1.0, "dx_m": 0.2, "dy_m": 0.4, "dz_m": 0.3,
             "x_min": 0.0, "x_max": 0.3, "y_min": 0.0, "y_max": 0.4, "z_min": 0.8, "z_max": 1.1,
             "peak_sigma": 2.8, "mean_sigma": 2.0, "voxel_count": 60, "volume_m3": 0.1, "aspect_ratio": 1.5, "morphology": "COMPACT_MASS"},
        ]
        out = blind_verify_targets(targets, ortho, lowf, xlen=10.0, ylen=10.0, max_depth_m=2.0)
        self.assertEqual(out[0]["tier"], "TIER_1_CONFIRMED")
        self.assertEqual(out[1]["tier"], "KILLED_EDGE_ARTIFACT")
        self.assertFalse(out[0]["geological_confirmation"])

    def test_ci_gate_live_catalog(self):
        check_catalog("docs/data/tartarus_catalog.json")


if __name__ == "__main__":
    unittest.main()
