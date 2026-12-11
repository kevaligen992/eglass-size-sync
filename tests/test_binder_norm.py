from __future__ import annotations

import math
from pathlib import Path
import unittest

from eglass_size_sync.binder_norm.contracts import NormRuleSpec
from eglass_size_sync.binder_norm.service import BinderNormService
from eglass_size_sync.mat_sampling.contracts import RawMatSample
from eglass_size_sync.mat_sampling.service import MatSamplingService


def _masked_from_rows(rows: list[tuple[float, float, float, float, float]]) -> list:
    sampling = MatSamplingService()
    samples = [
        RawMatSample(
            roll_id="RL-NORM",
            chopper_head="CH-A1",
            oven_zone="OV-Z1",
            slot_seq=idx + 1,
            sample_ts_s=100.0 + idx,
            silane_solids_pct=r[0],
            belt_speed_mpm=r[1],
            atomizer_kpa=r[2],
            oven_air_c=r[3],
            binder_wt_pct=r[4],
        )
        for idx, r in enumerate(rows)
    ]
    masked, _ = sampling.ingest_and_mask(samples)
    return masked


class TestBinderNorm(unittest.TestCase):
    def setUp(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "config" / "sizing_profile.json"
        self.svc = BinderNormService.from_profile_file(cfg_path)

    def test_loads_versioned_rules_from_config(self) -> None:
        versions = self.svc.list_rule_versions()
        self.assertIn("sizing-v2.4", versions)
        self.assertIn("sizing-v3.0", versions)
        r24 = self.svc.get_rule("sizing-v2.4")
        r30 = self.svc.get_rule("sizing-v3.0")
        self.assertNotEqual(r24.feature_means, r30.feature_means)

    def test_isolates_missing_sentinels_and_non_finite_values(self) -> None:
        masked = _masked_from_rows(
            [
                (-999.0, 24.0, 260.0, 188.0, 4.25),
                (6.4, float("nan"), 260.0, 188.0, 4.25),
                (6.4, 24.0, float("inf"), 188.0, -9999.0),
            ]
        )
        vectors, report = self.svc.transform_records(masked, rule_version="sizing-v2.4")
        self.assertEqual(vectors[0].missing_flags, (1, 0, 0, 0))
        self.assertEqual(vectors[0].features[0], 0.0)
        self.assertTrue(vectors[0].is_valid)
        self.assertEqual(vectors[1].missing_flags, (0, 1, 0, 0))
        self.assertTrue(all(math.isfinite(x) for x in vectors[1].features))
        self.assertFalse(vectors[2].target_valid)
        self.assertFalse(vectors[2].is_valid)
        self.assertGreaterEqual(report.sentinel_hits, 4)

    def test_extreme_high_scale_1e120_fits_and_transforms_without_overflow(self) -> None:
        scale = 1e120
        masked = _masked_from_rows(
            [
                (1.0 * scale, 24.0, 260.0, 188.0, 4.1),
                (2.0 * scale, 25.0, 265.0, 190.0, 4.2),
                (3.0 * scale, 26.0, 270.0, 192.0, 4.3),
            ]
        )
        rule, stats = self.svc.fit_rule_from_records(masked, rule_version="sizing-hi-120")
        self.assertTrue(stats[0].extreme_scaled)
        self.assertGreater(rule.feature_exp_shifts[0], 300)
        vectors, _ = self.svc.transform_records(masked, rule_version="sizing-hi-120")
        zs = [v.features[0] for v in vectors]
        self.assertTrue(all(math.isfinite(z) for z in zs))
        self.assertAlmostEqual(zs[1], 0.0, places=9)
        self.assertAlmostEqual(zs[2] - zs[0], math.sqrt(6.0), places=9)

    def test_extreme_low_scale_1e_minus_120_fits_without_underflow(self) -> None:
        scale = 1e-120
        masked = _masked_from_rows(
            [
                (6.4, 2.0 * scale, 260.0, 188.0, 4.1),
                (6.5, 4.0 * scale, 265.0, 190.0, 4.2),
                (6.6, 6.0 * scale, 270.0, 192.0, 4.3),
            ]
        )
        rule, stats = self.svc.fit_rule_from_records(masked, rule_version="sizing-lo-120")
        self.assertTrue(stats[1].extreme_scaled)
        self.assertLess(rule.feature_exp_shifts[1], -300)
        vectors, _ = self.svc.transform_records(masked, rule_version="sizing-lo-120")
        zs = [v.features[1] for v in vectors]
        self.assertTrue(all(math.isfinite(z) for z in zs))
        self.assertAlmostEqual(zs[1], 0.0, places=9)
        self.assertAlmostEqual(zs[2], math.sqrt(1.5), places=9)

    def test_zero_variance_column_protected_from_nan(self) -> None:
        masked = _masked_from_rows(
            [
                (6.4, 24.0, 260.0, 188.0, 4.2),
                (6.4, 25.0, 260.0, 188.0, 4.3),
                (6.4, 26.0, 260.0, 188.0, 4.4),
            ]
        )
        _, stats = self.svc.fit_rule_from_records(masked, rule_version="sizing-const")
        self.assertTrue(stats[0].zero_var_protected)
        self.assertTrue(stats[2].zero_var_protected)
        vectors, report = self.svc.transform_records(masked, rule_version="sizing-const")
        for vec in vectors:
            self.assertEqual(vec.features[0], 0.0)
            self.assertEqual(vec.features[2], 0.0)
            self.assertTrue(all(math.isfinite(x) for x in vec.features))
        self.assertEqual(report.valid_records, 3)

    def test_rogue_extreme_scalar_under_fixed_rule_is_clamped_safely(self) -> None:
        masked = _masked_from_rows(
            [
                (1e120, 24.0, 1e-120, 188.0, 4.25),
            ]
        )
        vectors, report = self.svc.transform_records(masked, rule_version="sizing-v2.4")
        self.assertTrue(all(math.isfinite(x) for x in vectors[0].features))
        self.assertGreaterEqual(report.extreme_scale_hits, 2)

        zero_std_rule = NormRuleSpec(
            rule_version="sizing-zero-std",
            feature_means=(6.4, 24.0, 260.0, 188.0),
            feature_stds=(0.0, 3.2, 24.0, 9.5),
        )
        self.svc.register_rule(zero_std_rule)
        zvecs, zrep = self.svc.transform_records(masked, rule_version="sizing-zero-std")
        self.assertEqual(zvecs[0].features[0], 0.0)
        self.assertIn("silane_solids_pct", zrep.zero_var_features)


if __name__ == "__main__":
    unittest.main()
