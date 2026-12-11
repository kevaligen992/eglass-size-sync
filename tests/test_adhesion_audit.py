from __future__ import annotations

from pathlib import Path
import unittest

from eglass_size_sync.adhesion_audit.service import AdhesionAuditService
from eglass_size_sync.binder_norm.service import BinderNormService
from eglass_size_sync.chopper_sum.service import ChopperSumService
from eglass_size_sync.coat_accum.service import CoatAccumService
from eglass_size_sync.mat_sampling.service import MatSamplingService
from eglass_size_sync.oven_filter.service import OvenFilterService


class TestAdhesionAudit(unittest.TestCase):
    def setUp(self) -> None:
        cfg_dir = Path(__file__).resolve().parents[1] / "config"
        self.sampling = MatSamplingService.from_bounds_file(cfg_dir / "dryer_bounds.json")
        self.norm = BinderNormService.from_profile_file(cfg_dir / "sizing_profile.json")
        self.oven_filter = OvenFilterService.from_bounds_file(cfg_dir / "dryer_bounds.json")
        self.chopper_sum = ChopperSumService()
        self.coat_accum = CoatAccumService()
        self.audit = AdhesionAuditService(
            sampling_svc=self.sampling,
            norm_svc=self.norm,
            filter_svc=self.oven_filter,
            sum_svc=self.chopper_sum,
            accum_svc=self.coat_accum,
        )

    def test_five_state_equivalence_passes_with_anomalies_and_padding(self) -> None:
        samples = self.audit.generate_synthetic_rolls(rolls=20, slots_per_roll=5, seed=1411)
        padded = self.sampling.append_belt_padding(samples, pad_count=12, pad_value=-50.0)
        report = self.audit.verify_five_state_equivalence(padded, rule_version="sizing-v2.4", slice_size=7)
        self.assertTrue(report.passed)
        self.assertTrue(report.digest_identical)
        self.assertEqual(report.max_moment_diff, 0.0)
        self.assertEqual(report.max_coeff_diff, 0.0)
        self.assertEqual(report.max_step_diff, 0.0)
        self.assertEqual(len(report.outcomes), 5)

    def test_reconcile_residuals_improves_rmse_after_ridge_alignment(self) -> None:
        rule = self.norm.get_rule("sizing-v2.4")
        samples = self.audit.generate_synthetic_rolls(rolls=25, slots_per_roll=4, seed=77)
        masked, _ = self.sampling.ingest_and_mask(samples)
        vectors, _ = self.norm.transform_records(masked, rule_version=rule.rule_version)
        filtered, _ = self.oven_filter.filter_batch(vectors)
        stats = self.chopper_sum.aggregate_filtered(filtered, rule_version=rule.rule_version)
        coeffs = self.coat_accum.solve_ridge_closed_form(stats, rule)

        recon = self.audit.reconcile_residuals(filtered, rule, coeffs)
        self.assertGreater(recon.valid_samples, 60)
        self.assertGreater(recon.rmse_reduction, 0.0)
        self.assertLess(recon.post_weighted_rmse, recon.pre_weighted_rmse)

    def test_reconcile_residuals_handles_empty_valid_set(self) -> None:
        rule = self.norm.get_rule("sizing-v2.4")
        empty_stats = self.chopper_sum.empty_stats(rule_version=rule.rule_version)
        coeffs = self.coat_accum.solve_ridge_closed_form(empty_stats, rule)
        recon = self.audit.reconcile_residuals([], rule, coeffs)
        self.assertEqual(recon.valid_samples, 0)
        self.assertEqual(recon.post_weighted_rmse, 0.0)

    def test_benchmark_reports_throughput_p95_and_peak_memory(self) -> None:
        bench = self.audit.run_benchmark(rolls=120, slice_size=24, rule_version="sizing-v2.4")
        self.assertEqual(bench.rolls, 120)
        self.assertEqual(bench.total_samples, 600)
        self.assertGreater(bench.valid_samples, 450)
        self.assertGreater(bench.throughput_samples_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_ms, bench.p50_ms)
        self.assertGreater(bench.peak_kb, 0.0)
        self.assertTrue(bench.equivalence_passed)

    def test_synthetic_generator_is_deterministic_and_includes_marine_regime(self) -> None:
        s1 = self.audit.generate_synthetic_rolls(rolls=30, slots_per_roll=4, seed=1411)
        s2 = self.audit.generate_synthetic_rolls(rolls=30, slots_per_roll=4, seed=1411)
        self.assertEqual(s1, s2)
        marine_cnt = sum(1 for item in s1 if item.grade_code == "high_gsm_marine")
        self.assertGreater(marine_cnt, 0)

    def test_five_state_report_serialization_contains_all_modes(self) -> None:
        samples = self.audit.generate_synthetic_rolls(rolls=8, slots_per_roll=4, seed=99)
        rep = self.audit.verify_five_state_equivalence(samples, slice_size=5)
        payload = rep.to_dict()
        mode_names = [m["mode_name"] for m in payload["modes"]]
        self.assertEqual(
            mode_names,
            ["single_record", "micro_batch", "full_batch", "shuffled_order", "sharded_split"],
        )


if __name__ == "__main__":
    unittest.main()
