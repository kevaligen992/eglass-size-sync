from __future__ import annotations

from pathlib import Path
import unittest

from eglass_size_sync.binder_norm.contracts import NormalizedMatVector
from eglass_size_sync.oven_filter.contracts import DryerBoundsPolicy
from eglass_size_sync.oven_filter.service import OvenFilterService


def _make_vec(
    canonical_key: str = "RL-1|CH-A1|OV-Z1|000001|1000",
    shard_id: str = "SH-A1",
    features: tuple[float, float, float, float] = (0.1, -0.2, 0.3, 0.0),
    raw_values: tuple[float, float, float, float] = (6.5, 23.4, 267.0, 188.0),
    target_binder: float = 4.3,
    basis_gsm: float = 300.0,
    grade_code: str = "standard_csm",
    effective_weight: float = 1.0,
    is_valid: bool = True,
    scale_tags: tuple[str, ...] = (),
) -> NormalizedMatVector:
    return NormalizedMatVector(
        canonical_key=canonical_key,
        shard_id=shard_id,
        rule_version="sizing-v2.4",
        features=features,
        missing_flags=(0, 0, 0, 0),
        raw_values=raw_values,
        target_binder=target_binder,
        target_valid=True,
        basis_gsm=basis_gsm,
        grade_code=grade_code,
        effective_weight=effective_weight,
        is_valid=is_valid,
        scale_tags=scale_tags,
    )


class TestOvenFilter(unittest.TestCase):
    def setUp(self) -> None:
        bounds_path = Path(__file__).resolve().parents[1] / "config" / "dryer_bounds.json"
        self.svc = OvenFilterService.from_bounds_file(bounds_path)

    def test_accepts_nominal_standard_mat_sample(self) -> None:
        vec = _make_vec()
        res = self.svc.evaluate_vector(vec)
        self.assertEqual(res.status, "accepted")
        self.assertEqual(res.adjudicated_weight, 1.0)
        self.assertTrue(res.is_included)

    def test_downweights_clogged_nozzle_and_thermocouple_drift(self) -> None:
        clog = _make_vec(raw_values=(6.5, 24.0, 540.0, 188.0), features=(0.1, 0.0, 11.6, 0.0))
        drift = _make_vec(raw_values=(6.5, 24.0, 260.0, 270.0), features=(0.1, 0.0, 0.0, 8.6))
        r_clog = self.svc.evaluate_vector(clog)
        r_drift = self.svc.evaluate_vector(drift)
        self.assertEqual(r_clog.status, "downweighted_anomaly")
        self.assertIn("nozzle_clog_spike", r_clog.anomaly_flags)
        self.assertAlmostEqual(r_clog.adjudicated_weight, self.svc.policy.downweight_factor, places=8)
        self.assertEqual(r_drift.status, "downweighted_anomaly")
        self.assertIn("oven_thermocouple_drift", r_drift.anomaly_flags)

    def test_isolates_physical_bounds_breach_to_zero_weight(self) -> None:
        impossible = _make_vec(raw_values=(-2.0, 24.0, 260.0, 188.0), target_binder=4.2)
        res = self.svc.evaluate_vector(impossible)
        self.assertEqual(res.status, "isolated_bounds_breach")
        self.assertEqual(res.adjudicated_weight, 0.0)
        self.assertFalse(res.is_included)
        self.assertIn("bounds:silane_solids_pct", res.anomaly_flags)

    def test_preserves_high_gsm_marine_longtail_regime(self) -> None:
        marine = _make_vec(
            features=(4.8, -4.5, 1.2, 0.5),
            raw_values=(10.5, 9.6, 289.0, 193.0),
            target_binder=9.4,
            basis_gsm=720.0,
            grade_code="high_gsm_marine",
        )
        res = self.svc.evaluate_vector(marine)
        self.assertEqual(res.status, "marine_longtail_preserved")
        self.assertGreaterEqual(res.adjudicated_weight, 0.92)
        self.assertTrue(res.is_included)

    def test_downweights_non_marine_statistical_outlier(self) -> None:
        outlier = _make_vec(
            features=(5.2, 0.1, 0.2, 0.0),
            raw_values=(10.8, 24.3, 264.8, 188.0),
            target_binder=5.0,
            basis_gsm=300.0,
            grade_code="standard_csm",
        )
        res = self.svc.evaluate_vector(outlier)
        self.assertEqual(res.status, "downweighted_anomaly")
        self.assertIn("statistical_outlier_z", res.anomaly_flags)
        self.assertAlmostEqual(res.adjudicated_weight, 0.12, places=8)

    def test_filter_batch_flags_faulty_shard_without_altering_pointwise_weights(self) -> None:
        good = _make_vec(canonical_key="K1", shard_id="SH-OK")
        bad1 = _make_vec(canonical_key="K2", shard_id="SH-CLOG", raw_values=(6.4, 24.0, 535.0, 188.0))
        bad2 = _make_vec(canonical_key="K3", shard_id="SH-CLOG", raw_values=(6.4, 24.0, 550.0, 188.0))
        masked = _make_vec(canonical_key="K4", shard_id="SH-OK", is_valid=False, effective_weight=0.0)

        filtered, report = self.svc.filter_batch([good, bad1, bad2, masked])
        self.assertEqual(report.accepted_count, 1)
        self.assertEqual(report.downweighted_count, 2)
        self.assertEqual(report.masked_count, 1)
        self.assertEqual(report.flagged_shards, ("SH-CLOG",))

        # 逐点裁决与批内其他样本无关，确保分片切分不变
        single_bad1 = self.svc.evaluate_vector(bad1)
        self.assertEqual(filtered[1].adjudicated_weight, single_bad1.adjudicated_weight)

        policy_roundtrip = DryerBoundsPolicy.from_dict(self.svc.policy.to_dict())
        self.assertEqual(policy_roundtrip.clog_pressure_jump_kpa, self.svc.policy.clog_pressure_jump_kpa)


if __name__ == "__main__":
    unittest.main()
