from __future__ import annotations

import unittest

from eglass_size_sync.binder_norm.contracts import NormRuleSpec, NormalizedMatVector
from eglass_size_sync.chopper_sum.service import ChopperSumService
from eglass_size_sync.coat_accum.contracts import CoatAccumState, VersionLockError
from eglass_size_sync.coat_accum.service import CoatAccumService
from eglass_size_sync.oven_filter.contracts import FilteredMatVector


def _build_filtered_samples(rule_version: str = "sizing-v2.4", count: int = 24) -> list[FilteredMatVector]:
    out: list[FilteredMatVector] = []
    for i in range(1, count + 1):
        z0 = ((i % 5) - 2) * 0.6
        z1 = (((i * 2) % 7) - 3) * 0.4
        z2 = (((i * 3) % 5) - 2) * 0.5
        z3 = (((i * 4) % 6) - 2.5) * 0.35
        y = 4.35 + 0.58 * z0 - 0.25 * z1 + 0.32 * z2 - 0.14 * z3
        vec = NormalizedMatVector(
            canonical_key=f"RL-CA|CH-A1|OV-Z1|{i:06d}|{1000 + i}",
            shard_id=f"SH-{(i % 3) + 1}",
            rule_version=rule_version,
            features=(z0, z1, z2, z3),
            missing_flags=(0, 0, 0, 0),
            raw_values=(6.4, 24.0, 260.0, 188.0),
            target_binder=y,
            target_valid=True,
            basis_gsm=300.0,
            grade_code="standard_csm",
            effective_weight=1.0,
            is_valid=True,
            scale_tags=(),
        )
        out.append(
            FilteredMatVector(
                vector=vec,
                adjudicated_weight=1.0,
                status="accepted",
                anomaly_flags=(),
            )
        )
    return out


class TestCoatAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.sum_svc = ChopperSumService()
        self.svc = CoatAccumService()
        self.rule_v24 = NormRuleSpec(
            rule_version="sizing-v2.4",
            feature_means=(6.4, 24.0, 260.0, 188.0),
            feature_stds=(0.85, 3.2, 24.0, 9.5),
            ridge_lambda=0.15,
            learning_rate=0.1,
            grad_clip_norm=0.25,
            init_weights=(0.1, 0.1, 0.1, 0.1),
            init_bias=3.0,
        )
        self.rule_v30 = NormRuleSpec(
            rule_version="sizing-v3.0",
            feature_means=(7.2, 19.5, 290.0, 196.0),
            feature_stds=(0.95, 2.8, 28.0, 10.0),
            ridge_lambda=0.22,
            learning_rate=0.06,
            grad_clip_norm=2.0,
            init_weights=(0.48, -0.21, 0.31, -0.14),
            init_bias=5.04,
        )

    def test_micro_batch_accumulation_with_unified_clipping_matches_full_batch(self) -> None:
        items = _build_filtered_samples("sizing-v2.4", count=24)
        full_stats = self.sum_svc.aggregate_filtered(items, rule_version="sizing-v2.4", shard_id="FULL")
        micro_stats = [
            self.sum_svc.aggregate_filtered(items[i : i + 4], rule_version="sizing-v2.4", shard_id=f"MB-{i}")
            for i in range(0, len(items), 4)
        ]

        full_state, full_summary = self.svc.step_over_shards([full_stats], self.rule_v24)
        micro_state, micro_summary = self.svc.step_over_shards(micro_stats, self.rule_v24)

        self.assertTrue(full_summary.was_clipped)
        self.assertTrue(micro_summary.was_clipped)
        self.assertAlmostEqual(micro_summary.clipped_grad_norm, self.rule_v24.grad_clip_norm, places=12)
        self.assertEqual(micro_state.weights, full_state.weights)
        self.assertEqual(micro_state.bias, full_state.bias)
        self.assertEqual(micro_summary.raw_grad_norm, full_summary.raw_grad_norm)

    def test_version_lock_rejects_mismatched_shard_accumulation(self) -> None:
        state = self.svc.init_state(self.rule_v24)
        v30_items = _build_filtered_samples("sizing-v3.0", count=4)
        v30_stats = self.sum_svc.aggregate_filtered(v30_items, rule_version="sizing-v3.0")
        with self.assertRaises(VersionLockError):
            self.svc.accumulate_shard(state, v30_stats)

    def test_switch_rule_version_flushes_pending_micro_batch_buffers(self) -> None:
        state = self.svc.init_state(self.rule_v24)
        v24_items = _build_filtered_samples("sizing-v2.4", count=8)
        v24_stats = self.sum_svc.aggregate_filtered(v24_items, rule_version="sizing-v2.4")
        dirty = self.svc.accumulate_shard(state, v24_stats)
        self.assertGreater(dirty.accum_weight_q, 0)
        self.assertEqual(dirty.pending_micro_batches, 1)

        switched = self.svc.switch_rule_version(dirty, self.rule_v30)
        self.assertEqual(switched.rule_version, "sizing-v3.0")
        self.assertEqual(switched.accum_weight_q, 0)
        self.assertEqual(switched.accum_valid_count, 0)
        self.assertEqual(switched.pending_micro_batches, 0)
        self.assertEqual(switched.weights, self.rule_v30.init_weights)
        self.assertEqual(switched.bias, self.rule_v30.init_bias)

    def test_closed_form_ridge_recovers_true_linear_coefficients(self) -> None:
        items = _build_filtered_samples("sizing-v2.4", count=30)
        stats = self.sum_svc.aggregate_filtered(items, rule_version="sizing-v2.4")
        low_reg_rule = NormRuleSpec(
            rule_version="sizing-v2.4",
            feature_means=self.rule_v24.feature_means,
            feature_stds=self.rule_v24.feature_stds,
            ridge_lambda=1e-6,
        )
        coeffs = self.svc.solve_ridge_closed_form(stats, low_reg_rule)
        self.assertAlmostEqual(coeffs.weights[0], 0.58, places=4)
        self.assertAlmostEqual(coeffs.weights[1], -0.25, places=4)
        self.assertAlmostEqual(coeffs.weights[2], 0.32, places=4)
        self.assertAlmostEqual(coeffs.weights[3], -0.14, places=4)
        self.assertAlmostEqual(coeffs.bias, 4.35, places=4)

    def test_empty_step_commit_leaves_weights_unchanged(self) -> None:
        state = self.svc.init_state(self.rule_v24)
        next_state, summary = self.svc.commit_accumulated_step(state, self.rule_v24)
        self.assertEqual(next_state.weights, state.weights)
        self.assertEqual(next_state.bias, state.bias)
        self.assertEqual(summary.valid_samples, 0)
        self.assertFalse(summary.was_clipped)

    def test_state_serialization_roundtrip(self) -> None:
        items = _build_filtered_samples("sizing-v2.4", count=6)
        stats = self.sum_svc.aggregate_filtered(items, rule_version="sizing-v2.4")
        accum = self.svc.accumulate_shard(self.svc.init_state(self.rule_v24), stats)
        restored = CoatAccumState.from_dict(accum.to_dict())
        self.assertEqual(restored, accum)


if __name__ == "__main__":
    unittest.main()
