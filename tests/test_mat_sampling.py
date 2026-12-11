from __future__ import annotations

from pathlib import Path
import unittest

from eglass_size_sync.mat_sampling.contracts import DryingWindow, RawMatSample
from eglass_size_sync.mat_sampling.service import MatSamplingService


def _make_sample(
    slot_seq: int = 1,
    roll_id: str = "RL-1001",
    chopper_head: str = "CH-A1",
    oven_zone: str = "OV-Z1",
    sample_ts_s: float = 120.0,
    belt_occupied: bool = True,
    is_pad: bool = False,
    sample_weight: float = 1.0,
    basis_gsm: float = 300.0,
    shard_id: str = "SH-A1",
) -> RawMatSample:
    return RawMatSample(
        roll_id=roll_id,
        chopper_head=chopper_head,
        oven_zone=oven_zone,
        slot_seq=slot_seq,
        sample_ts_s=sample_ts_s,
        silane_solids_pct=6.5,
        belt_speed_mpm=24.0,
        atomizer_kpa=260.0,
        oven_air_c=188.0,
        binder_wt_pct=4.3,
        basis_gsm=basis_gsm,
        belt_occupied=belt_occupied,
        is_pad=is_pad,
        sample_weight=sample_weight,
        shard_id=shard_id,
    )


class TestMatSampling(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = MatSamplingService(default_window=DryingWindow(start_s=10.0, end_s=500.0))

    def test_masks_empty_belt_and_padding_slots(self) -> None:
        samples = [
            _make_sample(slot_seq=1, belt_occupied=True, is_pad=False),
            _make_sample(slot_seq=2, belt_occupied=False, is_pad=False),
            _make_sample(slot_seq=3, belt_occupied=True, is_pad=True),
        ]
        masked, summary = self.svc.ingest_and_mask(samples)
        self.assertEqual(summary.total_slots, 3)
        self.assertEqual(summary.valid_slots, 1)
        self.assertEqual(summary.empty_belt_slots, 1)
        self.assertEqual(summary.pad_slots, 1)
        reasons = {rec.sample.slot_seq: (rec.is_valid, rec.mask_reason, rec.effective_weight) for rec in masked}
        self.assertEqual(reasons[1], (True, "valid", 1.0))
        self.assertEqual(reasons[2], (False, "empty_belt", 0.0))
        self.assertEqual(reasons[3], (False, "pad_slot", 0.0))

    def test_clips_drying_window_boundaries(self) -> None:
        samples = [
            _make_sample(slot_seq=1, sample_ts_s=9.99),
            _make_sample(slot_seq=2, sample_ts_s=10.0),
            _make_sample(slot_seq=3, sample_ts_s=500.0),
            _make_sample(slot_seq=4, sample_ts_s=500.01),
        ]
        masked, summary = self.svc.ingest_and_mask(samples)
        self.assertEqual(summary.valid_slots, 2)
        self.assertEqual(summary.out_of_window_slots, 2)
        valid_seqs = [rec.sample.slot_seq for rec in masked if rec.is_valid]
        self.assertEqual(valid_seqs, [2, 3])

    def test_masks_non_positive_weight_and_low_gsm(self) -> None:
        samples = [
            _make_sample(slot_seq=1, sample_weight=0.0),
            _make_sample(slot_seq=2, sample_weight=-1.5),
            _make_sample(slot_seq=3, basis_gsm=20.0),
            _make_sample(slot_seq=4, sample_weight=1.2, basis_gsm=320.0),
        ]
        masked, summary = self.svc.ingest_and_mask(samples)
        self.assertEqual(summary.valid_slots, 1)
        self.assertEqual(summary.zero_weight_slots, 3)
        self.assertEqual([r.sample.slot_seq for r in masked if r.is_valid], [4])

    def test_canonical_sort_is_deterministic_under_permutation(self) -> None:
        samples = [
            _make_sample(slot_seq=5, roll_id="RL-02", chopper_head="CH-B1"),
            _make_sample(slot_seq=2, roll_id="RL-01", chopper_head="CH-A2"),
            _make_sample(slot_seq=1, roll_id="RL-01", chopper_head="CH-A1"),
            _make_sample(slot_seq=3, roll_id="RL-01", chopper_head="CH-A2"),
        ]
        fwd, _ = self.svc.ingest_and_mask(samples, canonicalize=True)
        rev, _ = self.svc.ingest_and_mask(list(reversed(samples)), canonicalize=True)
        self.assertEqual(
            [r.canonical_key for r in fwd],
            [r.canonical_key for r in rev],
        )

    def test_partition_micro_batches_and_split_by_shard(self) -> None:
        samples = [
            _make_sample(slot_seq=i, shard_id="SH-A1" if i % 2 == 0 else "SH-B2")
            for i in range(1, 8)
        ]
        masked, _ = self.svc.ingest_and_mask(samples)
        slices = self.svc.partition_micro_batches(masked, slice_size=3, rule_version="sizing-v2.4")
        self.assertEqual(len(slices), 3)
        self.assertEqual([sl.valid_count for sl in slices], [3, 3, 1])

        sharded = self.svc.split_by_shard(masked, slice_size=2, rule_version="sizing-v2.4")
        self.assertEqual(sorted(sharded.keys()), ["SH-A1", "SH-B2"])
        self.assertEqual(sum(sl.valid_count for sl in sharded["SH-A1"]), 3)
        self.assertEqual(sum(sl.valid_count for sl in sharded["SH-B2"]), 4)

    def test_append_belt_padding_and_bounds_file_loader(self) -> None:
        base = [_make_sample(slot_seq=1), _make_sample(slot_seq=2)]
        padded = self.svc.append_belt_padding(base, pad_count=4, pad_value=-88.0)
        self.assertEqual(len(padded), 6)
        _, summary = self.svc.ingest_and_mask(padded)
        self.assertEqual(summary.valid_slots, 2)
        self.assertEqual(summary.pad_slots, 4)

        bounds_path = Path(__file__).resolve().parents[1] / "config" / "dryer_bounds.json"
        loaded = MatSamplingService.from_bounds_file(bounds_path)
        self.assertEqual(loaded.default_window.start_s, 0.0)
        self.assertEqual(loaded.default_window.end_s, 7200.0)


if __name__ == "__main__":
    unittest.main()
