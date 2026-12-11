from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Sequence

from .contracts import DryingWindow, MaskedMatRecord, MicroBatchSlice, RawMatSample, SamplingSummary


class MatSamplingService:
    """短切毡多烘箱采样接入、有效时间窗裁剪、空网带掩码与微批切分服务。"""

    def __init__(self, default_window: DryingWindow | None = None) -> None:
        self._default_window = default_window or DryingWindow()

    @classmethod
    def from_bounds_file(cls, bounds_path: str | Path) -> MatSamplingService:
        raw = json.loads(Path(bounds_path).read_text(encoding="utf-8"))
        win = DryingWindow(
            start_s=float(raw.get("oven_window_start_s", 0.0)),
            end_s=float(raw.get("oven_window_end_s", 7200.0)),
            require_occupied=True,
            min_basis_gsm=float(raw.get("min_basis_gsm", 50.0)),
        )
        return cls(default_window=win)

    @property
    def default_window(self) -> DryingWindow:
        return self._default_window

    def classify_slot(self, sample: RawMatSample, window: DryingWindow | None = None) -> MaskedMatRecord:
        win = window or self._default_window
        key = sample.canonical_key()
        if sample.is_pad:
            return MaskedMatRecord(sample, key, False, "pad_slot", 0.0)
        if win.require_occupied and not sample.belt_occupied:
            return MaskedMatRecord(sample, key, False, "empty_belt", 0.0)
        if not math.isfinite(sample.sample_ts_s) or not (win.start_s <= sample.sample_ts_s <= win.end_s):
            return MaskedMatRecord(sample, key, False, "out_of_window", 0.0)
        if not math.isfinite(sample.sample_weight) or sample.sample_weight <= 0.0:
            return MaskedMatRecord(sample, key, False, "non_positive_weight", 0.0)
        if not math.isfinite(sample.basis_gsm) or sample.basis_gsm < win.min_basis_gsm:
            return MaskedMatRecord(sample, key, False, "under_min_gsm", 0.0)
        return MaskedMatRecord(sample, key, True, "valid", float(sample.sample_weight))

    def canonical_sort(self, records: Sequence[MaskedMatRecord]) -> list[MaskedMatRecord]:
        return sorted(records, key=lambda rec: rec.sample.sort_tuple())

    def ingest_and_mask(
        self,
        samples: Iterable[RawMatSample],
        window: DryingWindow | None = None,
        canonicalize: bool = True,
    ) -> tuple[list[MaskedMatRecord], SamplingSummary]:
        win = window or self._default_window
        masked_list: list[MaskedMatRecord] = []
        counts = {"valid": 0, "empty_belt": 0, "pad_slot": 0, "out_of_window": 0, "zero": 0}
        for item in samples:
            rec = self.classify_slot(item, win)
            masked_list.append(rec)
            if rec.is_valid:
                counts["valid"] += 1
            elif rec.mask_reason in counts:
                counts[rec.mask_reason] += 1
            else:
                counts["zero"] += 1
        if canonicalize:
            masked_list = self.canonical_sort(masked_list)
        summary = SamplingSummary(
            total_slots=len(masked_list),
            valid_slots=counts["valid"],
            empty_belt_slots=counts["empty_belt"],
            pad_slots=counts["pad_slot"],
            out_of_window_slots=counts["out_of_window"],
            zero_weight_slots=counts["zero"],
            slice_count=0,
        )
        return masked_list, summary

    def partition_micro_batches(
        self,
        records: Sequence[MaskedMatRecord],
        slice_size: int,
        rule_version: str,
        shard_id: str = "SH-ALL",
        sort_before_slice: bool = True,
    ) -> list[MicroBatchSlice]:
        if slice_size <= 0:
            raise ValueError("slice_size must be a positive integer")
        ordered = self.canonical_sort(records) if sort_before_slice else list(records)
        slices: list[MicroBatchSlice] = []
        for idx, start in enumerate(range(0, len(ordered), slice_size)):
            chunk = tuple(ordered[start : start + slice_size])
            valid_cnt = sum(1 for item in chunk if item.is_valid)
            slices.append(MicroBatchSlice(idx, shard_id, rule_version, chunk, valid_cnt, len(chunk) - valid_cnt))
        return slices

    def split_by_shard(
        self,
        records: Sequence[MaskedMatRecord],
        slice_size: int,
        rule_version: str,
    ) -> dict[str, list[MicroBatchSlice]]:
        if slice_size <= 0:
            raise ValueError("slice_size must be a positive integer")
        grouped: dict[str, list[MaskedMatRecord]] = {}
        for rec in self.canonical_sort(records):
            grouped.setdefault(rec.sample.shard_id, []).append(rec)
        return {
            shard_key: self.partition_micro_batches(grouped[shard_key], slice_size, rule_version, shard_key, True)
            for shard_key in sorted(grouped)
        }

    def append_belt_padding(
        self,
        samples: Sequence[RawMatSample],
        pad_count: int,
        pad_value: float = 0.0,
    ) -> list[RawMatSample]:
        if pad_count < 0:
            raise ValueError("pad_count must be non-negative")
        padded = list(samples)
        base_seq = max((s.slot_seq for s in samples), default=0) + 1000
        for idx in range(pad_count):
            padded.append(
                RawMatSample(
                    roll_id="PAD-ROLL",
                    chopper_head="CH-PAD",
                    oven_zone="OV-PAD",
                    slot_seq=base_seq + idx,
                    sample_ts_s=10.0 + idx,
                    silane_solids_pct=pad_value,
                    belt_speed_mpm=pad_value,
                    atomizer_kpa=pad_value,
                    oven_air_c=pad_value,
                    binder_wt_pct=pad_value,
                    basis_gsm=0.0,
                    belt_occupied=False,
                    is_pad=True,
                    sample_weight=0.0,
                    grade_code="pad_slot",
                    shard_id="SH-PAD",
                )
            )
        return padded
