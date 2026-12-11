from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RawMatSample:
    """无碱玻纤短切毡施胶烘干线单槽位原始采样记录。"""

    roll_id: str
    chopper_head: str
    oven_zone: str
    slot_seq: int
    sample_ts_s: float
    silane_solids_pct: float
    belt_speed_mpm: float
    atomizer_kpa: float
    oven_air_c: float
    binder_wt_pct: float
    basis_gsm: float = 300.0
    belt_occupied: bool = True
    is_pad: bool = False
    sample_weight: float = 1.0
    grade_code: str = "standard_csm"
    shard_id: str = "SH-01"

    def sort_tuple(self) -> tuple[str, str, str, int, int, str]:
        return (self.roll_id, self.chopper_head, self.oven_zone, int(self.slot_seq), int(round(self.sample_ts_s * 1_000_000)), self.shard_id)

    def canonical_key(self) -> str:
        return f"{self.roll_id}|{self.chopper_head}|{self.oven_zone}|{self.slot_seq:06d}|{int(round(self.sample_ts_s * 1000))}"

    def feature_tuple(self) -> tuple[float, float, float, float]:
        return (float(self.silane_solids_pct), float(self.belt_speed_mpm), float(self.atomizer_kpa), float(self.oven_air_c))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RawMatSample:
        return cls(
            roll_id=str(payload["roll_id"]),
            chopper_head=str(payload["chopper_head"]),
            oven_zone=str(payload["oven_zone"]),
            slot_seq=int(payload["slot_seq"]),
            sample_ts_s=float(payload["sample_ts_s"]),
            silane_solids_pct=float(payload["silane_solids_pct"]),
            belt_speed_mpm=float(payload["belt_speed_mpm"]),
            atomizer_kpa=float(payload["atomizer_kpa"]),
            oven_air_c=float(payload["oven_air_c"]),
            binder_wt_pct=float(payload["binder_wt_pct"]),
            basis_gsm=float(payload.get("basis_gsm", 300.0)),
            belt_occupied=bool(payload.get("belt_occupied", True)),
            is_pad=bool(payload.get("is_pad", False)),
            sample_weight=float(payload.get("sample_weight", 1.0)),
            grade_code=str(payload.get("grade_code", "standard_csm")),
            shard_id=str(payload.get("shard_id", "SH-01")),
        )


@dataclass(frozen=True)
class DryingWindow:
    """烘干段有效采样时间窗与网带负载门槛。"""

    start_s: float = 0.0
    end_s: float = 7200.0
    require_occupied: bool = True
    min_basis_gsm: float = 50.0


@dataclass(frozen=True)
class MaskedMatRecord:
    """经过烘道时间窗裁剪与空网带/填充槽位掩码标注的采样记录。"""

    sample: RawMatSample
    canonical_key: str
    is_valid: bool
    mask_reason: str
    effective_weight: float


@dataclass(frozen=True)
class MicroBatchSlice:
    """按规范键与分片边界切分出的微批采样切片。"""

    slice_index: int
    shard_id: str
    rule_version: str
    records: tuple[MaskedMatRecord, ...]
    valid_count: int
    masked_count: int


@dataclass(frozen=True)
class SamplingSummary:
    """批次采样接入与掩码过滤统计摘要。"""

    total_slots: int
    valid_slots: int
    empty_belt_slots: int
    pad_slots: int
    out_of_window_slots: int
    zero_weight_slots: int
    slice_count: int
