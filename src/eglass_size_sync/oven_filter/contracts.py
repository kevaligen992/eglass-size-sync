from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from eglass_size_sync.binder_norm.contracts import NormalizedMatVector


@dataclass(frozen=True)
class DryerBoundsPolicy:
    """烘道物理上下界、喷嘴堵头/温漂降权与高克重船用毡长尾保护策略。"""

    silane_solids_bounds: tuple[float, float] = (1.0, 18.0)
    belt_speed_bounds: tuple[float, float] = (4.0, 55.0)
    atomizer_kpa_bounds: tuple[float, float] = (60.0, 580.0)
    oven_air_c_bounds: tuple[float, float] = (110.0, 275.0)
    binder_wt_bounds: tuple[float, float] = (0.8, 12.5)
    clog_pressure_jump_kpa: float = 520.0
    thermocouple_drift_c: float = 265.0
    outlier_z_threshold: float = 4.2
    downweight_factor: float = 0.12
    marine_min_basis_gsm: float = 600.0
    marine_max_belt_speed_mpm: float = 18.0
    marine_max_binder_wt_pct: float = 10.8
    marine_min_weight_preserve: float = 0.92

    def to_dict(self) -> dict[str, Any]:
        return {
            "physical_bounds": {
                "silane_solids_pct": list(self.silane_solids_bounds),
                "belt_speed_mpm": list(self.belt_speed_bounds),
                "atomizer_kpa": list(self.atomizer_kpa_bounds),
                "oven_air_c": list(self.oven_air_c_bounds),
                "binder_wt_pct": list(self.binder_wt_bounds),
            },
            "clog_pressure_jump_kpa": self.clog_pressure_jump_kpa,
            "thermocouple_drift_c": self.thermocouple_drift_c,
            "outlier_z_threshold": self.outlier_z_threshold,
            "downweight_factor": self.downweight_factor,
            "marine_heavy_mat": {
                "min_basis_gsm": self.marine_min_basis_gsm,
                "max_belt_speed_mpm": self.marine_max_belt_speed_mpm,
                "max_binder_wt_pct": self.marine_max_binder_wt_pct,
                "min_weight_preserve": self.marine_min_weight_preserve,
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DryerBoundsPolicy:
        pb = payload.get("physical_bounds", {})
        marine = payload.get("marine_heavy_mat", {})

        def pair(key: str, default: tuple[float, float]) -> tuple[float, float]:
            val = pb.get(key)
            if isinstance(val, (list, tuple)) and len(val) == 2:
                return (float(val[0]), float(val[1]))
            return default

        return cls(
            silane_solids_bounds=pair("silane_solids_pct", (1.0, 18.0)),
            belt_speed_bounds=pair("belt_speed_mpm", (4.0, 55.0)),
            atomizer_kpa_bounds=pair("atomizer_kpa", (60.0, 580.0)),
            oven_air_c_bounds=pair("oven_air_c", (110.0, 275.0)),
            binder_wt_bounds=pair("binder_wt_pct", (0.8, 12.5)),
            clog_pressure_jump_kpa=float(payload.get("clog_pressure_jump_kpa", 520.0)),
            thermocouple_drift_c=float(payload.get("thermocouple_drift_c", 265.0)),
            outlier_z_threshold=float(payload.get("outlier_z_threshold", 4.2)),
            downweight_factor=float(payload.get("downweight_factor", 0.12)),
            marine_min_basis_gsm=float(marine.get("min_basis_gsm", 600.0)),
            marine_max_belt_speed_mpm=float(marine.get("max_belt_speed_mpm", 18.0)),
            marine_max_binder_wt_pct=float(marine.get("max_binder_wt_pct", 10.8)),
            marine_min_weight_preserve=float(marine.get("min_weight_preserve", 0.92)),
        )


@dataclass(frozen=True)
class FilteredMatVector:
    """经过物理边界裁决与异常降权后的标准化短切毡样本。"""

    vector: NormalizedMatVector
    adjudicated_weight: float
    status: str
    anomaly_flags: tuple[str, ...]

    @property
    def is_included(self) -> bool:
        return self.vector.is_valid and self.adjudicated_weight > 0.0


@dataclass(frozen=True)
class OvenFilterReport:
    """烘道与喷嘴异常过滤裁决统计报告。"""

    total_vectors: int
    accepted_count: int
    marine_preserved_count: int
    downweighted_count: int
    isolated_count: int
    masked_count: int
    flagged_shards: tuple[str, ...]
