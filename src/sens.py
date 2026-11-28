"""灵敏度换算：像素误差 -> 鼠标 counts。

为什么要单独一层：
  * counts_per_px 不是常数，它随【倍镜 FOV】和【游戏内 ADS 灵敏度倍率】变化；
  * 旧代码里 aim.counts_per_px 手填 0.55，等于把"腰射灵敏度"当成所有状态的常量，
    开镜必然不到位（ADS 需要更多 counts/px）；
  * 采集卡是 1080p，游戏是 1440p，deg_per_px 必须按【采集宽度】算，混用就差 33%。

约定：
    counts_per_degree(hip) = dpi * cm360 / 2.54 / 360
    counts_per_degree(zoom) = counts_per_degree(hip) / mult
    deg_per_px(zoom)       = fov(zoom) / width_px
    counts_per_px(zoom)    = deg_per_px(zoom) * counts_per_degree(zoom)
"""
from __future__ import annotations

import math


class Sensitivity:
    def __init__(self, cfg: dict, width_px: int = 1920):
        sens = (cfg or {})
        self.width = float(width_px)
        self.dpi = float(sens.get("dpi", 1600))
        self.cm360 = float(sens.get("cm360_hip", 32.0))
        self.profiles: dict[str, dict] = dict(sens.get("zoom_profiles") or {})
        if "hip" not in self.profiles:
            self.profiles["hip"] = {"fov": 90.0, "mult": 1.0}
        self.fallback = float(sens.get("fallback_counts_per_px", 1.10))

    # ---- 基础换算 ----
    @property
    def counts_per_degree_hip(self) -> float:
        return self.dpi * self.cm360 / 2.54 / 360.0

    def profile(self, zoom: str) -> dict:
        return self.profiles.get(zoom) or self.profiles["hip"]

    def fov(self, zoom: str) -> float:
        return float(self.profile(zoom).get("fov", 90.0))

    def mult(self, zoom: str) -> float:
        m = float(self.profile(zoom).get("mult", 1.0))
        return m if m > 1e-6 else 1.0

    def counts_per_degree(self, zoom: str = "hip") -> float:
        return self.counts_per_degree_hip / self.mult(zoom)

    def deg_per_px(self, zoom: str = "hip") -> float:
        return self.fov(zoom) / max(self.width, 1.0)

    def counts_per_px(self, zoom: str = "hip") -> float:
        v = self.deg_per_px(zoom) * self.counts_per_degree(zoom)
        return v if v > 1e-6 else self.fallback

    def px_to_counts(self, px: float, zoom: str = "hip") -> float:
        return px * self.counts_per_px(zoom)

    def counts_to_px(self, counts: float, zoom: str = "hip") -> float:
        return counts / self.counts_per_px(zoom)

    # ---- 工具 ----
    def table(self) -> list[dict]:
        rows = []
        for name in self.profiles:
            rows.append({
                "zoom": name,
                "fov": self.fov(name),
                "mult": self.mult(name),
                "deg_per_px": round(self.deg_per_px(name), 5),
                "counts_per_px": round(self.counts_per_px(name), 3),
            })
        return rows

    def solve_cm360(self, measured_counts_per_px: float, zoom: str = "hip") -> float:
        """已知实测 counts_per_px，反解 cm360（反向标定用）。"""
        cpd = measured_counts_per_px / max(self.deg_per_px(zoom), 1e-9)
        cpd_hip = cpd * self.mult(zoom)
        return cpd_hip * 2.54 * 360.0 / max(self.dpi, 1e-9)

    def solve_fov(self, measured_counts_per_px: float, zoom: str = "hip") -> float:
        """已知实测 counts_per_px，反解 FOV（判断 FOV 是否记错）。"""
        cpd = self.counts_per_degree(zoom)
        return measured_counts_per_px / max(cpd, 1e-9) * self.width
