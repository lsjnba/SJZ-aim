"""延迟账本。

没有这张表，预测就是瞎猜：
    命中时刻 = 采集时刻 + 采集延迟 + 推理延迟 + 后处理 + 串口 + 游戏帧间隔
每段都用 perf_counter 量，滑动 EMA 出 p50；预测器直接吃 total。
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from collections import deque
from typing import Iterator


class LatencyLedger:
    STAGES = ("capture", "detect", "track", "target", "humanize", "output")

    def __init__(self, window: int = 120, game_frame_ms: float = 5.6):
        self.game_frame_ms = float(game_frame_ms)
        self.window = window
        self.samples: dict[str, deque[float]] = {s: deque(maxlen=window) for s in self.STAGES}
        self.frame_ms: deque[float] = deque(maxlen=window)
        self._t0 = time.perf_counter()

    def add(self, stage: str, ms: float) -> None:
        self.samples.setdefault(stage, deque(maxlen=self.window)).append(ms)

    @staticmethod
    def now_ms() -> float:
        return time.perf_counter() * 1000.0

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        t = time.perf_counter()
        try:
            yield
        finally:
            self.add(stage, (time.perf_counter() - t) * 1000.0)

    def add_frame_interval(self, ms: float) -> None:
        self.frame_ms.append(ms)

    @staticmethod
    def _pct(vals, q: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        k = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
        return s[k]

    def median(self, stage: str) -> float:
        return self._pct(self.samples.get(stage, ()), 0.5)

    @property
    def pipeline_ms(self) -> float:
        """采集到串口写出，不含游戏渲染的那一段。"""
        return sum(self.median(s) for s in ("detect", "track", "target", "humanize", "output"))

    @property
    def total_ms(self) -> float:
        """从"这一帧被采到"到"准星在游戏里动"的延迟。

        不含采集卡自身管线（要做到那一步得用光电/闪光法标定），
        也不含显示器呈现，所以是【可优化的那部分】。
        游戏帧用配置里的 game_frame_ms（180fps ≈ 5.6ms），不要用采集帧间隔，
        否则 60fps 采集会把 total 凭空撑大 11ms。
        """
        return self.median("capture") + self.pipeline_ms + self.game_frame_ms

    def snapshot(self) -> dict:
        return {
            "capture": round(self.median("capture"), 2),
            "detect": round(self.median("detect"), 2),
            "track": round(self.median("track"), 2),
            "target": round(self.median("target"), 2),
            "humanize": round(self.median("humanize"), 2),
            "output": round(self.median("output"), 2),
            "frame_ms": round(self._pct(self.frame_ms, 0.5), 2),
            "fps": round(1000.0 / max(self._pct(self.frame_ms, 0.5), 0.1), 1),
            "total_ms": round(self.total_ms, 2),
        }
