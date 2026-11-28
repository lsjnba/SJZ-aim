"""IoU 跟踪器：给每个目标一个稳定 id，消除逐帧闪烁。

没有 id 的后果：
  * 选靶每帧重算，"当前目标"其实是"每帧最近的目标"，稍微一晃就换靶；
  * 反应延迟、锁定配额、切换惩罚这些需要"目标身份"的机制全都落不了地；
  * 预测器没有轨迹可拟合，只能拿单帧框当速度 0。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .detect import Detection, iou


@dataclass
class Track:
    id: int
    det: Detection
    hits: int = 1
    age: int = 1
    misses: int = 0
    history: deque = field(default_factory=lambda: deque(maxlen=24))  # (ts, cx, cy, h)
    first_ts: float = 0.0
    last_ts: float = 0.0

    @property
    def cls(self) -> int:
        return self.det.cls

    @property
    def conf(self) -> float:
        return self.det.conf

    @property
    def confirmed(self) -> bool:
        return self.hits >= 2

    def velocity(self) -> tuple[float, float]:
        if len(self.history) < 2:
            return 0.0, 0.0
        (t0, x0, y0, _), (t1, x1, y1, _) = self.history[0], self.history[-1]
        dt = max(t1 - t0, 1e-3)
        return (x1 - x0) / dt, (y1 - y0) / dt


class IouTracker:
    def __init__(self, iou_threshold: float = 0.3, max_age: int = 4, min_hits: int = 2):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, dets: list[Detection], ts: float) -> list[Track]:
        for t in self.tracks:
            t.misses += 1

        pairs: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(self.tracks):
            for di, d in enumerate(dets):
                if d.cls != tr.cls:
                    continue
                v = iou(tr.det.xyxy(), d.xyxy())
                if v >= self.iou_threshold:
                    pairs.append((v, ti, di))
        pairs.sort(reverse=True)

        used_t, used_d = set(), set()
        for v, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            tr = self.tracks[ti]
            tr.det = dets[di]
            tr.hits += 1
            tr.misses = 0
            tr.age += 1
            tr.last_ts = ts
            tr.history.append((ts, tr.det.cx, tr.det.cy, tr.det.h))

        for di, d in enumerate(dets):
            if di in used_d:
                continue
            tr = Track(id=self._next_id, det=d, first_ts=ts, last_ts=ts)
            tr.history.append((ts, d.cx, d.cy, d.h))
            self._next_id += 1
            self.tracks.append(tr)

        self.tracks = [t for t in self.tracks if t.misses <= self.max_age]
        return self.visible()

    def visible(self, max_miss: int = 1) -> list[Track]:
        """允许 <=max_miss 帧漏检仍算可见。

        否则 3% 的漏检率会让"当前目标"每 30 帧消失一次，选靶立刻换人、
        反应延迟被重置 —— 症状是"一直不开枪"，根因却在一个 iou 阈值上。
        """
        return [t for t in self.tracks if t.hits >= self.min_hits and t.misses <= max_miss]

    def get(self, tid: int) -> Track | None:
        for t in self.tracks:
            if t.id == tid:
                return t
        return None

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1
