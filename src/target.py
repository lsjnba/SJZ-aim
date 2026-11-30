"""选靶层：FOV 门限、类别权重、切换迟滞、部位选择、威胁打分。

旧逻辑大概率是"FOV 内最近的那个"。问题：
  * 一个刚复活/背对着你走远的敌人，会跟正在压你的敌人抢优先级；
  * 框压在采集画面边缘时坐标失真，锁上去准星会飞；
  * 部位一帧头一帧身，表面看是"抖动"，实际是选靶在跳。

所以这里改成打分 + 迟滞 + 部位锁：
    score = w_conf*conf + w_size*size + w_center*(1-d/fov) + w_lateral*|vx| - w_edge*edge - w_occl*occl
    再加 current_bonus 给当前目标，非当前目标要超出一截才换（stickiness）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .detect import Detection
from .predict import TrackPredictor
from .tracker import Track


@dataclass
class AimTarget:
    track: Track
    point_x: float
    point_y: float
    part: str
    score: float
    dist_px: float
    err_x: float = 0.0
    err_y: float = 0.0
    predicted: bool = False
    vx: float = 0.0
    vy: float = 0.0

    @property
    def track_id(self) -> int:
        return self.track.id

    @property
    def err_px(self) -> float:
        return math.hypot(self.err_x, self.err_y)


PART_OFFSETS = {"head": 0.11, "chest": 0.30, "body": 0.50}


class TargetSelector:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.class_roles: dict[int, str] = {}
        self.fov_px = float(cfg.get("fov_px", 300))
        self.edge_margin = float(cfg.get("screen_edge_margin", 12))
        self.deadzone = float(cfg.get("deadzone_px", 2.5))
        self.stickiness = float(cfg.get("stickiness_px", 45))
        part = cfg.get("part") or {}
        self.part_mode = str(part.get("mode", "auto"))
        self.head_slice = float(part.get("head_slice", 0.22))
        self.chest_slice = float(part.get("chest_slice", 0.45))
        self.aim_y_ratio_body = float(part.get("aim_y_ratio_body", 0.15))
        self.switch_penalty = float(part.get("switch_penalty", 0.35))
        # 部位切换迟滞：框高变化不到 15% 且未超过锁定时长，就不许换部位
        self.part_lock_s = float(part.get("lock_ms", 600)) / 1000.0
        self.part_hysteresis = float(part.get("hysteresis", 0.15))
        th = cfg.get("threat") or {}
        self.w = {k: float(th.get(k, d)) for k, d in
                  dict(conf=1.0, size=0.8, center=0.6, lateral=0.4,
                       occlusion=1.2, edge=1.5, current_bonus=0.5).items()}
        # 目标最短驻留：换靶太频繁会不断重置反应延迟，结果就是永远不开枪
        self.min_dwell = float(cfg.get("min_dwell_ms", 600)) / 1000.0
        # 换靶所需的分数优势。规则：只在"当前目标已经不可用"或"新目标明显更好"时换
        self.switch_margin = float(cfg.get("switch_margin", 0.8))
        self.current_id: int | None = None
        self._current_since: float = 0.0
        self.stale_grace = float(cfg.get("stale_grace_ms", 140)) / 1000.0
        # alpha-beta（g-h）跟踪滤波器：对目标点做位置+速度估计，把检测框抖当噪声滤掉。
        # 这是 Kalman 在匀速模型下的闭式简化，成熟跟踪器的标准做法。
        # alpha 越小越稳越滞后；beta 让它在目标持续移动时跟着加速，不至于拖后腿。
        filt = cfg.get("filter") or {}
        self.ab_alpha = float(filt.get("alpha", 0.30))
        self.ab_beta = float(filt.get("beta", 0.06))
        self._ab: dict[int, dict] = {}
        # ID 抖动时继承上一段轨迹的状态：同一目标被跟踪器换 ID 不该让准星跳
        self.ab_carry_px = float(filt.get("carry_px", 30.0))
        self._ab_last: dict | None = None
        self._ab_vel: tuple[float, float] = (0.0, 0.0)
        self._cache: dict[int, tuple[Track, str]] = {}
        self._part_lock: dict[int, tuple[str, float, float]] = {}

    # ---------------- 几何 ----------------
    @staticmethod
    def center(frame_shape: tuple[int, int]) -> tuple[float, float]:
        h, w = frame_shape[:2]
        return w / 2.0, h / 2.0

    def _edge_penalty(self, d: Detection, shape: tuple[int, int]) -> float:
        h, w = shape[:2]
        m = self.edge_margin
        pen = 0.0
        if d.x1 <= m or d.y1 <= m or d.x2 >= w - m or d.y2 >= h - m:
            pen += 1.0
        frac = d.area / max(w * h, 1)
        if frac > 0.22:          # 贴脸糊屏，坐标不可信
            pen += 1.0
        return pen

    def _occlusion(self, t: Track, tracks: list[Track]) -> float:
        """别的框压在自己身上（互相遮挡）时降权。没有分割模型，只能这样近似。"""
        pen = 0.0
        for o in tracks:
            if o.id == t.id or o.cls == t.cls and o.cls in (1, 6):
                continue
            ix = max(0.0, min(t.det.x2, o.det.x2) - max(t.det.x1, o.det.x1))
            iy = max(0.0, min(t.det.y2, o.det.y2) - max(t.det.y1, o.det.y1))
            inter = ix * iy
            if inter > 0 and o.det.area > t.det.area * 0.6:
                pen = max(pen, inter / max(t.det.area, 1.0))
        return pen

    def _dead(self, t: Track, shape: tuple[int, int]) -> bool:
        """当前目标是否已经不该再跟：贴边、糊屏、面积异常。"""
        return self._edge_penalty(t.det, shape) >= 1.0

    def _size_norm(self, h: float, shape: tuple[int, int]) -> float:
        return float(min(h / (shape[0] * 0.35), 1.0))

    def _score(self, t: Track, tracks: list[Track], shape: tuple[int, int],
               cx: float, cy: float) -> float:
        d = t.det
        dist = math.hypot(d.cx - cx, d.cy - cy)
        if dist > self.fov_px:
            return -1e9
        can = 1.0 - dist / max(self.fov_px, 1.0)
        vx, _vy = t.velocity()
        lateral = min(abs(vx) / 500.0, 1.0)
        s = (self.w["conf"] * d.conf - 0.3 * t.misses
             + self.w["size"] * self._size_norm(d.h, shape)
             + self.w["center"] * can
             + self.w["lateral"] * lateral
             - self.w["edge"] * self._edge_penalty(d, shape)
             - self.w["occlusion"] * self._occlusion(t, tracks))
        if t.id == self.current_id:
            s += self.w["current_bonus"]
        # 类别偏好：倒地（4）优先级最低，假人（5）只在训练场才该高
        role = self.class_roles.get(t.cls)
        if role == "downed":
            s -= 0.8
        if role in ("range", "range_body"):
            s -= 0.4
        return s

    # ---------------- 部位 ----------------
    def _aim_part(self, t: Track, dist_px: float, ts: float) -> str:
        d = t.det
        h = max(d.h, 1.0)
        if self.part_mode in PART_OFFSETS:
            part = self.part_mode
        else:
            # auto：近距离打头，中距离胸口，远距离只求命中
            h_px = d.h
            if h_px >= 200 and d.conf >= 0.45:
                part = "head"
            elif h_px >= 110:
                part = "chest"
            else:
                part = "body"
        # 部位锁：防止一帧头一帧身。框高没明显变化就不许换，否则 Y 轴会一格一格跳。
        prev = self._part_lock.get(t.id)
        if prev is not None:
            p_part, p_ts, p_h = prev
            stable = (ts - p_ts) < self.part_lock_s
            size_same = abs(h - p_h) / max(p_h, 1.0) < self.part_hysteresis
            if p_part != part and stable and size_same:
                part = p_part
            else:
                self._part_lock[t.id] = (part, ts, h)
        else:
            self._part_lock[t.id] = (part, ts, h)
        return part

    def _part_y(self, t: Track, part: str) -> float:
        d = t.det
        h = max(d.h, 1.0)
        if part == "head":
            return d.y1 + h * min(self.head_slice, 0.5) * 0.5
        if part == "chest":
            return d.y1 + h * min(self.chest_slice, 0.8) * 0.75
        # body：兼容旧的 aim_y_ratio_body（0.15 表示框顶往下 15%）
        return d.y1 + h * max(min(self.aim_y_ratio_body, 1.0), 0.0)

    # ---------------- 目标点平滑 ----------------
    def _smooth_point(self, tid: int, x: float, y: float, ts: float) -> tuple[float, float]:
        st = self._ab.get(tid)
        if st is None:
            prev = self._ab_last
            if (prev is not None and ts - prev["t"] < 0.35
                    and math.hypot(x - prev["x"], y - prev["y"]) < self.ab_carry_px):
                # 新 ID 但位置接得上 -> 当作同一个人，继承位置和速度
                st = {"x": prev["x"], "y": prev["y"], "vx": prev["vx"], "vy": prev["vy"],
                      "t": prev["t"], "seen": ts}
                self._ab[tid] = st
            else:
                st = {"x": x, "y": y, "vx": 0.0, "vy": 0.0, "t": ts, "seen": ts}
                self._ab[tid] = st
                return x, y
        dt = ts - st["t"]
        st["seen"] = ts
        if dt <= 0.0 or dt > 0.5:
            st.update(x=x, y=y, vx=0.0, vy=0.0, t=ts)
            return x, y
        # 先按速度外推，再用测量残差修正（g-h 滤波）
        px = st["x"] + st["vx"] * dt
        py = st["y"] + st["vy"] * dt
        rx, ry = x - px, y - py
        nx = px + self.ab_alpha * rx
        ny = py + self.ab_alpha * ry
        st["vx"] = st["vx"] + self.ab_beta * rx / dt
        st["vy"] = st["vy"] + self.ab_beta * ry / dt
        st["x"], st["y"], st["t"] = nx, ny, ts
        self._ab_last = st
        # 前馈用滤波后的速度：原始最小二乘速度抖得多，直接喂给前馈会把抖动放大
        self._ab_vel = (st["vx"], st["vy"])
        # 丢掉久未出现的轨迹
        if len(self._ab) > 64:
            for key in [k for k, v in self._ab.items() if ts - v["seen"] > 2.0]:
                self._ab.pop(key, None)
        return nx, ny

    # ---------------- 主入口 ----------------
    def select(self, tracks: list[Track], shape: tuple[int, int], ts: float,
               predictor: TrackPredictor | None = None,
               latency_ms: float = 30.0,
               all_tracks: list[Track] | None = None,
               raw_point: bool = False) -> AimTarget | None:
        if raw_point:
            # 快拉只对本帧确认看到的目标输出，不向缓存框做大步捕获。
            tracks = [t for t in tracks if t.misses == 0]
            if not tracks:
                self.current_id = None
                return None
        if not tracks:
            # 目标刚丢一两帧：继续按最后已知位置输出，别立刻松开（松开就会重置反应延迟）
            held = self._stale_hold(shape, ts)
            if held is not None:
                return held
            self.current_id = None
            return None
        cx, cy = self.center(shape)
        best: tuple[float, Track] | None = None
        for t in tracks:
            s = self._score(t, tracks, shape, cx, cy)
            if s <= -1e8:
                continue
            if best is None or s > best[0]:
                best = (s, t)
        if best is None:
            if raw_point:
                self.current_id = None
                return None
            held = self._stale_hold(shape, ts)
            if held is not None:
                return held
            self.current_id = None
            return None

        score, t = best
        # 切换迟滞：非当前目标要明显更优才换，且当前目标有最短驻留时间
        if self.current_id is not None and t.id != self.current_id:
            cur = next((x for x in tracks if x.id == self.current_id), None)
            if cur is not None:
                cs = self._score(cur, tracks, shape, cx, cy)
                cd = math.hypot(cur.det.cx - cx, cur.det.cy - cy)
                nd = math.hypot(t.det.cx - cx, t.det.cy - cy)
                dwell_ok = (ts - self._current_since) >= self.min_dwell
                cur_bad = cs <= -1e8 or cur.misses > 0 or self._dead(cur, shape)
                better = (score - cs) >= self.switch_margin and (cd - nd) >= -self.stickiness
                if (not dwell_ok) or (not cur_bad and not better):
                    t, score = cur, cs
        if t.id != self.current_id:
            self._current_since = ts
        self.current_id = t.id

        part = self._aim_part(t, math.hypot(t.det.cx - cx, t.det.cy - cy), ts)
        px, py = t.det.cx, self._part_y(t, part)
        predicted = False
        vx = vy = 0.0
        if predictor is not None and not raw_point:
            kx, ky, vx, vy = predictor.predict(t, latency_ms)
            # 只借预测的 x 和纵向修正，纵向按部位锚点重算，避免预测把准星推到头顶外
            dxp = kx - t.det.cx
            px = t.det.cx + max(min(dxp, t.det.w), -t.det.w)
            predicted = abs(dxp) > 0.5
        if not raw_point:
            px, py = self._smooth_point(t.id, px, py, ts)
            vx, vy = self._ab_vel
        self._cache[t.id] = (t, part)
        aim = AimTarget(track=t, point_x=px, point_y=py, part=part, score=score,
                        dist_px=math.hypot(px - cx, py - cy),
                        err_x=px - cx, err_y=py - cy, predicted=predicted,
                        vx=vx, vy=vy)
        return aim

    def _stale_hold(self, shape: tuple[int, int], ts: float) -> AimTarget | None:
        """当前目标在可见列表里消失 <= grace 毫秒时，沿用最后位置，避免掉锁。"""
        if self.current_id is None or ts - self._current_since < 1e-6:
            return None
        if (ts - self._current_since) > self.stale_grace:
            return None
        cached = self._cache.get(self.current_id)
        if cached is None:
            return None
        t, part = cached
        cx, cy = self.center(shape)
        py = self._part_y(t, part)
        return AimTarget(track=t, point_x=t.det.cx, point_y=py, part=part,
                         score=-1.0, dist_px=math.hypot(t.det.cx - cx, py - cy),
                         err_x=t.det.cx - cx, err_y=py - cy, predicted=True)

    def reset(self) -> None:
        self.current_id = None
        self._current_since = 0.0
        self._part_lock.clear()
        self._ab.clear()
