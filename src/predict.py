"""目标预测：速度估计 + 延迟补偿外推。

这里踩过一个很典型的坑，值得写下来：
    第一版用标准卡尔曼（4 状态常速模型），单元测试里对匀速直线目标误差 1.2px，
    但接到真实框序列上，预测点总是**固定落后 10px 左右**，而且 horizon 越大优势越小。
    原因不是卡尔曼错，而是 Q/R 比例把滤波器调得太"信模型"：速度要几十帧才收敛，
    收敛期间状态一直落后于实测；于是"用滞后状态外推"等于把滞后也外推了。

结论（也是现在的做法）：
  * 外推基准用【最新观测】，不是滤波器平滑值 —— 平滑值天然有滞后；
  * 速度用最小二乘拟合最近 6 帧 —— 抖动被平均掉，又不会拖尾；
  * 速度低于噪声底就判静止、不外推，否则框抖动会被放大成"目标在动"；
  * 外推量 = (端到端延迟 + 子弹飞行时间)，封顶 max_extrapolate_ms。
"""
from __future__ import annotations

import math

import numpy as np

from .tracker import Track


class Kalman2D:
    """4 状态常速模型，保留作对照/低抖动场景的备选（velocity_method: kalman）。"""

    def __init__(self, meas_noise: float = 6.0, accel_noise: float = 900.0):
        self.H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        self.x = np.zeros((4, 1))
        self.P = np.eye(4) * 500.0
        self.R = np.eye(2) * (meas_noise ** 2)
        self.q = accel_noise
        self.dt = 1 / 120.0

    @staticmethod
    def _F(dt: float) -> np.ndarray:
        F = np.eye(4)
        F[0, 2] = dt
        F[1, 3] = dt
        return F

    def _Q(self, dt: float) -> np.ndarray:
        q = self.q
        q11, q13 = dt ** 4 / 4 * q, dt ** 3 / 2 * q
        return np.array([[q11, 0, q13, 0], [0, q11, 0, q13],
                         [q13, 0, dt ** 2 * q, 0], [0, q13, 0, dt ** 2 * q]])

    def init(self, cx: float, cy: float) -> None:
        self.x = np.array([[cx], [cy], [0.0], [0.0]])
        self.P = np.eye(4) * 400.0

    def predict(self, dt: float) -> None:
        dt = max(min(dt, 0.5), 1e-4)
        self.dt = dt
        F = self._F(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self._Q(dt)

    def update(self, cx: float, cy: float) -> None:
        z = np.array([[cx], [cy]])
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(4) - K @ self.H) @ self.P

    def state_at(self, ahead: float) -> tuple[float, float, float, float]:
        return (float(self.x[0, 0] + self.x[2, 0] * ahead),
                float(self.x[1, 0] + self.x[3, 0] * ahead),
                float(self.x[2, 0]), float(self.x[3, 0]))


class TrackPredictor:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.enable = bool(cfg.get("enable", True))
        self.method = str(cfg.get("velocity_method", "lsq")).lower()
        pn = cfg.get("process_noise") or {}
        self.meas_noise = float(cfg.get("measure_noise", 6.0))
        self.accel_noise = float(pn.get("vel", 900.0))
        self.window = int(cfg.get("lsq_window", 6))
        self.max_extrap_ms = float(cfg.get("max_extrapolate_ms", 120))
        self.bullet_speed = float(cfg.get("bullet_speed_mps", 480.0))
        self.zero_range = float(cfg.get("zero_range_m", 100.0))
        self.static_thresh = float(cfg.get("static_threshold_px_s", 40.0))
        self.filters: dict[int, Kalman2D] = {}
        self._last_ts: dict[int, float] = {}

    # ---------------- 距离/飞行时间 ----------------
    @staticmethod
    def estimate_range_m(box_h: float, ref_h_px: float = 240.0,
                         ref_range_m: float = 50.0) -> float:
        if box_h <= 1:
            return 200.0
        return float(np.clip(ref_range_m * ref_h_px / box_h, 3.0, 400.0))

    def flight_time(self, box_h: float) -> float:
        rng = self.estimate_range_m(box_h)
        return max(rng - self.zero_range, 0.0) / max(self.bullet_speed, 1.0)

    # ---------------- 生命周期 ----------------
    def reset(self, tid: int | None = None) -> None:
        if tid is None:
            self.filters.clear()
            self._last_ts.clear()
        else:
            self.filters.pop(tid, None)
            self._last_ts.pop(tid, None)

    def update(self, tracks: list[Track], ts: float) -> None:
        alive = {t.id for t in tracks}
        for tid in list(self.filters):
            if tid not in alive:
                self.filters.pop(tid, None)
                self._last_ts.pop(tid, None)
        for t in tracks:
            kf = self.filters.get(t.id)
            if kf is None:
                kf = Kalman2D(self.meas_noise, self.accel_noise)
                kf.init(t.det.cx, t.det.cy)
                self.filters[t.id] = kf
                self._last_ts[t.id] = ts
                continue
            dt = max(ts - self._last_ts.get(t.id, ts), 1e-3)
            self._last_ts[t.id] = ts
            kf.predict(dt)
            kf.update(t.det.cx, t.det.cy)

    # ---------------- 速度 ----------------
    def velocity(self, t: Track) -> tuple[float, float]:
        hist = list(t.history)[-self.window:]
        if len(hist) < 3:
            vx, vy = t.velocity()
        else:
            tt = np.array([h[0] for h in hist], dtype=float)
            xs = np.array([h[1] for h in hist], dtype=float)
            ys = np.array([h[2] for h in hist], dtype=float)
            tt -= tt.mean()
            denom = float((tt ** 2).sum())
            if denom < 1e-9:
                return 0.0, 0.0
            vx = float((tt * (xs - xs.mean())).sum() / denom)
            vy = float((tt * (ys - ys.mean())).sum() / denom)
        if self.method == "kalman":
            kf = self.filters.get(t.id)
            if kf is not None:
                vx, vy = float(kf.x[2, 0]), float(kf.x[3, 0])
        return vx, vy

    # ---------------- 预测 ----------------
    def predict(self, t: Track, latency_ms: float) -> tuple[float, float, float, float]:
        vx, vy = self.velocity(t)
        speed = math.hypot(vx, vy)
        if not self.enable or speed < self.static_thresh:
            return t.det.cx, t.det.cy, 0.0, 0.0
        ahead = (max(latency_ms, 0.0) / 1000.0) + self.flight_time(t.det.h)
        ahead = min(ahead, self.max_extrap_ms / 1000.0 + self.flight_time(t.det.h))
        # 基准用最新观测（无滞后），不是滤波值
        return t.det.cx + vx * ahead, t.det.cy + vy * ahead, vx, vy
