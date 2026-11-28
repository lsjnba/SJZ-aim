"""行为层：反应、拉枪、跟枪、抖动、节流、疲劳。

新增的重点不是"更像人"，而是【降低可检测性】——鼠标输入是这套架构唯一暴露给
游戏/反作弊的面（推理在 Mac、注入在硬件桥，游戏看不到进程）。可检测性主要来自四条：

  1. 完美周期性：每 33.3ms 一拍、每 7.1ms 一拍 —— 人不会这样
  2. 高频小幅抖动：框抖直接打进鼠标 —— 频谱上会有尖峰
  3. 完美收敛：每次都把误差压到 0 —— 人跟枪有 1-3px 稳态残差
  4. 过快的拉枪：3640px/s 不是人类手速

所以这里提供三档预设：保守 / 均衡 / 激进。
数值越大越"机器"（更准更跟手），越小越"人"（更钝更容易被检测放过）。
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

# 三档预设。键名保持英文，界面里映射成中文。
PROFILES: dict[str, dict] = {
    "conservative": {
        "label": "保守",
        "desc": "最像人：强平滑、死区大、修正次数少、拉枪限速。最不容易被行为检测盯上，但手感最钝。",
        "smooth_min_cutoff": 1.0, "smooth_beta": 0.015,
        "dz_enter": 6.0, "dz_exit": 2.5,
        "sched_min_ms": 30.0, "sched_max_ms": 45.0, "max_per_s": 20,
        "tremor_amp": 0.70, "tremor_resample_s": 2.0,
        "residual_keep": 2.0, "overshoot_p": 0.10,
        "max_speed_px_s": 900.0, "reaction_mu": 0.26,
    },
    "balanced": {
        "label": "均衡",
        "desc": "折中：平滑适中、修正约 25-30 次/秒、拉枪限速 1400px/s。日常用这档。",
        "smooth_min_cutoff": 1.8, "smooth_beta": 0.03,
        "dz_enter": 4.5, "dz_exit": 2.0,
        "sched_min_ms": 24.0, "sched_max_ms": 34.0, "max_per_s": 28,
        "tremor_amp": 0.55, "tremor_resample_s": 3.0,
        "residual_keep": 1.2, "overshoot_p": 0.12,
        "max_speed_px_s": 1400.0, "reaction_mu": 0.24,
    },
    "aggressive": {
        "label": "激进",
        "desc": "最准最跟手：弱平滑、死区小、修正约 40 次/秒、拉枪限速 2400px/s。手感接近裸配置。",
        "smooth_min_cutoff": 4.0, "smooth_beta": 0.08,
        "dz_enter": 3.0, "dz_exit": 1.2,
        "sched_min_ms": 16.0, "sched_max_ms": 24.0, "max_per_s": 40,
        "tremor_amp": 0.45, "tremor_resample_s": 4.0,
        "residual_keep": 0.5, "overshoot_p": 0.15,
        "max_speed_px_s": 2400.0, "reaction_mu": 0.20,
    },
}

STATE_CN = {
    "idle": "待机", "react": "反应中", "flick": "拉枪", "track": "跟枪",
    "hold": "保持", "cool": "冷却", "wait": "节流",
}


@dataclass
class AimCommand:
    dx_px: float = 0.0
    dy_px: float = 0.0
    state: str = "idle"
    reaction_left_ms: float = 0.0
    err_px: float = 0.0
    miss: bool = False

    @property
    def active(self) -> bool:
        return abs(self.dx_px) > 1e-6 or abs(self.dy_px) > 1e-6


class OneEuro:
    """低速强平滑、高速弱平滑的滤波器。比 EMA 更适合"跟手但不抖"。"""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.02,
                 d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: float | None = None
        self.dx_prev = 0.0

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        tau = 1.0 / (2 * math.pi * max(cutoff, 1e-3))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def __call__(self, x: float, dt: float) -> float:
        if self.x_prev is None:
            self.x_prev = x
            return x
        dx = (x - self.x_prev) / max(dt, 1e-4)
        a_d = self._alpha(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(dt, cutoff)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat

    def reset(self) -> None:
        self.x_prev = None
        self.dx_prev = 0.0


def _min_jerk(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5


class Humanizer:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.cfg = cfg
        self.mu = float(cfg.get("reaction_mu", 0.24))
        self.sigma = float(cfg.get("reaction_sigma", 0.22))
        self.floor = float(cfg.get("reaction_floor", 0.11))
        self.ceil = float(cfg.get("reaction_ceiling", 0.42))
        self.track_scale = float(cfg.get("tracking_reaction_scale", 0.45))
        self.max_step = {"hip": float(cfg.get("max_step_hip", 26)),
                         "ads": float(cfg.get("max_step_ads", 38))}
        self.ease = {"hip": float(cfg.get("ease_hip", 0.30)),
                     "ads": float(cfg.get("ease_ads", 0.34))}
        fl = cfg.get("flick") or {}
        self.flick_enable = bool(fl.get("enable", True))
        self.flick_min = float(fl.get("min_duration", 0.10))
        self.flick_max = float(fl.get("max_duration", 0.30))
        self.overshoot = float(fl.get("overshoot", 1.06))
        fa = cfg.get("fatigue") or {}
        self.fatigue_enable = bool(fa.get("enable", True))
        self.fatigue_half_min = float(fa.get("half_life_min", 25))
        self.fatigue_max = float(fa.get("max_penalty", 0.35))
        mi = cfg.get("miss") or {}
        self.miss_base = float(mi.get("base", 0.04))
        self.miss_gain = float(mi.get("fatigue_gain", 0.30))
        qu = cfg.get("quota") or {}
        self.quota_enable = bool(qu.get("enable", True))
        self.quota_lock = float(qu.get("max_lock_ms", 1500)) / 1000.0
        self.quota_cool = float(qu.get("cooldown_ms", 220)) / 1000.0
        self.quota_per_min = int(qu.get("per_minute", 60))

        # 预设
        self.profile = str(cfg.get("profile", "conservative"))
        if self.profile not in PROFILES:
            self.profile = "conservative"
        self.apply_profile(self.profile)

        tr = cfg.get("tremor") or {}
        self.tremor_freqs = list(tr.get("freqs", [3.1, 5.7, 8.3]))
        self.tremor_enable = bool(tr.get("enable", True))

        self.rng = np.random.default_rng(2024)
        self._oe_x = OneEuro(self.smooth_min_cutoff, self.smooth_beta)
        self._oe_y = OneEuro(self.smooth_min_cutoff, self.smooth_beta)
        self._start = time.perf_counter()
        self._last_ts = 0.0
        self._tid: int | None = None
        self._engage_at = 0.0
        self._lock_start = 0.0
        self._cool_until = 0.0
        self._bias = 1.0
        self._miss = False
        self._flick: dict | None = None
        self._engagements: list[float] = []
        self._last_state = "idle"
        self._in_dz = True
        self._next_emit = 0.0
        self._emit_times: deque[float] = deque()
        self._prev_emit = 0.0
        self._tremor_at = 0.0
        self._tremor_phase = [0.0, 1.1, 2.3]
        self._tremor_scale = 1.0

    # ---------------- 预设 ----------------
    def apply_profile(self, name: str) -> None:
        p = PROFILES.get(name) or PROFILES["conservative"]
        self.profile = name
        self.smooth_min_cutoff = float(p["smooth_min_cutoff"])
        self.smooth_beta = float(p["smooth_beta"])
        self.dz_enter = float(p["dz_enter"])
        self.dz_exit = float(p["dz_exit"])
        self.sched_min_ms = float(p["sched_min_ms"])
        self.sched_max_ms = float(p["sched_max_ms"])
        self.max_per_s = int(p["max_per_s"])
        self.tremor_amp = float(p["tremor_amp"])
        self.tremor_resample_s = float(p["tremor_resample_s"])
        self.residual_keep = float(p["residual_keep"])
        self.overshoot_p = float(p["overshoot_p"])
        self.max_speed = float(p["max_speed_px_s"])
        # 武器方案可以单独覆盖拉枪限速（狙击比步枪更慢）
        override = self.cfg.get("max_speed_px_s")
        if override:
            self.max_speed = float(override)
        self.mu = float(p["reaction_mu"])
        if hasattr(self, "_oe_x"):
            self._oe_x.min_cutoff, self._oe_x.beta = self.smooth_min_cutoff, self.smooth_beta
            self._oe_y.min_cutoff, self._oe_y.beta = self.smooth_min_cutoff, self.smooth_beta
        self.cfg["deadzone_px"] = self.dz_exit

    # ---------------- 疲劳 ----------------
    def fatigue(self) -> float:
        if not self.fatigue_enable:
            return 0.0
        t_min = (time.perf_counter() - self._start) / 60.0
        half = max(self.fatigue_half_min, 1.0)
        return min(t_min / (t_min + half), 1.0)

    def _reaction_s(self, tracking: bool) -> float:
        s = self.mu * float(np.exp(self.rng.normal(0.0, self.sigma)))
        s *= (1.0 + self.fatigue() * self.fatigue_max)
        if tracking:
            s *= self.track_scale
        return float(min(max(s, self.floor), self.ceil))

    def _roll_miss(self) -> bool:
        p = self.miss_base + self.fatigue() * self.miss_gain
        return bool(self.rng.random() < p * 0.5)

    def _plan_flick(self, err: float, ts: float) -> None:
        T = (self.flick_min + (self.flick_max - self.flick_min)
             * math.log2(1 + max(err, 1) / 8.0) / 5.0)
        os_ = self.overshoot * float(self.rng.uniform(0.85, 1.15))
        if self.rng.random() < self.overshoot_p:
            os_ += 0.03
        self._flick = {"err0": err, "t0": ts, "T": T, "pos": err, "os": os_}

    # ---------------- 调度 ----------------
    def _schedule_ok(self, ts: float) -> bool:
        if ts < self._next_emit:
            return False
        cut = ts - 1.0
        while self._emit_times and self._emit_times[0] < cut:
            self._emit_times.popleft()
        if len(self._emit_times) >= self.max_per_s:
            return False
        self._next_emit = ts + float(
            self.rng.uniform(self.sched_min_ms, self.sched_max_ms)) / 1000.0
        self._emit_times.append(ts)
        self._prev_emit = ts
        return True

    # ---------------- 主循环 ----------------
    def step(self, err_x: float, err_y: float, ts: float, zoom: str = "hip",
             target_id: int | None = None) -> AimCommand:
        dt = max(ts - self._last_ts, 1e-4) if self._last_ts else 1 / 120.0
        self._last_ts = ts
        key = "ads" if zoom != "hip" else "hip"

        if target_id is None:
            self._tid = None
            self._flick = None
            self._in_dz = True
            self._oe_x.reset()
            self._oe_y.reset()
            self._last_state = "idle"
            return AimCommand(0.0, 0.0, "idle")

        if target_id != self._tid:
            tracking = self._tid is not None
            self._tid = target_id
            self._engage_at = ts + self._reaction_s(tracking)
            self._lock_start = self._engage_at
            self._bias = float(self.rng.uniform(0.80, 0.92)) if self._roll_miss() else 1.0
            self._miss = self._bias < 0.95
            self._flick = None
            self._in_dz = True
            self._oe_x.reset()
            self._oe_y.reset()
            self._engagements.append(ts)
            cut = ts - 60.0
            self._engagements = [t for t in self._engagements if t >= cut]

        if ts < self._engage_at:
            return AimCommand(0.0, 0.0, "react",
                              reaction_left_ms=(self._engage_at - ts) * 1000.0,
                              err_px=float(np.hypot(err_x, err_y)), miss=self._miss)

        if self.quota_enable:
            if ts < self._cool_until:
                return AimCommand(0.0, 0.0, "cool", err_px=float(np.hypot(err_x, err_y)),
                                  miss=self._miss)
            if (ts - self._lock_start) > self.quota_lock:
                self._cool_until = ts + self.quota_cool
                self._lock_start = ts
                return AimCommand(0.0, 0.0, "cool")
            if len(self._engagements) > self.quota_per_min:
                self._cool_until = ts + 1.0
                self._engagements.clear()
                return AimCommand(0.0, 0.0, "cool")

        # 1) 平滑：把框抖从鼠标信号里拿掉
        sx = self._oe_x(err_x, dt)
        sy = self._oe_y(err_y, dt)
        amp = math.hypot(sx, sy)
        raw_amp = math.hypot(err_x, err_y)

        # 2) 迟滞死区：进出用不同阈值，避免在阈值附近高频开关
        if self._in_dz:
            if amp <= self.dz_exit:
                return AimCommand(0.0, 0.0, "hold", err_px=raw_amp, miss=self._miss)
            self._in_dz = False
        elif amp <= self.dz_enter:
            self._in_dz = True
            return AimCommand(0.0, 0.0, "hold", err_px=raw_amp, miss=self._miss)

        # 3) 残差：不追求把误差压到 0（人类有稳态误差）
        if amp <= self.residual_keep + self.dz_enter:
            return AimCommand(0.0, 0.0, "hold", err_px=raw_amp, miss=self._miss)

        # 4) 节流：随机间隔 + 每秒上限，破掉完美周期性
        if not self._schedule_ok(ts):
            return AimCommand(0.0, 0.0, "wait", err_px=raw_amp, miss=self._miss)

        tx = sx * self._bias
        ty = sy * self._bias
        amp2 = math.hypot(tx, ty)

        # 5) 大误差：minimum-jerk 拉枪
        if self.flick_enable and amp2 > 55.0:
            plan = self._flick
            if plan is None or abs(plan["err0"] - amp2) > plan["err0"] * 0.5:
                self._plan_flick(amp2, ts)
                plan = self._flick
            assert plan is not None
            u = (ts - plan["t0"]) / max(plan["T"], 1e-3)
            end = -plan["err0"] * (plan["os"] - 1.0)
            pval = plan["err0"] + (end - plan["err0"]) * _min_jerk(u)
            prev = plan["pos"]
            plan["pos"] = pval
            step = prev - pval
            dx = step * (tx / max(amp2, 1e-6))
            dy = step * (ty / max(amp2, 1e-6))
            if u >= 1.0:
                self._flick = None
            dx, dy = self._clamp(dx, dy, key, ts)
            return AimCommand(dx, dy, "flick", err_px=raw_amp, miss=self._miss)

        self._flick = None
        gain = self.ease[key] * min(max(amp2 / 10.0, 0.22), 1.0) * (1.0 - self.fatigue() * 0.25)
        dx = tx * gain
        dy = ty * gain
        dx, dy = self._clamp(dx, dy, key, ts)
        dx, dy = self._tremor(dx, dy, ts)
        return AimCommand(dx, dy, "track", err_px=raw_amp, miss=self._miss)

    # ---------------- 限速 ----------------
    def _clamp(self, dx: float, dy: float, key: str, ts: float) -> tuple[float, float]:
        lim = self.max_step[key]
        m = math.hypot(dx, dy)
        if m > lim > 0:
            k = lim / m
            dx, dy = dx * k, dy * k
            m = lim
        # 速度上限：按"距上次下发的间隔"换算，避免 30Hz 下甩枪过快
        dt_emit = max(ts - self._prev_emit, 1 / 240.0)
        cap = self.max_speed * dt_emit
        if m > cap > 0:
            k = cap / m
            dx, dy = dx * k, dy * k
        return dx, dy

    # ---------------- 抖动 ----------------
    def _tremor(self, dx: float, dy: float, ts: float) -> tuple[float, float]:
        if not self.tremor_enable or not self.tremor_freqs:
            return dx, dy
        if ts - self._tremor_at > self.tremor_resample_s:
            self._tremor_at = ts
            self._tremor_phase = [float(self.rng.uniform(0, math.tau))
                                  for _ in self.tremor_freqs]
            self._tremor_scale = float(self.rng.uniform(0.6, 1.4))
        amp = self.tremor_amp * self._tremor_scale * (1.0 + self.fatigue() * 0.6)
        t = ts - self._start
        tx = sum(math.sin(2 * math.pi * f * t + ph)
                 for f, ph in zip(self.tremor_freqs, self._tremor_phase))
        ty = sum(math.cos(2 * math.pi * f * t * 1.13 + ph)
                 for f, ph in zip(self.tremor_freqs, self._tremor_phase))
        n = max(len(self.tremor_freqs), 1)
        return dx + tx / n * amp, dy + ty / n * amp

    # ---------------- 外部 ----------------
    def request_release(self) -> None:
        self._tid = None
        self._flick = None
        self._in_dz = True
        self._last_state = "idle"

    def reset(self) -> None:
        self._start = time.perf_counter()
        self._tid = None
        self._flick = None
        self._engagements.clear()
        self._cool_until = 0.0
        self._oe_x.reset()
        self._oe_y.reset()

    @property
    def emit_rate(self) -> float:
        """最近 1 秒实际下了多少次鼠标修正（受档位上限约束）。"""
        return float(len(self._emit_times))

    @property
    def stats(self) -> dict:
        return {"档位": self.profile,
                "死区": f"{self.dz_exit:g}/{self.dz_enter:g}px",
                "修正上限": f"{self.max_per_s}次/秒",
                "拉枪限速": f"{self.max_speed:.0f}px/秒"}
