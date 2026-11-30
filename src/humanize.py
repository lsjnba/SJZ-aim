"""运动平滑、限速与三种拉枪进度曲线。只描述数学/手感性质，不保证反作弊安全。"""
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
        "desc": "强平滑：死区较大、修正次数较少、拉枪限速，手感较钝；不代表反作弊安全。",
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
    "direct": {
        "label": "直锁",
        "desc": "不做反应延迟、不做开锁冷却、不故意打偏、不加抖动；每帧按比例把准星压到目标点上。要的就是锁得住。",
        "smooth_min_cutoff": 12.0, "smooth_beta": 0.5,
        "dz_enter": 1.2, "dz_exit": 0.5,
        "sched_min_ms": 0.0, "sched_max_ms": 0.0, "max_per_s": 240,
        "tremor_amp": 0.0, "tremor_resample_s": 1.0,
        "residual_keep": 0.0, "overshoot_p": 0.0,
        "max_speed_px_s": 9000.0, "reaction_mu": 0.0,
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


CURVE_CHOICES = [("min_jerk", "最小跃度（默认）"), ("cosine", "余弦缓入缓出"), ("smoothstep", "平滑阶跃")]

def curve_progress(u, kind="min_jerk", strength=1.0):
    if kind not in dict(CURVE_CHOICES): raise ValueError("未知拉枪曲线")
    if not math.isfinite(u) or not math.isfinite(strength) or not 0 <= strength <= 1: raise ValueError("无效曲线输入")
    u = min(max(u, 0.0), 1.0)
    if kind == "min_jerk": shaped = _min_jerk(u)
    elif kind == "cosine": shaped = (1-math.cos(math.pi*u))/2
    else: shaped = u*u*(3-2*u)
    return (1-strength)*u + strength*shaped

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
        curve = cfg.get("curve") or {}
        self.curve_kind = str(curve.get("kind", "min_jerk"))
        self.curve_strength = float(curve.get("strength", 1.0))
        self.curve_duration_scale = float(curve.get("duration_scale", 1.0))
        curve_progress(.5, self.curve_kind, self.curve_strength)
        if not math.isfinite(self.curve_duration_scale) or not .5 <= self.curve_duration_scale <= 2: raise ValueError("拉枪时长倍率应为0.5–2")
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
        # 直锁：不节流、不冷却、不故意打偏、不加抖动。人味开关全部让位给"锁得住"。
        self.direct = self.profile == "direct"
        # 增益 1.0 在灵敏度稍偏时就是每帧过冲一下，看起来就是"左右晃"。
        # 0.85 左右是阻尼收敛：几帧内贴住目标且不来回打摆。
        self.direct_gain = float(cfg.get("direct_gain", 0.85))
        self.direct_smooth = float(cfg.get("direct_smooth", 4.0))
        # 追踪时间常数：每帧压掉 dt/tau 的剩余误差。越小越猛，越大越柔。
        self.direct_tau_ms = float(cfg.get("direct_tau_ms", 40.0))
        # 速度上限（px/秒）：远距离拉枪的上限，防止一帧跳太狠
        self.direct_max_speed = float(cfg.get("direct_max_speed_px_s", 3200.0))
        # 单帧绝对上限（px）：只是保险，正常时比例控制先到
        self.direct_max_step = float(cfg.get("direct_max_step_px", 120.0))
        # 方向粘性：cos 阈值越大越"认死方向"，0.85 ≈ 32°
        self.direct_dir_cos = float(cfg.get("direct_dir_cos", 0.85))
        # 误差小于这个值就放开方向锁，允许细修
        self.direct_dir_release_px = float(cfg.get("direct_dir_release_px", 10.0))
        # 速度前馈系数：1.0 = 完全跟随目标速度；0 = 关闭（纯比例，会有滞后）
        self.direct_ff = float(cfg.get("direct_ff", 1.0))
        self.direct_ff_max_px_s = float(cfg.get("direct_ff_max_px_s", 1200.0))
        # 每帧最多走掉剩余误差的这个比例。没有这个上限，帧间隔一变大（低帧率）
        # alpha 会饱和到 1.0 = 零阻尼，灵敏度差一点就会无限振荡。
        self.direct_alpha_max = float(cfg.get("direct_alpha_max", 0.5))
        # 振荡自检：误差在运动方向上的投影反复变号 = 过冲，自动降增益
        self._osc_scale = 1.0
        self._proj_signs: list[int] = []
        if not (0.2 <= self.direct_gain <= 1.2):
            self.direct_gain = 0.85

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
        self._dir_c: tuple[float, float] | None = None
        self._osc_scale = 1.0
        self._proj_signs = []

    # ---------------- 预设 ----------------
    def apply_profile(self, name: str) -> None:
        p = PROFILES.get(name) or PROFILES["conservative"]
        self.profile = name
        self.direct = name == "direct"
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
        self._flick = {"err0": err, "t0": ts, "T": T * self.curve_duration_scale, "pos": err, "os": os_}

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
             target_id: int | None = None,
             vel_x: float = 0.0, vel_y: float = 0.0) -> AimCommand:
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
            self._engage_at = ts if self.direct else ts + self._reaction_s(tracking)
            self._lock_start = self._engage_at
            self._bias = 1.0 if self.direct else (
                float(self.rng.uniform(0.80, 0.92)) if self._roll_miss() else 1.0)
            self._miss = self._bias < 0.95
            self._flick = None
            self._in_dz = True
            self._oe_x.reset()
            self._oe_y.reset()
            self._dir_c = None
            self._engagements.append(ts)
            cut = ts - 60.0
            self._engagements = [t for t in self._engagements if t >= cut]

        if ts < self._engage_at:
            return AimCommand(0.0, 0.0, "react",
                              reaction_left_ms=(self._engage_at - ts) * 1000.0,
                              err_px=float(np.hypot(err_x, err_y)), miss=self._miss)

        if self.quota_enable and not self.direct:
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

        if self.direct:
            return self._step_direct(err_x, err_y, ts, dt, key, vel_x, vel_y)

        # 1) 平滑：只用来吃框抖。大误差必须直通，否则滤波延迟会把"锁"变成"慢慢挪"。
        raw_amp = math.hypot(err_x, err_y)
        if self.direct:
            self._oe_x.min_cutoff = self._oe_y.min_cutoff = self.direct_smooth
            if raw_amp > self.direct_bypass_px:
                # 大误差：完全不过滤，一帧一帧按 max_step 全力压过去
                sx, sy = err_x, err_y
                self._oe_x.reset()
                self._oe_y.reset()
            else:
                sx = self._oe_x(err_x, dt)
                sy = self._oe_y(err_y, dt)
        else:
            sx = self._oe_x(err_x, dt)
            sy = self._oe_y(err_y, dt)
        amp = math.hypot(sx, sy)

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

        # 4) 节流：随机间隔 + 每秒上限，破掉完美周期性（直锁每帧都发）
        if not self.direct and not self._schedule_ok(ts):
            return AimCommand(0.0, 0.0, "wait", err_px=raw_amp, miss=self._miss)

        tx = sx * self._bias
        ty = sy * self._bias
        amp2 = math.hypot(tx, ty)

        # 5) 大误差：minimum-jerk 拉枪
        if self.flick_enable and not self.direct and amp2 > 55.0:
            plan = self._flick
            if plan is None or abs(plan["err0"] - amp2) > plan["err0"] * 0.5:
                self._plan_flick(amp2, ts)
                plan = self._flick
            assert plan is not None
            u = (ts - plan["t0"]) / max(plan["T"], 1e-3)
            end = -plan["err0"] * (plan["os"] - 1.0)
            pval = plan["err0"] + (end - plan["err0"]) * curve_progress(u, self.curve_kind, self.curve_strength)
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
        if self.direct:
            self._emit_times.append(ts)
            while self._emit_times and self._emit_times[0] < ts - 1.0:
                self._emit_times.popleft()
        if self.direct:
            # 远处/大误差全力追；贴住之后用 direct_gain 阻尼，避免每帧过冲变成左右晃
            ramp = min(max((amp2 - 12.0) / 60.0, 0.0), 1.0)
            gain = self.direct_gain + (1.0 - self.direct_gain) * ramp
        else:
            gain = (
            self.ease[key] * min(max(amp2 / 10.0, 0.22), 1.0) * (1.0 - self.fatigue() * 0.25))
        dx = tx * gain
        dy = ty * gain
        dx, dy = self._clamp(dx, dy, key, ts)
        dx, dy = self._tremor(dx, dy, ts)
        return AimCommand(dx, dy, "track", err_px=raw_amp, miss=self._miss)

    # ---------------- 直锁：比例追踪 ----------------
    def _step_direct(self, err_x: float, err_y: float, ts: float, dt: float,
                     key: str, vel_x: float = 0.0, vel_y: float = 0.0) -> AimCommand:
        """远快近慢的比例追踪：每帧压掉剩余误差的固定比例。

        为什么不用"单帧限幅"：限幅在误差大时把每帧都截成同一个数 -> 纯匀速冲过去，
        手感是"直勾勾平移"。这里改成 step = 误差 × (dt/tau)：误差越大，单帧走得越多，
        速度随距离线性衰减，且 step 永远小于剩余误差，所以不会越过目标点来回打摆。
        """
        self._oe_x.min_cutoff = self._oe_y.min_cutoff = self.direct_smooth
        sx = self._oe_x(err_x, dt)
        sy = self._oe_y(err_y, dt)
        amp = math.hypot(sx, sy)
        raw = math.hypot(err_x, err_y)

        # 位置贴住不等于目标静止：先计算本帧速度前馈，不能在死区内把它吞掉。
        fx = fy = 0.0
        if self.direct_ff > 0.0:
            fx = max(min(vel_x, self.direct_ff_max_px_s), -self.direct_ff_max_px_s) * dt * self.direct_ff
            fy = max(min(vel_y, self.direct_ff_max_px_s), -self.direct_ff_max_px_s) * dt * self.direct_ff
        if amp <= self.dz_exit:
            self._in_dz = True
            # 沿用现有死区抑制静止/小速度噪声；明显移动时只前馈，不叠加位置修正。
            if math.hypot(fx, fy) <= self.dz_exit:
                return AimCommand(0.0, 0.0, "hold", err_px=raw)
            sx = sy = amp = 0.0
        else:
            self._in_dz = False

        tau = max(self.direct_tau_ms, 8.0) / 1000.0
        alpha = min(dt / tau, self.direct_alpha_max) * self.direct_gain

        # 过冲自检：把"剩余误差"投影到上一次的移动方向上。
        # 投影变号说明已经越过目标点，连续翻转就把增益压下来。
        if self._dir_c is not None:
            proj = err_x * self._dir_c[0] + err_y * self._dir_c[1]
            if abs(proj) > self.dz_exit:
                self._proj_signs.append(1 if proj > 0 else -1)
                if len(self._proj_signs) > 6:
                    self._proj_signs.pop(0)
                flips = sum(1 for a, b in zip(self._proj_signs, self._proj_signs[1:]) if a != b)
                if flips >= 2:
                    self._osc_scale = max(0.35, self._osc_scale * 0.75)   # 过冲：变柔
                elif flips == 0:
                    self._osc_scale = min(1.0, self._osc_scale * 1.03 + 0.01)  # 稳：慢慢恢复
        alpha *= self._osc_scale
        step = amp * alpha
        if dt > 1e-5 and step / dt > self.direct_max_speed:
            step = self.direct_max_speed * dt
        if step > self.direct_max_step:
            step = self.direct_max_step
        step = min(step, amp)                      # 永不越过目标点

        k = step / max(amp, 1e-6)
        dx, dy = sx * k, sy * k

        # 速度前馈：目标每秒移动多少像素，准星就同步移动多少。
        # 纯比例控制对移动目标必然有稳态滞后（误差 = 速度/增益），
        # 加前馈后滞后接近 0 —— 这才是"吸附感"，而不是靠把增益拉满。
        if fx or fy:
            total = math.hypot(dx + fx, dy + fy)
            if total > self.max_step[key] > 0:
                sc = self.max_step[key] / total
                dx, dy = (dx + fx) * sc, (dy + fy) * sc
            else:
                dx, dy = dx + fx, dy + fy

        # 方向锁定：路径歪歪扭扭的根源是"每帧按抖动的框重算方向"。
        # 这里把方向做成有惯性的：新方向与原方向夹角小于约 30° 就继续走原方向，
        # 只有目标真的换了方位才翻转。贴脸（<10px）时放开，允许细修。
        m = math.hypot(dx, dy)
        if m > 1e-6:
            ux, uy = dx / m, dy / m
            if amp < self.direct_dir_release_px:
                self._dir_c = None
            elif self._dir_c is None or (ux * self._dir_c[0] + uy * self._dir_c[1]) < self.direct_dir_cos:
                self._dir_c = (ux, uy)
            else:
                ux, uy = self._dir_c
                dx, dy = ux * m, uy * m

        self._emit_times.append(ts)
        while self._emit_times and self._emit_times[0] < ts - 1.0:
            self._emit_times.popleft()
        return AimCommand(dx, dy, "track", err_px=raw)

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
        if self.direct or not self.tremor_enable or not self.tremor_freqs:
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
        # 空闲也应过期；兼容离线测试使用向前推进的合成时间戳。
        cut = max(time.perf_counter(), self._last_ts) - 1.0
        return float(sum(t >= cut for t in tuple(self._emit_times)))

    @property
    def stats(self) -> dict:
        return {"档位": self.profile,
                "死区": f"{self.dz_exit:g}/{self.dz_enter:g}px",
                "修正上限": f"{self.max_per_s}次/秒",
                "拉枪限速": f"{self.max_speed:.0f}px/秒"}
