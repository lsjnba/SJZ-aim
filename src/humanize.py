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
        "desc": "大误差快速捕获瞄点，近点阻尼；成功位移回传前不重复修正。不加反应延迟、冷却或抖动。",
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
        # 直锁2：已确认位移在回传画面中出现前，先从待修正误差中扣除。
        # 默认80ms仅为合成延迟覆盖值，真实位移/采集反馈时延仍须实测。
        self.direct_feedback_s = float(cfg.get("direct_feedback_ms", 80.0)) / 1000.0
        self.direct_capture_px = float(cfg.get("direct_capture_px", 18.0))
        if not (0.0 <= self.direct_feedback_s <= .2):
            raise ValueError("直锁反馈窗口必须在0–200毫秒")
        if not (2.0 <= self.direct_capture_px <= 100.0):
            raise ValueError("直锁快拉阈值必须在2–100像素")
        self._direct_pending = deque(maxlen=128)
        self._direct_zoom = None
        # 位移交给 1kHz AimLoop 走弹道时置 True；此时 _step_direct 只透传误差
        self.direct_passthrough = bool(cfg.get("direct_passthrough", False))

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
        dt = max(ts - self._last_ts, 1e-4) if self._last_ts else (1 / 60.0 if self.direct else 1 / 120.0)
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
    def note_direct_output(self, dx_px: float, dy_px: float, sent_ts: float,
                           zoom: str = "hip") -> None:
        """只登记已经成功发送的实际量化位移；失败/仅请求不能算反馈。"""
        if not self.direct or not all(math.isfinite(v) for v in (dx_px, dy_px, sent_ts)):
            return
        key = "ads" if zoom != "hip" else "hip"
        if self._direct_zoom != key:
            self._direct_pending.clear()
            self._direct_zoom = key
        if dx_px or dy_px:
            self._direct_pending.append((sent_ts, dx_px, dy_px))

    def _step_direct(self, err_x: float, err_y: float, ts: float, dt: float,
                     key: str, vel_x: float = 0.0, vel_y: float = 0.0) -> AimCommand:
        """快拉捕获＋近点阻尼；不再对大误差全程低比例、双重平滑。"""
        if not all(math.isfinite(v) for v in (err_x, err_y, ts, dt, vel_x, vel_y)):
            return AimCommand(0., 0., "hold")
        if self.direct_passthrough:
            # 位移由 AimLoop 按 min-jerk 弹道下发；这里只做死区和状态透传，
            # 避免"检测帧算一次位移"和 1kHz 控制环各算一遍、互相打架。
            raw = math.hypot(err_x, err_y)
            if raw <= self.dz_exit:
                return AimCommand(0., 0., "hold", err_px=raw)
            return AimCommand(err_x, err_y, "track", err_px=raw)
        if self._direct_zoom != key:
            self._direct_pending.clear()
            self._direct_zoom = key
        while self._direct_pending and ts - self._direct_pending[0][0] >= self.direct_feedback_s:
            self._direct_pending.popleft()
        pending_x = sum(v[1] for v in self._direct_pending)
        pending_y = sum(v[2] for v in self._direct_pending)
        # 回传还没显示的位移不可再发一遍。预算只会减少当前修正，
        # 不能凭预测把准星向测量误差的反方向推，或放大反向误差。
        sx = 0. if err_x * pending_x < 0 else min(max(err_x - pending_x, min(0., err_x)), max(0., err_x))
        sy = 0. if err_y * pending_y < 0 else min(max(err_y - pending_y, min(0., err_y)), max(0., err_y))
        amp = math.hypot(sx, sy)
        raw = math.hypot(err_x, err_y)
        speed = min(max(float(self.ease[key]), .05), 1.)
        if amp > self.direct_capture_px:
            # 远处直通最新瞄点；跟枪速度现在真实参与直锁。
            # 0.05→52.5%，1→100%，当前用户0.8974→94.87%。
            alpha = .5 + .5 * speed
            self._oe_x.reset(); self._oe_y.reset()
        else:
            # 贴近后才阻尼；不继承旧的永久降增益/方向锁状态。
            alpha = min(.6, max(.15, .6 * speed))
        dx, dy = sx * alpha, sy * alpha
        if amp <= self.dz_exit:
            dx = dy = 0.
        # 独立调用者可提供已消除自身镜头运动的速度；流水线的快拉
        # 使用最新框位置，不把自己拉枪造成的屏幕速度当目标速度。
        fx = max(min(vel_x, self.direct_ff_max_px_s), -self.direct_ff_max_px_s) * dt * self.direct_ff
        fy = max(min(vel_y, self.direct_ff_max_px_s), -self.direct_ff_max_px_s) * dt * self.direct_ff
        if math.hypot(fx, fy) > self.dz_exit:
            dx += fx; dy += fy
        distance = math.hypot(dx, dy)
        limit = min(self.direct_max_step, self.direct_max_speed * max(dt, 1 / 120.),
                    self.max_step[key] if self.max_step[key] > 0 else float("inf"))
        if distance > limit > 0:
            dx *= limit / distance; dy *= limit / distance
        if abs(dx) + abs(dy) <= 1e-6:
            return AimCommand(0., 0., "hold", err_px=raw)
        self._emit_times.append(ts)
        while self._emit_times and self._emit_times[0] < ts - 1.:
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
        self._direct_pending.clear()
        self._direct_zoom = None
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
