# -*- coding: utf-8 -*-
"""
src/aim_loop.py —— 独立 1kHz 瞄准控制环（min-jerk 弹道版）
============================================================
解决原来 _step_direct 的问题：
  * 位移跟着 60Hz 检测帧发 → 一帧一个大台阶（"一顿一顿"）
  * 每帧 alpha 比例修正 → 十几帧才贴住（"非常慢"）
  * direct_feedback_ms 与真实延迟不匹配 → 到位后来回打摆

现在的做法：
  1. 控制环按自己的 1kHz 时基跑，检测帧只负责更新误差模型。
  2. 大误差走 min-jerk 弹道：加速 → 匀速 → 减速，全程 1kHz 采样，
     每 tick 只发 1~4 个 count。路径是连续的，不是瞬移。
  3. 贴近后切比例阻尼，压住残差不抖。
  4. 死区时间补偿：帧 ts 反映 ts-L 时刻的世界，之后发出去的位移先从测量误差里扣掉，
     既不会重复下发（打摆），也不用为了延迟而降增益（变慢）。

调参只有一个入口：`aim_loop.duration_scale`
    0.5 = 极猛（时长减半）
    1.0 = 平衡（默认，也是你现在的档）
    1.6 = 柔和
其余参数都有独立默认值，不动也能用。

自检：
    python src/aim_loop.py
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque

MONO = time.perf_counter


def _begin_timer(ms: int = 1) -> None:
    try:
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(ms)
    except Exception:
        pass


def _boost_thread() -> None:
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentThread.restype = ctypes.c_void_p
        k32.SetThreadPriority(k32.GetCurrentThread(), 15)
    except Exception:
        pass


def _shape(u: float, kind: str = "min_jerk") -> float:
    u = 0.0 if u < 0.0 else (1.0 if u > 1.0 else u)
    if kind == "cosine":
        return (1.0 - math.cos(math.pi * u)) / 2.0
    if kind == "smoothstep":
        return u * u * (3.0 - 2.0 * u)
    return 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5


class AimLoop:
    def __init__(self, output, sens, cfg: dict | None = None) -> None:
        cfg = cfg or {}
        self.out = output
        self.sens = sens

        self.hz = max(int(cfg.get("hz", 1000)), 120)
        self.dt = 1.0 / self.hz

        # --- 轨迹 ---
        self.duration_scale = float(cfg.get("duration_scale", 1.0))
        self.base_ms = float(cfg.get("duration_base_ms", 24.0))
        self.gain_ms = float(cfg.get("duration_gain_ms", 14.0))
        self.min_ms = float(cfg.get("duration_min_ms", 38.0))
        self.max_ms = float(cfg.get("duration_max_ms", 240.0))
        self.curve = str(cfg.get("curve", "min_jerk"))

        # --- 约束 ---
        self.max_rate_px_s = float(cfg.get("max_rate_px_s", 6500.0))
        self.capture_px = float(cfg.get("capture_px", 24.0))
        self.settle_kp = float(cfg.get("settle_kp", 18.0))
        self.deadband_px = float(cfg.get("deadband_px", 0.90))
        self.ff = float(cfg.get("ff", 1.0))
        # MAKCU 每个完整事务都要等应答（AGENTS.md 硬约束：不得关闭 require_ack），
        # 单次往返 3~15ms，所以下发按"能承受的频率"来，不是死磕 1kHz。
        # 控制环仍按 hz 走时基，只是隔 flush_hz 才真的写一次串口。
        self.flush_hz = max(int(cfg.get("flush_hz", 250)), 30)
        # 测量回灌低通：硬覆盖会把 YOLO 框抖原样灌进控制环，表现就是到位后来回蹭
        self.rebase_alpha = min(max(float(cfg.get("rebase_alpha", 0.35)), 0.05), 1.0)
        # 拉枪完成后给在途位移一点落地时间，别马上反向追
        self.quiet_s = max(float(cfg.get("quiet_ms", 60.0)), 0.0) / 1000.0
        self.quiet_px = float(cfg.get("quiet_px", 3.0))

        # --- 延迟 ---
        self.view_latency = float(cfg.get("view_latency_ms", 150.0)) / 1000.0
        self.stale_s = float(cfg.get("stale_ms", 220.0)) / 1000.0

        self._lock = threading.Lock()
        self._e_x = 0.0
        self._e_y = 0.0
        self._vel_x = 0.0
        self._vel_y = 0.0
        self._zoom = "hip"
        self._armed = False
        self._last_pub = 0.0
        self._sent: deque = deque(maxlen=16384)
        self._acc_x = 0.0
        self._acc_y = 0.0
        self._plan: dict | None = None
        self._quiet_until = 0.0
        self._need_hard = True
        self._next_flush = 0.0
        self._last_flush = 0.0
        self.trace: list | None = None      # 调试用：设为 list 即开始记录每 tick
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self.stats = {
            "ticks": 0, "sends": 0, "saturated": 0, "failed": 0,
            "flicks": 0, "max_step_px": 0.0, "last_flick_ms": 0.0,
            "last_err_px": 0.0,
        }

    # ---------------- 生命周期 ----------------
    def start(self) -> None:
        _begin_timer()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="aim-1khz", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)

    def release(self) -> None:
        with self._lock:
            self._armed = False
            self._sent.clear()
            self._acc_x = self._acc_y = 0.0
            self._plan = None
            self._quiet_until = 0.0
            self._need_hard = True

    def set_tuning(self, **kw) -> None:
        """运行期改参（UI 用），不重启线程。"""
        with self._lock:
            for k, v in kw.items():
                if hasattr(self, k):
                    setattr(self, k, float(v) if not isinstance(v, str) else v)

    # ---------------- 检测帧入口（60Hz） ----------------
    def publish(self, err_x: float, err_y: float, ts: float, zoom: str = "hip",
                armed: bool = True, vel_x: float = 0.0, vel_y: float = 0.0) -> None:
        if not (math.isfinite(err_x) and math.isfinite(err_y) and math.isfinite(ts)):
            with self._lock:
                self._armed = False
                self._plan = None
            return
        with self._lock:
            if not armed:
                self._armed = False
                self._plan = None
                self._sent.clear()
                self._acc_x = self._acc_y = 0.0
                self._quiet_until = 0.0
                self._need_hard = True
                return
            if zoom != self._zoom:
                self._sent.clear()
                self._acc_x = self._acc_y = 0.0
                self._zoom = zoom
                self._plan = None
                self._quiet_until = 0.0
                self._need_hard = True

            # 这一帧反映的是 ts - view_latency 时刻的世界；
            # 之后才发出去的位移还没进画面，先从测量误差里扣掉。
            t_world = ts - self.view_latency
            ax = ay = 0.0
            for t, px, py in self._sent:
                if t > t_world:
                    ax += px
                    ay += py
            te = float(err_x) - ax
            tf = float(err_y) - ay
            if self._need_hard:
                # 刚接手的第一个测量直接采用，避免从 0 慢慢爬上来
                self._e_x, self._e_y = te, tf
                self._need_hard = False
            else:
                a = self.rebase_alpha
                self._e_x += (te - self._e_x) * a
                self._e_y += (tf - self._e_y) * a
            self._vel_x = float(vel_x) if math.isfinite(vel_x) else 0.0
            self._vel_y = float(vel_y) if math.isfinite(vel_y) else 0.0
            self._last_pub = ts
            self._armed = True

    # ---------------- 轨迹规划 ----------------
    def _flick_duration(self, dist: float) -> float:
        t = (self.base_ms + self.gain_ms * math.log2(1.0 + max(dist, 0.0) / 16.0)) / 1000.0
        t = min(max(t, self.min_ms / 1000.0), self.max_ms / 1000.0)
        t *= max(self.duration_scale, 0.15)
        # min-jerk 峰值速度 = 1.875 * D / T，不能超限速
        if self.max_rate_px_s > 1.0:
            t = max(t, 1.875 * dist / self.max_rate_px_s)
        return max(t, 0.004)

    def _new_plan(self, now: float, ex: float, ey: float) -> None:
        d = math.hypot(ex, ey)
        if d < 1e-6:
            self._plan = None
            return
        t = self._flick_duration(d)
        self._plan = {
            "t0": now, "T": t, "P": d,
            "ux": ex / d, "uy": ey / d, "last": 0.0,
        }
        self.stats["flicks"] += 1
        self.stats["last_flick_ms"] = t * 1000.0

    def _plan_step(self, now: float) -> tuple[float, float]:
        p = self._plan
        if p is None:
            return 0.0, 0.0
        u = (now - p["t0"]) / max(p["T"], 1e-6)
        if u >= 1.0:
            target = p["P"]
            self._plan = None
            self._quiet_until = now + self.quiet_s
        else:
            target = p["P"] * _shape(u, self.curve)
        delta = target - p["last"]
        p["last"] = target
        return delta * p["ux"], delta * p["uy"]

    def _needs_replan(self, ex: float, ey: float) -> bool:
        p = self._plan
        if p is None:
            return True
        remain = p["P"] - p["last"]
        if remain <= 0.0:
            return False
        m = math.hypot(ex, ey)
        if m <= 1e-6:
            return False
        # 目标跑远了：实际误差明显超过轨迹剩余量
        if m > remain + max(8.0, 0.40 * p["P"]):
            return True
        # 方向反了：目标横移或换人
        cosang = (ex * p["ux"] + ey * p["uy"]) / m
        if cosang < 0.2 and m > 8.0:
            return True
        # 其余情况（误差小于剩余量）说明正在正常逼近。
        # 这里绝不能重规划，否则轨迹被不断重启，越拉越长。
        return False

    # ---------------- 主循环 ----------------
    def _run(self) -> None:
        _boost_thread()
        next_t = MONO()
        while not self._stop.is_set():
            self._tick(MONO())
            next_t += self.dt
            now = MONO()
            if next_t <= now:
                # 串口应答/调度已经错过时隙：跳到下一条未来时隙，
                # 不用紧循环追补过期 tick，也不改弹道/下发限速计算。
                missed = math.floor((now - next_t) / self.dt) + 1
                next_t += missed * self.dt
            # 默认1ms时隙也必须阻塞并释放GIL；旧版仅在>1.5ms时sleep，
            # 导致1kHz下未按键也持续空转，拖慢检测/界面。stop可立即唤醒。
            self._stop.wait(max(next_t - now, 0.0))

    def _tick(self, now: float) -> None:
        with self._lock:
            self.stats["ticks"] += 1
            horizon = self.view_latency * 3.0 + 0.3
            while self._sent and now - self._sent[0][0] > horizon:
                self._sent.popleft()

            if not self._armed or (now - self._last_pub) > self.stale_s:
                self._plan = None
                return

            if now < self._next_flush:
                return
            # 限速必须按"距上次真正写串口"的时长算。用控制环 dt(1ms) 会把
            # 250Hz 下的有效速度误压到 1/4，轨迹永远追不上计划，触发无限重规划。
            dt_send = max(now - self._last_flush, self.dt) if self._last_flush else self.dt
            self._last_flush = now
            self._next_flush = now + (1.0 / self.flush_hz)

            ex, ey = self._e_x, self._e_y
            zoom = self._zoom
            mag = math.hypot(ex, ey)
            self.stats["last_err_px"] = mag

            cpp = self.sens.counts_per_px(zoom)
            dx_px = dy_px = 0.0

            if self._needs_replan(ex, ey):
                if mag > self.capture_px:
                    self._new_plan(now, ex, ey)
                    dx_px, dy_px = self._plan_step(now)
                else:
                    self._plan = None
                    if now < self._quiet_until and mag < self.quiet_px:
                        # 刚拉完枪：在途位移还在落，别反向追制造回摆
                        return
                    k = min(1.0, self.settle_kp * self.dt)
                    dx_px, dy_px = ex * k, ey * k
            else:
                dx_px, dy_px = self._plan_step(now)

            # 移动目标前馈
            if self.ff > 0.0 and (self._vel_x or self._vel_y):
                dx_px += self._vel_x * self.dt * self.ff
                dy_px += self._vel_y * self.dt * self.ff

            # 单次下发限速（这是唯一的速度上限，没有"每帧 80px"那种硬限幅）
            cap = self.max_rate_px_s * dt_send
            m = math.hypot(dx_px, dy_px)
            if m > cap > 0:
                dx_px *= cap / m
                dy_px *= cap / m
                self.stats["saturated"] += 1

            self._acc_x += dx_px * cpp
            self._acc_y += dy_px * cpp
            dx = int(self._acc_x)
            dy = int(self._acc_y)
            if dx == 0 and dy == 0:
                return
            self._acc_x -= dx
            self._acc_y -= dy
            px = dx / cpp
            py = dy / cpp
            if self.trace is not None:
                self.trace.append({"t": now, "ex": ex, "dx_px": dx_px,
                                   "px": px, "mag": mag,
                                   "plan": bool(self._plan)})

        # 锁外发送：串口阻塞不能卡住模型更新
        ok = False
        try:
            sent = self.out.move_counts(dx, dy, zoom)
            ok = bool(sent[0] or sent[1])
        except Exception:
            ok = False

        with self._lock:
            if ok:
                # 相对扣减：publish 若在这期间重算了误差也不会重复记账
                self._e_x -= px
                self._e_y -= py
                self._sent.append((now, px, py))
                self.stats["sends"] += 1
                d = math.hypot(px, py)
                if d > self.stats["max_step_px"]:
                    self.stats["max_step_px"] = d
            else:
                self._acc_x += dx
                self._acc_y += dy
                self.stats["failed"] += 1


# ====================================================================== #
#                                自检                                    #
# ====================================================================== #
class _FakeSens:
    def __init__(self, cpp: float = 1.379) -> None:
        self.cpp = cpp

    def counts_per_px(self, zoom: str = "hip") -> float:
        return self.cpp


class _FakeOutput:
    """4ms 串口延迟的被控对象；err_at 用累积表精确求值，不受仿真采样率影响。"""

    def __init__(self, err0: float, cpp: float = 1.379, serial_s: float = 0.004) -> None:
        self.err = float(err0)
        self.e0 = float(err0)
        self.cpp = cpp
        self.serial = serial_s
        self.applied: list[tuple[float, float]] = []
        self.log: list[tuple[float, float]] = []

    def move_counts(self, dx: int, dy: int, zoom: str = "hip"):
        if dx == 0 and dy == 0:
            return 0, 0
        px = dx / self.cpp
        self.applied.append((MONO() + self.serial, px))
        self.log.append((MONO(), px))
        return dx, dy

    def advance(self, now: float) -> None:
        for ta, px in self.applied:
            if ta <= now:
                self.err -= px
        self.applied = [a for a in self.applied if a[0] > now]

    def err_at(self, t: float) -> float:
        """t 时刻的真实误差（精确）。"""
        v = self.e0
        for ta, px in self.log:
            if ta + self.serial <= t:
                v -= px
        return v


def _self_test(err0: float = 100.0, latency_ms: float = 150.0, scale: float = 1.0,
               fps: float = 60.0, dur: float = 1.2, extra: dict | None = None) -> None:
    cpp = 1.379
    plant = _FakeOutput(err0, cpp)
    cfg = {"duration_scale": scale, "view_latency_ms": latency_ms}
    cfg.update(extra or {})
    loop = AimLoop(plant, _FakeSens(cpp), cfg)
    loop.start()

    t0 = MONO()
    next_frame = 0.0
    frame = 1.0 / fps
    settle = None
    over = 0.0
    while True:
        now = MONO()
        el = now - t0
        if el >= dur:
            break
        plant.advance(now)
        if now - t0 >= next_frame:
            next_frame += frame
            loop.publish(plant.err_at(now - latency_ms / 1000.0), 0.0, now, "hip", True)
        e = abs(plant.err_at(now))
        if settle is None and e < 2.0:
            settle = el
        elif settle is not None:
            over = max(over, e)
        time.sleep(0.0004)

    loop.stop()
    steps = [s for _, s in plant.log]
    print("=" * 64)
    print(f"初始 {err0:.0f}px  延迟 {latency_ms:.0f}ms  60Hz检测  duration_scale={scale}")
    print("=" * 64)
    print(f"  规划时长         : {loop.stats['last_flick_ms']:.0f} ms（加速-匀速-减速）")
    print(f"  收敛到 <2px      : {(settle*1000):.0f} ms" if settle else "  收敛到 <2px      : 未收敛")
    print(f"  到位后最大回摆   : {over:.2f} px")
    print(f"  最终残差         : {plant.err_at(MONO()):+.2f} px")
    print(f"  下发次数         : {loop.stats['sends']}  ({loop.stats['sends']/dur:.0f} 次/秒)")
    print(f"  重规划次数       : {loop.stats['flicks']}")
    print(f"  累计下发         : {sum(plant.log[i][1] for i in range(len(plant.log))):.2f} px")
    print(f"  单步最大位移     : {loop.stats['max_step_px']:.2f} px")
    if steps:
        peak = max(abs(s) for s in steps)
        print(f"  单步峰值         : {peak:.2f} px  (={peak*cpp:.1f} counts)")
    print("=" * 64)


if __name__ == "__main__":
    _self_test(100.0, 150.0, 1.0)
    print()
    _self_test(400.0, 150.0, 1.0)
