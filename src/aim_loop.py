# -*- coding: utf-8 -*-
"""短时、固定终点、多包轨迹控制。不是一帧瞬移。

所有超过死区的误差都走有限时长轨迹；一条轨迹的终点按整数count固定，
中间按min-jerk/cosine/smoothstep进度采样。以成功发送的累计位置记账，
I/O阻塞、限速或失败不能丢掉终点。新检测帧不反复重启当前轨迹。
保留输入释放、过期停推、应答确认与协作等待；不承诺实际游戏灵敏度已标定。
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
        self.deadband_px = float(cfg.get("deadband_px", 0.90))
        # MAKCU 每个完整事务都要等应答（AGENTS.md 硬约束：不得关闭 require_ack），
        # 单次往返 3~15ms，所以下发按"能承受的频率"来，不是死磕 1kHz。
        # 控制环仍按 hz 走时基，只是隔 flush_hz 才真的写一次串口。
        self.flush_hz = max(int(cfg.get("flush_hz", 250)), 30)

        # --- 延迟 ---
        self.view_latency = float(cfg.get("view_latency_ms", 150.0)) / 1000.0
        self.stale_s = float(cfg.get("stale_ms", 220.0)) / 1000.0

        self.min_segments = max(int(cfg.get("min_segments", 4)), 3)
        self._dispatch_lock = threading.RLock()
        self._epoch = 0
        self._completed_pub = -math.inf
        self._feedback_candidate = None
        self._correction_ready = False
        self._lock = threading.Lock()
        self._e_x = 0.0
        self._e_y = 0.0
        self._zoom = "hip"
        self._armed = False
        self._last_pub = 0.0
        self._sent: deque = deque(maxlen=16384)
        self._plan: dict | None = None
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
        self.release()
        if self._thread is not None:
            self._thread.join(timeout=0.5)

    def _clear_locked(self) -> None:
        self._epoch += 1
        self._armed = False
        self._sent.clear()
        self._plan = None
        self._completed_pub = -math.inf
        self._feedback_candidate = None
        self._correction_ready = False
        self._next_flush = self._last_flush = 0.0

    def release(self) -> None:
        # release返回后不能再开始新的移动事务；已经在途的串口应答须完成。
        with self._dispatch_lock:
            with self._lock:
                self._clear_locked()

    def set_tuning(self, **kw) -> None:
        """运行期改参（UI 用），不重启线程。"""
        with self._lock:
            for k, v in kw.items():
                if hasattr(self, k):
                    setattr(self, k, float(v) if not isinstance(v, str) else v)

    # ---------------- 检测帧入口（60Hz） ----------------
    def publish(self, err_x: float, err_y: float, ts: float, zoom: str = "hip",
                armed: bool = True, vel_x: float = 0.0, vel_y: float = 0.0) -> None:
        if not armed or not all(math.isfinite(v) for v in (err_x, err_y, ts)):
            self.release()
            return
        with self._lock:
            if ts <= self._last_pub:
                return
            if zoom != self._zoom:
                self._clear_locked()
                self._zoom = zoom
            # 仅扣减尚未回传的成功位移；不能凭补偿把修正推到观测反方向。
            # view_latency仍是待实测参数；它不决定轨迹时长。
            # 一包刷新裕量覆盖应答后HID应用的边界，防每个回传帧漏扣末包。
            t_world = ts - self.view_latency - 1.0 / self.flush_hz
            ax = sum(px for t, px, py in self._sent if t > t_world)
            ay = sum(py for t, px, py in self._sent if t > t_world)
            def remaining(raw, pending):
                if raw * pending < 0:
                    return 0.0
                return min(max(raw - pending, min(0.0, raw)), max(0.0, raw))
            self._e_x, self._e_y = remaining(err_x, ax), remaining(err_y, ay)
            # 一条轨迹已走完后，新的残差必须在连续新观测中成立。
            # 避免串口/回传相差几毫秒的一帧瞬态被再做成一条完整轨迹。
            # 初次拉枪无此等待；这里没有固定静默计时器。
            if self._plan is None and self._completed_pub > -math.inf:
                current = (self._e_x, self._e_y)
                magnitude = math.hypot(*current)
                previous = self._feedback_candidate
                self._correction_ready = False
                if magnitude > self.deadband_px and previous is not None:
                    pm = math.hypot(*previous)
                    dot = current[0]*previous[0] + current[1]*previous[1]
                    self._correction_ready = (dot > .8*magnitude*pm and
                        abs(magnitude-pm) <= max(2.0, .5*pm))
                self._feedback_candidate = current if magnitude > self.deadband_px else None
            else:
                self._feedback_candidate = None
                self._correction_ready = False
            # 新帧不重启正在执行的短轨迹；下条轨迹才使用新的瞄点。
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
        cpp = self.sens.counts_per_px(self._zoom)
        if not math.isfinite(cpp) or cpp <= 0:
            return
        cx, cy = int(round(ex * cpp)), int(round(ey * cpp))
        if cx == 0 and cy == 0:
            return
        distance = math.hypot(cx, cy) / cpp
        duration = self._flick_duration(distance)
        self._plan = {"t0": now, "T": duration, "P": distance,
                      "end_x": cx, "end_y": cy, "sent_x": 0, "sent_y": 0,
                      "cpp": cpp, "zoom": self._zoom}
        self.stats["flicks"] += 1
        self.stats["last_flick_ms"] = duration * 1000.0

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
            if not self._armed or self._stop.is_set() or now - self._last_pub > self.stale_s:
                self._plan = None
                return
            if now < self._next_flush:
                return
            self._next_flush = now + 1.0 / self.flush_hz
            if self._plan is None:
                mag = math.hypot(self._e_x, self._e_y)
                self.stats["last_err_px"] = mag
                if (mag <= self.deadband_px or self._last_pub <= self._completed_pub
                        or (self._completed_pub > -math.inf and not self._correction_ready)):
                    return
                self._new_plan(now, self._e_x, self._e_y)
            plan = self._plan
            if plan is None:
                return
            progress = _shape((now - plan["t0"]) / plan["T"], self.curve)
            # 目标进度减去“成功发送的位置”，而不是减去上次计划位置。
            # 串口阻塞/限速/失败后仍须补足终点，不能到时就扔掉最后一段。
            wanted_x = int(round(plan["end_x"] * progress))
            wanted_y = int(round(plan["end_y"] * progress))
            rx, ry = wanted_x - plan["sent_x"], wanted_y - plan["sent_y"]
            if rx == 0 and ry == 0:
                return
            cpp, zoom = plan["cpp"], plan["zoom"]
            elapsed = max(now - (self._last_flush or plan["t0"]), self.dt)
            cap = min(self.max_rate_px_s * elapsed,
                      max(plan["P"] / self.min_segments, 2.0 / cpp))
            length = math.hypot(rx, ry) / cpp
            fraction = min(1.0, cap / length) if length else 0.0
            dx, dy = int(round(rx * fraction)), int(round(ry * fraction))
            if dx == 0 and dy == 0:
                return
            epoch = self._epoch
        with self._dispatch_lock:
            with self._lock:
                if (epoch != self._epoch or not self._armed or self._stop.is_set()
                        or self._plan is not plan or MONO() - self._last_pub > self.stale_s):
                    return
            try:
                sent = self.out.move_counts(dx, dy, zoom)
                ok = tuple(sent) == (dx, dy)
            except Exception:
                ok = False
            with self._lock:
                if not ok:
                    self.stats["failed"] += 1
                    return
                px, py = dx / cpp, dy / cpp
                self.stats["sends"] += 1
                self.stats["max_step_px"] = max(self.stats["max_step_px"], math.hypot(px, py))
                if epoch != self._epoch or self._plan is not plan:
                    return
                self._last_flush = now
                plan["sent_x"] += dx
                plan["sent_y"] += dy
                self._e_x -= px
                self._e_y -= py
                self._sent.append((MONO(), px, py))
                if self.trace is not None:
                    self.trace.append({"t": now, "dx": dx, "dy": dy,
                                       "sent_x": plan["sent_x"], "sent_y": plan["sent_y"],
                                       "end_x": plan["end_x"], "end_y": plan["end_y"]})
                if (plan["sent_x"], plan["sent_y"]) == (plan["end_x"], plan["end_y"]):
                    self._completed_pub = self._last_pub
                    self._plan = None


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
