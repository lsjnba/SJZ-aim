"""输出层：null / serial(RP2040) / makcu / kmbox，含子像素累积。

绕不开的工程细节：
  * MAKCU 的 km.move(x,y) 只吃整数 counts，而 counts_per_px ~1.1，
    一次 0.7px 的微调会被 int() 变成 0 直接丢掉 —— 后坐力补偿和跟枪会越走越偏。
    必须把小数残差累积起来（subpixel accumulator），这是"看起来总是差一点"的真凶之一。
  * 官方说带插值的 km.move(x,y,steps) 是坏的（斜向不动），这里只用基础版。
  * MAKCU 完整应答才算下发成功，超时要计数；能测出串口段延迟，喂给延迟账本。
"""
from __future__ import annotations

import socket
import threading
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class OutputStats:
    moves: int = 0
    counts_x: int = 0
    counts_y: int = 0
    clicks: int = 0
    saturations: int = 0
    errors: int = 0
    ack_ms: float = 0.0


class SubPixel:
    """把小数 counts 累积成整数，余数留到下一帧。"""

    def __init__(self) -> None:
        self.rx = 0.0
        self.ry = 0.0

    def take(self, fx: float, fy: float) -> tuple[int, int]:
        self.rx += fx
        self.ry += fy
        ix = int(self.rx)          # trunc toward zero
        iy = int(self.ry)
        self.rx -= ix
        self.ry -= iy
        return ix, iy

    def reset(self) -> None:
        self.rx = self.ry = 0.0


class OutputBase:
    name = "base"

    def __init__(self) -> None:
        self.stats = OutputStats()

    def open(self) -> None: ...
    def move(self, dx: int, dy: int) -> bool: return True
    def click(self, down: bool) -> bool: return True
    def close(self) -> None: ...


class NullOutput(OutputBase):
    name = "null"

    def __init__(self) -> None:
        super().__init__()
        self.last = (0, 0)

    def move(self, dx: int, dy: int) -> bool:
        self.stats.moves += 1
        self.stats.counts_x += dx
        self.stats.counts_y += dy
        self.last = (dx, dy)
        return True


class SerialOutput(OutputBase):
    """RP2040 串口。协议模板可改，默认 "M,dx,dy\\n"。"""
    name = "serial"

    def __init__(self, cfg: dict | None = None) -> None:
        super().__init__()
        cfg = cfg or {}
        self.port = str(cfg.get("port", "/dev/cu.usbmodem"))
        self.baud = int(cfg.get("baud", 115200))
        self.template = str(cfg.get("move_template", "M,{dx},{dy}\n"))
        self.click_down = str(cfg.get("click_down", "D,1\n"))
        self.click_up = str(cfg.get("click_up", "D,0\n"))
        self.ser = None

    def open(self) -> None:
        import serial
        self.ser = serial.Serial(self.port, self.baud, timeout=0.02, write_timeout=0.05)

    def _write(self, s: str) -> bool:
        if self.ser is None:
            return False
        try:
            self.ser.write(s.encode())
            return True
        except Exception:
            self.stats.errors += 1
            return False

    def move(self, dx: int, dy: int) -> bool:
        ok = self._write(self.template.format(dx=dx, dy=dy))
        if ok:
            self.stats.moves += 1
            self.stats.counts_x += dx
            self.stats.counts_y += dy
        return ok

    def click(self, down: bool) -> bool:
        ok = self._write(self.click_down if down else self.click_up)
        if ok:
            self.stats.clicks += 1
        return ok

    def close(self) -> None:
        if self.ser is not None:
            try:
                self.ser.close()
            finally:
                self.ser = None


class MakcuOutput(OutputBase):
    """MAKCU 盒子：位移/点击走共享链路 MakcuLink，物理按键查询也走同一个串口。"""

    name = "makcu"

    def __init__(self, cfg: dict | None = None) -> None:
        super().__init__()
        from .makcu_link import MakcuLink
        self.link = MakcuLink(cfg)

    # ---- 兼容旧调用方的属性透传 ----
    @property
    def port(self) -> str:
        return self.link.port

    @port.setter
    def port(self, value: str) -> None:
        self.link.port = value

    @property
    def baud(self) -> int:
        return self.link.baud

    @baud.setter
    def baud(self, value: int) -> None:
        self.link.baud = value

    @property
    def identity_verified(self) -> bool:
        return self.link.identity_verified

    @property
    def protocol(self) -> str:
        return self.link.protocol

    @property
    def last_response(self) -> bytes:
        return self.link.last_response

    @property
    def require_ack(self) -> bool:
        return self.link.require_ack

    @property
    def ser(self):
        return self.link.ser

    def open(self) -> None:
        """设备身份握手成功才算连上；串口能打开不代表波特率正确。"""
        self.link.open()
        self.stats.errors = 0
        print(f"[makcu] 身份已确认 {self.link.port} @ {self.link.baud}（完整提示符应答）", flush=True)

    def move(self, dx: int, dy: int) -> bool:
        if dx == 0 and dy == 0:
            return True
        ok = self.link.move(dx, dy)
        if ok:
            self.stats.moves += 1
            self.stats.counts_x += dx
            self.stats.counts_y += dy
            self.stats.ack_ms = self.link.ack_ms
        else:
            self.stats.errors += 1
        return ok

    def click(self, down: bool) -> bool:
        ok = self.link.click(down)
        if ok:
            self.stats.clicks += 1
        else:
            self.stats.errors += 1
        return ok

    def query_buttons(self) -> int | None:
        return self.link.query_buttons()

    def verify(self) -> float:
        return self.link.verify()

    def close(self) -> None:
        self.link.close()


class KmboxOutput(OutputBase):
    name = "kmbox"

    def __init__(self, cfg: dict | None = None) -> None:
        super().__init__()
        cfg = cfg or {}
        self.addr = (str(cfg.get("host", "127.0.0.1")), int(cfg.get("port", 9000)))
        self.sock: socket.socket | None = None

    def open(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def move(self, dx: int, dy: int) -> bool:
        if self.sock is None:
            return False
        try:
            self.sock.sendto(f"km.move({dx},{dy})".encode(), self.addr)
            self.stats.moves += 1
            self.stats.counts_x += dx
            self.stats.counts_y += dy
            return True
        except Exception:
            self.stats.errors += 1
            return False

    def click(self, down: bool) -> bool:
        if self.sock is None:
            return False
        try:
            self.sock.sendto(f"km.left({1 if down else 0})".encode(), self.addr)
            self.stats.clicks += 1
            return True
        except Exception:
            self.stats.errors += 1
            return False

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
            self.sock = None


class AimOutput:
    """像素 -> counts -> 子像素累积 -> 限幅 -> 下发。"""

    def __init__(self, cfg: dict | None = None, sens=None):
        cfg = cfg or {}
        # YAML 的 null 会变成 None，不是字符串 "null" —— 这里显式兜底
        raw = cfg.get("backend")
        self.backend_name = str(raw).lower() if raw else "null"
        self.subpixel = bool(cfg.get("subpixel", True))
        self.sens = sens
        self.acc = SubPixel()
        self.sent_px = (0.0, 0.0)
        # 量化健康度：累积【有符号】期望 counts 与实发 counts。
        # 用绝对值会误判：抖动下 +0.9/-0.9 互相抵消，绝对值统计看起来"丢了一半"，
        # 实际位移是 0。正确指标是漂移量 |Σout − Σin|，正常应始终 < 2 counts。
        self.in_x = self.in_y = 0.0
        self.out_x = self.out_y = 0.0
        self.cfg = cfg
        if self.backend_name == "makcu":
            self.backend: OutputBase = MakcuOutput(cfg.get("makcu"))
        elif self.backend_name == "serial":
            self.backend = SerialOutput(cfg.get("serial"))
        elif self.backend_name == "kmbox":
            self.backend = KmboxOutput(cfg.get("kmbox"))
        else:
            self.backend = NullOutput()
        self._last_click = False
        # 单次超时不能永久判死：连续失败到阈值才停，并且可以从看门狗里恢复
        self.faulted = False
        self._fail_streak = 0
        self.fail_limit = 5
        self._io_lock = threading.RLock()
        self._successful_moves = deque(maxlen=1024)

    # ---- 生命周期 ----
    def open(self) -> bool:
        try:
            self.backend.open()
            return True
        except Exception as e:
            print(f"[output] {self.backend_name} 打开失败: {e}", flush=True)
            return False

    def close(self) -> None:
        self.backend.close()

    @property
    def stats(self) -> OutputStats:
        return self.backend.stats

    # ---- 下发 ----
    def move_px(self, dx_px: float, dy_px: float, zoom: str = "hip",
                max_step_px: float | None = None) -> tuple[int, int]:
        with self._io_lock:
            if self.faulted:
                self.sent_px = (0.0, 0.0)
                return 0, 0
            return self._move_px(dx_px, dy_px, zoom, max_step_px)

    def _move_px(self, dx_px: float, dy_px: float, zoom: str = "hip",
                 max_step_px: float | None = None) -> tuple[int, int]:
        if self.sens is None:
            raise RuntimeError("AimOutput 需要 Sensitivity 实例")
        if max_step_px is not None:
            import math
            m = math.hypot(dx_px, dy_px)
            if m > max_step_px > 0:
                k = max_step_px / m
                dx_px, dy_px = dx_px * k, dy_px * k
                self.backend.stats.saturations += 1
        fx = self.sens.px_to_counts(dx_px, zoom)
        fy = self.sens.px_to_counts(dy_px, zoom)
        if self.subpixel:
            dx, dy = self.acc.take(fx, fy)
        else:
            dx, dy = int(fx), int(fy)
        self.in_x += fx
        self.in_y += fy
        self.sent_px = (0.0, 0.0)
        if dx == 0 and dy == 0:
            return 0, 0
        if not self.backend.move(dx, dy):
            self._fail_streak += 1
            self.acc.reset()
            self.sent_px = (0.0, 0.0)
            if self._fail_streak >= self.fail_limit:
                self.faulted = True
            return 0, 0
        self._fail_streak = 0
        self.faulted = False
        self._successful_moves.append(time.perf_counter())
        self.out_x += dx
        self.out_y += dy
        self.sent_px = (self.sens.counts_to_px(dx, zoom), self.sens.counts_to_px(dy, zoom))
        return dx, dy

    def recover(self) -> bool:
        """故障后自愈：探测设备还在不在，通了就清掉故障，不用重启程序。"""
        if not self.faulted:
            return True
        with self._io_lock:
            try:
                probe = getattr(self.backend, "verify", None)
                if probe is not None:
                    probe()
                elif not getattr(self.backend, "is_open", True):
                    return False
            except Exception:
                return False
            self._fail_streak = 0
            self.faulted = False
            self.acc.reset()
            self._last_click = False
            print("[output] 输出链路已恢复，故障标记清除", flush=True)
            return True

    def motion_snapshot(self) -> dict:
        """最近一秒成功的非零输出；请求、失败、量化为零均不计数。"""
        now = time.perf_counter()
        recent = [t for t in tuple(self._successful_moves) if now - 1.0 <= t <= now]
        intervals = sorted((b - a) * 1000.0 for a, b in zip(recent, recent[1:]))
        link = getattr(self.backend, "link", None)
        return {"successful_rate": len(recent), "interval_samples": len(intervals),
                "interval_p95_ms": round(intervals[(95 * len(intervals) + 99) // 100 - 1], 3) if intervals else None,
                "interval_max_ms": round(intervals[-1], 3) if intervals else None,
                "last_move_age_ms": round((now - self._successful_moves[-1]) * 1000.0, 3) if self._successful_moves else None,
                "link": link.stats() if link is not None else {}}

    def move_counts(self, dx: int, dy: int, zoom: str = "hip") -> tuple[int, int]:
        """1kHz 控制环用：参数已经是 count，不再走 px 换算和子像素累积。"""
        if dx == 0 and dy == 0:
            return 0, 0
        with self._io_lock:
            if self.faulted:
                return 0, 0
            if not self.backend.move(dx, dy):
                self._fail_streak += 1
                if self._fail_streak >= self.fail_limit:
                    self.faulted = True
                return 0, 0
            self._fail_streak = 0
            self._successful_moves.append(time.perf_counter())
            self.out_x += dx
            self.out_y += dy
            self.sent_px = (self.sens.counts_to_px(dx, zoom),
                            self.sens.counts_to_px(dy, zoom))
            return dx, dy

    def quant_report(self) -> dict:
        tot_in = abs(self.in_x) + abs(self.in_y)
        drift = abs(self.out_x - self.in_x) + abs(self.out_y - self.in_y)
        return {
            "in_counts": round(tot_in, 1),
            "out_counts": round(abs(self.out_x) + abs(self.out_y), 1),
            "drift_counts": round(drift, 3),
            "ratio": round(1.0 - drift / max(tot_in, 1e-9), 4),
        }

    def click(self, down: bool) -> bool:
        with self._io_lock:
            if down and self.faulted:return False
            if down == self._last_click and not self.faulted:
                return True
            if self.backend.click(down):
                self._last_click = down
                self._fail_streak = 0
                self.faulted = False
                return True
            self._fail_streak += 1
            if self._fail_streak >= self.fail_limit:
                self.faulted = True
            return False


def build(cfg: dict | None = None, sens=None) -> AimOutput:
    return AimOutput(cfg, sens)
