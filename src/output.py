"""输出层：null / serial(RP2040) / makcu / kmbox，含子像素累积。

绕不开的工程细节：
  * MAKCU 的 km.move(x,y) 只吃整数 counts，而 counts_per_px ~1.1，
    一次 0.7px 的微调会被 int() 变成 0 直接丢掉 —— 后坐力补偿和跟枪会越走越偏。
    必须把小数残差累积起来（subpixel accumulator），这是"看起来总是差一点"的真凶之一。
  * 官方说带插值的 km.move(x,y,steps) 是坏的（斜向不动），这里只用基础版。
  * MAKCU 回 EXECUTED 才算下发成功，超时要计数；能测出串口段延迟，喂给延迟账本。
"""
from __future__ import annotations

import socket
import threading
import time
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
    """MAKCU 盒子：串口 "km.move(x,y)\\r\\n"，设备回 EXECUTED。"""
    name = "makcu"

    def __init__(self, cfg: dict | None = None) -> None:
        super().__init__()
        cfg = cfg or {}
        self.port = str(cfg.get("port", "/dev/cu.usbmodem"))
        self.baud = int(cfg.get("baud", 4_000_000))
        self.timeout = float(cfg.get("read_timeout_ms", 20)) / 1000.0
        self.require_ack = bool(cfg.get("require_ack", True))
        self.ser = None
        self._ack_ema = 0.0

    def open(self) -> None:
        """打开串口。4M 波特率在部分 CH343 驱动/系统上会失败，自动降级重试。"""
        import serial
        last = None
        tried = []
        for baud in [self.baud] + [b for b in (921600, 115200) if b != self.baud]:
            try:
                self.ser = serial.Serial(self.port, baud, timeout=self.timeout, write_timeout=self.timeout)
                self.baud = baud
                tried.append(f"{baud}成功")
                print(f"[makcu] 串口已打开 {self.port} @ {baud}"
                      f"{'（降级）' if baud != 4000000 else ''}", flush=True)
                break
            except Exception as e:
                tried.append(f"{baud}失败({type(e).__name__})")
                last = e
                self.ser = None
        if self.ser is None:
            raise RuntimeError(f"打开 {self.port} 失败，尝试过: {', '.join(tried)}；"
                               f"最后错误 {last}")
        time.sleep(0.05)
        self.ser.reset_input_buffer()

    def _send(self, line: str) -> tuple[bool, float]:
        if self.ser is None:
            return False, 0.0
        t0 = time.perf_counter()
        try:
            self.ser.write(line.encode())
            if not self.require_ack:
                return True, (time.perf_counter() - t0) * 1000.0
            # 必须把整行读完再返回。之前看到 "EXECUTED" 就 break，
            # 剩下的 "\r\n" 留在缓冲区，下一次读到的就是空行 -> 隔一条失败一条。
            resp = b""
            deadline = t0 + self.timeout
            while time.perf_counter() < deadline:
                chunk = self.ser.read(1)
                if not chunk:
                    continue
                resp += chunk
                if resp.endswith(b"\n"):
                    break
            ok = b"EXECUTED" in resp
            ms = (time.perf_counter() - t0) * 1000.0
            if ok:
                self._ack_ema = ms if self._ack_ema == 0 else self._ack_ema * 0.8 + ms * 0.2
                self.stats.ack_ms = self._ack_ema
            else:
                self.stats.errors += 1
            return ok, ms
        except Exception:
            self.stats.errors += 1
            return False, 0.0

    def move(self, dx: int, dy: int) -> bool:
        if dx == 0 and dy == 0:
            return True
        ok, _ = self._send(f"km.move({dx},{dy})\r\n")
        if ok:
            self.stats.moves += 1
            self.stats.counts_x += dx
            self.stats.counts_y += dy
        return ok

    def click(self, down: bool) -> bool:
        ok, _ = self._send(f"km.left({1 if down else 0})\r\n")
        if ok:
            self.stats.clicks += 1
        return ok

    def close(self) -> None:
        if self.ser is not None:
            try:
                self.ser.close()
            finally:
                self.ser = None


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
        self.faulted = False
        self._io_lock = threading.RLock()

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
            self.faulted = True
            self.acc.reset()
            self.sent_px = (0.0, 0.0)
            return 0, 0
        self.out_x += dx
        self.out_y += dy
        self.sent_px = (self.sens.counts_to_px(dx, zoom), self.sens.counts_to_px(dy, zoom))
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
                return True
            self.faulted = True
            return False


def build(cfg: dict | None = None, sens=None) -> AimOutput:
    return AimOutput(cfg, sens)
