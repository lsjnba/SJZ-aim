"""MAKCU 单串口链路：输出（km.move / km.left）+ 输入（km.buttons 查询）共用同一个端口。

为什么必须共用：
  * MAKCU 是"命令-应答"式串口，一个端口只有一个读窗口。两个线程各开一个
    serial 对象（或各读一半）会把应答切碎，解析必炸：一边看到半行回显，
    另一边看到别人的提示符。
  * 物理按键查询（km.buttons()）和位移下发（km.move）必须严格串行，
    否则位移会被查询的应答顶掉，表现为"偶尔不下发"。

协议事实（2026-11-29 实机，VID 1A86 / PID 55D3，115200）：
  km.version()   -> "km.MAKCU\r\n>>> "
  km.move(0,0)   -> "km.move(0,0)\r\n>>> "          （回显 + 提示符）
  km.buttons()   -> "km.buttons()\n0\r\n>>> "       （回显 + 换行 + 数值）
                    【实测】这台固件的 km.buttons() 恒为 0，不反映物理按键，
                    不能拿它当按键状态；按键必须逐键查询（或吃事件流）。
  km.left()      -> "km.left()\n0\r\n>>> "          （单键查询，批量发 5 键 14.8ms 收齐）
  km.side1()/()  -> 该固件无应答；侧键用 km.ms1()/km.ms2() 查
  每次往返约 4ms。应答一律以 ">>> " 收尾。
"""
from __future__ import annotations

import threading
import time
from collections import deque

PROMPT = b">>> "

# 官方语义：0 无 / 1 物理 / 2 注入 / 3 两者。只认"物理"位，避免程序自己的注入触发自己。
PHYSICAL_BIT = 1


class MakcuError(RuntimeError):
    pass


def _is_event(line: str) -> bool:
    """按键事件流：km. 加一个控制字符（掩码字节），例如 km.\x03。"""
    return len(line) == 4 and line.startswith("km.") and ord(line[3]) < 0x20


class MakcuLink:
    """一个 MAKCU 端口的所有者。线程安全：内部 RLock 串行化每次收发。"""

    # 单次 read 的阻塞上限。实测 10ms 会让每次往返变成 11ms（macOS tty 的
    # VTIME 粒度），2ms 时往返 4.6ms，是这台设备的下限。
    SERIAL_TIMEOUT = 0.002

    def __init__(self, cfg: dict | None = None) -> None:
        cfg = cfg or {}
        self.port = str(cfg.get("port", "/dev/cu.usbmodem"))
        self.baud = int(cfg.get("baud", 115200))
        self.timeout = float(cfg.get("read_timeout_ms", 30)) / 1000.0
        self.require_ack = bool(cfg.get("require_ack", True))
        self.ser = None
        self.identity = ""
        self.protocol = "unknown"
        self.identity_verified = False
        # 统计
        self.moves = 0
        self.clicks = 0
        self.errors = 0
        self.queries = 0
        self.ack_ms = 0.0
        self.last_response = b""
        self._io = threading.RLock()
        self._move_wait_ms = deque(maxlen=120)
        self._move_ack_ms = deque(maxlen=120)
        self._poll_ms = deque(maxlen=120)
        self._err_streak = 0
        self._last_reopen = 0.0
        self._reopen_backoff = 1.0
        # 显式 close() 之后不再自动重连：避免输入线程在停止流程里把端口又抢回来
        self._disabled = False
        self._last_fail_log = 0.0

    # ------------------------------------------------------------------ #
    # 打开 / 关闭
    # ------------------------------------------------------------------ #
    def open(self) -> None:
        import serial
        with self._io:
            # 幂等：输入线程可能已经先把它打开了，重复 open 会抢同一个 exclusive 端口
            if self.ser is not None and self.identity_verified:
                self._disabled = False
                return
            self._disabled = False
            errors: list[str] = []
            for baud in dict.fromkeys([self.baud, 115200, 4_000_000]):
                try:
                    self._open_at(serial, baud)
                    self.baud = baud
                    return
                except Exception as exc:                   # noqa: BLE001
                    errors.append(f"{baud}: {exc}")
                    self._hard_close()
            raise MakcuError("MAKCU 握手失败；" + "；".join(errors))

    def _open_at(self, serial_mod, baud: int) -> None:
        self.identity_verified = False
        self.protocol = "unknown"
        self.ser = serial_mod.Serial(
            self.port, baud, timeout=self.SERIAL_TIMEOUT, write_timeout=0.2,
            xonxoff=False, rtscts=False, dsrdtr=False, exclusive=True)
        time.sleep(0.05)
        try:
            self.ser.reset_input_buffer()
        except Exception:                                  # noqa: BLE001
            pass
        old = self.timeout
        self.timeout = 0.5
        try:
            ok, _ = self._exchange("km.version()", expect_value=False)
        finally:
            self.timeout = old
        if not ok or not self.identity_verified:
            raise MakcuError("没有收到完整 MAKCU 身份应答")
        # 关掉按键事件流：它会把二进制事件插进命令应答里，破坏收发配对。
        # 只写设备状态，不动波特率/固件/应答校验。
        old = self.timeout
        self.timeout = 0.3
        try:
            self._exchange("km.buttons(0)", expect_value=True, timeout=0.3)
        except Exception:
            pass
        finally:
            self.timeout = old

    def close(self) -> None:
        with self._io:
            self._disabled = True
            self._hard_close()

    def _hard_close(self) -> None:
        ser, self.ser = self.ser, None
        self.identity_verified = False
        if ser is not None:
            try:
                ser.close()
            except Exception:                              # noqa: BLE001
                pass

    @property
    def is_open(self) -> bool:
        return self.ser is not None

    def _ensure_open(self) -> bool:
        if self.ser is not None:
            return True
        if self._disabled:
            return False
        now = time.perf_counter()
        if now - self._last_reopen < self._reopen_backoff:
            return False
        self._last_reopen = now
        self._reopen_backoff = min(self._reopen_backoff * 1.6, 5.0)
        try:
            self.open()
            self._reopen_backoff = 1.0
            self._err_streak = 0
            print(f"[makcu] 已重连 {self.port} @ {self.baud}", flush=True)
            return True
        except Exception as exc:                           # noqa: BLE001
            print(f"[makcu] 重连失败：{exc}", flush=True)
            return False

    # ------------------------------------------------------------------ #
    # 收发
    # ------------------------------------------------------------------ #
    def _exchange(self, command: str, expect_value: bool, timeout: float | None = None
                  ) -> tuple[bool, list[str]]:
        """发一条命令并消费到提示符。返回 (成功, 应答行列表[不含提示符])。"""
        if self.ser is None:
            return False, []
        try:
            if self.ser.timeout != self.SERIAL_TIMEOUT:
                self.ser.timeout = self.SERIAL_TIMEOUT
        except Exception:                                  # noqa: BLE001
            pass
        limit = self.timeout if timeout is None else timeout
        buf = b""
        try:
            payload = (command + "\r\n").encode("ascii")
            try:
                self.ser.reset_input_buffer()
            except Exception:                              # noqa: BLE001
                pass
            if self.ser.write(payload) != len(payload):
                raise MakcuError("串口未完整写入命令")
            if not self.require_ack:
                return True, []
            deadline = time.perf_counter() + limit
            while time.perf_counter() < deadline and len(buf) <= 8192:
                chunk = self.ser.read(64)
                if not chunk:
                    continue
                buf += chunk
                if buf.endswith(PROMPT):
                    break
            self.last_response = buf
            if not buf.endswith(PROMPT):
                return False, []
            body = buf[:-len(PROMPT)]
            lines = [ln.strip() for ln in body.decode("ascii", "replace").splitlines()]
            lines = [ln for ln in lines if ln]
            # 按键事件流是 km.<一个控制字符>，它会插在应答中间。丢掉它，
            # 否则每次位移都可能读到事件行而不是自己的回显，被判成失败。
            lines = [ln for ln in lines if not _is_event(ln)]
            if any("ERR" in ln.upper() for ln in lines):
                return False, lines
            if command == "km.version()":
                # 必须整行等于 km.MAKCU；"not_km.MAKCU" 之类不算身份
                if "km.MAKCU" in lines:
                    self.identity = "km.MAKCU"
                    self.identity_verified = True
                    self.protocol = "prompt"
                    return True, lines
                return False, lines
            # 未确认身份前不接受任何动作命令：串口能写不代表对面是 MAKCU
            if not self.identity_verified:
                return False, lines
            echoed = command in lines
            rest = [ln for ln in lines if ln != command]
            if expect_value:
                if not echoed or not rest:
                    return False, lines
                self.queries += 1
                return True, rest
            # 动作命令必须能在应答里看到"本命令的精确回显"；单独提示符或别人的回显都不算
            if not echoed:
                return False, lines
            return True, lines
        except Exception as exc:                           # noqa: BLE001
            self.last_response = buf
            self._note_error(str(exc))
            return False, []

    def _note_error(self, why: str) -> None:
        self.errors += 1
        self._err_streak += 1
        if self._err_streak >= 8:
            print(f"[makcu] 连续失败 {self._err_streak} 次，关闭端口等待重连（{why}）", flush=True)
            self._hard_close()
            self._err_streak = 0

    def _note_ok(self, ms: float) -> None:
        self._err_streak = 0
        self.ack_ms = ms if self.ack_ms == 0 else self.ack_ms * 0.8 + ms * 0.2

    # ------------------------------------------------------------------ #
    # 对外动作
    # ------------------------------------------------------------------ #
    def move(self, dx: int, dy: int) -> bool:
        dx, dy = int(dx), int(dy)
        if dx == 0 and dy == 0:
            return True
        wait_start = time.perf_counter()
        with self._io:
            self._move_wait_ms.append((time.perf_counter() - wait_start) * 1000.0)
            if not self._ensure_open():
                return False
            for attempt in (1, 2):
                t0 = time.perf_counter()
                ok, _ = self._exchange(f"km.move({dx},{dy})", expect_value=False)
                if ok:
                    self.moves += 1
                    ms = (time.perf_counter() - t0) * 1000.0
                    self._move_ack_ms.append(ms)
                    self._note_ok(ms)
                    return True
                reason = self.last_response[:120]
                now = time.perf_counter()
                if now - self._last_fail_log > 2.0:
                    self._last_fail_log = now
                    print(f"[makcu] km.move({dx},{dy}) 第{attempt}次失败，原始应答={reason!r}", flush=True)
            return False

    def click(self, down: bool) -> bool:
        with self._io:
            if not self._ensure_open():
                return False
            ok, _ = self._exchange(f"km.left({1 if down else 0})", expect_value=False)
            if ok:
                self.clicks += 1
            return ok

    def query_buttons(self) -> int | None:
        """一次拿回所有键的掩码（约 4ms）。失败返回 None。"""
        with self._io:
            if not self._ensure_open():
                return None
            ok, rest = self._exchange("km.buttons()", expect_value=True)
            if not ok or not rest:
                return None
            try:
                return int(rest[-1].strip())
            except ValueError:
                return None

    def query_button(self, name: str) -> int | None:
        """单键查询，返回官方语义 0..3；物理位 = 值 & 1。"""
        values = self.poll_buttons([name])
        return None if values is None else values.get(name)

    def poll_buttons(self, names) -> dict | None:
        """一次写入多条单键查询再统一收应答。

        实测一台固件 5 键分开查要 24ms，批量只要 14.8ms —— 因为设备回包是
        等 USB 事务时才一起上来，逐条查等于把 USB 延迟重复付五遍。
        """
        names = [n for n in names if n]
        if not names:
            return {}
        with self._io:
            if not self._ensure_open() or not self.identity_verified:
                return None
            payload = "".join(f"km.{name}()\r\n" for name in names).encode("ascii")
            deadline_s = self.timeout + 0.004 * len(names)
            t0 = time.perf_counter()
            bulk = b""
            try:
                try:
                    self.ser.reset_input_buffer()
                except Exception:                          # noqa: BLE001
                    pass
                if self.ser.write(payload) != len(payload):
                    raise MakcuError("串口未完整写入查询")
                deadline = t0 + deadline_s
                while time.perf_counter() < deadline:
                    chunk = self.ser.read(256)
                    if chunk:
                        bulk += chunk
                        if bulk.count(PROMPT) >= len(names):
                            break
                self.last_response = bulk
                if bulk.count(PROMPT) < len(names):
                    self._note_error("批量查询应答不全")
                    return None
                parts = bulk.split(PROMPT)
                values: dict[str, int] = {}
                for name, part in zip(names, parts):
                    lines = [ln.strip() for ln in part.decode("ascii", "replace").splitlines()]
                    lines = [ln for ln in lines if ln and not _is_event(ln)]
                    # 每个槽必须是本键的精确回显和唯一合法值；缺值绝不能伪造成松开。
                    command = f"km.{name}()"
                    if (len(lines) != 2 or lines[0] != command
                            or lines[1] not in ("0", "1", "2", "3")):
                        self._note_error("批量查询回显/值不匹配")
                        return None
                    values[name] = int(lines[1])
                self.queries += 1
                ms = (time.perf_counter() - t0) * 1000.0
                self._poll_ms.append(ms)
                self._note_ok(ms)
                return values
            except Exception as exc:                       # noqa: BLE001
                self.last_response = bulk
                self._note_error(str(exc))
                return None

    def raw_exchange(self, command: str, timeout: float = 0.4) -> str:
        """诊断用：原样发一条命令（不带 km. 前缀也能发），返回可读应答。"""
        line = command.strip()
        if not line.lower().startswith("km."):
            line = line
        with self._io:
            if not self._ensure_open():
                return "<端口未打开>"
            ok, rest = self._exchange(line, expect_value=True, timeout=timeout)
            return ("OK: " if ok else "FAIL: ") + " | ".join(rest)

    def verify(self) -> float:
        # 零位移探测也是完整串口事务，必须和按键/移动互斥。
        with self._io:
            if not self.identity_verified:
                raise MakcuError("尚未确认 MAKCU 设备身份")
            old = self.timeout
            self.timeout = 0.4
            try:
                t0 = time.perf_counter()
                ok, _ = self._exchange("km.move(0,0)", expect_value=False)
                if not ok:
                    detail = self.last_response.decode("replace").strip()
                    raise MakcuError("零位移命令没有完整应答" + (f"：{detail[:120]!r}" if detail else ""))
                return (time.perf_counter() - t0) * 1000
            finally:
                self.timeout = old

    def stats(self) -> dict:
        return {"moves": self.moves, "clicks": self.clicks, "errors": self.errors,
                "queries": self.queries, "ack_ms": round(self.ack_ms, 2),
                "open": self.is_open, "identity": self.identity,
                "move_lock_wait_p95_ms": self._p95(self._move_wait_ms),
                "move_ack_p95_ms": self._p95(self._move_ack_ms),
                "poll_p95_ms": self._p95(self._poll_ms)}

    @staticmethod
    def _p95(values) -> float:
        sample = sorted(tuple(values))
        return round(sample[(95 * len(sample) + 99) // 100 - 1], 3) if sample else 0.0
