"""MAKCU 协议自检：用虚拟串口(pseudo-tty)模拟【真实固件】的行为。

    .venv/bin/python tools/makcu_selftest.py

模拟的是 2026-11-29 实机实测到的协议：
  * 收 "km.version()"        -> "km.MAKCU\\r\\n>>> "
  * 收 "km.move(x,y)"        -> 回显 + "\\r\\n>>> "
  * 收 "km.left(1|0)"        -> 回显 + "\\r\\n>>> "（只回显，不返回数值）
  * 收 "km.left()" 等查询    -> 回显 + "\\n<0..3>\\r\\n>>> "
  * 收 "km.buttons()"        -> 回显 + "\\n0\\r\\n>>> "（这台固件恒为 0）
  * 其它                     -> "ERR\\r\\n>>> "

虚拟设备的按键状态可以用 Sim.set_buttons(**kw) 改，用来测输入层。
"""
from __future__ import annotations

import os
import pty
import re
import sys
import threading
import time
import tty
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MOVE_RE = re.compile(r"km\.move\((-?\d+),(-?\d+)\)")
CLICK_RE = re.compile(r"km\.left\(([012])\)")
QUERY_RE = re.compile(r"km\.(left|right|middle|side1|side2|ms1|ms2)\(\)")
BUTTONS_RE = re.compile(r"km\.buttons\(\s*([0-9]*)\s*\)")

ALIASES = {"side1": "ms1", "side2": "ms2", "ms1": "ms1", "ms2": "ms2",
           "left": "left", "right": "right", "middle": "middle"}


class Sim:
    def __init__(self) -> None:
        self.master, slave = pty.openpty()
        tty.setraw(slave)
        self.path = os.ttyname(slave)
        self.slave = slave
        self.stop = threading.Event()
        self.buf = b""
        self.moves: list[tuple[int, int]] = []
        self.clicks: list[int] = []
        self.queries: list[str] = []
        self.bad: list[str] = []
        self.buttons = {"left": 0, "right": 0, "middle": 0, "ms1": 0, "ms2": 0}
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def set_buttons(self, **values) -> None:
        with self.lock:
            for key, value in values.items():
                self.buttons[ALIASES.get(key, key)] = int(value)

    def _reply(self, command: str) -> bytes:
        if command == "km.version()" or command == "version()":
            return b"km.MAKCU\r\n>>> "
        m = MOVE_RE.fullmatch(command)
        if m:
            self.moves.append((int(m.group(1)), int(m.group(2))))
            return (command + "\r\n>>> ").encode()
        c = CLICK_RE.fullmatch(command)
        if c:
            value = int(c.group(1))
            self.clicks.append(value)
            if value in (0, 1):
                with self.lock:
                    self.buttons["left"] = 2 if value else 0
            return (command + "\r\n>>> ").encode()
        q = QUERY_RE.fullmatch(command)
        if q:
            key = ALIASES.get(q.group(1), q.group(1))
            self.queries.append(key)
            with self.lock:
                value = self.buttons.get(key, 0)
            return (command + f"\n{value}\r\n>>> ").encode()
        b = BUTTONS_RE.fullmatch(command)
        if b:
            if b.group(1) == "":
                return (command + "\n0\r\n>>> ").encode()
            return (command + "\r\n>>> ").encode()
        self.bad.append(command)
        return b"ERR\r\n>>> "

    def _loop(self) -> None:
        while not self.stop.is_set():
            try:
                chunk = os.read(self.master, 4096)
            except OSError:
                break
            if not chunk:
                time.sleep(0.001)
                continue
            self.buf += chunk
            while b"\n" in self.buf:
                line, self.buf = self.buf.split(b"\n", 1)
                text = line.decode(errors="replace").strip()
                if not text:
                    continue
                os.write(self.master, self._reply(text))

    def close(self) -> None:
        self.stop.set()
        try:
            os.close(self.slave)
            os.close(self.master)
        except Exception:
            pass


def main() -> int:
    from src.makcu_link import MakcuLink

    sim = Sim()
    print(f"虚拟 MAKCU（真实回显+提示符协议）: {sim.path}")
    link = MakcuLink({"port": sim.path, "baud": 115200, "read_timeout_ms": 80})
    link.open()
    print(f"  身份：{link.identity}  零位移：{link.verify():.2f} 毫秒")

    seq = [(10, 0), (0, 10), (-7, 3), (120, -60), (1, 1)]
    for dx, dy in seq:
        ok = link.move(dx, dy)
        print(f"  下发 km.move({dx},{dy}) -> {'确认' if ok else '失败'}")

    ok = link.click(True) and link.click(False)
    print(f"  点击确认：{ok}")

    sim.set_buttons(left=1)
    left = link.query_button("left")
    sim.set_buttons(left=0)
    print(f"  物理左键查询：{left}（应为 1）")

    values = link.poll_buttons(["left", "right", "middle", "ms1", "ms2"])
    print(f"  批量五键：{values}")

    time.sleep(0.15)
    print("\n设备侧收到：")
    print(f"  移动指令 {len(sim.moves)} 条，前 5 条: {sim.moves[:5]}")
    print(f"  点击指令: {sim.clicks}")
    print(f"  非法指令: {sim.bad or '无'}")
    print(f"  链路统计: {link.stats()}")

    good = (sim.moves == [(0, 0)] + seq and sim.clicks == [1, 0] and not sim.bad
            and left == 1 and values is not None and values.get("left") == 0)
    print("\n结果:", "通过（身份/回显/提示符/查询/点击全部正确）" if good else "有问题，看上面日志")
    link.close()
    sim.close()
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
