"""MAKCU 协议自检：用虚拟串口(pseudo-tty)模拟设备，验证 output.makcu 的实现。

    .venv/bin/python tools/makcu_selftest.py

模拟器行为与官方固件一致：
  * 收到 "km.move(x,y)\\r\\n" 回 "EXECUTED\\r\\n"
  * 收到 "km.move(x,y,steps)\\r\\n" 视为非法（官方明确说带插值的是坏的）
  * 收到 "km.left(1|0)\\r\\n" 回 "EXECUTED\\r\\n"

这样在盒子到货前就能确认：格式对不对、ack 能不能解析、延迟怎么算、错误怎么计。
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

from src.output import MakcuOutput  # noqa: E402

MOVE_RE = re.compile(r"km\.move\((-?\d+),(-?\d+)\)")
LEFT_RE = re.compile(r"km\.left\(([01])\)")


class Sim:
    def __init__(self):
        self.master, slave = pty.openpty()
        tty.setraw(slave)
        self.path = os.ttyname(slave)
        self.slave = slave
        self.stop = threading.Event()
        self.buf = b""
        self.moves: list[tuple[int, int]] = []
        self.clicks: list[int] = []
        self.bad: list[str] = []
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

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
                m = MOVE_RE.fullmatch(text)
                if m:
                    self.moves.append((int(m.group(1)), int(m.group(2))))
                    os.write(self.master, b"EXECUTED\r\n")
                    continue
                c = LEFT_RE.fullmatch(text)
                if c:
                    self.clicks.append(int(c.group(1)))
                    os.write(self.master, b"EXECUTED\r\n")
                    continue
                self.bad.append(text)
                os.write(self.master, b"ERROR\r\n")

    def close(self) -> None:
        self.stop.set()
        try:
            os.close(self.slave)
            os.close(self.master)
        except Exception:
            pass


def main() -> int:
    sim = Sim()
    print(f"虚拟 MAKCU: {sim.path}")
    # 虚拟串口不支持 4M 自定义波特率，这里用 115200；真机默认仍是 4M（失败会自动降级）
    out = MakcuOutput({"port": sim.path, "baud": 115200, "read_timeout_ms": 50,
                       "require_ack": True})
    out.open()

    seq = [(10, 0), (0, 10), (-7, 3), (120, -60), (1, 1)]
    for dx, dy in seq:
        ok = out.move(dx, dy)
        print(f"  下发 km.move({dx},{dy}) -> {'EXECUTED' if ok else '失败'}")

    out.click(True)
    out.click(False)

    time.sleep(0.2)
    print("\n设备侧收到：")
    print(f"  移动指令 {len(sim.moves)} 条，前 5 条: {sim.moves[:5]}")
    print(f"  点击指令: {sim.clicks}")
    print(f"  非法指令: {sim.bad or '无'}")
    print(f"  客户端统计: {out.stats}")
    print(f"  ack 延迟(EMA): {out.stats.ack_ms:.2f} 毫秒")

    good = (sim.moves == seq and sim.clicks == [1, 0] and not sim.bad
            and out.stats.errors == 0)
    print("\n结果:", "通过（协议与 ack 链路正确）" if good else "有问题，看上面日志")
    out.close()
    sim.close()
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
