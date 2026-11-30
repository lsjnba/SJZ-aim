#!/usr/bin/env python3
"""鼠标按键实测监视器：同时用「掩码查询」和「单键查询」两种方式看物理按键。

用法：
    .venv/bin/python tools/makcu_input_monitor.py --port /dev/cu.usbmodemXXXX --seconds 90

只读：不移动、不点击。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KEYS = ("left", "right", "middle", "ms1", "ms2")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--seconds", type=float, default=90.0)
    args = ap.parse_args()

    from src.makcu_link import MakcuLink
    link = MakcuLink({"port": args.port, "baud": 115200})
    link.open()
    print(f"READY {args.port} identity={link.identity}", flush=True)

    t0 = time.perf_counter()
    last = None
    while time.perf_counter() - t0 < args.seconds:
        mask = link.query_buttons()
        if mask is not None and mask != last:
            print(f"MASK  t={time.perf_counter()-t0:6.2f}s value={mask:3d} bin={mask:08b}", flush=True)
            last = mask
        singles = {}
        for name in KEYS:
            value = link.query_button(name)
            singles[name] = value
        nonzero = {k: v for k, v in singles.items() if v}
        if nonzero:
            print(f"KEYS  t={time.perf_counter()-t0:6.2f}s {nonzero}", flush=True)
        time.sleep(0.05)
    print("DONE", flush=True)
    link.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
