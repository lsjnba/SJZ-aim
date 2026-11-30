#!/usr/bin/env python3
"""输入链路端到端验证：真实 MAKCU 按钮 -> HoldState -> 规则 -> armed。

    .venv/bin/python tools/makcu_input_e2e.py --port /dev/cu.usbmodemXXXX --seconds 40

安全设计：把 output.move_px / click 替换成只记录不发送，所以整个过程中
不会往游戏机推一格鼠标、也不会点一下。只验证"按住左键能不能让流水线进入锁定态"。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--seconds", type=float, default=40.0)
    args = ap.parse_args()

    from src.config import load
    from src.pipeline import AimPipeline

    cfg = load(ROOT / "configs/config.yaml")
    for key, value in (("capture.backend", "mock"), ("detect.backend", "mock"),
                       ("output.backend", "makcu"), ("hotkey.backend", "makcu"),
                       ("trigger.enable", False), ("recoil.enable", False)):
        cfg.set_path(key, value)
    cfg.set_path("output.makcu.port", args.port)
    cfg.set_path("output.makcu.baud", 115200)

    pipe = AimPipeline(cfg)
    if not pipe.output.open():
        print("输出设备打开失败", flush=True)
        return 1

    sent: list[tuple[float, int, int]] = []
    original = pipe.output.move_px

    def dry_run(dx, dy, zoom="hip", max_step=None):
        sent.append((time.perf_counter(), dx, dy))
        return 0, 0

    pipe.output.move_px = dry_run
    pipe.keys.paused = False

    print(f"READY 端口 {args.port}；移动指令已被拦截（不会真的动鼠标）", flush=True)
    print("请按住【左键】2 秒、松开 2 秒，重复 3 次", flush=True)
    import numpy as np
    blank = np.zeros((1080, 1920, 3), np.uint8)
    t0 = time.perf_counter()
    ts = t0
    last = None
    armed_frames = 0
    total = 0
    while time.perf_counter() - t0 < args.seconds:
        ts += 0.02
        time.sleep(0.02)
        result = pipe.step(blank, ts)
        total += 1
        armed = bool(result.armed)
        armed_frames += int(armed)
        aim_rule, _trigger_rule = pipe.keys.selected_rules()
        state = (armed, aim_rule["key"] if aim_rule else None,
                 tuple(pipe.keys.provider.down_keys()))
        if state != last:
            keys = "、".join(pipe.keys.provider.down_keys()) or "无"
            print(f"t={time.perf_counter()-t0:6.2f}s armed={armed!s:5} 按住={keys}", flush=True)
            last = state
    pipe.keys.provider.close()
    pipe.output.close()
    print(f"统计：{total} 帧，其中 armed {armed_frames} 帧（{100*armed_frames/max(total,1):.0f}%）", flush=True)
    print(f"被拦截的移动指令 {len(sent)} 条（本意 0 条，因为输出被替换）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
