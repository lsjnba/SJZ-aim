#!/usr/bin/env python3
"""实地标定 MAKCU 物理鼠标按钮上报。

只读：只发送 km.buttons() / km.left() 之类查询，不移动、不点击。
用法：
    .venv/bin/python tools/makcu_button_probe.py --port /dev/cu.usbmodemXXXX
    .venv/bin/python tools/makcu_button_probe.py --port ... --watch   # 被动监视，按任意键看变化
完成后把输出的「掩码位序」写进 configs/config.yaml 的 input.makcu.button_bits。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STEPS = [
    ("left", "左键", "鼠标左键"),
    ("right", "右键", "鼠标右键"),
    ("middle", "中键", "滚轮按下（中键）"),
    ("back", "后侧键", "靠拇指的一侧键（按钮4）"),
    ("forward", "前侧键", "另一只侧键（按钮5）"),
]


def read_mask(link) -> int | None:
    return link.query_buttons()


def cmdline(link, line: str, timeout=0.4) -> str:
    return link.raw_exchange(line, timeout=timeout)


def per_button(link, name: str) -> str:
    return cmdline(link, f"km.{name}()")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--watch", action="store_true", help="被动监视模式，不做引导")
    ap.add_argument("--trace", action="store_true", help="只打时间线，用于我这边判读位序")
    ap.add_argument("--seconds", type=float, default=25.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from src.makcu_link import MakcuLink

    port = args.port.strip()
    if not port:
        from serial.tools import list_ports
        rows = list(list_ports.comports())
        cand = [r.device for r in rows if "usbmodem" in r.device or "usbserial" in r.device]
        print("可用串口：")
        for r in rows:
            print(f"  {r.device}  {r.description}")
        if len(cand) == 1:
            port = cand[0]
            print(f"\n自动选用：{port}")
        else:
            print("\n请用 --port 指定 MAKCU 数据口")
            return 2

    link = MakcuLink({"port": port, "baud": args.baud, "read_timeout_ms": 60})
    link.open()
    print(f"已连接 {port} @ {link.baud}，身份应答：{link.identity or '未知'}\n")

    result = {"port": port, "baud": link.baud, "steps": [], "watch": []}

    if args.trace:
        last = None
        t0 = time.perf_counter()
        print("TRACE 开始，按顺序按：左键 / 右键 / 中键 / 后侧键 / 前侧键，每个按住约 1 秒", flush=True)
        while time.perf_counter() - t0 < args.seconds:
            mask = read_mask(link)
            if mask is not None and mask != last:
                print(f"TRACE {time.perf_counter()-t0:6.2f}s mask={mask:3d} bin={mask:08b}", flush=True)
                last = mask
            time.sleep(0.01)
        print("TRACE 结束", flush=True)
        link.close()
        return 0

    if args.watch:
        print("被动监视：按任意鼠标键，观察掩码变化。Ctrl+C 结束。")
        last = None
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < args.seconds:
            mask = read_mask(link)
            if mask is not None and mask != last:
                print(f"{time.perf_counter()-t0:6.2f}s  mask={mask:3d}  bin={mask:08b}")
                result["watch"].append({"t": round(time.perf_counter() - t0, 3), "mask": mask})
                last = mask
            time.sleep(0.02)
    else:
        base = read_mask(link)
        print(f"全部松开时 mask={base}（bin={base:08b}）\n")
        for key, cn, desc in STEPS:
            print(f"\n>>> 请【按住 {desc}】不放，保持 3 秒……")
            for i in (3, 2, 1):
                print(f"    {i}", end="", flush=True)
                time.sleep(0.7)
            print()
            pressed = read_mask(link)
            per = per_button(link, key)
            time.sleep(0.4)
            print(f"    按住时 mask={pressed}（bin={pressed:08b}）  km.{key}() -> {per!r}")
            print("    现在松开")
            time.sleep(1.0)
            released = read_mask(link)
            print(f"    松开后 mask={released}（bin={released:08b}）")
            result["steps"].append({"button": key, "cn": cn, "base": base, "pressed": pressed,
                                    "released": released, "per_button": per})
            base = released if released is not None else base

    # 位序推导：按住某个键时，相对于"全松开"多出来的那一位
    bits = {}
    for row in result["steps"]:
        p, b = row.get("pressed"), row.get("base")
        if p is None or b is None:
            continue
        diff = p ^ b
        if diff:
            bits[row["button"]] = diff.bit_length() - 1
    result["bit_map"] = bits
    print("\n================ 标定结果 ================")
    for row in result["steps"]:
        bit = bits.get(row["button"])
        print(f"  {row['cn']:4s} mask={row['pressed']!s:>4}  位={bit if bit is not None else '未上报'}")
    print("=========================================")
    print("\n把下面这段写进 configs/config.yaml（input.makcu.button_bits）：")
    print(json.dumps(bits, ensure_ascii=False))

    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n完整结果已写入 {args.out}")
    link.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
