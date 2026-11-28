"""找到采集卡并把 index 写进 config.yaml。

    .venv/bin/python tools/find_capture.py                 # 枚举 + 选 1080p 那台
    .venv/bin/python tools/find_capture.py --write          # 顺手写进配置
    .venv/bin/python tools/find_capture.py --wait 20        # 等你在系统设置里点允许
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as cfg_mod  # noqa: E402
from src import perm  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--wait", type=float, default=0.0)
    ap.add_argument("--index", type=int, default=None)
    args = ap.parse_args()

    st = perm.wait_for_camera(args.wait) if args.wait else perm.camera_status()
    if not st["authorized"]:
        print("❌ 没有可用的视频设备")
        print(st["hint"])
        print(f"\n系统设置直达: {perm.SETTINGS_URL}")
        # 不自动弹系统设置（很烦），只打印地址
        return 2

    print("可用视频设备：")
    for d in st["devices"]:
        print(f"  index {d['index']}: {d['w']}x{d['h']} @{d['fps']}fps "
              f"frame_ok={d['ok']} mean={d['mean']}")

    target = args.index
    if target is None:
        cand = [d for d in st["devices"] if d["w"] >= 1280]
        target = (cand or st["devices"])[0]["index"]
    dev = next((d for d in st["devices"] if d["index"] == target), None)
    print(f"\n选中 index {target}  ({dev['w']}x{dev['h']})")

    if args.write:
        cfg = cfg_mod.load(args.config)
        cfg.set_path("capture.backend", "uvc")
        cfg.set_path("capture.uvc.index", int(target))
        cfg.save()
        print(f"已写入 {cfg.path}: capture.backend=uvc, capture.uvc.index={target}")
    else:
        print("加 --write 可以直接写进 config.yaml")
    if dev and dev["mean"] is not None and dev["mean"] < 3:
        print("⚠️ 画面接近全黑：采集卡有信号但源没画面（游戏机没开机 / HDR / HDCP）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
