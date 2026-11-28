"""快速判断采集卡现在看到的是不是游戏画面。

    .venv/bin/python tools/check_live.py

看三件事：亮度、画面是否在动、模型能不能框到东西。
全是"桌面"特征时直接提示怎么改 Windows 显示模式。
"""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as cfg_mod  # noqa: E402
from src.detect import build as build_det, filter_dets  # noqa: E402
from src.models import resolve_detect_cfg  # noqa: E402
from src.shm import ShmReader  # noqa: E402


def main() -> int:
    r = ShmReader("/tmp/dfaim_frame.shm")
    frames = []
    t0 = time.time()
    last_ts = None
    while time.time() - t0 < 4 and len(frames) < 60:
        got = r.read()
        if got is None:
            time.sleep(0.004)
            continue
        img, ts = got
        if last_ts is None or ts != last_ts:
            frames.append(img)
            last_ts = ts
        time.sleep(0.01)
    if len(frames) < 5:
        print("采集桥没有新帧：先双击「启动全部.command」")
        return 2

    diffs = [float(np.mean(np.abs(frames[i].astype(np.int16) -
                                 frames[i - 1].astype(np.int16))))
             for i in range(1, len(frames))]
    motion = statistics.fmean(diffs)
    mean = statistics.fmean(float(f.mean()) for f in frames)
    uniq = len({f[::8, ::8].tobytes() for f in frames})

    cfg = cfg_mod.load("configs/config.yaml")
    cfg.set_path("detect.model_id", "11")
    dcfg, spec = resolve_detect_cfg(cfg["detect"])
    det = build_det(dcfg)
    hits = 0
    for f in frames[:10]:
        ds = filter_dets(det.detect(f), spec.classes, spec.exclude_classes)
        hits += len(ds)

    print(f"帧数 {len(frames)} ｜ 亮度 {mean:.0f} ｜ 帧间差 {motion:.2f} ｜ "
          f"不同画面 {uniq}/{len(frames)} ｜ 检测到目标 {hits} 个")

    if motion < 0.3 and uniq <= 2:
        print("\n⚠️ 画面几乎静止且只有一两张不同画面 —— 采集卡看到的是静态桌面/暂停画面。")
        print("   如果游戏正在跑：Windows 上按 Win+P → 选「复制」，")
        print("   或 设置 → 系统 → 显示 → 多显示器 → 「复制这些显示器」。")
        return 1
    if hits == 0:
        print("\n画面在动，但模型没框到东西：可能是菜单/跑图/远景，也可能类别表不含当前目标。")
        return 0
    print("\n✓ 看起来是正常的游戏画面（有运动 + 有目标）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
