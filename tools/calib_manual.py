"""counts_per_px 手工标定（Mac 包里原来漏了这个工具）。

    .venv/bin/python tools/calib_manual.py

三种用法：
  1. 已知 DPI / cm360 / FOV / 分辨率 -> 直接算 counts_per_px 和整张倍镜表；
  2. 已知实测 counts_per_px -> 反解 cm360 或 FOV（判断哪个数记错了）；
  3. 现场实测：进训练场，用红点/腰射对着 10 米墙上的标记，把准星从 A 移到 B，
     记录鼠标物理移动距离和像素距离，反推 counts_per_px。

关键提醒（很多人在这里翻车）：
  * 公式里的"屏幕宽"是【采集画面宽度】。1080p 采集卡 = 1920，
    不是游戏渲染的 2560。用错就差 33%。
  * FOV 要用【水平 FOV】，不是垂直；很多游戏设置里给的是垂直。
    hfov = 2*atan(tan(vfov/2) * aspect)
  * 游戏内 ADS 灵敏度倍率 < 1 表示更慢 -> counts_per_px 更大，不是更小。
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sens import Sensitivity  # noqa: E402


def hfov_from_vfov(vfov: float, width: int, height: int) -> float:
    return 2 * math.degrees(math.atan(math.tan(math.radians(vfov / 2))
                                     * width / height))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpi", type=float, default=1600)
    ap.add_argument("--cm360", type=float, default=32.0)
    ap.add_argument("--fov", type=float, default=90.0, help="水平 FOV")
    ap.add_argument("--vfov", type=float, default=None, help="垂直 FOV（给了就自动换算）")
    ap.add_argument("--width", type=int, default=1920, help="采集画面宽度，不是游戏分辨率")
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--measured", type=float, default=None, help="实测 counts_per_px")
    ap.add_argument("--move-cm", type=float, default=None, help="实测：鼠标移动的物理厘米")
    ap.add_argument("--move-px", type=float, default=None, help="实测：准星移动的像素")
    args = ap.parse_args()

    fov = args.fov
    if args.vfov:
        fov = hfov_from_vfov(args.vfov, args.width, args.height)
        print(f"垂直 FOV {args.vfov}° -> 水平 FOV {fov:.2f}°（{args.width}x{args.height}）")

    if args.move_cm and args.move_px:
        counts = args.move_cm / 2.54 * args.dpi
        measured = counts / args.move_px
        print(f"实测：{args.move_cm}cm = {counts:.0f} counts，位移 {args.move_px}px "
              f"-> counts_per_px = {measured:.4f}")
        args.measured = measured

    sens = Sensitivity({"dpi": args.dpi, "cm360_hip": args.cm360,
                        "zoom_profiles": {"hip": {"fov": fov, "mult": 1.0}}},
                       width_px=args.width)
    base = sens.counts_per_px("hip")
    print(f"\nDPI {args.dpi:.0f} / cm360 {args.cm360}cm / HFOV {fov:.1f}° / "
          f"采集宽 {args.width}px")
    print(f"counts/degree = {sens.counts_per_degree_hip:.2f}")
    print(f"deg/px        = {sens.deg_per_px('hip'):.5f}")
    print(f"counts_per_px = {base:.4f}")

    if args.measured:
        cm = sens.solve_cm360(args.measured, "hip")
        fv = sens.solve_fov(args.measured, "hip")
        print(f"\n反解：若实测 cpp={args.measured:.4f}，则 cm360 应为 {cm:.1f}cm"
              f"（你填的是 {args.cm360}）")
        print(f"      或 HFOV 应为 {fv:.1f}°（你填的是 {fov:.1f}°）")
        if not (25.0 <= fv <= 140.0):
            print("      -> 两个解都落在物理上不可能的范围：说明这次实测本身有问题"
                  "（鼠标移动量/像素位移没测准，或者采集画面被缩放）。先重测。")
        else:
            if abs(cm - args.cm360) > args.cm360 * 0.15:
                print("      -> cm360/DPI 很可能记错了；先复测这两个数")
            if abs(fv - fov) > 5:
                print("      -> FOV 很可能记错了（垂直/水平搞混？）")

    print("\n# 贴进 configs/config.yaml 的 aim.sens")
    print("  sens:")
    print(f"    dpi: {args.dpi:.0f}")
    print(f"    cm360_hip: {args.cm360}")
    print("    zoom_profiles:")
    print(f"      hip:    {{ fov: {fov:.1f}, mult: 1.00 }}")
    for name, mult in (("ads", 0.85), ("scope2", 0.60), ("scope4", 0.45), ("scope6", 0.35)):
        print(f"      {name}: {{ fov: FILL, mult: {mult} }}   # FOV 按倍镜填，mult 查游戏设置")
    print("\n每个 mult 都要单独实测：开镜后重复 --move-cm/--move-px，"
          "用 --measured 反解 cm360，比值就是 mult。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
