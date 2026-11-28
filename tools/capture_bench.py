"""采集模式矩阵实测：分辨率 × 帧率 × 像素格式。

    # 在 Terminal 里跑（需要相机权限）：
    .venv/bin/python tools/capture_bench.py

测什么：
  * 实际协商到的 w/h/fps（很多人以为自己在 1080p120，其实协商成了 30fps）
  * 帧间隔 p50/p90/max + 卡顿次数（>2 倍中位数的帧）
  * 每帧字节数（判断是不是撞了 USB 带宽）
  * read() 阻塞时间（驱动缓冲的间接指标）

不测什么：玻璃到玻璃的真实延迟（那要用闪光法，见 docs/latency.md）。
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

COMBOS = [
    ("1080p60  YUY2", 1920, 1080, 60, "YUY2"),
    ("1080p60  MJPG", 1920, 1080, 60, "MJPG"),
    ("1080p120 YUY2", 1920, 1080, 120, "YUY2"),
    ("1080p120 MJPG", 1920, 1080, 120, "MJPG"),
    ("720p60   YUY2", 1280, 720, 60, "YUY2"),
    ("720p120  YUY2", 1280, 720, 120, "YUY2"),
    ("720p120  MJPG", 1280, 720, 120, "MJPG"),
]


def run_one(index: int, name: str, w: int, h: int, fps: int,
            fourcc: str, seconds: float) -> dict:
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        return {"mode": name, "error": "打不开设备"}
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    for _ in range(4):
        ok, _f = cap.read()
        if not ok:
            cap.release()
            return {"mode": name, "error": "读不到帧（可能这个模式不支持）"}

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = float(cap.get(cv2.CAP_PROP_FPS))
    intervals, blocks, means = [], [], []
    t_end = time.perf_counter() + seconds
    last = time.perf_counter()
    n = 0
    frame_shape = None
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        blocks.append((time.perf_counter() - t0) * 1000)
        if not ok or frame is None:
            continue
        now = time.perf_counter()
        intervals.append((now - last) * 1000)
        last = now
        means.append(float(frame.mean()))
        frame_shape = frame.shape
        n += 1
    cap.release()
    if len(intervals) < 5:
        return {"mode": name, "error": f"帧太少（{len(intervals)}）",
                "actual": [actual_w, actual_h, round(actual_fps, 1)]}
    iv = intervals[1:]
    med = statistics.median(iv)
    stalls = sum(1 for v in iv if v > med * 2)
    return {
        "mode": name,
        "requested": [w, h, fps, fourcc],
        "actual": [actual_w, actual_h, round(actual_fps, 1)],
        "frame_shape": list(frame_shape or []),
        "fps_measured": round(1000.0 / med, 1),
        "interval_p50": round(med, 2),
        "interval_p90": round(float(np.percentile(iv, 90)), 2),
        "interval_max": round(max(iv), 2),
        "stalls": stalls,
        "stall_pct": round(100.0 * stalls / len(iv), 1),
        "read_block_p50": round(statistics.median(blocks), 2),
        "read_block_p90": round(float(np.percentile(blocks, 90)), 2),
        "mb_per_s": round(actual_w * actual_h * 2 * (1000.0 / med) / 1e6, 1),
        "mean": round(float(np.mean(means)), 1),
        "frames": n,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="auto")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--out", default="logs/capture_bench.json")
    args = ap.parse_args()

    if str(args.index) == "auto":
        try:
            from src import perm
            devs = perm.list_devices()
            cand = [d for d in devs if d["w"] >= 1280]
            index = int((cand or devs)[0]["index"]) if devs else 0
            print("设备:", devs)
        except Exception:
            index = 0
    else:
        index = int(args.index)
    print(f"用 index={index}，每个模式 {args.seconds}s\n")

    rows = []
    for name, w, h, fps, fourcc in COMBOS:
        r = run_one(index, name, w, h, fps, fourcc, args.seconds)
        rows.append(r)
        if "error" in r:
            print(f"{name:16s} ❌ {r['error']}")
        else:
            print(f"{name:16s} 协商 {r['actual'][0]}x{r['actual'][1]}@{r['actual'][2]:.0f}  "
                  f"实测 {r['fps_measured']:5.1f}fps  p50 {r['interval_p50']:5.1f} "
                  f"p90 {r['interval_p90']:5.1f} max {r['interval_max']:6.1f}  "
                  f"卡顿 {r['stall_pct']:4.1f}%  {r['mb_per_s']:6.1f}MB/s")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")
    ok = [r for r in rows if "error" not in r]
    if ok:
        best = min(ok, key=lambda r: (r["interval_p90"], -r["fps_measured"]))
        print(f"\n按 p90 间隔最优: {best['mode']}  "
              f"({best['fps_measured']}fps, p90 {best['interval_p90']}ms, "
              f"卡顿 {best['stall_pct']}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
