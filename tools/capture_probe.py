"""采集卡探测 + 延迟测量。

    .venv/bin/python tools/capture_probe.py            # 枚举所有 AVFoundation 视频设备
    .venv/bin/python tools/capture_probe.py --seconds 5 # 对选中的设备测 5 秒

会回答三个问题：
  1. 采集卡在 OpenCV 里的 index 是几（macOS 没有 /dev/video*，只能枚举）
  2. 实际协商到的分辨率 / 帧率 / 像素格式（YUY2 还是 MJPG）
  3. 帧间隔分布：p50 / p90 / 抖动，以及"取帧延迟"（read() 阻塞了多久）
"""
from __future__ import annotations

import argparse
import statistics
import time

import cv2
import numpy as np


def try_open(index: int, width: int, height: int, fps: int,
             fourcc: str | None) -> dict | None:
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap.release()
        return None
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc[:4]))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        return None
    info = {
        "index": index,
        "actual_w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "actual_h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "actual_fps": round(float(cap.get(cv2.CAP_PROP_FPS)), 1),
        "frame_shape": frame.shape,
        "mean": round(float(frame.mean()), 1),
        "fourcc_actual": int(cap.get(cv2.CAP_PROP_FOURCC)),
    }
    cap.release()
    return info


def measure(index: int, width: int, height: int, fps: int, fourcc: str,
            seconds: float) -> dict:
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc[:4]))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"打不开 index={index}")

    # 预热：丢掉最初几帧（驱动/管线还没稳）
    for _ in range(5):
        cap.read()

    intervals, read_ms, means = [], [], []
    t_end = time.perf_counter() + seconds
    last = time.perf_counter()
    n = 0
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        dt_read = (time.perf_counter() - t0) * 1000.0
        if not ok or frame is None:
            continue
        now = time.perf_counter()
        intervals.append((now - last) * 1000.0)
        read_ms.append(dt_read)
        means.append(float(frame.mean()))
        last = now
        n += 1
    cap.release()
    if not intervals:
        raise RuntimeError("没读到帧")
    intervals = intervals[1:]  # 第一帧间隔不准
    return {
        "frames": n,
        "fps_measured": round(1000.0 / statistics.median(intervals), 1),
        "interval_p50_ms": round(statistics.median(intervals), 2),
        "interval_p90_ms": round(float(np.percentile(intervals, 90)), 2),
        "interval_max_ms": round(max(intervals), 2),
        "jitter_ms": round(statistics.pstdev(intervals), 2),
        "read_block_p50_ms": round(statistics.median(read_ms), 2),
        "read_block_p90_ms": round(float(np.percentile(read_ms, 90)), 2),
        "frame_mean": round(float(np.mean(means)), 1),
        "dark_frames_pct": round(100.0 * sum(1 for m in means if m < 3) / len(means), 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=None)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--fourcc", default="YUY2")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--scan", type=int, default=4, help="枚举 0..N-1")
    args = ap.parse_args()

    print("== 枚举 AVFoundation 视频设备 ==")
    found = []
    for i in range(args.scan):
        info = try_open(i, args.width, args.height, args.fps, args.fourcc)
        if info:
            found.append(info)
            print(f"  index {i}: {info['actual_w']}x{info['actual_h']}"
                  f" @{info['actual_fps']}fps  mean={info['mean']}")
        else:
            print(f"  index {i}: 打不开")
    if not found:
        print("没有可用设备")
        return 2

    target = args.index
    if target is None:
        # 1920x1080 优先，其次第一台
        cand = [f for f in found if f["actual_w"] >= 1280]
        target = cand[0]["index"] if cand else found[0]["index"]
    print(f"\n== 测量 index {target}（{args.fourcc}, {args.fps}fps 请求）==")
    r = measure(target, args.width, args.height, args.fps, args.fourcc, args.seconds)
    for k, v in r.items():
        print(f"  {k:22s} {v}")

    print("\n== window_size（平均每帧读阻塞）==")
    print(f"  采集中枢每帧额外开销 ≈ {r['read_block_p50_ms']}ms，"
          f"接入流水线后这一段会进 capture 延迟账本")
    print("\n# 贴进 configs/config.yaml")
    print("capture:")
    print("  backend: uvc")
    print("  uvc:")
    print(f"    index: {target}")
    print(f"    width: {args.width}")
    print(f"    height: {args.height}")
    print(f"    fps: {args.fps}")
    print(f"    fourcc: {args.fourcc}")
    if r["dark_frames_pct"] > 80:
        print("\n⚠️ 画面几乎全黑：采集卡在出信号但源没画面（游戏机没开/HDR/HDCP），"
              "先开主机或用其他 HDMI 源验证。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
