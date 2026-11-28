"""同一个录像、同一批帧，横向比模型：框得多不多、稳不稳、快不快。

    .venv/bin/python tools/model_ab.py --video replay/delta_force/game_xxx.mp4 --models 01 03 07

没有人工标注，所以不算 recall；算的是【工程可用性】：
  * 有框帧占比 / 每帧框数 —— 漏不漏
  * 类别分布 —— 会不会乱框（把道具/靶场当敌人）
  * bbox 中心抖动 std —— 跟枪稳不稳（直接决定准星抖不抖）
  * id 切换次数 —— 跟踪是否连续（切换=反应延迟被重置）
  * 推理延迟 p50/p90 —— 决定流水线帧率
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as cfg_mod  # noqa: E402
from src.detect import build as build_det, filter_dets  # noqa: E402
from src.models import resolve_detect_cfg  # noqa: E402
from src.tracker import IouTracker  # noqa: E402


def run_model(cfg, model_id: str, frames: list[np.ndarray]) -> dict:
    cfg.set_path("detect.model_id", model_id)
    dcfg, spec = resolve_detect_cfg(cfg["detect"])
    det = build_det(dcfg)
    det.detect(frames[0])                      # 预热（CoreML 编译）
    tracker = IouTracker(0.3, 4, 2)
    lat, per_frame = [], []
    classes = Counter()
    confs = []
    switches = 0
    last_tid = None
    jitter = []
    prev_center: dict[int, tuple[float, float]] = {}
    t_sim = 0.0
    for img in frames:
        t = time.perf_counter()
        dets = filter_dets(det.detect(img), spec.classes, spec.exclude_classes)
        lat.append((time.perf_counter() - t) * 1000)
        per_frame.append(len(dets))
        for d in dets:
            classes[d.cls] += 1
            confs.append(d.conf)
        t_sim += 1 / 60
        tracks = tracker.update(dets, t_sim)
        if tracks:
            t0 = max(tracks, key=lambda x: x.conf)
            if last_tid is not None and t0.id != last_tid:
                switches += 1
            last_tid = t0.id
            for tr in tracks:
                c = (tr.det.cx, tr.det.cy)
                if tr.id in prev_center:
                    dx = c[0] - prev_center[tr.id][0]
                    dy = c[1] - prev_center[tr.id][1]
                    if abs(dx) < 40 and abs(dy) < 40:
                        jitter.append((dx * dx + dy * dy) ** 0.5)
                prev_center[tr.id] = c
    n = len(frames)
    return {
        "model": model_id,
        "name": spec.name,
        "input": spec.input_size,
        "layout": spec.layout,
        "f0_5": spec.f05,
        "hot_frames_pct": round(100.0 * sum(1 for v in per_frame if v) / n, 1),
        "dets_per_frame": round(float(np.mean(per_frame)), 2),
        "class_hist": dict(classes),
        "conf_mean": round(statistics.fmean(confs), 3) if confs else 0.0,
        "bbox_jitter_px": round(statistics.fmean(jitter), 2) if jitter else 0.0,
        "id_switches_per_s": round(switches / (n / 60.0), 2) if n else 0,
        "infer_p50": round(statistics.median(lat), 1),
        "infer_p90": round(float(np.percentile(lat, 90)), 1),
        "fps_ceiling": round(1000.0 / max(statistics.median(lat), 1e-6), 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--models", nargs="*", default=["01", "03", "07"])
    ap.add_argument("--max-frames", type=int, default=900)
    ap.add_argument("--save-dir", default="docs/ab")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    frames = []
    while len(frames) < args.max_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        print("录像读不出来")
        return 2
    print(f"素材 {args.video}  {len(frames)} 帧  {frames[0].shape[1]}x{frames[0].shape[0]}")

    cfg = cfg_mod.load(args.config)
    cfg.set_path("detect.backend", "onnx")
    rows = [run_model(cfg, m, frames) for m in args.models]

    hdr = (f"{'模型':26s} {'输入':>4s} {'有框帧%':>7s} {'框/帧':>5s} {'conf':>5s} "
           f"{'抖动px':>7s} {'换靶/s':>7s} {'p50ms':>6s} {'p90ms':>6s} {'fps上限':>7s}")
    print("\n" + hdr)
    for r in rows:
        print(f"#{r['model']:>2} {r['name'][:22]:23s} {r['input']:>4d} "
              f"{r['hot_frames_pct']:>7.1f} {r['dets_per_frame']:>5.2f} {r['conf_mean']:>5.3f} "
              f"{r['bbox_jitter_px']:>7.2f} {r['id_switches_per_s']:>7.2f} "
              f"{r['infer_p50']:>6.1f} {r['infer_p90']:>6.1f} {r['fps_ceiling']:>7.1f}")
    print("\n类别分布：")
    for r in rows:
        print(f"  #{r['model']}: {r['class_hist']}")

    out = Path("models") / "ab_result.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")

    # 存一张每个模型的检测结果，肉眼对比
    save = Path(args.save_dir)
    save.mkdir(parents=True, exist_ok=True)
    pick = frames[len(frames) // 2]
    for r in rows:
        cfg.set_path("detect.model_id", r["model"])
        dcfg, spec = resolve_detect_cfg(cfg["detect"])
        d = build_det(dcfg)
        boxes = filter_dets(d.detect(pick), spec.classes, spec.exclude_classes)
        vis = pick.copy()
        for b in boxes:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy()]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis, f"{b.cls}:{b.conf:.2f}", (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imwrite(str(save / f"model_{r['model']}.jpg"), cv2.resize(vis, (960, 540)))
    print(f"对比图: {save}/model_*.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
