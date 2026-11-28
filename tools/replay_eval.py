"""拿录像离线评估检测/选靶，改参数前后做 A/B。

    # 只看检测统计（没有标注也能跑）
    .venv/bin/python tools/replay_eval.py --video samples/demo.mp4

    # 有标注就能算 recall / precision
    .venv/bin/python tools/replay_eval.py --video x.mp4 --labels x.json

    # 域偏移实验：同素材，归一化/ROI 开关各跑一次，比 recall
    .venv/bin/python tools/replay_eval.py --video x.mp4 --labels x.json --normalize 0
    .venv/bin/python tools/replay_eval.py --video x.mp4 --labels x.json --roi 640,180,1280,720

标注格式（每帧一个 key，值是 [x1,y1,x2,y2,cls] 列表）：
    {"0": [[100,200,160,380,0]], "1": [[...]]}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as cfg_mod  # noqa: E402
from src import detect as det_mod  # noqa: E402
from src.capture import Normalizer  # noqa: E402
from src.models import resolve_detect_cfg
from src.sens import Sensitivity  # noqa: E402


def parse_roi(s: str | None):
    if not s:
        return None
    x, y, w, h = [int(v) for v in s.split(",")]
    return x, y, w, h


def match_labels(dets, gts, iou_hit=0.5):
    """Class-aware one-to-one matching on explicitly annotated frames only."""
    used = set()
    hits = misses = 0
    for gt in gts:
        if not isinstance(gt, list) or len(gt) != 5:
            raise ValueError("每个标注必须是 [x1,y1,x2,y2,cls]")
        best, index = 0.0, -1
        for i, det in enumerate(dets):
            if i in used or det.cls != int(gt[4]):
                continue
            score = det_mod.iou(gt[:4], det.xyxy())
            if score > best:
                best, index = score, i
        if best >= iou_hit:
            hits += 1
            used.add(index)
        else:
            misses += 1
    return hits, misses, len(dets) - len(used)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--video", default=None)
    ap.add_argument("--game", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--backend", default="onnx", choices=["onnx", "yolo", "mock"])
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--roi", default=None, help="x,y,w,h")
    ap.add_argument("--normalize", type=int, default=None, choices=[0, 1])
    ap.add_argument("--iou-hit", type=float, default=0.5)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--save", default=None, help="输出带框视频")
    args = ap.parse_args()

    cfg = cfg_mod.load(args.config)
    if args.game:
        cfg.set_path("game.id", args.game)
    dcfg = dict(cfg.get("detect") or {})
    dcfg["backend"] = args.backend
    if args.model:
        dcfg["model_id"] = args.model
    dcfg, spec = resolve_detect_cfg(dcfg, cfg.get_path("game.id", "delta_force"))
    if args.conf is not None and "onnx" in dcfg:
        dcfg["onnx"] = dict(dcfg["onnx"])
        dcfg["onnx"]["conf"] = args.conf
    classes = dcfg.get("classes") or [0, 3, 4, 5]
    exclude = dcfg.get("exclude_classes") or [1, 2, 6]
    scene = None
    if not args.video and args.backend == "onnx" and not Path(
            (dcfg.get("onnx") or {}).get("path", "models/df_aim.onnx")).exists():
        print("没有可用模型文件；请先导入，或显式指定 --backend mock")
        return 2
    if args.backend == "mock" and not args.video:
        from src.capture import MockScene
        scene = MockScene({"spawn_near_center": True})
        detector = det_mod.MockDetector(scene)
    else:
        detector = det_mod.build(dcfg)
    norm_cfg = dict((cfg.get("capture") or {}).get("normalize") or {})
    if args.normalize is not None:
        norm_cfg["enable"] = bool(args.normalize)
    norm = Normalizer(norm_cfg)
    roi = parse_roi(args.roi)
    sens = Sensitivity((cfg.get("aim") or {}).get("sens") or {}, 1920)
    _ = sens

    labels = {}
    if args.labels:
        if args.roi:
            print("标注评估当前不支持 ROI 坐标变换，请去掉 --roi 后评估")
            return 2
        labels = {int(k): v for k, v in json.loads(
            Path(args.labels).read_text(encoding="utf-8")).items()}
        if any(not isinstance(rows, list) or any(not isinstance(row, list) or len(row) != 5 for row in rows) for rows in labels.values()):
            print("标注格式错误：请完成 template 中的 null；每帧是 [x1,y1,x2,y2,cls] 列表，空列表代表确认无目标")
            return 2

    src = args.video
    cap = None
    if src:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            print(f"打不开视频: {src}")
            return 2
    elif scene is None:
        # 无视频：用合成场景自检
        from src.capture import MockScene
        scene = MockScene({"spawn_near_center": True})
    writer = None
    per_class = Counter()
    track_like = Counter()
    hits = misses = false_pos = 0
    n_frames = 0
    infer_ms: list[float] = []
    t0 = time.perf_counter()

    while True:
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                break
        else:
            scene.step(1 / 120)
            frame = scene.render()
        n_frames += 1
        if roi:
            x, y, w, h = roi
            frame = frame[y:y + h, x:x + w]
        img = norm(frame)
        dets = det_mod.filter_dets(detector.detect(img), classes, exclude)
        infer_ms.append(getattr(detector, "last_ms", 0.0))
        for d in dets:
            per_class[d.cls] += 1

        if labels and (n_frames - 1) in labels:
            gts = labels[n_frames - 1]
            allowed = set(classes or [])
            excluded = set(exclude or [])
            gts = [gt for gt in gts if int(gt[4]) not in excluded and (not allowed or int(gt[4]) in allowed)]
            h, m, f = match_labels(dets, gts, args.iou_hit)
            hits += h
            misses += m
            false_pos += f

        if args.save:
            vis = frame.copy()
            for d in dets:
                x1, y1, x2, y2 = [int(v) for v in d.xyxy()]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(vis, f"{d.cls}:{d.conf:.2f}", (x1, max(y1 - 5, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                         60, (w, h))
            writer.write(vis)

        track_like[len(dets)] += 1
        if args.max_frames and n_frames >= args.max_frames:
            break

    if cap is not None:
        cap.release()
    if writer is not None:
        writer.release()

    if not n_frames:
        print("未读取到可评估帧，不生成精度或延迟统计")
        return 2
    dur = time.perf_counter() - t0
    print(f"frames           {n_frames}  ({n_frames / max(dur, 1e-6):.1f} fps 处理速度)")
    print(f"infer ms (mean)  {np.mean(infer_ms):.2f}  p90 {np.percentile(infer_ms, 90):.2f}")
    print(f"det/帧 分布      {dict(sorted(track_like.items()))}")
    print(f"类别计数         {dict(per_class)}")
    if labels:
        rec = hits / max(hits + misses, 1)
        prec = hits / max(hits + false_pos, 1)
        print(f"recall           {hits}/{hits + misses} = {rec * 100:.1f}%")
        print(f"precision        {hits}/{hits + false_pos} = {prec * 100:.1f}%")
    print("提示：recall 的分母来自标注；没有 --labels 时只输出检测统计。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
