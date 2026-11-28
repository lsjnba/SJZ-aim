"""对局录像分析：找交战片段 -> 同批帧比模型 -> 裁剪 vs 全屏对照。

    .venv/bin/python tools/session_analyze.py --glob "replay/delta_force/game_20261128_18*_p*.mp4"

三步：
  1. 扫片（快速模型，每 15 帧一次）找出"画面里有目标"的片段
  2. 在交战帧上跑 01/02/03/11 的对比（有框率/框数/抖动/耗时）
  3. 同一批帧做「全屏 letterbox」vs「中心裁 640」对照（框数 + 预处理耗时）
"""
from __future__ import annotations

import argparse
import glob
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
from src.models import resolve_detect_cfg, load as load_registry  # noqa: E402
from src.tracker import IouTracker  # noqa: E402


def make_det(cfg, model_id: str):
    cfg.set_path("detect.model_id", model_id)
    dcfg, spec = resolve_detect_cfg(cfg["detect"])
    return build_det(dcfg), spec


def scan(files, cfg, stride=15, conf=0.25):
    """返回每个文件里"有目标"的帧号列表（稀疏）。"""
    candidates = load_registry(cfg.get_path("detect.registry", "models/registry.yaml")).available("delta_force")
    if not candidates:
        raise ValueError("三角洲没有已确认类别的可用模型")
    fast = min(candidates, key=lambda m: m.latency_ms or float("inf"))
    det, spec = make_det(cfg, fast.id)     # 最快的保留模型扫片，不强行加载已归档模型
    det.conf = conf
    out = {}
    for f in files:
        cap = cv2.VideoCapture(f)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        hits = []
        t0 = time.perf_counter()
        i = 0
        while i < n:
            ok = cap.grab()
            if not ok:
                break
            if i % stride == 0:
                ok, img = cap.retrieve()
                if ok and img is not None:
                    ds = filter_dets(det.detect(img), spec.classes, spec.exclude_classes)
                    if ds:
                        hits.append((i, len(ds)))
            i += 1
        cap.release()
        out[f] = hits
        print(f"  扫片 {Path(f).name}: {len(hits)} 个命中帧 / {n} 帧 "
              f"({(time.perf_counter() - t0):.0f}秒)", flush=True)
    return out


def intervals(hits, stride, fps, gap_s=2.0, min_s=3.0):
    if not hits:
        return []
    ts = [h[0] / fps for h in hits]
    segs = []
    start = prev = ts[0]
    counts = [h[1] for h in hits]
    for t, c in zip(ts[1:], counts[1:]):
        if t - prev > gap_s:
            if prev - start >= min_s:
                segs.append((start, prev, sum(counts)))
            start = t
            counts = [c]
        prev = t
    if prev - start >= min_s:
        segs.append((start, prev, sum(counts)))
    return segs


def collect_frames(files, segs, stride=6, cap_total=900):
    """按选中片段抽帧。"""
    frames = []
    for f, seg_list in segs.items():
        cap = cv2.VideoCapture(f)
        fps = cap.get(cv2.CAP_PROP_FPS) or 60
        for (a, b, _score) in seg_list:
            i0, i1 = int(a * fps), int(b * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
            i = i0
            while i < i1 and len(frames) < cap_total:
                ok, img = cap.read()
                if not ok:
                    break
                if (i - i0) % stride == 0:
                    frames.append(img)
                i += 1
            if len(frames) >= cap_total:
                break
        cap.release()
        if len(frames) >= cap_total:
            break
    return frames


def ab(frames, cfg, model_ids):
    rows = []
    for mid in model_ids:
        det, spec = make_det(cfg, mid)
        det.detect(frames[0])
        tracker = IouTracker(0.3, 4, 2)
        lat, per_frame, confs = [], [], []
        jitter, prev = [], {}
        t_sim = 0.0
        for img in frames:
            t = time.perf_counter()
            ds = filter_dets(det.detect(img), spec.classes, spec.exclude_classes)
            lat.append((time.perf_counter() - t) * 1000)
            per_frame.append(len(ds))
            for d in ds:
                confs.append(d.conf)
            t_sim += 1 / 60
            for tr in tracker.update(ds, t_sim):
                c = (tr.det.cx, tr.det.cy)
                if tr.id in prev:
                    dx, dy = c[0] - prev[tr.id][0], c[1] - prev[tr.id][1]
                    if abs(dx) < 40 and abs(dy) < 40:
                        jitter.append((dx * dx + dy * dy) ** 0.5)
                prev[tr.id] = c
        n = len(frames)
        rows.append({
            "模型": f"第{spec.rank}名",
            "名称": spec.name,
            "评分": spec.f05,
            "有框帧%": round(100.0 * sum(1 for v in per_frame if v) / n, 1),
            "框/帧": round(float(np.mean(per_frame)), 2),
            "平均置信": round(statistics.fmean(confs), 3) if confs else 0.0,
            "抖动px": round(statistics.fmean(jitter), 2) if jitter else 0.0,
            "耗时ms": round(statistics.median(lat), 1),
        })
        print(f"  {rows[-1]['模型']} 完成", flush=True)
    return rows


def roi_test(frames, cfg, model_ids, crop=640):
    """同批帧：全屏 letterbox vs 中心裁剪 1:1。"""
    out = []
    for mid in model_ids:
        det, spec = make_det(cfg, mid)
        h, w = frames[0].shape[:2]
        x0, y0 = (w - crop) // 2, (h - crop) // 2
        det.detect(frames[0])
        res = {}
        for tag in ("全屏", "裁剪"):
            lat, counts, confs = [], [], []
            for img in frames:
                if tag == "裁剪":
                    img2 = img[y0:y0 + crop, x0:x0 + crop]
                else:
                    img2 = img
                t = time.perf_counter()
                ds = filter_dets(det.detect(img2), spec.classes, spec.exclude_classes)
                lat.append((time.perf_counter() - t) * 1000)
                counts.append(len(ds))
                confs.extend(d.conf for d in ds)
            res[tag] = {
                "有框帧%": round(100.0 * sum(1 for v in counts if v) / len(counts), 1),
                "框/帧": round(float(np.mean(counts)), 2),
                "平均置信": round(statistics.fmean(confs), 3) if confs else 0.0,
                "耗时ms": round(statistics.median(lat), 1),
            }
        out.append({"模型": f"第{spec.rank}名 {spec.name}", **res})
        print(f"  {out[-1]['模型']} 裁剪对照完成", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="replay/delta_force/game_*.mp4")
    ap.add_argument("--max-frames", type=int, default=700)
    ap.add_argument("--out", default="models/session_report.json")
    args = ap.parse_args()

    files = sorted(glob.glob(args.glob))
    if not files:
        print("没有匹配的录像")
        return 2
    print(f"共 {len(files)} 段录像")

    cfg = cfg_mod.load("configs/config.yaml")
    cfg.set_path("detect.backend", "onnx")

    print("\n[1/3] 扫片找交战片段（快速模型，每 15 帧一次）")
    hits = scan(files, cfg)

    print("\n[2/3] 选片段")
    segs = {}
    for f, h in hits.items():
        cap = cv2.VideoCapture(f)
        fps = cap.get(cv2.CAP_PROP_FPS) or 60
        cap.release()
        s = intervals(h, 15, fps)
        s.sort(key=lambda x: -x[2])
        segs[f] = s[:3]
        print(f"  {Path(f).name}: {len(s)} 段活跃，取前 {len(segs[f])} 段 "
              f"{[(round(a,1), round(b,1)) for a, b, _ in segs[f]]}")

    frames = collect_frames(files, segs, stride=6, cap_total=args.max_frames)
    print(f"  抽到 {len(frames)} 帧用于对比")

    if not frames:
        print("未找到足够连续交战片段；不生成伪造的对比指标")
        return 2
    print("\n[3/3] 模型对比")
    selected = [m.id for m in load_registry(cfg.get_path("detect.registry", "models/registry.yaml")).available("delta_force")]
    rows = ab(frames, cfg, selected[:4])
    print(f"\n{'模型':8s} {'名称':22s} {'评分':>6s} {'有框帧%':>7s} {'框/帧':>6s} "
          f"{'平均置信':>8s} {'抖动px':>7s} {'耗时ms':>7s}")
    for r in rows:
        print(f"{r['模型']:8s} {r['名称'][:20]:22s} {r['评分']:>6.3f} "
              f"{r['有框帧%']:>7.1f} {r['框/帧']:>6.2f} {r['平均置信']:>8.3f} "
              f"{r['抖动px']:>7.2f} {r['耗时ms']:>7.1f}")

    print("\n[附加] 全屏 vs 中心裁剪 640×640")
    roi = roi_test(frames[:300], cfg, ["01", "03"])
    for r in roi:
        print(f"  {r['模型'][:26]:28s} 全屏 {r['全屏']}  裁剪 {r['裁剪']}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"frames": len(frames), "ab": rows, "roi": roi}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"\n写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
