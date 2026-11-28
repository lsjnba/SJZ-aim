"""在真实对局素材上扫 conf × fov_px，看"多框到人"和"多乱换靶"的拐点。

    .venv/bin/python tools/param_sweep.py

没有人工标注，所以不比 recall，比的是【选靶行为】：
  * 锁定率：有目标的帧里，有多少帧真的选出了一个目标（漏人不锁 = 低）
  * 换靶次数/秒：越低越稳（频繁换靶会重置反应延迟）
  * 目标存活帧数：同一个目标连续被锁多少帧（越长越稳）
  * 锁定置信：锁上的目标有多可信（低置信 = 容易锁到小点/误检）

检测结果按 conf 缓存一次，fov 只影响选靶，所以不会重复推理。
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
from src.models import resolve_detect_cfg  # noqa: E402
from src.target import TargetSelector  # noqa: E402
from src.tracker import IouTracker  # noqa: E402


def pick_frames(files, per_file=200, stride=3):
    frames = []
    for f in files:
        cap = cv2.VideoCapture(f)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * 0.35))
        got = 0
        i = 0
        while got < per_file:
            ok, img = cap.read()
            if not ok:
                break
            if i % stride == 0:
                frames.append(img)
                got += 1
            i += 1
        cap.release()
    return frames


def detect_cache(frames, cfg, conf):
    cfg.set_path("detect.model_id", "01")
    dcfg, spec = resolve_detect_cfg(cfg["detect"])
    dcfg = dict(dcfg)
    dcfg["onnx"] = dict(dcfg.get("onnx") or {})
    dcfg["onnx"]["conf"] = conf
    det = build_det(dcfg)
    det.conf = conf
    det.detect(frames[0])
    out = []
    for img in frames:
        out.append(filter_dets(det.detect(img), spec.classes, spec.exclude_classes))
    return out, spec


def track_all(dets_seq):
    tr = IouTracker(0.3, 4, 2)
    snaps = []
    ts = 0.0
    for dets in dets_seq:
        ts += 1 / 60
        snaps.append(tr.update(dets, ts))
    return snaps


def evaluate(snaps, fov_px: float, shape=(1080, 1920)):
    sel = TargetSelector({"fov_px": fov_px, "deadzone_px": 2.5,
                          "min_dwell_ms": 600, "switch_margin": 0.8,
                          "screen_edge_margin": 12,
                          "part": {"mode": "auto"}, "threat": {}})
    locked = 0
    switches = 0
    last = None
    confs = []
    holds = []
    run_len = 0
    ts = 0.0
    for tracks in snaps:
        ts += 1 / 60
        aim = sel.select(tracks, shape, ts, None, 30.0)
        if aim is None:
            if run_len:
                holds.append(run_len)
                run_len = 0
            last = None
            continue
        locked += 1
        confs.append(aim.track.conf)
        if last is not None and aim.track_id != last:
            switches += 1
            holds.append(run_len)
            run_len = 0
        last = aim.track_id
        run_len += 1
    if run_len:
        holds.append(run_len)
    n = len(snaps)
    return {
        "fov": fov_px,
        "锁定率%": round(100.0 * locked / n, 1),
        "换靶/秒": round(switches / (n / 60.0), 2),
        "存活帧中位": round(statistics.median(holds), 1) if holds else 0,
        "锁定置信": round(statistics.fmean(confs), 3) if confs else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="replay/delta_force/game_20261128_18*_p*.mp4")
    ap.add_argument("--per-file", type=int, default=180)
    ap.add_argument("--confs", nargs="*", type=float,
                    default=[0.20, 0.25, 0.30, 0.35, 0.45])
    ap.add_argument("--fovs", nargs="*", type=float, default=[220, 260, 300, 340])
    ap.add_argument("--out", default="models/sweep_report.json")
    args = ap.parse_args()

    files = sorted(glob.glob(args.glob))
    if not files:
        print("没有录像")
        return 2
    frames = pick_frames(files, args.per_file)
    print(f"素材 {len(files)} 段，取 {len(frames)} 帧\n")

    cfg = cfg_mod.load("configs/config.yaml")
    cfg.set_path("detect.backend", "onnx")
    rows = []
    for conf in args.confs:
        t0 = time.perf_counter()
        dets, spec = detect_cache(frames, cfg, conf)
        snaps = track_all(dets)
        boxes = sum(len(d) for d in dets)
        print(f"[conf {conf:.2f}] 检出框 {boxes}（{boxes / len(frames):.2f}/帧），"
              f"推理缓存耗时 {time.perf_counter() - t0:.0f}s")
        for fov in args.fovs:
            r = evaluate(snaps, fov)
            r["conf"] = conf
            r["框/帧"] = round(boxes / len(frames), 2)
            rows.append(r)
            print(f"    fov {fov:>3.0f}: 锁定率 {r['锁定率%']:>5.1f}%  "
                  f"换靶 {r['换靶/秒']:>5.2f}/秒  存活 {r['存活帧中位']:>5.1f} 帧  "
                  f"置信 {r['锁定置信']:.3f}")

    Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print(f"\n写入 {args.out}")

    # 给个推荐：锁定率高、换靶少、置信高
    def score(r):
        return r["锁定率%"] * 0.5 + r["锁定置信"] * 40 - r["换靶/秒"] * 8

    best = max(rows, key=score)
    print(f"\n综合最优：conf {best['conf']:.2f} + fov {best['fov']:.0f}"
          f"（锁定率 {best['锁定率%']}%，换靶 {best['换靶/秒']}/秒，"
          f"置信 {best['锁定置信']}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
