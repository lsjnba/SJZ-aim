"""预测质量单独验证。

闭环测试里预测的好坏测不准：采集->输出的延迟被相机运动补掉了，指标看上去
"预测没有收益"。这里改成开环：不动鼠标，只问一个问题 ——
"用第 i 帧的信息外推 h 秒，落点误差有多大？" 和 "拿第 i 帧的位置当答案" 比。

    .venv/bin/python tools/predict_eval.py --seconds 20

判据：pred_err < hold_err，且 horizon 越大优势越明显。
"""
from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as cfg_mod  # noqa: E402
from src.pipeline import AimPipeline  # noqa: E402

DT = 1.0 / 120.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--speed", type=float, default=2.0)
    args = ap.parse_args()

    cfg = cfg_mod.load(args.config)
    cfg.set_path("hotkey.backend", "none")
    cfg.set_path("bindings.games." + cfg.get_path("game.id", "delta_force"), {"enable": False, "rules": []})
    cfg.set_path("output.backend", "null")
    cfg.set_path("capture.backend", "mock")
    cfg.set_path("detect.backend", "mock")
    cfg.set_path("capture.mock.spawn_near_center", True)
    cfg.set_path("capture.mock.speed", args.speed)
    cfg.set_path("predict.enable", True)
    pipe = AimPipeline(cfg)
    pipe.output.open()
    pipe.keys.sim_hold = False           # 关键：不动鼠标，开环
    scene = pipe.capture.scene

    horizons = (2, 4, 6, 12)             # 帧 -> 16.7 / 33 / 50 / 100 ms
    pending: dict[tuple[int, int], deque] = {(h, tid): deque()
                                             for h in horizons for tid in range(64)}
    pred_err = defaultdict(list)
    hold_err = defaultdict(list)
    ts = 1000.0
    i = 0
    for _ in range(int(args.seconds / DT)):
        scene.step(DT)
        ts += DT
        i += 1
        res = pipe.step(scene.render(), ts)
        actual = {t.id: (t.det.cx, t.det.cy) for t in res.tracks}
        # 1) 先结算到期的那批
        for h in horizons:
            for tid, q in list(pending.items()):
                if tid[0] != h or tid[1] >= 64:
                    continue
                if not q:
                    continue
                fi, px, py, bx, by = q[0]
                if i - fi < h:
                    continue
                q.popleft()
                a = actual.get(tid[1])
                if a is None:
                    continue
                pred_err[h].append(((px - a[0]) ** 2 + (py - a[1]) ** 2) ** 0.5)
                hold_err[h].append(((bx - a[0]) ** 2 + (by - a[1]) ** 2) ** 0.5)
        # 2) 用当前帧的信息做预测，排队
        for t in res.tracks:
            for h in horizons:
                px, py, *_ = pipe.predictor.predict(t, h * DT * 1000.0)
                q = pending[(h, t.id)]
                if len(q) > 8:
                    q.popleft()
                q.append((i, px, py, t.det.cx, t.det.cy))
    pipe.stop()

    print(f"{'horizon':>10} {'pred_err(px)':>13} {'hold_err(px)':>13} {'gain%':>7} {'n':>7}")
    gains = []
    for h in horizons:
        p, q = pred_err[h], hold_err[h]
        if not p:
            continue
        pm, qm = statistics.fmean(p), statistics.fmean(q)
        gains.append((qm - pm) / max(qm, 1e-6) * 100)
        print(f"{h * DT * 1000:8.1f}ms {pm:13.2f} {qm:13.2f} "
              f"{(qm - pm) / max(qm, 1e-6) * 100:6.1f}% {len(p):7d}")
    ok = bool(gains) and statistics.fmean(gains) > 5.0
    print("\nRESULT:", "PASS（预测确实降低了落点误差）" if ok else "CHECK（预测收益不足）")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
