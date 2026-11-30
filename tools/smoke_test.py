"""确定性闭环验证：不靠手感，靠数字调参。

    .venv/bin/python tools/smoke_test.py --seconds 12
    .venv/bin/python tools/smoke_test.py --seconds 12 --item sweep

不用线程、不用真实时钟推进场景：固定 dt=1/120 手工步进，结果可复现。
指标：
  * err 中位数 / p90（稳态跟枪误差，单位：采集像素）
  * 换靶频率（次/秒）：>2 说明反复重置反应延迟，实际表现是"永远不开枪"
  * 状态占比：react 应该 <35%，track 应该占大头
  * 开镜检测准确率 vs 场景真值
  * 子像素量化损失：发出的 counts 折算像素 / 期望像素
"""
from __future__ import annotations

import argparse
import statistics
import time
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as cfg_mod  # noqa: E402
from src.pipeline import AimPipeline  # noqa: E402

DT = 1.0 / 120.0


def run(cfg, seconds: float, predict_on: bool = True, seed: int = 7,
        speed: float = 1.0) -> dict:
    cfg.set_path("predict.enable", predict_on)
    cfg.set_path("trigger.enable", False)
    cfg.set_path("capture.mock.spawn_near_center", True)
    cfg.set_path("capture.mock.speed", speed)
    cfg.set_path("capture.mock.occlusion", 0.0)
    pipe = AimPipeline(cfg)
    pipe.output.open()
    pipe.keys.sim_hold = True
    scene = pipe.capture.scene
    scene.rng = np.random.default_rng(seed)

    ts = time.perf_counter()   # 必须用真实时钟：帧龄 = now - ts
    states, errs, settled = Counter(), [], []
    last_id, switches = None, 0
    zoom_hit = zoom_n = 0
    want_px = 0.0
    t_first = None
    frames = int(seconds / DT)
    for i in range(frames):
        scene.step(DT)
        img = scene.render()
        ts += DT
        res = pipe.step(img, ts)
        states[res.state] += 1
        if res.aim is not None:
            errs.append(res.aim.err_px)
            if last_id is not None and res.aim.track_id != last_id:
                switches += 1
            last_id = res.aim.track_id
            if res.state == "track":
                settled.append(res.aim.err_px)
                if t_first is None and res.aim.err_px < 25:
                    t_first = i * DT
        if res.cmd is not None and res.cmd.active:
            want_px += abs(res.cmd.dx_px) + abs(res.cmd.dy_px)

        zoom_n += 1
        if (res.zoom != "hip") == scene.ads:
            zoom_hit += 1
    pipe.stop()
    n = max(len(errs), 1)
    return {
        "frames": frames,
        "engaged_pct": round(100 * n / frames, 1),
        "switch_per_s": round(switches / seconds, 2),
        "states": dict(states),
        "err_median": round(statistics.median(errs), 2) if errs else None,
        "err_p90": round(float(np.percentile(errs, 90)), 2) if errs else None,
        "track_err_median": round(statistics.median(settled), 2) if settled else None,
        "first_sub25_s": round(t_first, 2) if t_first else None,
        "zoom_acc": round(zoom_hit / max(zoom_n, 1), 3),
        # 量化：累积漂移 / 期望量。理想 >0.99；漂移 >2 counts 说明小数被 int() 吃掉了
        "quant": pipe.output.quant_report(),
        "out": vars(pipe.output.stats),
        "latency": pipe.latency.snapshot(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--item", default="predict", choices=["predict", "sweep"])
    args = ap.parse_args()
    cfg = cfg_mod.load(args.config)
    cfg.set_path("hotkey.backend", "none")
    cfg.set_path("bindings.games." + cfg.get_path("game.id", "delta_force"), {"enable": False, "rules": []})
    cfg.set_path("output.backend", "null")
    cfg.set_path("capture.backend", "mock")
    cfg.set_path("detect.backend", "mock")

    if args.item == "predict":
        # 预测要在"目标会跑"的场景里才测得出来：速度 ×2
        on = run(cfg, args.seconds, True, args.seed, speed=2.0)
        off = run(cfg, args.seconds, False, args.seed, speed=2.0)
        for name, r in (("predict ON", on), ("predict OFF", off)):
            print(f"=== {name} ===")
            for k, v in r.items():
                print(f"  {k}: {v}")
        if on["err_median"] is not None and off["err_median"] is not None:
            print(f"\nprediction gain (off-on): {off['err_median'] - on['err_median']:+.2f} px")
        active = on["states"].get("track", 0) + on["states"].get("flick", 0)
        ok = (on["switch_per_s"] < 2.0 and active > 20
              and (on["track_err_median"] or 99) < 25 and on["zoom_acc"] > 0.8
              and on["quant"]["drift_counts"] < 3.0)
        print("RESULT:", "PASS" if ok else "CHECK")
        return 0 if ok else 1

    # 参数扫：conf / fov / max_step 对稳态误差和锁定率的影响
    print(f"{'conf':>5} {'fov':>5} {'step':>5} {'err_med':>8} {'switch/s':>8} {'track%':>7}")
    for conf in (0.20, 0.30, 0.45):
        for fov in (200, 300, 420):
            for step_px in (18, 26, 38):
                c = cfg_mod.load(args.config)
                c.set_path("capture.backend", "mock")
                c.set_path("detect.backend", "mock")
                c.set_path("detect.onnx.conf", conf)
                c.set_path("aim.fov_px", fov)
                c.set_path("humanize.max_step_hip", step_px)
                r = run(c, args.seconds, True, args.seed)
                tr = 100.0 * r["states"].get("track", 0) / max(r["frames"], 1)
                print(f"{conf:5.2f} {fov:5d} {step_px:5d} {str(r['err_median']):>8} "
                      f"{r['switch_per_s']:8.2f} {tr:7.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
