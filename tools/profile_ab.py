"""档位 A/B：走用户真实的「鼠标规则」路径，比较不同 humanize.profile 的锁定质量。

    .venv/bin/python tools/profile_ab.py --seconds 10

为什么要这么绕：如果只改全局 humanize.profile，武器预设会在进入模式时把它覆盖掉。
用户实际用的是「按键规则」——规则自带参数，按下时才生效。这里就模拟那条路径：
一条 key='f' 的锁定规则，参数里的 humanize.profile 换成待测档位，然后一直按住。

关注数字：
  * 误差中位 / 跟枪误差：越小越锁得住
  * 冷却帧%：旧档位到 1.5 秒强制松手，这个比例越高越像"锁一半突然不动"
  * 待机帧%：死区/残差把人挡在门外
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as cfg_mod  # noqa: E402
from src.bindings import new_rule  # noqa: E402
from src.humanize import PROFILES  # noqa: E402
from src.pipeline import AimPipeline  # noqa: E402

DT = 1.0 / 120.0


class AlwaysPressed:
    def pressed(self, key):
        return key == "f"

    def close(self):
        pass


def measure(name: str, seconds: float, seed: int) -> dict:
    cfg = cfg_mod.load(Path("configs/config.yaml"))
    for key, value in (("capture.backend", "mock"), ("detect.backend", "mock"),
                       ("output.backend", "null"), ("hotkey.backend", "none")):
        cfg.set_path(key, value)
    cfg.set_path("trigger.enable", False)
    cfg.set_path("capture.mock.spawn_near_center", True)
    cfg.set_path("capture.mock.speed", 1.0)
    cfg.set_path("capture.mock.occlusion", 0.0)
    rule = new_rule(cfg)
    rule.update(name=f"{name} 锁定", key="f", action="aim")
    rule["parameters"]["humanize.profile"] = name
    cfg.set_path("bindings.games.delta_force", {"enable": True, "rules": [rule]})

    pipe = AimPipeline(cfg)
    pipe.output.open()
    pipe.keys.provider = AlwaysPressed()
    scene = pipe.capture.scene
    scene.rng = np.random.default_rng(seed)
    ts = time.perf_counter()
    states, errs, settled, moves = Counter(), [], [], 0
    t_first = None
    frames = int(seconds / DT)
    for i in range(frames):
        scene.step(DT)
        ts += DT
        res = pipe.step(scene.render(), ts)
        states[res.state] += 1
        if res.aim is not None:
            errs.append(res.aim.err_px)
            if res.state in ("track", "flick"):
                settled.append(res.aim.err_px)
                if t_first is None and res.aim.err_px < 20:
                    t_first = i * DT
        if res.cmd is not None and res.cmd.active:
            moves += 1
    pipe.stop()
    return {
        "档位": name,
        "误差中位": round(statistics.median(errs), 2) if errs else None,
        "跟枪误差": round(statistics.median(settled), 2) if settled else None,
        "误差p90": round(float(np.percentile(errs, 90)), 2) if errs else None,
        "首次入20px(s)": round(t_first, 2) if t_first is not None else None,
        "冷却帧%": round(100 * states.get("cool", 0) / frames, 1),
        "反应帧%": round(100 * states.get("react", 0) / frames, 1),
        "待机帧%": round(100 * (states.get("hold", 0) + states.get("wait", 0)) / frames, 1),
        "跟枪帧%": round(100 * (states.get("track", 0) + states.get("flick", 0)) / frames, 1),
        "下发次数": moves,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rows = [measure(name, args.seconds, args.seed)
            for name in ("direct", "balanced", "aggressive", "conservative") if name in PROFILES]
    keys = list(rows[0])
    widths = {k: max(len(str(k)), *(len(str(r[k])) for r in rows)) for k in keys}
    print(" | ".join(str(k).ljust(widths[k]) for k in keys))
    print("-+-".join("-" * widths[k] for k in keys))
    for row in rows:
        print(" | ".join(str(row[k]).ljust(widths[k]) for k in keys))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
