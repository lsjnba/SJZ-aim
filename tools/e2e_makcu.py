"""端到端联调（无硬件）：mock 画面 -> 检测 -> 选靶 -> 行为 -> 触发 -> 虚拟 MAKCU。

    .venv/bin/python tools/e2e_makcu.py

验证的是整条链路真的能"发出去"：
  * 开了触发键才会动（按住才生效）
  * triggerbot 判定成立时开火、松开时停火
  * 鼠标移动 / 点击都走 km.move / km.left，且设备确实收到
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config as cfg_mod  # noqa: E402
from src.pipeline import AimPipeline  # noqa: E402
from makcu_selftest import Sim  # noqa: E402


def run(seconds: float = 6.0, hold: bool = True) -> tuple[dict, dict]:
    sim = Sim()
    cfg = cfg_mod.load("configs/config.yaml")
    cfg.set_path("hotkey.backend", "none")
    cfg.set_path("bindings.games." + cfg.get_path("game.id", "delta_force"), {"enable": False, "rules": []})
    cfg.set_path("capture.backend", "mock")
    # 让目标出现在准星附近，否则选靶层会一直判"视野内无目标"
    cfg.set_path("capture.mock.spawn_near_center", True)
    cfg.set_path("detect.backend", "mock")
    cfg.set_path("output.backend", "makcu")
    cfg.set_path("output.makcu.port", sim.path)
    cfg.set_path("output.makcu.baud", 115200)
    cfg.set_path("output.makcu.require_ack", True)
    cfg.set_path("trigger.enable", True)
    cfg.set_path("trigger.radius_px", 8)
    cfg.set_path("trigger.settle_frames", 1)
    cfg.set_path("recoil.enable", True)
    pipe = AimPipeline(cfg)
    pipe.output.open()
    pipe.keys.sim_hold = hold
    pipe.start()
    time.sleep(seconds)
    snap = pipe.snapshot()
    pipe.stop()
    stats = {
        "下发移动": len(sim.moves),
        "点击": len(sim.clicks),
        "开火次数": sum(1 for i, v in enumerate(sim.clicks) if v == 1),
        "非法指令": len(sim.bad),
        "客户端统计": vars(pipe.output.stats),
        "帧数": snap["steps"],
        "修正": snap.get("emit_rate"),
    }
    sim.close()
    return stats, snap


def main() -> int:
    print("== 场景 1：按住触发键 ==")
    a, _ = run(6.0, hold=True)
    for k, v in a.items():
        print(f"  {k}: {v}")

    print("\n== 场景 2：不按触发键（应该一动不动） ==")
    b, _ = run(4.0, hold=False)
    for k, v in b.items():
        print(f"  {k}: {v}")

    ok = (a["下发移动"] > 5 and a["开火次数"] >= 1 and a["非法指令"] == 0
          and b["下发移动"] <= 2 and b["开火次数"] == 0)
    print("\n结果:", "通过（触发键生效、触发/开火链路正确、无输入时不动作）"
          if ok else "有问题，看上面的数字")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
