"""界面离屏快照：无显示器环境也能验证 UI + 叠加层。

    QT_QPA_PLATFORM=offscreen .venv/bin/python tools/ui_snapshot.py

输出 docs/ui.png，同时打印控件数量，证明界面能真正构建并刷新。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

import app_main  # noqa: E402
from src import config as cfg_mod  # noqa: E402


def main() -> int:
    cfg = cfg_mod.load("configs/config.yaml")
    cfg.set_path("capture.backend", "mock")
    cfg.set_path("detect.backend", "mock")
    app = QApplication(sys.argv)
    win = app_main.MainWindow(cfg)
    win.resize(1440, 900)   # 固定尺寸方便截图比对（真实启动会按屏幕自适应）
    win.show()
    win.start_pipe(background=False)
    win.chk_sim.setChecked(True)
    for _ in range(80):          # 让流水线真正跑 1.5s 左右
        app.processEvents()
        win.on_tick()
        time.sleep(0.02)
    snap = win.pipe.snapshot()
    out = Path("docs")
    out.mkdir(exist_ok=True)
    path = out / "ui.png"
    crop = win.grab()
    crop.save(str(path))
    labels = win.findChildren(QLabel)
    print("window:", crop.width(), "x", crop.height())
    print("labels:", len(labels), "sliders:", len(win.sliders))
    print("steps:", snap["steps"], "zoom:", snap["zoom"], "state:", snap["state"],
          "counts:", snap["counts"], "latency:", snap["latency"]["total_ms"], "ms")
    print("saved:", path)
    win.stop_pipe()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
