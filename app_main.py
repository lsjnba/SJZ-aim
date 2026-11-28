"""三角洲 · 视觉瞄准后端（界面）。

启动：
    python app_main.py                 # 用 configs/config.yaml
    python app_main.py --selftest 5    # 无界面自检

日常请双击「启动全部.command」：一个窗口里同时起采集桥和本界面。
"""
from __future__ import annotations

import argparse
import sys
import time
import json
from pathlib import Path

import cv2
import numpy as np

from src import ads as ads_mod
from src import config as cfg_mod
from src import humanize as hum_mod
from src import models as models_mod
from src import overlay
from src import weapons
from src import perm
from src.games import ROOT, load_games
from src.model_catalog import confirm_roles
from src.ranking import format_features
from src.pipeline import AimPipeline

try:
    from PySide6.QtCore import Qt, QTimer, QProcess
    from PySide6.QtGui import QFont, QGuiApplication, QImage, QPixmap
    from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
                                   QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                                   QMainWindow, QPushButton, QScrollArea, QSlider,
                                   QTextEdit, QVBoxLayout, QWidget, QFileDialog, QDialog,
                                   QDialogButtonBox, QTableWidget, QTableWidgetItem, QHeaderView)
    QT_OK = True
except Exception:  # pragma: no cover
    QT_OK = False

# ---------------------------------------------------------------- 中文映射
CAPTURE_CN = {
    "bridge": "采集桥（推荐）",
    "mock": "模拟画面（不接硬件）",
    "uvc": "采集卡直连（需权限）",
    "replay": "录像回放",
    "dxcam": "窗口抓取（仅 Windows）",
}
CAPTURE_EN = {v: k for k, v in CAPTURE_CN.items()}
DETECT_CN = {"onnx": "真实模型", "mock": "模拟检测", "yolo": "传统格式模型"}
DETECT_EN = {v: k for k, v in DETECT_CN.items()}
LAYOUT_CN = {"e2e": "端到端格式", "v8": "标准格式", "v5": "旧版格式"}
PART_CN = {"head": "头部", "chest": "胸部", "body": "身体", "auto": "自动"}
ZOOM_CHOICES = [("自动判断", ""), ("腰射", "hip"), ("开镜", "ads"),
                ("2 倍镜", "scope2"), ("4 倍镜", "scope4")]
PROFILE_CHOICES = [("conservative", "保守"), ("balanced", "均衡"),
                   ("aggressive", "激进")]
PROFILE_CN = dict(PROFILE_CHOICES)

SLIDERS = [
    ("置信度阈值", "detect.onnx.conf", 0.05, 0.9, 0.01, 2,
     "模型多确信才算一个目标。调低=更容易框到但也更容易框错"),
    ("搜索范围（像素半径）", "aim.fov_px", 60, 700, 10, 0,
     "只在准星周围这个半径内选靶。越小越专注，越大越容易换靶"),
    ("死区（像素）", "aim.deadzone_px", 0.0, 12.0, 0.5, 1,
     "误差小于这个值就不动，用来吃掉框的抖动"),
    ("换靶粘滞（像素）", "aim.stickiness_px", 0, 200, 5, 0,
     "新目标要比当前目标近这么多才换，防止来回跳"),
    ("腰射每步上限（像素）", "humanize.max_step_hip", 4, 80, 1, 0,
     "一次修正最多移动多少像素，越小越平滑"),
    ("开镜每步上限（像素）", "humanize.max_step_ads", 4, 120, 1, 0,
     "同上，开镜状态用"),
    ("腰射跟枪速度", "humanize.ease_hip", 0.05, 1.0, 0.01, 2,
     "每帧吃掉误差的比例，越大越跟手、越容易过冲"),
    ("开镜跟枪速度", "humanize.ease_ads", 0.05, 1.0, 0.01, 2,
     "同上，开镜状态用"),
    ("反应延迟中位数（秒）", "humanize.reaction_mu", 0.05, 0.6, 0.01, 2,
     "从发现目标到开始修正的时间，按对数正态分布随机"),
    ("瞄准部位纵向比例", "aim.part.aim_y_ratio_body", 0.0, 0.9, 0.01, 2,
     "从框顶往下多少比例作为瞄准点，0.15 ≈ 上胸"),
    ("鼠标 DPI", "aim.sens.dpi", 400, 6400, 100, 0,
     "鼠标硬件 DPI，灵敏度换算要用"),
    ("腰射 cm/360", "aim.sens.cm360_hip", 8, 80, 0.5, 1,
     "鼠标移动多少厘米转一整圈，游戏里实测"),
]


# 哪些参数已经在真实对局素材上验证过（key=配置路径）
MEASURED = {
    "detect.onnx.conf": "0.20 / 0.25 / 0.30 / 0.35 / 0.45 五档选靶结果完全一致，"
                        "因为框的置信中位是 0.84 —— 保持 0.30 即可",
    "aim.fov_px": "300 已覆盖全部可框目标（340 无增益）；260 更保守但锁定率从 18.9% 掉到 10%",
    "humanize.reaction_mu": "档位预设会覆盖此值（保守 0.26 / 均衡 0.24 / 激进 0.20），改档位即可",
}
PENDING_NOTE = "尚未用实战素材验证，属于默认值"


class MainWindow(QMainWindow):
    def __init__(self, cfg, auto_start: bool = True):
        super().__init__()
        self.cfg = cfg
        self.pipe: AimPipeline | None = None
        self.fallback_note = ""
        self._log_tick = 0
        self._preview_age = 0.0
        self.setWindowTitle("视觉控制台 · 多游戏模型库")
        self._import_process = None
        self.setStyleSheet("""
            QWidget { background:#101725; color:#e1e8f2; font-size:12px; }
            QGroupBox { border:1px solid #30425a; border-radius:9px; margin-top:14px; padding:12px 8px 6px; font-weight:600; }
            QGroupBox::title { subcontrol-origin:margin; left:12px; color:#79d9c4; }
            QPushButton { background:#22344c; border:1px solid #385473; border-radius:6px; padding:7px; }
            QPushButton:hover { background:#304d68; }
            QPushButton:disabled { color:#708096; background:#172131; }
            QComboBox,QDoubleSpinBox,QTextEdit { background:#152235; border:1px solid #30455f; padding:4px; border-radius:4px; }
            QComboBox QAbstractItemView { background:#152235; selection-background-color:#2a5b5a; }
            QScrollArea { border:0; }
            QSlider::groove:horizontal { height:4px; background:#30445c; }
            QSlider::sub-page:horizontal { background:#65d5be; }
            QSlider::handle:horizontal { width:13px; margin:-5px 0; border-radius:6px; background:#95e9d7; }
        """)

        # ---- 窗口自适应：不要超出屏幕 ----
        screen = QGuiApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else None
        max_w = int(avail.width() * 0.96) if avail else 1440
        max_h = int(avail.height() * 0.94) if avail else 900
        self.resize(min(1460, max_w), min(940, max_h))

        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        self.setCentralWidget(central)

        # ---- 左：预览 ----
        left = QVBoxLayout()
        self.view = QLabel("正在启动…")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setStyleSheet("background:#101010;color:#888")
        self.view.setMinimumSize(480, 270)
        left.addWidget(self.view, 1)
        self.status = QLabel("—")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("font-size:12px")
        left.addWidget(self.status)
        root.addLayout(left, 3)

        # ---- 右：控制 ----
        panel = QVBoxLayout()
        panel.setSpacing(6)

        run_box = QGroupBox("运行")
        rf = QFormLayout(run_box)
        self.cb_capture = QComboBox()
        for k in ("bridge", "mock", "uvc", "replay", "dxcam"):
            self.cb_capture.addItem(CAPTURE_CN[k], k)
        self._select_by_data(self.cb_capture,
                             cfg.get_path("capture.backend", "bridge"))
        self.cb_detect = QComboBox()
        for k in ("onnx", "mock", "yolo"):
            self.cb_detect.addItem(DETECT_CN[k], k)
        self._select_by_data(self.cb_detect, cfg.get_path("detect.backend", "onnx"))

        self.registry = models_mod.load(cfg.get_path("detect.registry",
                                                     "models/registry.yaml"))
        self.cb_model = QComboBox()
        self.cb_game = QComboBox()
        for game in load_games():
            count = len(self.registry.for_game(game.id))
            self.cb_game.addItem(f"{game.name} · {count} 个模型" + (" · 待导入" if count == 0 else ""), game.id)
        self._select_by_data(self.cb_game, cfg.get_path("game.id", "delta_force"))
        self.lbl_game = QLabel()
        self.lbl_game.setWordWrap(True)
        self.lbl_game.setStyleSheet("color:#a4b8cc;font-size:11px")
        rf.addRow("游戏分类", self.cb_game)
        rf.addRow(self.lbl_game)
        self.refresh_models()

        rf.addRow("画面来源", self.cb_capture)
        rf.addRow("检测方式", self.cb_detect)
        rf.addRow("所属模型", self.cb_model)

        row1 = QHBoxLayout()
        self.btn_apply_model = QPushButton("应用模型")
        self.btn_export_cfg = QPushButton("导出该模型配置")
        self.btn_apply_model.clicked.connect(self.apply_model)
        self.btn_export_cfg.clicked.connect(self.export_model_cfg)
        row1.addWidget(self.btn_apply_model)
        row1.addWidget(self.btn_export_cfg)
        rf.addRow(row1)
        row_import = QHBoxLayout()
        self.btn_import = QPushButton("导入 ONNX 模型")
        self.btn_roles = QPushButton("确认类别映射")
        self.btn_import.clicked.connect(self.import_model_dialog)
        self.btn_roles.clicked.connect(self.edit_model_roles)
        row_import.addWidget(self.btn_import)
        row_import.addWidget(self.btn_roles)
        rf.addRow(row_import)
        self.btn_rankings = QPushButton("查看分游戏排行榜 / 体检结果")
        self.btn_rankings.clicked.connect(self.show_rankings)
        rf.addRow(self.btn_rankings)
        self.btn_save_cfg = QPushButton("保存当前游戏与参数")
        self.btn_save_cfg.clicked.connect(self.save_configuration)
        rf.addRow(self.btn_save_cfg)

        row2 = QHBoxLayout()
        self.btn_start = QPushButton("启动")
        self.btn_stop = QPushButton("停止")
        self.btn_pause = QPushButton("暂停 / 继续")
        self.btn_start.clicked.connect(self.start_pipe)
        self.btn_stop.clicked.connect(self.stop_pipe)
        self.btn_pause.clicked.connect(self.toggle_pause)
        for b in (self.btn_start, self.btn_stop, self.btn_pause):
            row2.addWidget(b)
        rf.addRow(row2)

        self.btn_perm = QPushButton("检查采集卡与权限")
        self.btn_perm.clicked.connect(self.check_capture)
        rf.addRow(self.btn_perm)

        self.chk_sim = QCheckBox("模拟按住触发键（没有全局热键时用）")
        self.chk_trigger = QCheckBox("启用自动开火（triggerbot）")
        self.chk_recoil = QCheckBox("启用后坐力补偿")
        self.chk_trigger.setChecked(bool(cfg.get_path("trigger.enable", False)))
        self.chk_recoil.setChecked(bool(cfg.get_path("recoil.enable", False)))
        self.chk_trigger.toggled.connect(self.toggle_trigger)
        self.chk_recoil.toggled.connect(self.toggle_recoil)
        rf.addRow(self.chk_sim)
        rf.addRow(self.chk_trigger)
        rf.addRow(self.chk_recoil)
        panel.addWidget(run_box)

        # ---- 行为档位 ----
        beh_box = QGroupBox("武器方案 / 行为档位")
        bf = QFormLayout(beh_box)
        self.lbl_modes = QLabel(weapons.summary())
        self.lbl_modes.setWordWrap(True)
        self.lbl_modes.setStyleSheet("color:#a4b8cc;font-size:11px")
        bf.addRow("两种模式", self.lbl_modes)
        row_sim = QHBoxLayout()
        self.cb_sim_mode = QComboBox()
        self.cb_sim_mode.addItem("步枪", "rifle")
        self.cb_sim_mode.addItem("狙击", "sniper")
        row_sim.addWidget(QLabel("模拟模式（无热键时）"))
        row_sim.addWidget(self.cb_sim_mode)
        self.cb_sim_mode.currentIndexChanged.connect(self.change_sim_mode)
        bf.addRow(row_sim)

        self.cb_profile = QComboBox()
        for key, cn in PROFILE_CHOICES:
            self.cb_profile.addItem(cn, key)
        self._select_by_data(self.cb_profile,
                             cfg.get_path("humanize.profile", "conservative"))
        self.cb_profile.currentIndexChanged.connect(self.apply_profile)
        bf.addRow("档位", self.cb_profile)
        self.lbl_profile = QLabel("")
        self.lbl_profile.setWordWrap(True)
        self.lbl_profile.setStyleSheet("color:#a4b8cc;font-size:11px")
        bf.addRow(self.lbl_profile)

        self.cb_zoom = QComboBox()
        for cn, val in ZOOM_CHOICES:
            self.cb_zoom.addItem(cn, val)
        self._select_by_data(self.cb_zoom, cfg.get_path("ads.force_zoom", "") or "")
        self.cb_zoom.currentIndexChanged.connect(self.apply_zoom_force)
        bf.addRow("开镜档位", self.cb_zoom)
        panel.addWidget(beh_box)

        # ---- 状态（放在参数前面，保证一屏可见） ----
        info_box = QGroupBox("状态")
        ib = QVBoxLayout(info_box)
        self.lbl_info = QLabel("—")
        self.lbl_info.setStyleSheet("font-size:11px")
        self.lbl_info.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        ib.addWidget(self.lbl_info)
        legend = QLabel(
            "名词说明：\n"
            "· 端到端延迟＝帧龄＋推理＋选靶＋行为＋下发＋游戏一帧（不含采集卡内部处理）\n"
            "· 修正次数＝每秒真正发出多少次鼠标修正，受行为档位上限约束\n"
            "· 处理速度＝每秒能处理多少帧，由模型推理速度决定\n"
            "· 帧龄＝这一帧采到后放了多久才轮到处理\n"
            "· 死区＝误差小于它就不动，用来吃掉框抖动；迟滞＝进/出用不同阈值\n"
            "· 拉枪限速＝每秒最多移动多少像素，越低越像人、越慢\n"
            "· 灵敏度（计数/像素）＝屏幕上移动 1 像素需要鼠标发多少个计数"
        )
        legend.setWordWrap(True)
        legend.setStyleSheet("color:#91a6c0;font-size:10px")
        ib.addWidget(legend)
        panel.addWidget(info_box, 1)

        # ---- 参数 ----
        tune_box = QGroupBox("参数　（✔ 已实测＝用你的对局素材验证过；○ 待验证＝仍是默认值）")
        tf = QFormLayout(tune_box)
        self.sliders: dict[str, tuple[QSlider, QDoubleSpinBox]] = {}
        for name, path, lo, hi, step, dp, tip in SLIDERS:
            row = QHBoxLayout()
            sl = QSlider(Qt.Horizontal)
            sl.setRange(0, 1000)
            val = float(cfg.get_path(path, lo))
            sl.setValue(self._to_slider(val, lo, hi))
            spin = QDoubleSpinBox()
            spin.setDecimals(dp)
            spin.setRange(lo, hi)
            spin.setSingleStep(step)
            spin.setValue(val)
            spin.setToolTip(tip)
            sl.setToolTip(tip)
            row.addWidget(sl, 1)
            row.addWidget(spin)
            measured = MEASURED.get(path)
            mark = "✔ 已实测" if measured else "○ 待验证"
            lbl = QLabel(f"{name}   {mark}")
            lbl.setStyleSheet("font-size:12px")
            spin.setToolTip((tip + "\n\n" +
                             ("实测结论：" + measured if measured else
                              PENDING_NOTE + "；想验证需要一段你的对局录像")))
            sl.setToolTip(spin.toolTip())
            lbl.setToolTip(spin.toolTip())
            tf.addRow(lbl, row)
            self.sliders[path] = (sl, spin)
            sl.valueChanged.connect(lambda v, p=path, l=lo, h=hi: self._on_slider(p, v, l, h))
            spin.valueChanged.connect(lambda v, p=path: self._apply(p, float(v)))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(tune_box)
        panel.addWidget(scroll, 1)

        # ---- 模型说明 ----
        model_box = QGroupBox("模型说明（类别表 / 成绩 / 本机延迟）")
        ml = QVBoxLayout(model_box)
        self.txt_model = QTextEdit()
        self.txt_model.setReadOnly(True)
        self.txt_model.setStyleSheet("font-size:11px")
        self.txt_model.setMinimumHeight(150)
        ml.addWidget(self.txt_model)
        self.chk_notes = QCheckBox("显示榜单原始说明全文")
        self.chk_notes.toggled.connect(lambda _: self.show_model())
        ml.addWidget(self.chk_notes)
        panel.addWidget(model_box, 2)

        right = QWidget()
        right.setLayout(panel)
        right.setMaximumWidth(520)
        scroll_right = QScrollArea()
        scroll_right.setWidgetResizable(True)
        scroll_right.setWidget(right)
        root.addWidget(scroll_right, 2)

        self.cb_model.currentIndexChanged.connect(lambda _: self.show_model())
        self.cb_game.currentIndexChanged.connect(self.change_game)
        self.show_model()
        self._update_profile_label()


        self.timer = QTimer(self)
        self.timer.timeout.connect(self.on_tick)
        self.timer.start(16)
        if auto_start:
            QTimer.singleShot(300, self.start_pipe)

    # ------------------------------------------------------------ 工具
    @staticmethod
    def _select_by_data(combo: QComboBox, data) -> None:
        for i in range(combo.count()):
            if combo.itemData(i) == data:
                combo.setCurrentIndex(i)
                return

    @staticmethod
    def _to_slider(v: float, lo: float, hi: float) -> int:
        return int(round((v - lo) / max(hi - lo, 1e-9) * 1000))

    @staticmethod
    def _from_slider(v: int, lo: float, hi: float) -> float:
        return lo + (hi - lo) * v / 1000.0

    def _on_slider(self, path: str, v: int, lo: float, hi: float) -> None:
        val = self._from_slider(v, lo, hi)
        _sl, spin = self.sliders[path]
        spin.blockSignals(True)
        spin.setValue(val)
        spin.blockSignals(False)
        self._apply(path, val)

    def _apply(self, path: str, val: float) -> None:
        self.cfg.set_path(path, val)
        if path in self.sliders:
            sl, _spin = self.sliders[path]
            row = next(row for row in SLIDERS if row[1] == path)
            sl.blockSignals(True)
            sl.setValue(self._to_slider(val, row[2], row[3]))
            sl.blockSignals(False)
        p = self.pipe
        if p is None:
            return
        try:
            if path == "detect.onnx.conf":
                p.detector.conf = float(val)
            elif path == "aim.fov_px":
                p.selector.fov_px = float(val)
            elif path == "aim.deadzone_px":
                p.selector.deadzone = float(val)
                p.humanizer.dz_exit = float(val)
            elif path == "aim.stickiness_px":
                p.selector.stickiness = float(val)
            elif path == "humanize.max_step_hip":
                p.humanizer.max_step["hip"] = float(val)
            elif path == "humanize.max_step_ads":
                p.humanizer.max_step["ads"] = float(val)
            elif path == "humanize.ease_hip":
                p.humanizer.ease["hip"] = float(val)
            elif path == "humanize.ease_ads":
                p.humanizer.ease["ads"] = float(val)
            elif path == "humanize.reaction_mu":
                p.humanizer.mu = float(val)
            elif path == "aim.part.aim_y_ratio_body":
                p.selector.aim_y_ratio_body = float(val)
            elif path in ("aim.sens.dpi", "aim.sens.cm360_hip"):
                p.sens.dpi = float(self.cfg.get_path("aim.sens.dpi", 800))
                p.sens.cm360 = float(self.cfg.get_path("aim.sens.cm360_hip", 26.9))
        except Exception:
            pass

    # ------------------------------------------------------------ 档位
    def _update_profile_label(self) -> None:
        key = self.cb_profile.currentData()
        p = hum_mod.PROFILES.get(key) or {}
        self.lbl_profile.setText(p.get("desc", ""))
        st = hum_mod.PROFILES.get(key) or {}
        if st:
            self.lbl_profile.setText(
                f"{p.get('desc', '')}\n当前：死区 {st['dz_exit']:g}/{st['dz_enter']:g}像素，"
                f"修正上限 {st['max_per_s']} 次/秒，拉枪限速 {st['max_speed_px_s']:.0f} 像素/秒")

    def apply_profile(self) -> None:
        key = self.cb_profile.currentData()
        self.cfg.set_path("humanize.profile", key)
        if self.pipe is not None:
            self.pipe.set_profile(key)
        self._update_profile_label()
        self.status.setText(f"行为档位：{self.cb_profile.currentText()}")

    def apply_zoom_force(self) -> None:
        val = self.cb_zoom.currentData() or None
        ads_mod.FORCE_ZOOM = val
        self.cfg.set_path("ads.force_zoom", val)
        self.status.setText(f"开镜档位：{self.cb_zoom.currentText()}")

    # ------------------------------------------------------------ 游戏分类 / 模型导入
    def refresh_models(self) -> None:
        game_id = self.cb_game.currentData() or "delta_force"
        current = str(self.cfg.get_path("detect.model_id", "") or "")
        self.cb_model.blockSignals(True)
        self.cb_model.clear()
        models = self.registry.for_game(game_id)
        for model in models:
            status = {"ready": "类别已确认", "needs_mapping": "待确认类别", "needs_metadata": "缺少类别元数据", "needs_decoder": "待适配解码"}.get(model.validation_status, "待体检")
            latency = f"{model.latency_ms:.0f}毫秒" if model.latency_ms else "未测速"
            self.cb_model.addItem(f"{model.id} · {model.name[:20]} · {model.input_size}像素 · {latency} · {status}", model.id)
        if not models:
            self.cb_model.addItem("暂无模型，请先导入此游戏的 ONNX", None)
        self._select_by_data(self.cb_model, current)
        self.cb_model.blockSignals(False)
        self.lbl_game.setText(f"本分类 {len(models)} 个模型。" +
            "只显示当前保留的候选；待评测不代表已完成适配。")
        for index in range(self.cb_game.count()):
            gid = self.cb_game.itemData(index)
            game = next(g for g in load_games() if g.id == gid)
            n = len(self.registry.for_game(gid))
            self.cb_game.setItemText(index, f"{game.name} · {n} 个模型" + (" · 待导入" if not n else ""))

    def change_game(self) -> None:
        self.stop_pipe()
        game_id = self.cb_game.currentData()
        self.cfg.set_path("game.id", game_id)
        self.refresh_models()
        model = self.current_model()
        self.cfg.set_path("detect.model_id", model.id if model else "")
        # A previous game's path must never become an implicit fallback for a new game.
        self.cfg.set_path("detect.onnx.path", model.file if model else "")
        self.show_model()
        self.view.setText("已切换游戏，输出已停止。选择并应用模型后再启动。")
        self.status.setText("游戏切换已停止运行；新分类没有模型时可使用模拟检测预览。")

    def save_configuration(self) -> None:
        model = self.current_model()
        self.cfg.set_path("game.id", self.cb_game.currentData())
        self.cfg.set_path("detect.model_id", model.id if model else "")
        path = self.cfg.save()
        self.status.setText(f"已保存配置：{path}")

    def toggle_trigger(self, checked: bool) -> None:
        self.cfg.set_path("trigger.enable", checked)
        if self.pipe is not None and not checked:
            self.pipe._firing = False
            self.pipe._settle = 0
            self.pipe.output.click(False)

    def toggle_recoil(self, checked: bool) -> None:
        self.cfg.set_path("recoil.enable", checked)

    def change_sim_mode(self) -> None:
        if self.pipe is not None:
            self.pipe.keys.sim_mode = self.cb_sim_mode.currentData() or "rifle"

    def show_rankings(self) -> None:
        path = ROOT / "models/rankings.json"
        if not path.exists():
            self.status.setText("排行榜尚未生成，请先执行模型体检")
            return
        doc = json.loads(path.read_text(encoding="utf-8"))
        game_id = self.cb_game.currentData()
        game = next((g for g in doc["games"] if g["game_id"] == game_id), None)
        dialog = QDialog(self)
        dialog.setWindowTitle("分游戏模型排行榜 · 精度待评测")
        dialog.resize(1120, 620)
        layout = QVBoxLayout(dialog)
        note = QLabel("当前只有合成输入测速：候选序不是实战强度。精度/召回率/综合分均待人工标注；功能来源见各模型说明。")
        note.setWordWrap(True)
        layout.addWidget(note)
        combo = QComboBox()
        for item in doc["games"]:
            combo.addItem(item["name"], item["game_id"])
        self._select_by_data(combo, game_id)
        layout.addWidget(combo)
        table = QTableWidget()
        table.setColumnCount(7)
        table.setHorizontalHeaderLabels(["候选序", "模型", "推理p50", "推理p95", "综合分", "精度", "特殊功能 / 来源"])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(table, 1)
        info = QLabel()
        info.setWordWrap(True)
        layout.addWidget(info)
        def refresh():
            item = next(g for g in doc["games"] if g["game_id"] == combo.currentData())
            rows = item["retained"]
            table.setRowCount(len(rows))
            for row, model in enumerate(rows):
                features = format_features(model.get("features", []))
                values = [str(model["candidate_rank"]), model["name"], str(model.get("p50_ms", "—")) + "ms", str(model.get("p95_ms", "—")) + "ms", "待标注", "待标注", features]
                for col, text in enumerate(values):
                    cell = QTableWidgetItem(text)
                    cell.setFlags(cell.flags() & ~Qt.ItemIsEditable)
                    table.setItem(row, col, cell)
            info.setText(f"{item['name']}：{item['unique_models']} 个去重模型，保留 {len(rows)} 个候选，其余已归档。排序口径：{item['selection_basis']}。不按广告和类别数量加分。")
        combo.currentIndexChanged.connect(refresh)
        refresh()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText("关闭")
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    def import_model_dialog(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "导入当前游戏的 ONNX 模型", "", "ONNX 模型 (*.onnx)")
        if filename:
            self.start_model_import(filename)

    def start_model_import(self, filename: str) -> None:
        if self._import_process is not None:
            return
        self.stop_pipe()
        process = QProcess(self)
        self._import_process = process
        self.btn_import.setEnabled(False)
        self.cb_game.setEnabled(False)
        self.status.setText("正在后台检查模型元数据并复制，请稍候；不会进行训练或输出。")
        process.setWorkingDirectory(str(ROOT))
        process.finished.connect(self.finish_model_import)
        process.errorOccurred.connect(self.import_process_error)
        process.start(sys.executable, [str(ROOT / "tools/model_catalog.py"),
            "--registry", str(Path(self.cfg.get_path("detect.registry", "models/registry.yaml")).resolve()),
            "import", "--game", self.cb_game.currentData(), "--file", filename])

    def import_process_error(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self.status.setText("无法启动导入进程：" + self._import_process.errorString())
            self._finish_import_cleanup()

    def _finish_import_cleanup(self) -> None:
        process = self._import_process
        self._import_process = None
        self.btn_import.setEnabled(True)
        self.cb_game.setEnabled(True)
        if process is not None:
            process.deleteLater()

    def finish_model_import(self, code, _status) -> None:
        process = self._import_process
        if process is None:
            return
        stdout = bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace")
        stderr = bytes(process.readAllStandardError()).decode("utf-8", errors="replace")
        try:
            if code:
                self.status.setText("导入失败：" + (stderr or stdout)[-1000:])
                return
            result = json.loads(stdout)
            self.registry = models_mod.load(self.cfg.get_path("detect.registry", "models/registry.yaml"))
            self.refresh_models()
            self._select_by_data(self.cb_model, result["id"])
            self.show_model()
            self.status.setText("模型已归入所选游戏。请确认类别映射；尚未进行该游戏精度和灵敏度验证。")
        except (ValueError, KeyError) as exc:
            self.status.setText(f"导入结果读取失败：{exc}")
        finally:
            self._finish_import_cleanup()

    def edit_model_roles(self) -> None:
        model = self.current_model()
        if model is None:
            self.status.setText("请先导入当前游戏的模型")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("确认模型类别角色")
        dialog.resize(620, 450)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("逐项确认模型真实语义。未知类别不能用于运行；不要照搬其他游戏的编号。"))
        rows = model.table_rows()
        table = QTableWidget(len(rows), 3)
        table.setHorizontalHeaderLabels(["类 ID", "模型原始名称", "语义角色"])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        combos = []
        for index, row in enumerate(rows):
            for col, text in enumerate([str(row.id), row.raw]):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                table.setItem(index, col, item)
            combo = QComboBox()
            for role, text in models_mod.ROLE_CN.items():
                combo.addItem(text, role)
            self._select_by_data(combo, row.role)
            table.setCellWidget(index, 2, combo)
            combos.append(combo)
        layout.addWidget(table)
        e2e = QCheckBox("已确认端到端输出字段为 x1,y1,x2,y2,置信度,类别")
        e2e.setVisible(model.layout == "e2e")
        layout.addWidget(e2e)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("确认并保存")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            self.stop_pipe()
            confirm_roles(model.id, self.cb_game.currentData(),
                {row.id: combo.currentData() for row, combo in zip(rows, combos)},
                registry=self.cfg.get_path("detect.registry", "models/registry.yaml"),
                confirm_e2e=e2e.isChecked())
            self.registry = models_mod.load(self.cfg.get_path("detect.registry", "models/registry.yaml"))
            self.refresh_models()
            self._select_by_data(self.cb_model, model.id)
            self.show_model()
            self.status.setText("类别已确认保存；实际游戏适配仍需录像与标定验证。")
        except Exception as exc:
            self.status.setText(f"类别映射未保存：{exc}")

    # ------------------------------------------------------------ 模型
    def current_model(self):
        mid = self.cb_model.currentData()
        return self.registry.get(str(mid), game_id=self.cb_game.currentData()) if mid is not None else None

    def show_model(self) -> None:
        m = self.current_model()
        if m is None:
            self.txt_model.setPlainText("当前游戏尚无模型。\n请导入该游戏的 ONNX 模型，再逐项确认类别角色。\n其他游戏的模型不会自动混入此分类。")
            self.btn_apply_model.setEnabled(False)
            self.btn_roles.setEnabled(False)
            return
        self.btn_apply_model.setEnabled(m.validation_status == "ready" and m.available and not m.archived)
        self.btn_roles.setEnabled(bool(m.class_table))
        head = ""
        fast = [x for x in self.registry.recommend(15.0, self.cb_game.currentData()) if x.latency_ms][:3]
        if fast:
            head = "15 毫秒内候选（不代表精度）：" + " ｜ ".join(
                f"{x.name[:14]} {x.latency_ms:.1f}毫秒" for x in fast) + "\n\n"
        text = m.describe(with_notes=self.chk_notes.isChecked())
        try:
            if self.pipe is not None:
                rows = ["", "—— 当前灵敏度表（按倍镜）——"]
                zn = {"hip": "腰射", "ads": "开镜", "scope2": "2倍镜",
                      "scope4": "4倍镜", "scope6": "6倍镜"}
                for r in self.pipe.sens.table():
                    rows.append(f"{zn.get(r['zoom'], r['zoom'])}：视角 {r['fov']:.0f}°，"
                                f"倍率 {r['mult']:.2f} → {r['counts_per_px']:.3f} 计数/像素")
                text += "\n".join(rows)
        except Exception:
            pass
        text = (text.replace("F0.5", "综合评分 F0.5")
                    .replace("conf", "置信度")
                    .replace("classes", "参与选靶的类")
                    .replace("exclude_classes", "排除的类"))
        self.txt_model.setPlainText(head + text)

    def apply_model(self) -> None:
        m = self.current_model()
        if m is None:
            return
        if m.validation_status != "ready":
            self.status.setText("模型类别角色未确认，禁止应用")
            return
        self.cfg.set_path("game.id", self.cb_game.currentData())
        self.cfg.set_path("detect.model_id", m.id)
        self.cfg.set_path("detect.backend", "onnx")
        self._select_by_data(self.cb_detect, "onnx")
        self.status.setText(f"已选用：第{m.rank}名 {m.name}")
        if self.pipe is not None:
            self.start_pipe()

    def export_model_cfg(self) -> None:
        m = self.current_model()
        if m is None:
            return
        import yaml as _yaml
        from pathlib import Path as _P
        out = _P("configs") / f"model_{m.id.replace(':', '_')}.yaml"
        out.parent.mkdir(exist_ok=True)
        out.write_text(_yaml.safe_dump(
            {"game": {"id": m.game_id},
             "detect": {"model_id": m.id, "model": m.detect_override()},
             "model_meta": {"rank": m.rank, "name": m.name, "f05": m.f05,
                            "class_table": m.class_table, "warnings": m.warnings}},
            allow_unicode=True, sort_keys=False), encoding="utf-8")
        self.status.setText(f"已导出 {out}")

    # ------------------------------------------------------------ 采集
    def check_capture(self) -> None:
        st = perm.camera_status()
        if st["authorized"]:
            lines = ["可用画面设备："]
            for d in st["devices"]:
                lines.append(f"  第 {d['index']} 号：{d['w']}x{d['h']} @{d['fps']}帧")
            lines.append("\n如果采集桥没在跑：双击「启动全部.command」")
            self.txt_model.setPlainText("\n".join(lines))
        else:
            self.txt_model.setPlainText(
                "❌ 当前进程没有相机权限\n\n" + st["hint"] +
                "\n\n正确的用法是双击「启动全部.command」——采集跑在终端里，那里有权限。")

    # ------------------------------------------------------------ 运行
    def start_pipe(self) -> None:
        self.stop_pipe()
        cap_key = self.cb_capture.currentData()
        det_key = self.cb_detect.currentData()
        self.cfg.set_path("capture.backend", cap_key)
        self.cfg.set_path("detect.backend", det_key)
        self.cfg.set_path("trigger.enable", self.chk_trigger.isChecked())
        self.cfg.set_path("recoil.enable", self.chk_recoil.isChecked())
        self.fallback_note = ""
        if det_key != "mock":
            model = self.current_model()
            if model is None or model.validation_status != "ready":
                self.view.setText("当前游戏没有可用模型，请先导入并确认类别映射；也可手动选择模拟检测。")
                return
            self.cfg.set_path("detect.model_id", model.id)
        try:
            self.pipe = AimPipeline(self.cfg)
            if not self.pipe.output.open():
                raise RuntimeError("输出设备打开失败，已保持停止；请检查端口或改为观察模式")
            self.pipe.keys.sim_hold = self.chk_sim.isChecked()
            self.pipe.keys.sim_mode = self.cb_sim_mode.currentData() or "rifle"
            self.pipe.start()
            self.view.setText("运行中…")
            print(f"[app] 已启动 游戏={self.cb_game.currentData()} 画面={cap_key} 检测={det_key}", flush=True)
        except Exception as exc:
            self.stop_pipe()
            self.view.setText(f"启动失败，输出已停止：{exc}。需要模拟画面时请手动选择，不自动回退。")

    def stop_pipe(self) -> None:
        if self.pipe is not None:
            try:
                self.pipe.stop()
            finally:
                self.pipe = None

    def toggle_pause(self) -> None:
        if self.pipe:
            self.pipe.pause()

    # ------------------------------------------------------------ 刷新
    def on_tick(self) -> None:
        if self.pipe is None:
            return
        self.pipe.keys.sim_hold = self.chk_sim.isChecked()
        snap = self.pipe.snapshot()
        res = self.pipe.result

        frame = None
        try:
            frame = self.pipe.capture.read()
        except Exception:
            frame = None
        src = frame.image if frame is not None else res.frame
        ts = frame.ts if frame is not None else res.ts
        if src is not None:
            self._preview_age = (time.perf_counter() - ts) * 1000.0
            tw = max(self.view.width(), 320)
            th = max(self.view.height(), 180)
            h0, w0 = src.shape[:2]
            scale = min(tw / w0, th / h0)
            if abs(scale - 1.0) > 0.01:
                src = cv2.resize(src, (int(w0 * scale), int(h0 * scale)),
                                 interpolation=cv2.INTER_LINEAR)
            hud = dict(res.hud)
            hud["profile"] = self.cb_profile.currentText()
            img = overlay.draw_debug(src, res.tracks, res.aim, self.pipe._zoom_state,
                                     hud, self.cfg,
                                     names=getattr(self.pipe, "class_names", None),
                                     labels=getattr(self.pipe, "class_labels", None),
                                     scale=scale)
            h, w = img.shape[:2]
            rgb = np.ascontiguousarray(img[:, :, ::-1])
            qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
            self.view.setPixmap(QPixmap.fromImage(qimg))

        lat = snap["latency"]
        cap_stats = None
        try:
            if hasattr(self.pipe.capture, "stats"):
                cap_stats = self.pipe.capture.stats()
        except Exception:
            pass
        bridge_info = ""
        if cap_stats:
            frames = cap_stats.get("shm_frames") or cap_stats.get("bridge_frames")
            tr = cap_stats.get("shm_transit_ms") or cap_stats.get("transit_ms")
            bridge_info = f" ｜ 采集帧数 {frames} ｜ 传输 {tr}毫秒"

        zoom_cn_map = {"hip": "腰射", "ads": "开镜", "scope2": "2倍镜",
                       "scope4": "4倍镜", "scope6": "6倍镜"}
        state_cn_map = {"idle": "待机", "react": "反应中", "flick": "拉枪",
                        "track": "跟枪", "hold": "保持", "cool": "冷却", "wait": "节流"}
        self.status.setText(
            f"{zoom_cn_map.get(snap['zoom'], snap['zoom'])} ｜ "
            f"状态 {state_cn_map.get(snap['state'], snap['state'])} ｜ 目标 {snap['target_id']} "
            f"｜ 误差 {snap['err_px']:.1f}像素 ｜ 下发 {snap['counts']} "
            f"｜ 端到端 {lat['total_ms']:.0f}毫秒 ｜ 修正 {snap.get('emit_rate', 0):.0f}次/秒 "
            f"｜ 处理 {lat['fps']:.0f}帧/秒"
            f"{bridge_info}")
        if snap.get("fault"):
            self.status.setText("故障保护：" + snap["fault"] + "\n" + self.status.text())
        if self.fallback_note:
            self.status.setText(self.fallback_note + "\n" + self.status.text())

        zoom_cn = {"hip": "腰射", "ads": "开镜", "scope2": "2倍镜",
                   "scope4": "4倍镜", "scope6": "6倍镜"}
        state_cn = {"idle": "待机", "react": "反应中", "flick": "拉枪",
                    "track": "跟枪", "hold": "保持", "cool": "冷却", "wait": "节流"}
        rows = [
            f"开镜档位    {zoom_cn.get(snap['zoom'], snap['zoom'])}"
            f"（自动判断置信 {snap['ads_conf']:.2f}）",
            f"行为状态    {state_cn.get(snap['state'], snap['state'])}"
            f"（{'已暂停' if snap['paused'] else '运行中'}，"
            f"触发键{'按下' if snap['armed'] else '未按'}）",
            f"行为档位    {PROFILE_CN.get(snap.get('profile'), snap.get('profile'))}"
            f"（由模式自动设定）",
            f"当前模式    {snap.get('mode_label') or '未按键'}",
            f"锁定目标    #{snap['target_id']} 部位 {PART_CN.get(snap['part'], snap['part'])}",
            f"瞄准误差    {snap['err_px']} 像素",
            f"跟踪目标    {snap['tracks']} 个（本帧检测到 {snap['dets']} 个）",
            f"本帧下发    {snap['counts']} 计数",
            f"已处理帧数  {snap['steps']}",
            "",
            "—— 延迟分解（毫秒）——",
            f"帧龄 {lat['capture']} ｜ 推理 {lat['detect']} ｜ 跟踪 {lat['track']}"
            f" ｜ 选靶 {lat['target']} ｜ 行为 {lat['humanize']} ｜ 下发 {lat['output']}",
            f"端到端估计 {lat['total_ms']} 毫秒",
            f"实际修正 {snap.get('emit_rate', 0):.0f} 次/秒（档位上限 "
            f"{hum_mod.PROFILES[snap.get('profile', 'conservative')]['max_per_s']} 次/秒）",
            f"处理速度 {lat['fps']:.0f} 帧/秒（受模型推理速度限制）",
            "",
            f"—— 输出统计 —— 移动 {snap['output_stats']['moves']} 次，"
            f"计数 ({snap['output_stats']['counts_x']}, "
            f"{snap['output_stats']['counts_y']})，"
            f"错误 {snap['output_stats']['errors']}",
        ]
        self.lbl_info.setText("\n".join(rows))

        self._log_tick += 1
        if self._log_tick % 60 == 0:
            print(f"[app] 帧={snap['steps']} 修正={lat['fps']:.0f}/秒 "
                  f"预览帧龄={self._preview_age:.0f}毫秒 开镜={snap['zoom']} "
                  f"状态={snap['state']} 目标数={snap['tracks']} "
                  f"修正={snap.get('emit_rate', 0):.0f}/秒 处理={lat['fps']:.0f}/秒 "
                  f"推理={lat['detect']:.1f}毫秒 端到端={lat['total_ms']:.1f}毫秒 "
                  f"档位={snap['profile']}", flush=True)

    def closeEvent(self, ev) -> None:  # noqa: N802
        if self._import_process is not None:
            self.status.setText("模型导入正在写入，请等待完成后关闭")
            ev.ignore()
            return
        self.stop_pipe()
        super().closeEvent(ev)


def selftest(cfg, seconds: float) -> int:
    # 自检用固定场景，避免"目标刚好不在视野内"导致结果随机
    if str(cfg.get_path("capture.backend")) == "mock":
        cfg.set_path("capture.mock.spawn_near_center", True)
    pipe = AimPipeline(cfg)
    pipe.output.open()
    pipe.keys.sim_hold = True
    pipe.start()
    t_end = time.perf_counter() + seconds
    zoom_hist: dict[str, int] = {}
    states: dict[str, int] = {}
    while time.perf_counter() < t_end:
        time.sleep(0.05)
        s = pipe.snapshot()
        zoom_hist[s["zoom"]] = zoom_hist.get(s["zoom"], 0) + 1
        states[s["state"]] = states.get(s["state"], 0) + 1
    pipe.stop()
    s = pipe.snapshot()
    moves = pipe.output.stats.moves
    print("=== 自检 ===")
    print("处理帧数:", s["steps"], "开镜判断:", zoom_hist)
    print("行为状态:", states)
    print("下发次数:", moves, "｜ 修正:", f"{pipe.humanizer.emit_rate:.0f} 次/秒",
          "｜ 量化:", pipe.output.quant_report())
    print("档位:", s["profile"], s.get("profile_stats"))
    q = pipe.output.quant_report()
    # 保守档下发次数少，用"绝对漂移"判断量化是否正常（漂移应 <3 计数）
    ok = s["steps"] > 30 and moves > 5 and q["drift_counts"] < 3.0
    print("结果:", "通过" if ok else "偏弱")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--capture", default=None)
    ap.add_argument("--detect", default=None)
    ap.add_argument("--selftest", type=float, default=0.0)
    args = ap.parse_args()

    cfg = cfg_mod.load(args.config)
    if args.capture:
        cfg.set_path("capture.backend", args.capture)
    if args.detect:
        cfg.set_path("detect.backend", args.detect)

    if args.selftest > 0:
        return selftest(cfg, args.selftest)

    if not QT_OK:
        print("界面组件不可用，用 --selftest 跑无界面模式")
        return 2
    app = QApplication(sys.argv)
    win = MainWindow(cfg)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
