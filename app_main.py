"""三角洲 · 视觉瞄准后端（界面）。

启动：
    python app_main.py                 # 用 configs/config.yaml
    python app_main.py --selftest 5    # 无界面自检

日常请双击「启动全部.command」：一个窗口里同时起采集桥和本界面。
"""
from __future__ import annotations

import argparse
import os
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
from src.runtime import APP_VERSION
from src.model_catalog import confirm_roles
from src.ranking import format_features
from src.pipeline import AimPipeline

try:
    from PySide6.QtCore import Qt, QTimer, QProcess, QThread, Signal
    from PySide6.QtGui import QFont, QGuiApplication, QImage, QPixmap
    from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
                                   QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                                   QMainWindow, QPushButton, QScrollArea, QSlider,
                                   QTextEdit, QVBoxLayout, QWidget, QFileDialog, QDialog,
                                   QDialogButtonBox, QTableWidget, QTableWidgetItem, QHeaderView,
                                   QTabWidget, QSplitter, QFrame, QInputDialog, QMessageBox)
    from src.ui_widgets import SpaciousComboBox as QComboBox
    QT_OK = True
except Exception:  # pragma: no cover
    QT_OK = False
    QMainWindow = object
    QThread = object
    Signal = lambda *args: None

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
PROFILE_CHOICES = [("direct", "直锁"), ("balanced", "均衡"),
                   ("aggressive", "激进"), ("conservative", "保守")]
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
    ("__隐藏__每步上限（腰射）", "humanize.max_step_hip", 4, 80, 1, 0,
     "一次修正最多移动多少像素，越小越平滑"),
    ("每步上限（像素）", "humanize.max_step_ads", 4, 120, 1, 0,
     "直锁大误差快速捕获；调大更快，贴近后自动小幅修正。实机需校准灵敏度"),
    ("__隐藏__跟枪速度（腰射）", "humanize.ease_hip", 0.05, 1.0, 0.01, 2,
     "直锁：快拉比例52.5%–100%，贴近后阻尼；其他档位为每帧修正比例"),
    ("跟枪速度", "humanize.ease_ads", 0.05, 1.0, 0.01, 2,
     "直锁大误差快速捕获；调大更快，贴近后自动小幅修正。实机需校准灵敏度"),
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


class MakcuConnector(QThread):
    ready = Signal(object, float)
    failed = Signal(str)
    def __init__(self, cfg, parent=None):
        super().__init__(parent)
        import copy
        self.cfg = copy.deepcopy(cfg)
    def run(self):
        from src.makcu_connection import connect_makcu
        try:
            device, ms = connect_makcu(self.cfg)
            self.ready.emit(device, ms)
        except Exception as exc:
            self.failed.emit(str(exc))


class PipelineStarter(QThread):
    ready = Signal(object)
    failed = Signal(str)
    def __init__(self, cfg, sim_hold, sim_mode, parent=None):
        super().__init__(parent)
        import copy
        self.cfg=copy.deepcopy(cfg);self.sim_hold=sim_hold;self.sim_mode=sim_mode
    def run(self):
        pipe=None
        try:
            pipe=AimPipeline(self.cfg)
            if not pipe.output.open():raise RuntimeError("输出设备打开失败，保持停止")
            if pipe.output.backend_name == "makcu":
                from src.makcu_connection import verify_connection
                verify_connection(pipe.output.backend)
            pipe.keys.sim_hold=self.sim_hold;pipe.keys.sim_mode=self.sim_mode
            pipe.prepare();self.ready.emit(pipe)
        except Exception as exc:
            if pipe is not None:
                try:pipe.stop()
                except Exception:pass
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self, cfg, auto_start: bool = True):
        super().__init__()
        self.cfg = cfg
        self.pipe: AimPipeline | None = None
        self.fallback_note = ""
        self._log_tick = 0
        self._preview_age = 0.0
        self._import_process = None
        self._starter = None
        self._cancel_start = False
        self._closing = False
        self._makcu_worker = None
        self._makcu_device = None
        self._makcu_cancel = False
        from src.profiles import ProfileStore
        self.profile_store = ProfileStore()
        self._bridge_process = None
        self._bridge_buffer = b""
        self._bridge_ready = False
        # 用户点一次启动后，采集桥就绪时自动继续，不再让人回来点第二次
        self._pending_start = False
        # 运行时阻止显示器休眠：熄屏会触发 App Nap，把定时器和线程降频，
        # 表现就是"打一会儿变慢/发顿"，不是逻辑坏了。
        self._caffeinate = None
        self._bridge_last_error = ""
        self.setWindowTitle(f"视觉控制台 v{APP_VERSION} · 多游戏模型库")
        self.setMinimumSize(1120, 720)
        self.setStyleSheet("""
            QWidget { background:#101725; color:#e1e8f2; font-size:12px; }
            QLabel { background:transparent; }
            QFrame#toolbar { background:#152031; border:1px solid #2c4059; border-radius:10px; }
            QLabel#brand { color:#e6f4ff; font-size:20px; font-weight:600; }
            QLabel#caption { color:#97adc7; font-size:11px; }
            QGroupBox { border:1px solid #30425a; border-radius:9px; margin-top:12px; padding:18px 12px 12px; font-weight:600; }
            QGroupBox::title { subcontrol-origin:margin; left:14px; color:#79d9c4; }
            QPushButton { background:#22344c; border:1px solid #385473; border-radius:6px; padding:9px 14px; min-height:18px; }
            QPushButton:hover { background:#304d68; }
            QPushButton:disabled { color:#708096; background:#172131; }
            QPushButton#primary { background:#62cfb9; color:#102a27; border-color:#62cfb9; font-weight:600; }
            QPushButton#danger { background:#3a242e; color:#f2b2c1; border-color:#784255; }
            QComboBox { background:#17263a; border:1px solid #3a506c; padding:7px 12px; padding-right:32px; border-radius:6px; }
            QComboBox:hover,QComboBox:focus { border-color:#65c8b4; }
            QComboBox::drop-down { subcontrol-origin:padding; subcontrol-position:top right; width:28px; border-left:1px solid #334a64; }
            QComboBox QAbstractItemView { background:#172333; border:1px solid #49617b; padding:5px; outline:0; }
            QDoubleSpinBox, QLineEdit { background:#17263a; border:1px solid #3a506c; border-radius:6px; padding:7px 9px; min-height:20px; }
            QTextEdit { background:#121d2d; border:1px solid #2f425b; border-radius:7px; padding:12px; font-size:12px; }
            QTabWidget::pane { border:1px solid #2c4059; border-radius:8px; padding:4px; }
            QTabBar::tab { background:#162236; color:#9fb2cb; padding:12px 15px; border:0; margin:0 3px 4px 0; border-radius:6px; }
            QTabBar::tab:selected { color:#84e0cb; background:#203c43; }
            QTabBar::tab:hover { background:#263b50; }
            QSlider::groove:horizontal { height:4px; background:#30445c; border-radius:2px; }
            QSlider::sub-page:horizontal { background:#65d5be; border-radius:2px; }
            QSlider::handle:horizontal { width:14px; margin:-6px 0; border-radius:7px; background:#95e9d7; }
            QSplitter::handle { background:#101725; width:12px; }
            QToolTip { color:#ecf8ff; background:#22364b; border:1px solid #58758d; padding:8px; }
        """)
        screen = QGuiApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else None
        self.resize(min(1520, int(avail.width() * .96)) if avail else 1440,
                    min(960, int(avail.height() * .94)) if avail else 900)
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(14)
        self.setCentralWidget(central)
        self.toolbar = QFrame()
        self.toolbar.setObjectName("toolbar")
        top = QHBoxLayout(self.toolbar)
        top.setContentsMargins(18, 12, 18, 12)
        identity = QVBoxLayout()
        title = QLabel(f"视觉控制台  v{APP_VERSION}")
        title.setObjectName("brand")
        subtitle = QLabel("实时预览 · 独立参数模块")
        subtitle.setObjectName("caption")
        identity.addWidget(title)
        identity.addWidget(subtitle)
        top.addLayout(identity)
        top.addStretch()
        top.addWidget(QLabel("当前游戏"))
        self.registry = models_mod.load(cfg.get_path("detect.registry", "models/registry.yaml"))
        self.cb_game = QComboBox()
        self.cb_game.setMinimumWidth(260)
        for game in load_games():
            count = len(self.registry.for_game(game.id))
            self.cb_game.addItem(f"{game.name} · {count} 个模型", game.id)
        self._select_by_data(self.cb_game, cfg.get_path("game.id", "delta_force"))
        top.addWidget(self.cb_game)
        self.btn_start = QPushButton("启动")
        self.btn_start.setObjectName("primary")
        self.btn_stop = QPushButton("停止")
        self.btn_pause = QPushButton("暂停 / 继续")
        self.btn_emergency = QPushButton("急停")
        self.btn_emergency.setObjectName("danger")
        self.btn_start.clicked.connect(lambda: self.start_pipe())
        self.btn_stop.clicked.connect(self.stop_pipe)
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_emergency.clicked.connect(self.emergency_stop)
        for button in (self.btn_start, self.btn_stop, self.btn_pause, self.btn_emergency):
            top.addWidget(button)
        root.addWidget(self.toolbar)

        splitter = QSplitter(Qt.Horizontal)
        preview = QWidget()
        left = QVBoxLayout(preview)
        left.setContentsMargins(0, 0, 0, 0)
        preview_title = QLabel("实时预览")
        preview_title.setStyleSheet("font-size:15px;font-weight:600;color:#bcd3e6")
        left.addWidget(preview_title)
        self.view = QLabel("请选择来源与模型，或使用模拟画面预览")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setStyleSheet("background:#0b111b;color:#8095af;border:1px solid #273b51;border-radius:9px")
        self.view.setMinimumSize(380, 260)
        left.addWidget(self.view, 1)
        caption = QLabel("预览常驻；切换右侧模块不会重新加载模型。切换游戏会停止输出。")
        caption.setWordWrap(True)
        caption.setObjectName("caption")
        left.addWidget(caption)
        splitter.addWidget(preview)
        self.settings_tabs = QTabWidget()
        self.settings_tabs.setMinimumWidth(510)
        self.settings_tabs.setDocumentMode(False)
        splitter.addWidget(self.settings_tabs)
        splitter.setStretchFactor(0, 6)
        splitter.setStretchFactor(1, 5)
        splitter.setSizes([780, 620])
        root.addWidget(splitter, 1)

        def page():
            widget = QWidget()
            layout = QVBoxLayout(widget)
            layout.setContentsMargins(16, 16, 16, 16)
            layout.setSpacing(14)
            return widget, layout

        aim_page, aim_layout = page()
        self.aim_tabs = QTabWidget()
        aim_layout.addWidget(self.aim_tabs)
        self.settings_tabs.addTab(aim_page, "瞄准参数")
        groups = {}
        for key, name in (("target", "选靶"), ("tracking", "跟枪"),
                          ("sensitivity", "灵敏度"), ("preset", "方案 / 开镜")):
            widget, layout = page()
            self.aim_tabs.addTab(widget, name)
            groups[key] = layout
        self.recoil_tab, recoil_layout = page()
        self.aim_tabs.addTab(self.recoil_tab, "后坐补偿")
        self.chk_recoil = QCheckBox("启用手动后坐补偿（前侧键＋左键）")
        self.chk_recoil.setChecked(bool(cfg.get_path("recoil.enable", False)))
        recoil_layout.addWidget(self.chk_recoil)
        self.recoil_note = QLabel("只有同时按住物理前侧键和左键才下压；漏识别、无目标时仍补偿。\n"
                                 "普通左键点击不触发。菜单中也不要同时按住这两个键；松开任意键即停止。")
        self.recoil_note.setWordWrap(True); recoil_layout.addWidget(self.recoil_note)
        form_recoil = QFormLayout()
        self.recoil_rate = QDoubleSpinBox(); self.recoil_rate.setRange(0, 220); self.recoil_rate.setDecimals(1)
        self.recoil_rate.setSingleStep(5); self.recoil_rate.setSuffix(" 像素/秒")
        self.recoil_rate.setValue(float(cfg.get_path("recoil.down_px_per_s", 120)))
        self.recoil_rate_slider = QSlider(Qt.Horizontal); self.recoil_rate_slider.setRange(0, 2200)
        self.recoil_rate_slider.setValue(round(self.recoil_rate.value() * 10))
        row_recoil = QHBoxLayout(); row_recoil.addWidget(self.recoil_rate_slider, 1); row_recoil.addWidget(self.recoil_rate)
        form_recoil.addRow("下压强度", row_recoil)
        self.recoil_ramp = QDoubleSpinBox(); self.recoil_ramp.setRange(0, 1000); self.recoil_ramp.setDecimals(0)
        self.recoil_ramp.setSingleStep(25); self.recoil_ramp.setSuffix(" 毫秒")
        self.recoil_ramp.setValue(float(cfg.get_path("recoil.ramp_ms", 150)))
        form_recoil.addRow("起步渐进时间", self.recoil_ramp); recoil_layout.addLayout(form_recoil)
        self.recoil_status = QLabel("未运行；开启功能后仍须按住许可组合")
        self.recoil_status.setWordWrap(True); recoil_layout.addWidget(self.recoil_status)
        note_recoil = QLabel("强度0表示不下压；过强会向下沉。不同枪请在「方案 / 开镜」另存命名方案，换枪后手动选用。"
                            "参数尚未按真实枪械标定，不自动识别枪械或菜单。")
        note_recoil.setWordWrap(True); note_recoil.setObjectName("caption"); recoil_layout.addWidget(note_recoil)
        recoil_layout.addStretch()
        self.chk_recoil.toggled.connect(self.toggle_recoil)
        self.recoil_rate.valueChanged.connect(lambda v: self.change_recoil_parameter("down_px_per_s", float(v)))
        self.recoil_rate_slider.valueChanged.connect(lambda v: self.recoil_rate.setValue(v / 10.0))
        self.recoil_ramp.valueChanged.connect(lambda v: self.change_recoil_parameter("ramp_ms", float(v)))
        self.sliders = {}
        for name, path, lo, hi, step, dp, tip in SLIDERS:
            if name.startswith("__隐藏__"):
                # 只保留一个滑块占位，避免同步逻辑找不到
                continue
            category = ("sensitivity" if path.startswith("aim.sens.") else
                        "tracking" if path.startswith("humanize.") else "target")
            layout = groups[category]
            label_row = QHBoxLayout()
            label_row.addWidget(QLabel(name))
            label_row.addStretch()
            measured = MEASURED.get(path)
            badge = QLabel("实测参考" if measured else "待验证")
            badge.setObjectName("caption")
            label_row.addWidget(badge)
            layout.addLayout(label_row)
            value_row = QHBoxLayout()
            value_row.setSpacing(16)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 1000)
            val = float(cfg.get_parameter(path, lo))
            slider.setValue(self._to_slider(val, lo, hi))
            spin = QDoubleSpinBox()
            spin.setDecimals(dp)
            spin.setRange(lo, hi)
            spin.setSingleStep(step)
            spin.setValue(val)
            spin.setFixedWidth(100)
            tooltip = tip + "\n\n" + (("历史实测：" + measured) if measured else PENDING_NOTE)
            for widget in (slider, spin, badge):
                widget.setToolTip(tooltip)
            value_row.addWidget(slider, 1)
            value_row.addWidget(spin)
            layout.addLayout(value_row)
            self.sliders[path] = (slider, spin)
            slider.valueChanged.connect(lambda v, p=path, l=lo, h=hi: self._on_slider(p, v, l, h))
            slider.sliderReleased.connect(self._persist_parameters)
            spin.valueChanged.connect(lambda v, p=path: self._apply(p, float(v)))
        for key in ("target", "tracking", "sensitivity"):
            groups[key].addStretch()
        note = QLabel("命名方案位于「方案 / 开镜」；手动参数优先于武器预设。实测参考仅适用于历史三角洲样本。")
        note.setWordWrap(True)
        note.setObjectName("caption")
        aim_layout.addWidget(note)
        self.cb_profile = QComboBox()
        for key, name in PROFILE_CHOICES:
            self.cb_profile.addItem(name, key)
        self._select_by_data(self.cb_profile, cfg.get_parameter("humanize.profile", "conservative"))
        self.cb_profile.currentIndexChanged.connect(self.apply_profile)
        self.lbl_profile = QLabel()
        self.lbl_profile.setWordWrap(True)
        self.lbl_profile.setObjectName("caption")
        self.cb_zoom = QComboBox()
        for name, value in ZOOM_CHOICES:
            self.cb_zoom.addItem(name, value)
        self._select_by_data(self.cb_zoom, cfg.get_path("ads.force_zoom", "") or "")
        # 下拉框已下线：档位一律按开镜算（用户只有开镜打法）
        cfg.set_path("ads.force_zoom", "ads")
        self.lbl_modes = QLabel(weapons.summary())
        self.lbl_modes.setWordWrap(True)
        self.lbl_modes.setObjectName("caption")
        preset = groups["preset"]
        # 行为档位保留（切了要真的生效，见 apply_profile）；开镜档位下线，恒按开镜算。
        preset.addWidget(QLabel("行为档位"))
        preset.addWidget(self.cb_profile)
        preset.addWidget(self.lbl_profile)
        self.cb_zoom.hide()
        preset.addWidget(self.lbl_modes)
        profile_box = QGroupBox("我的参数方案 · 按游戏保存")
        profile_layout = QVBoxLayout(profile_box)
        self.cb_saved_profile = QComboBox()
        profile_layout.addWidget(self.cb_saved_profile)
        profile_actions = QHBoxLayout()
        self.btn_profile_apply = QPushButton("使用方案")
        self.btn_profile_save = QPushButton("另存方案")
        self.btn_profile_rename = QPushButton("重命名")
        self.btn_profile_delete = QPushButton("删除")
        for button, handler in ((self.btn_profile_apply, self.apply_saved_profile),
                                (self.btn_profile_save, self.save_named_profile),
                                (self.btn_profile_rename, self.rename_saved_profile),
                                (self.btn_profile_delete, self.delete_saved_profile)):
            button.clicked.connect(handler); profile_actions.addWidget(button)
        profile_layout.addLayout(profile_actions)
        self.profile_note = QLabel("保存当前参数和模型选择；不保存串口连接。使用方案会停止运行，保持无输出。")
        self.profile_note.setWordWrap(True)
        self.profile_note.setObjectName("caption")
        profile_layout.addWidget(self.profile_note)
        preset.addWidget(profile_box)
        preset.addStretch()

        binding_page, binding_layout = page()
        self.aim_tabs.addTab(binding_page, "按键规则")
        self.chk_custom_bindings = QCheckBox("启用自定义按键（替代默认 F / G 模式）")
        self.chk_custom_bindings.toggled.connect(self.toggle_custom_bindings)
        binding_layout.addWidget(self.chk_custom_bindings)
        self.chk_rule_trigger_master = QCheckBox("允许规则自动开火（总开关）")
        self.chk_rule_trigger_master.setChecked(bool(cfg.get_path("trigger.enable", False)))
        self.chk_rule_trigger_master.toggled.connect(self.toggle_trigger)
        binding_layout.addWidget(self.chk_rule_trigger_master)
        self.binding_table = QTableWidget(0, 4)
        self.binding_table.setHorizontalHeaderLabels(["启用", "规则名称", "按键", "功能"])
        self.binding_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.binding_table.setSelectionMode(QTableWidget.SingleSelection)
        self.binding_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.binding_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.binding_table.horizontalHeader().setStretchLastSection(True)
        self.binding_table.doubleClicked.connect(lambda *_: self.edit_binding())
        binding_layout.addWidget(self.binding_table, 1)
        binding_actions = QHBoxLayout()
        for label, handler in (("新增", lambda: self.edit_binding(new=True)), ("编辑", self.edit_binding),
                               ("删除", self.delete_binding), ("上移", lambda: self.move_binding(-1)),
                               ("下移", lambda: self.move_binding(1))):
            button = QPushButton(label); button.clicked.connect(handler); binding_actions.addWidget(button)
        binding_layout.addLayout(binding_actions)
        self.binding_note = QLabel("每条规则可单独设锁定、扳机和参数；按住生效，靠前优先。"
                                   "MAKCU 模式直接读鼠标物理按键（左/右/中/后侧/前侧），"
                                   "不需要游戏机键盘，也不需要 Windows 端程序。编辑规则会先停止运行。")
        self.binding_note.setWordWrap(True); self.binding_note.setObjectName("caption")
        binding_layout.addWidget(self.binding_note)

        curve_page, curve_layout = page()
        self.aim_tabs.addTab(curve_page, "瞄准曲线")
        curve_form = QFormLayout()
        self.cb_curve = QComboBox()
        for key, label in hum_mod.CURVE_CHOICES: self.cb_curve.addItem(label, key)
        self.curve_strength = QDoubleSpinBox(); self.curve_strength.setRange(0, 1); self.curve_strength.setSingleStep(.05); self.curve_strength.setDecimals(2)
        self.curve_duration = QDoubleSpinBox(); self.curve_duration.setRange(.5, 2); self.curve_duration.setSingleStep(.1); self.curve_duration.setDecimals(2)
        curve_form.addRow("拉枪进度曲线", self.cb_curve); curve_form.addRow("曲线强度（0 为线性）", self.curve_strength); curve_form.addRow("拉枪时长倍率", self.curve_duration)
        curve_layout.addLayout(curve_form)
        from src.ui_widgets import CurvePreview
        self.curve_preview = CurvePreview(); curve_layout.addWidget(self.curve_preview, 1)
        curve_note = QLabel("直锁档不使用这些进度曲线；直锁快慢请调跟枪速度和每步上限。以下仅作用于其他档位：最小跃度默认在两端具有零速度、零加速度；余弦与平滑阶跃为另外两种缓入缓出形状。强度控制曲线与线性进度的混合，时长倍率控制快慢。这里只控制大幅拉枪进度，小误差跟枪仍使用速度和滤波设置。参数可按规则独立保存；没有反作弊安全性或不封号保证。")
        curve_note.setWordWrap(True); curve_note.setObjectName("caption"); curve_layout.addWidget(curve_note)
        self.cb_curve.currentIndexChanged.connect(self.change_curve)
        self.curve_strength.valueChanged.connect(self.change_curve)
        self.curve_duration.valueChanged.connect(self.change_curve)
        self.refresh_curve_controls()

        model_page, model_layout = page()
        self.settings_tabs.addTab(model_page, "模型管理")
        self.lbl_game = QLabel()
        self.lbl_game.setWordWrap(True)
        self.lbl_game.setObjectName("caption")
        model_layout.addWidget(self.lbl_game)
        form = QFormLayout()
        form.setSpacing(12)
        self.cb_detect = QComboBox()
        for key in ("onnx", "mock", "yolo"):
            self.cb_detect.addItem(DETECT_CN[key], key)
        self._select_by_data(self.cb_detect, cfg.get_path("detect.backend", "onnx"))
        self.cb_model = QComboBox()
        form.addRow("检测方式", self.cb_detect)
        form.addRow("所选模型", self.cb_model)
        model_layout.addLayout(form)
        self.refresh_models()
        actions = QHBoxLayout()
        self.btn_apply_model = QPushButton("应用模型")
        self.btn_apply_model.clicked.connect(self.apply_model)
        self.btn_import = QPushButton("导入 ONNX")
        self.btn_import.clicked.connect(self.import_model_dialog)
        self.btn_roles = QPushButton("类别映射")
        self.btn_roles.clicked.connect(self.edit_model_roles)
        for button in (self.btn_apply_model, self.btn_import, self.btn_roles):
            actions.addWidget(button)
        model_layout.addLayout(actions)
        extras = QHBoxLayout()
        self.btn_rankings = QPushButton("排行榜 / 体检")
        self.btn_rankings.clicked.connect(self.show_rankings)
        self.btn_export_cfg = QPushButton("导出模型配置")
        self.btn_export_cfg.clicked.connect(self.export_model_cfg)
        extras.addWidget(self.btn_rankings)
        extras.addWidget(self.btn_export_cfg)
        model_layout.addLayout(extras)
        self.txt_model = QTextEdit()
        self.txt_model.setReadOnly(True)
        model_layout.addWidget(self.txt_model, 1)
        self.chk_notes = QCheckBox("显示原始说明全文")
        self.chk_notes.toggled.connect(lambda _: self.show_model())
        model_layout.addWidget(self.chk_notes)

        device_page, device_layout = page()
        self.settings_tabs.addTab(device_page, "设备与输入")
        self.device_tabs = QTabWidget()
        device_layout.addWidget(self.device_tabs)
        capture_page, capture_layout = page()
        output_page, output_layout = page()
        input_page, input_page_layout = page()
        self.device_tabs.addTab(output_page, "MAKCU / 输出")
        self.device_tabs.addTab(capture_page, "采集")
        self.device_tabs.addTab(input_page, "总开关")
        from src.input_panel import MouseInputPanel
        self.input_panel = MouseInputPanel(self)
        self.device_tabs.insertTab(0, self.input_panel, "鼠标输入")
        self.device_tabs.setCurrentIndex(0)
        from src.windows_input_ui import WindowsInputPanel
        self.windows_input_panel = WindowsInputPanel(self)
        self.device_tabs.addTab(self.windows_input_panel, "Windows 桥")
        capture_box = QGroupBox("采集来源")
        capture_form = QFormLayout(capture_box)
        capture_form.setSpacing(14)
        self.cb_capture = QComboBox()
        for key in ("bridge", "mock", "uvc", "replay", "dxcam"):
            self.cb_capture.addItem(CAPTURE_CN[key], key)
        self._select_by_data(self.cb_capture, cfg.get_path("capture.backend", "bridge"))
        capture_form.addRow("画面来源", self.cb_capture)
        self.btn_perm = QPushButton("检查采集卡与权限")
        self.btn_perm.clicked.connect(self.check_capture)
        capture_form.addRow(self.btn_perm)
        bridge_actions=QHBoxLayout()
        self.btn_bridge=QPushButton("启动采集桥")
        self.btn_bridge.clicked.connect(self.start_capture_bridge)
        self.btn_bridge_stop=QPushButton("停止采集桥")
        self.btn_bridge_stop.clicked.connect(self.stop_capture_bridge)
        self.capture_status = QLabel("采集未启动；只枚举设备不会打开本机摄像头。")
        self.capture_status.setWordWrap(True)
        capture_form.addRow(self.capture_status)
        bridge_actions.addWidget(self.btn_bridge);bridge_actions.addWidget(self.btn_bridge_stop)
        capture_form.addRow(bridge_actions)
        capture_layout.addWidget(capture_box)
        capture_layout.addStretch()
        output_box = QGroupBox("MAKCU 串口连接")
        output_form = QFormLayout(output_box)
        self.cb_output = QComboBox()
        for key, label in (("null", "仅观察（无输出）"), ("makcu", "MAKCU 串口"),
                           ("serial", "通用串口（使用配置文件）"), ("kmbox", "网络盒子（使用配置文件）")):
            self.cb_output.addItem(label, key)
        self._select_by_data(self.cb_output, cfg.get_path("output.backend", "null"))
        output_form.addRow("输出方式", self.cb_output)
        self.cb_makcu_port = QComboBox()
        self.cb_makcu_port.setEditable(True)
        self.cb_makcu_baud = QComboBox()
        for baud in (4000000, 921600, 115200): self.cb_makcu_baud.addItem(str(baud), baud)
        self._select_by_data(self.cb_makcu_baud, cfg.get_path("output.makcu.baud", 4000000))
        output_form.addRow("实际串口", self.cb_makcu_port)
        output_form.addRow("波特率", self.cb_makcu_baud)
        output_actions = QHBoxLayout()
        self.btn_makcu_refresh = QPushButton("刷新端口")
        self.btn_makcu_connect = QPushButton("连接 / 校验")
        self.btn_makcu_disconnect = QPushButton("断开 / 停用")
        for button, handler in ((self.btn_makcu_refresh, self.refresh_makcu_ports),
                                (self.btn_makcu_connect, self.connect_makcu),
                                (self.btn_makcu_disconnect, self.disconnect_makcu)):
            button.clicked.connect(handler); output_actions.addWidget(button)
        output_form.addRow(output_actions)
        self.makcu_status = QLabel("未连接。刷新只枚举串口；校验只查询设备身份和发送零位移，不点击鼠标。")
        self.makcu_status.setWordWrap(True)
        output_form.addRow(self.makcu_status)
        output_layout.addWidget(output_box)
        output_tip = QLabel("连接 Mac 的是 MAKCU 数据/控制口，不是鼠标输入口；用支持数据的 USB 线。未出现端口时检查线缆、数据口和设备驱动。校验通过只证明串口应答，不能证明游戏机已收到鼠标动作。启动时会重新握手；断开会停止输出。")
        output_tip.setWordWrap(True)
        output_tip.setObjectName("caption")
        output_layout.addWidget(output_tip)
        output_layout.addStretch()
        self.cb_output.currentIndexChanged.connect(self.change_output)
        self.cb_makcu_port.currentTextChanged.connect(self.makcu_settings_changed)
        self.cb_makcu_baud.currentIndexChanged.connect(self.makcu_settings_changed)
        input_box = QGroupBox("输入与输出总开关")
        input_layout = QVBoxLayout(input_box)
        input_layout.setSpacing(16)
        self.chk_sim = QCheckBox("模拟按住触发键（仅用于调试）")
        self.chk_sim.toggled.connect(self.toggle_simulation)
        self.cb_sim_mode = QComboBox()
        self.cb_sim_mode.addItem("步枪", "rifle")
        self.cb_sim_mode.addItem("狙击", "sniper")
        self.cb_sim_mode.currentIndexChanged.connect(self.change_sim_mode)
        input_layout.addWidget(self.chk_sim)
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("模拟模式"))
        mode_row.addWidget(self.cb_sim_mode, 1)
        input_layout.addLayout(mode_row)
        self.chk_trigger = QCheckBox("启用自动开火（总开关）")
        self.chk_trigger.setChecked(bool(cfg.get_path("trigger.enable", False)))
        self.chk_trigger.toggled.connect(self.toggle_trigger)
        input_layout.addWidget(self.chk_trigger)
        input_layout.addWidget(QLabel("后坐补偿开关和强度已移至「瞄准参数 → 后坐补偿」。"))
        input_page_layout.addWidget(input_box)
        device_note = QLabel("当前页只选择来源与开关；启动和停止始终位于顶部。模拟模式不代表真实硬件已连接。")
        device_note.setWordWrap(True)
        device_note.setObjectName("caption")
        input_page_layout.addWidget(device_note)
        input_page_layout.addStretch()

        state_page, state_layout = page()
        self.settings_tabs.addTab(state_page, "运行状态")
        state_layout.addWidget(QLabel("运行快照与分段延迟"))
        self.lbl_info = QTextEdit()
        self.lbl_info.setReadOnly(True)
        self.lbl_info.setPlainText("尚未启动。启动后在这里查看帧率、推理、目标与输出统计。")
        state_layout.addWidget(self.lbl_info, 1)
        glossary = QLabel("软件链路延迟不含采集卡内部处理；帧龄是画面等待处理的时间。指标为运行快照，不是模型精度。")
        glossary.setWordWrap(True)
        glossary.setObjectName("caption")
        state_layout.addWidget(glossary)

        footer = QHBoxLayout()
        self.status = QLabel("界面就绪 · 选择右侧模块查看和调整配置")
        self.status.setWordWrap(True)
        self.status.setObjectName("caption")
        footer.addWidget(self.status, 1)
        self.btn_save_cfg = QPushButton("保存配置")
        self.btn_save_cfg.clicked.connect(self.save_configuration)
        footer.addWidget(self.btn_save_cfg)
        root.addLayout(footer)
        self.cb_model.currentIndexChanged.connect(lambda _: self.show_model())
        self.cb_game.currentIndexChanged.connect(self.change_game)
        self.show_model()
        self._update_profile_label()
        self.refresh_saved_profiles()
        self.refresh_bindings()
        self.refresh_makcu_ports()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.on_tick)
        self.timer.start(max(16, int(1000 / float(cfg.get_path("ui.preview_fps", 30)))))
        if auto_start:
            QTimer.singleShot(300, self.start_pipe)

    def emergency_stop(self) -> None:
        self.chk_sim.setChecked(False)
        self._makcu_cancel = True
        self._cancel_start = True
        self._close_idle_makcu()
        if self.pipe is not None:
            self.pipe.pause(True)
            self.pipe._release_output()
        self.status.setText("已急停：辅助输出暂停；检查后可显式继续或重新启动。")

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
        self.cfg.set_parameter(path, val)
        if path in self.sliders:
            sl, _spin = self.sliders[path]
            row = next(row for row in SLIDERS if row[1] == path)
            sl.blockSignals(True)
            sl.setValue(self._to_slider(val, row[2], row[3]))
            sl.blockSignals(False)
        if self.pipe is not None:self.pipe.set_parameter(path,val)
        self._propagate_to_rules(path, float(val))

    def _propagate_to_rules(self, path: str, value: float) -> None:
        """手动调的参数必须同时写进当前游戏的按键规则。

        规则自带一份参数，按下时会覆盖全局值 —— 不同步的话就会出现
        "滑块拖了、圆圈也变了、一按左键又回到老值"。
        """
        try:
            doc = ((self.cfg.get("bindings") or {}).get("games") or {}).get(
                self.cb_game.currentData())
            if doc:
                for rule in doc.get("rules") or []:
                    if path in (rule.get("parameters") or {}):
                        rule["parameters"][path] = value
            if self.pipe is not None and self.pipe.keys.custom:
                for rule in self.pipe.keys.custom.get("rules") or []:
                    if path in (rule.get("parameters") or {}):
                        rule["parameters"][path] = value
                if path in self.pipe._binding_parameters:
                    self.pipe._binding_parameters[path] = value
        except Exception:
            pass

    def _persist_parameters(self) -> None:
        if self._busy_settings():
            return
        try:
            self.cfg.save()
            self.status.setText(f"参数已保存：搜索范围 {self.cfg.get_parameter('aim.fov_px'):.0f} 像素")
        except Exception as exc:
            self.status.setText(f"参数保存失败：{exc}")

    # ------------------------------------------------------------ MAKCU / 命名方案
    def _busy_settings(self):
        return self._starter is not None or self._makcu_worker is not None or self._import_process is not None

    def _close_idle_makcu(self):
        if self._makcu_device is not None:
            self._makcu_device.close(); self._makcu_device = None

    def _sync_choices(self, cfg=None):
        cfg = cfg if cfg is not None else self.cfg
        for path, combo in (("capture.backend", self.cb_capture), ("detect.backend", self.cb_detect),
                            ("output.backend", self.cb_output)):
            cfg.set_path(path, combo.currentData())
        cfg.set_path("output.makcu.port", self.cb_makcu_port.currentText().split(" · ", 1)[0].strip())
        cfg.set_path("output.makcu.baud", self.cb_makcu_baud.currentData())
        cfg.set_path("output.makcu.require_ack", True)
        self.input_panel.sync_config()
        model = self.current_model()
        cfg.set_path("detect.model_id", model.id if model else "")
        cfg.setdefault("game_models", {})[self.cb_game.currentData()] = model.id if model else ""

    def refresh_makcu_ports(self):
        from src.makcu_connection import list_makcu_ports
        current = self.cb_makcu_port.currentText() or str(self.cfg.get_path("output.makcu.port", ""))
        current = current.split(" · ", 1)[0]
        self.cb_makcu_port.blockSignals(True)
        self.cb_makcu_port.clear()
        try:
            rows = list_makcu_ports()
            for row in rows: self.cb_makcu_port.addItem(row["port"] + " · " + row["description"], row["port"])
            # Never guess which serial device is MAKCU, even if only one is attached.
            self.cb_makcu_port.setEditText(current if current and not any(c in current for c in "*?[]") else "")
            self.makcu_status.setText(f"枚举到 {len(rows)} 个串口，请选择 MAKCU 的实际数据口；尚未校验。")
        except Exception as exc:
            self.makcu_status.setText(f"串口枚举失败：{exc}")
        finally: self.cb_makcu_port.blockSignals(False)

    def makcu_settings_changed(self, *_):
        if self._busy_settings(): return
        if not self.stop_pipe(): return
        self._close_idle_makcu()
        self.makcu_status.setText("串口设置已更改，连接已释放；请重新连接校验。")

    def change_output(self):
        if self._busy_settings():
            self.cb_output.blockSignals(True)
            self._select_by_data(self.cb_output, self.cfg.get_path("output.backend", "null"))
            self.cb_output.blockSignals(False)
            self.status.setText("请等待连接或加载完成后更改输出")
            return
        if not self.stop_pipe(): return
        self._close_idle_makcu()
        self.cfg.set_path("output.backend", self.cb_output.currentData())
        self.makcu_status.setText("输出方式已更改，运行已停止。选择 MAKCU 后先连接校验。")

    def connect_makcu(self):
        if self._busy_settings():
            self.status.setText("请等待当前加载或连接完成"); return
        if not self.stop_pipe(): return
        self.chk_sim.setChecked(False)
        self._close_idle_makcu()
        self._select_by_data(self.cb_output, "makcu")
        self._sync_choices()
        self._makcu_cancel = False
        self._makcu_worker = MakcuConnector(self.cfg["output"]["makcu"], self)
        self.btn_makcu_connect.setEnabled(False)
        self.cb_makcu_port.setEnabled(False); self.cb_makcu_baud.setEnabled(False)
        self._makcu_worker.ready.connect(self._makcu_connected)
        self._makcu_worker.failed.connect(lambda msg: self.makcu_status.setText("连接失败：" + msg))
        self._makcu_worker.finished.connect(self._makcu_finished)
        self.makcu_status.setText("正在识别设备与波特率，并校验完整应答；不会移动或点击鼠标。")
        self._makcu_worker.start()

    def _makcu_connected(self, device, ms):
        if self._makcu_cancel or self._closing:
            device.close(); self.makcu_status.setText("连接已取消，串口已释放。")
            return
        self._makcu_device = device
        self._select_by_data(self.cb_makcu_baud, device.baud)
        self.cfg.set_path("output.makcu.baud", device.baud)
        self.makcu_status.setText(f"MAKCU 已连接：{device.port} @ {device.baud}，设备身份与零位移应答通过（{ms:.1f} 毫秒）。流水线未启动。")

    def _makcu_finished(self):
        worker = self._makcu_worker; self._makcu_worker = None
        self.btn_makcu_connect.setEnabled(True)
        self.cb_makcu_port.setEnabled(True); self.cb_makcu_baud.setEnabled(True)
        if worker: worker.deleteLater()
        if self._closing: QTimer.singleShot(0, self.close)

    def disconnect_makcu(self):
        self._makcu_cancel = True
        self._cancel_start = True
        if not self.stop_pipe(): return
        self._close_idle_makcu()
        self.cb_output.blockSignals(True); self._select_by_data(self.cb_output, "null"); self.cb_output.blockSignals(False)
        self.cfg.set_path("output.backend", "null")
        self.chk_sim.setChecked(False)
        self.makcu_status.setText("已停用输出，正在进行的连接/加载也已取消；空闲串口已释放。")

    def refresh_saved_profiles(self, selected=None):
        self.cb_saved_profile.clear()
        game = self.cb_game.currentData()
        try:
            for name in self.profile_store.names(game): self.cb_saved_profile.addItem(name, name)
            selected = selected or (self.cfg.get("profile_selection") or {}).get(game)
            if selected: self._select_by_data(self.cb_saved_profile, selected)
            has = self.cb_saved_profile.count() > 0
            for button in (self.btn_profile_apply, self.btn_profile_rename, self.btn_profile_delete): button.setEnabled(has)
            if not has: self.cb_saved_profile.addItem("尚无方案，调整参数后点击另存方案", None)
        except Exception as exc:
            for button in (self.btn_profile_apply, self.btn_profile_rename, self.btn_profile_delete): button.setEnabled(False)
            self.profile_note.setText(str(exc))

    def save_named_profile(self):
        if self._busy_settings(): self.status.setText("请等待当前任务结束再保存方案"); return
        name, ok = QInputDialog.getText(self, "另存参数方案", "方案名称（当前游戏独立）", text=self.cb_saved_profile.currentData() or "")
        if not ok: return
        import copy
        candidate = copy.deepcopy(self.cfg)
        self._sync_choices(candidate)
        for path, (_, spin) in self.sliders.items(): candidate.set_parameter(path, spin.value())
        candidate.set_parameter("humanize.profile", self.cb_profile.currentData())
        try:
            overwrite = name.strip() in self.profile_store.names(self.cb_game.currentData())
            if overwrite and QMessageBox.question(self, "覆盖方案", f"覆盖「{name.strip()}」？", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes: return
            saved = self.profile_store.save_profile(candidate, name, overwrite=overwrite)
            self.cfg.setdefault("profile_selection", {})[self.cb_game.currentData()] = saved
            self.cfg.save()
            self.refresh_saved_profiles(saved)
            self.profile_note.setText(f"已保存「{saved}」。方案包含当前参数与模型选择；不含硬件连接。")
        except Exception as exc: self.profile_note.setText(f"方案未保存：{exc}")

    def apply_saved_profile(self):
        if self._busy_settings(): self.status.setText("请等待当前任务结束再切换方案"); return
        name = self.cb_saved_profile.currentData()
        if name is None: return
        try:
            candidate = self.profile_store.apply(self.cfg, name)
            if not self.stop_pipe(): return
            self._close_idle_makcu(); self.chk_sim.setChecked(False)
            candidate.save()
            self.cfg = candidate
            for path, combo in (("detect.backend", self.cb_detect), ("ads.force_zoom", self.cb_zoom), ("output.backend", self.cb_output)):
                combo.blockSignals(True); self._select_by_data(combo, self.cfg.get_path(path, "") or ""); combo.blockSignals(False)
            self.refresh_models()
            for _, path, lo, hi, *_ in SLIDERS:
                if path not in self.sliders: continue
                value = self.cfg.get_parameter(path); slider, spin = self.sliders[path]
                slider.blockSignals(True); spin.blockSignals(True)
                slider.setValue(self._to_slider(value, lo, hi)); spin.setValue(value)
                slider.blockSignals(False); spin.blockSignals(False)
            self.cb_profile.blockSignals(True); self._select_by_data(self.cb_profile, self.cfg.get_parameter("humanize.profile")); self.cb_profile.blockSignals(False)
            for path, checkbox in (("trigger.enable", self.chk_trigger), ("recoil.enable", self.chk_recoil)):
                checkbox.blockSignals(True); checkbox.setChecked(bool(self.cfg.get_path(path, False))); checkbox.blockSignals(False)
            self._sync_recoil_widgets()
            self._update_profile_label(); self.show_model(); self.refresh_bindings(); self.refresh_curve_controls()
            self.chk_rule_trigger_master.blockSignals(True); self.chk_rule_trigger_master.setChecked(self.chk_trigger.isChecked()); self.chk_rule_trigger_master.blockSignals(False)
            self.makcu_status.setText("使用方案已断开设备，保持无输出；如需 MAKCU 请显式重新连接。")
            self.profile_note.setText(f"已使用「{name}」，参数已持久化。运行保持停止；模型仍须通过类别/可用性校验。")
            self.status.setText(f"已使用方案「{name}」；输出已停止，启动前检查模型和设备。")
        except Exception as exc: self.profile_note.setText(f"方案未应用：{exc}")

    def rename_saved_profile(self):
        if self._busy_settings(): return
        old = self.cb_saved_profile.currentData()
        if old is None: return
        name, ok = QInputDialog.getText(self, "重命名方案", "新名称", text=old)
        if not ok: return
        try:
            name = self.profile_store.rename(self.cb_game.currentData(), old, name)
            self.cfg.setdefault("profile_selection", {})[self.cb_game.currentData()] = name
            self.cfg.save(); self.refresh_saved_profiles(name)
            self.profile_note.setText(f"方案已重命名为「{name}」。")
        except Exception as exc: self.profile_note.setText(str(exc))

    def delete_saved_profile(self):
        if self._busy_settings(): return
        name = self.cb_saved_profile.currentData()
        if name is None: return
        if QMessageBox.question(self, "删除方案", f"删除「{name}」？当前参数不会改变。", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes: return
        try:
            self.profile_store.delete(self.cb_game.currentData(), name)
            self.cfg.setdefault("profile_selection", {}).pop(self.cb_game.currentData(), None)
            self.cfg.save(); self.refresh_saved_profiles()
            self.profile_note.setText("方案已删除；当前参数未改变。")
        except Exception as exc: self.profile_note.setText(str(exc))

    # ------------------------------------------------------------ 自定义按键规则
    def refresh_bindings(self):
        from src.bindings import game_bindings, MOUSE_CHOICES
        doc = game_bindings(self.cfg)
        self.lbl_modes.setText("自定义按键已启用：锁定与扳机分别按规则列表取最高优先级；默认 F/G 模式暂不生效。"
                               if doc["enable"] else weapons.summary())
        self.chk_custom_bindings.blockSignals(True); self.chk_custom_bindings.setChecked(doc["enable"]); self.chk_custom_bindings.blockSignals(False)
        self.binding_table.setRowCount(len(doc["rules"]))
        labels = dict((key, label) for label, key in MOUSE_CHOICES)
        for row, rule in enumerate(doc["rules"]):
            values = ["是" if rule["enabled"] else "否", rule["name"], labels.get(rule["key"], rule["key"].upper()),
                      {"aim": "仅锁定", "trigger": "仅扳机", "aim_trigger": "锁定 + 扳机"}[rule["action"]]]
            for col, value in enumerate(values): self.binding_table.setItem(row, col, QTableWidgetItem(value))

    def _commit_bindings(self, doc):
        import copy
        from src.bindings import validate_bindings
        if self._busy_settings(): raise RuntimeError("请等待连接、加载或导入结束")
        doc = validate_bindings(doc)
        if str(self.cfg.get_path("hotkey.backend", "makcu")).lower() == "windows" and any(r["enabled"] and r["key"].startswith("mouse.extra") for r in doc["rules"]):
            raise ValueError("Windows 标准输入不提供额外肩键编号；请将肩键映射为键盘键再录入")
        if not self.stop_pipe(): raise RuntimeError("流水线未安全停止，未修改规则")
        self._close_idle_makcu(); self.chk_sim.setChecked(False)
        candidate = copy.deepcopy(self.cfg)
        candidate.set_path("bindings.games." + self.cb_game.currentData(), doc)
        candidate.save(); self.cfg = candidate; self.refresh_bindings()
        self.binding_note.setText("规则已保存，运行已停止。每条规则参数独立；扳机还需总开关允许。"
                                  "按键来源在「鼠标输入（MAKCU）」页选择。")

    def toggle_custom_bindings(self, enabled):
        from src.bindings import game_bindings
        doc = game_bindings(self.cfg); doc["enable"] = enabled
        try: self._commit_bindings(doc)
        except Exception as exc:
            self.refresh_bindings(); self.binding_note.setText(str(exc))

    def edit_binding(self, checked=False, new=False):
        from src.bindings import game_bindings, new_rule
        from src.binding_editor import RuleEditor
        if self._busy_settings(): self.binding_note.setText("请等待当前任务结束"); return
        # Opening a key-capture dialog must not let the captured key operate a running output.
        if not self.stop_pipe(): return
        self._close_idle_makcu(); self.chk_sim.setChecked(False)
        doc = game_bindings(self.cfg); row = self.binding_table.currentRow()
        if not new and not 0 <= row < len(doc["rules"]): self.binding_note.setText("请先选择一条规则"); return
        rule = new_rule(self.cfg) if new else doc["rules"][row]
        remote = None
        if str(self.cfg.get_path("hotkey.backend", "makcu")).lower() == "windows":
            if not self.windows_input_panel.start_receiver():
                self.binding_note.setText("请先在设备页配置 Windows 输入桥"); return
            remote = self.windows_input_panel.receiver
        dialog = RuleEditor(rule, SLIDERS, self, input_provider=remote,
                            input_backend=str(self.cfg.get_path("hotkey.backend", "makcu")))
        if dialog.exec() != QDialog.Accepted: return
        if new: doc["rules"].append(dialog.rule); doc["enable"] = True
        else: doc["rules"][row] = dialog.rule
        try:
            self._commit_bindings(doc)
            self.binding_table.selectRow(len(doc["rules"]) - 1 if new else row)
        except Exception as exc: self.binding_note.setText(str(exc))

    def delete_binding(self):
        from src.bindings import game_bindings
        doc = game_bindings(self.cfg); row = self.binding_table.currentRow()
        if not 0 <= row < len(doc["rules"]): return
        if QMessageBox.question(self, "删除按键规则", "删除选中的规则？", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes: return
        del doc["rules"][row]
        try: self._commit_bindings(doc)
        except Exception as exc: self.binding_note.setText(str(exc))

    def move_binding(self, delta):
        from src.bindings import game_bindings
        doc = game_bindings(self.cfg); row = self.binding_table.currentRow(); other = row + delta
        if not 0 <= row < len(doc["rules"]) or not 0 <= other < len(doc["rules"]): return
        doc["rules"][row], doc["rules"][other] = doc["rules"][other], doc["rules"][row]
        try: self._commit_bindings(doc); self.binding_table.selectRow(other)
        except Exception as exc: self.binding_note.setText(str(exc))

    def refresh_curve_controls(self, values=None):
        values = values or {"kind":self.cfg.get_parameter("humanize.curve.kind","min_jerk"), "strength":self.cfg.get_parameter("humanize.curve.strength",1.0), "duration_scale":self.cfg.get_parameter("humanize.curve.duration_scale",1.0)}
        for widget in (self.cb_curve,self.curve_strength,self.curve_duration):widget.blockSignals(True)
        self._select_by_data(self.cb_curve,values["kind"]);self.curve_strength.setValue(values["strength"]);self.curve_duration.setValue(values["duration_scale"])
        for widget in (self.cb_curve,self.curve_strength,self.curve_duration):widget.blockSignals(False)
        self.curve_preview.set_curve(values["kind"],values["strength"])

    def change_curve(self):
        values={"kind":self.cb_curve.currentData(),"strength":self.curve_strength.value(),"duration_scale":self.curve_duration.value()}
        for key,value in values.items():
            self.cfg.set_parameter("humanize.curve."+key,value)
            if self.pipe is not None:self.pipe.set_parameter("humanize.curve."+key,value)
        self.curve_preview.set_curve(values["kind"],values["strength"])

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
        """切档位要真的改参数。

        以前只写了一个 humanize.profile，而按键规则自带一整套参数，按下时把档位
        覆盖回去，于是"选了激进什么都没变"。这里把该档位对应的死区/反应/单步
        一起写进规则和运行中的流水线。
        """
        key = self.cb_profile.currentData()
        preset = hum_mod.PROFILES.get(key) or {}
        self.cfg.set_parameter("humanize.profile", key)
        if preset:
            self._apply("aim.deadzone_px", float(preset.get("dz_exit", 2.0)))
            # 直锁档的 reaction_mu 是 0（不等待），但流水线下限是 0.05，夹一下再写
            self._apply("humanize.reaction_mu", max(0.05, min(0.6, float(preset.get("reaction_mu", 0.24)))))
            speed = float(preset.get("max_speed_px_s", 1500.0))
            step = max(8.0, min(60.0, round(speed / 60.0)))
            self._apply("humanize.max_step_hip", step)
            self._apply("humanize.max_step_ads", step)
            self._propagate_to_rules("humanize.profile", key)
            if self.pipe is not None:
                self.pipe.set_parameter("humanize.profile", key)
                if self.pipe.keys.custom:
                    for rule in self.pipe.keys.custom.get("rules") or []:
                        rule["parameters"]["humanize.profile"] = key
                self.pipe._binding_parameters["humanize.profile"] = key
        self._update_profile_label()
        self.status.setText(f"行为档位：{self.cb_profile.currentText()}（参数已同步到规则）")

    def apply_zoom_force(self) -> None:
        val = "ads"
        if self.pipe is not None and self.pipe.ads is not None:
            self.pipe.ads.force_zoom = val
        self.cfg.set_path("ads.force_zoom", val)
        self.status.setText(f"开镜档位：{self.cb_zoom.currentText()}")

    # ------------------------------------------------------------ 游戏分类 / 模型导入
    def refresh_models(self) -> None:
        game_id = self.cb_game.currentData() or "delta_force"
        current = str((self.cfg.get("game_models") or {}).get(game_id, self.cfg.get_path("detect.model_id", "")) or "")
        self.cb_model.blockSignals(True)
        self.cb_model.clear()
        models = self.registry.for_game(game_id)
        for model in models:
            status = {"ready": "类别已确认", "needs_mapping": "待确认类别", "needs_metadata": "缺少类别元数据", "needs_decoder": "待适配解码"}.get(model.validation_status, "待体检")
            latency = f"{model.latency_ms:.0f}毫秒" if model.latency_ms else "未测速"
            self.cb_model.addItem(f"{model.id} · {model.name} · {model.input_size}像素 · {latency} · {status}", model.id)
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
        if self._busy_settings():
            self.cb_game.blockSignals(True); self._select_by_data(self.cb_game, self.cfg.get_path("game.id")); self.cb_game.blockSignals(False)
            self.status.setText("请等待当前任务结束再切换游戏"); return
        if not self.stop_pipe(): return
        self._close_idle_makcu()
        game_id = self.cb_game.currentData()
        self.cfg.set_path("game.id", game_id)
        self.refresh_models()
        model = self.current_model()
        self.cfg.set_path("detect.model_id", model.id if model else "")
        # A previous game's path must never become an implicit fallback for a new game.
        self.cfg.set_path("detect.onnx.path", model.file if model else "")
        for name,path,lo,hi,step,dp,tip in SLIDERS:
            if path not in self.sliders: continue
            value=float(self.cfg.get_parameter(path,lo));slider,spin=self.sliders[path]
            slider.blockSignals(True);spin.blockSignals(True)
            slider.setValue(self._to_slider(value,lo,hi));spin.setValue(value)
            slider.blockSignals(False);spin.blockSignals(False)
        self.cb_profile.blockSignals(True)
        self._select_by_data(self.cb_profile,self.cfg.get_parameter("humanize.profile","conservative"))
        self.cb_profile.blockSignals(False)
        self._update_profile_label()
        self.show_model()
        self.refresh_saved_profiles()
        self.refresh_bindings()
        self.refresh_curve_controls()
        self.view.setText("已切换游戏，输出已停止。选择并应用模型后再启动。")
        self.status.setText("游戏切换已停止运行；新分类没有模型时可使用模拟检测预览。")

    def save_configuration(self) -> None:
        if self._busy_settings(): self.status.setText("请等待当前任务结束再保存配置"); return
        self.input_panel.sync_config()
        self.windows_input_panel.sync_config()
        self._sync_choices()
        model = self.current_model()
        self.cfg.set_path("game.id", self.cb_game.currentData())
        self.cfg.set_path("detect.model_id", model.id if model else "")
        self.cfg.setdefault("game_models",{})[self.cb_game.currentData()]=model.id if model else ""
        try:
            path = self.cfg.save()
            self.status.setText(f"已保存配置：{path}；命名方案请在「方案 / 开镜」中另存。")
        except Exception as exc: self.status.setText(f"配置未保存：{exc}")

    def toggle_trigger(self, checked: bool) -> None:
        for checkbox in (self.chk_trigger, self.chk_rule_trigger_master):
            checkbox.blockSignals(True); checkbox.setChecked(checked); checkbox.blockSignals(False)
        self.cfg.set_path("trigger.enable", checked)
        if self.pipe is not None:self.pipe.cfg.set_path("trigger.enable",checked)
        if self.pipe is not None and not checked:
            self.pipe._firing = False
            self.pipe._settle = 0
            self.pipe.output.click(False)

    def _sync_recoil_widgets(self) -> None:
        for widget, value in ((self.chk_recoil, bool(self.cfg.get_path("recoil.enable", False))),
                              (self.recoil_rate, float(self.cfg.get_path("recoil.down_px_per_s", 120))),
                              (self.recoil_ramp, float(self.cfg.get_path("recoil.ramp_ms", 150)))):
            widget.blockSignals(True)
            if isinstance(widget, QCheckBox): widget.setChecked(value)
            else: widget.setValue(value)
            widget.blockSignals(False)
        self.recoil_rate_slider.blockSignals(True)
        self.recoil_rate_slider.setValue(round(self.recoil_rate.value() * 10))
        self.recoil_rate_slider.blockSignals(False)

    def change_recoil_parameter(self, key: str, value) -> None:
        from src.recoil import read_settings, input_conflict
        candidate = dict(self.cfg.get("recoil") or {}); candidate[key] = value
        try:
            read_settings(candidate)
            if candidate.get("enable") and input_conflict(self.cfg):
                raise ValueError("前侧键已用于暂停/切档/扳机开关，请先在设备页解除冲突")
            if self.pipe is not None: self.pipe.set_recoil_parameter(key, value)
            self.cfg.set_path("recoil." + key, value)
            self.cfg.save()
            self.status.setText("后坐补偿已保存；仅物理前侧键＋左键生效，不依赖识别")
        except Exception as exc:
            self.status.setText(f"后坐补偿设置未应用：{exc}")
        self._sync_recoil_widgets()
        if not self.cfg.get_path("recoil.enable", False): self.recoil_status.setText("后坐补偿已关闭")
        elif self.pipe is None: self.recoil_status.setText("未运行；启动后按住物理前侧键＋左键")

    def toggle_recoil(self, checked: bool) -> None:
        self.change_recoil_parameter("enable", bool(checked))

    def toggle_simulation(self, checked):
        if checked and self.cb_output.currentData() != "null":
            self.chk_sim.blockSignals(True); self.chk_sim.setChecked(False); self.chk_sim.blockSignals(False)
            self.status.setText("真实输出模式禁止模拟按住；请切换到仅观察。")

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
        if self._import_process is not None or self._starter is not None:
            self.status.setText("正在加载或导入，请稍候")
            return
        if not self.stop_pipe():return
        process = QProcess(self)
        self._import_process = process
        self.btn_import.setEnabled(False)
        self.cb_game.setEnabled(False)
        self.status.setText("正在后台检查模型元数据并复制，请稍候；不会进行训练或输出。")
        process.setWorkingDirectory(str(ROOT))
        process.finished.connect(self.finish_model_import)
        process.errorOccurred.connect(self.import_process_error)
        from src.runtime import task_command
        program, arguments = task_command("model-catalog", [
            "--registry", str(Path(self.cfg.get_path("detect.registry", "models/registry.yaml")).resolve()),
            "import", "--game", self.cb_game.currentData(), "--file", filename])
        process.start(program, arguments)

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
            table.setRowHeight(index, 48)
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
        self.cfg.setdefault("game_models",{})[m.game_id]=m.id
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
        out = ROOT / "configs" / f"model_{m.id.replace(':', '_')}.yaml"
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
        lines = [f"相机授权：{st.get('authorization', 'unknown')}（仅枚举，不开流）"]
        lines += [f"{d['name']} · {d['uniqueID']}" for d in st["devices"]]
        lines.append(st["hint"])
        self.capture_status.setText("\n".join(lines))

    # ------------------------------------------------------------ 运行
    def start_pipe(self, background: bool = True) -> None:
        if self._busy_settings():
            self.status.setText("正在连接、加载或导入，请等待当前任务完成")
            return
        if not self.stop_pipe():return
        self._close_idle_makcu()
        self.input_panel.sync_config()
        self.windows_input_panel.sync_config()
        backend_in = str(self.cfg.get_path("hotkey.backend", "makcu")).lower()
        if backend_in == "makcu" and self.cb_output.currentData() != "makcu":
            self.status.setText("输入来源是 MAKCU 鼠标，但输出方式不是 MAKCU 串口：输入和输出必须共用同一个端口。请到「MAKCU / 输出」页选择并连接。")
            return
        if backend_in == "windows" and not self.windows_input_panel.start_receiver():
            self.status.setText("Windows 输入接收未启动，请先完成设备页配对"); return
        self._sync_choices()
        if self.cb_output.currentData() != "null" and (self.chk_sim.isChecked() or self.cb_capture.currentData() == "mock" or self.cb_detect.currentData() == "mock"):
            self.status.setText("模拟画面/检测/触发只允许无输出；先切换为仅观察，再运行模拟测试。")
            return
        cap_key = self.cb_capture.currentData()
        if cap_key == "uvc" and sys.platform == "darwin":
            self._select_by_data(self.cb_capture,"bridge")
            cap_key = "bridge"  # macOS GUI never opens numeric OpenCV camera indexes.
        if cap_key == "bridge":
            if self._bridge_process is None:
                self._pending_start = True
                self.start_capture_bridge()
                self.view.setText("正在启动采集卡；收到真实首帧后会自动开始，不用再点一次启动。")
                return
            if not self._bridge_ready:
                self._pending_start = True
                self.view.setText("采集进程已启动，正在等采集卡真实首帧；收到后自动开始。不会回退本机摄像头。")
                return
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
        if not background:
            try:
                pipe=AimPipeline(self.cfg)
                self.pipe=pipe
                if not pipe.output.open():raise RuntimeError("输出设备打开失败")
                if pipe.output.backend_name == "makcu":
                    from src.makcu_connection import verify_connection
                    verify_connection(pipe.output.backend)
                pipe.keys.sim_hold=self.chk_sim.isChecked()
                pipe.keys.sim_mode=self.cb_sim_mode.currentData() or "rifle"
                pipe.start();self.view.setText("运行中…")
            except Exception as exc:
                self.stop_pipe();self.view.setText(f"启动失败，输出已停止：{exc}")
            return
        self._cancel_start=False
        self.cb_makcu_port.setEnabled(False); self.cb_makcu_baud.setEnabled(False)
        self.btn_start.setEnabled(False);self.cb_game.setEnabled(False)
        self.view.setText("正在后台加载模型和采集…界面可继续操作，停止可取消启动。")
        self._starter=PipelineStarter(self.cfg,self.chk_sim.isChecked(),self.cb_sim_mode.currentData() or "rifle",self)
        self._starter.ready.connect(self._pipeline_ready)
        self._starter.failed.connect(self._pipeline_failed)
        self._starter.finished.connect(self._pipeline_start_finished)
        self._starter.start()

    def _pipeline_ready(self, pipe):
        if not self._cancel_start and not self._closing:
            self._keep_awake(True)
        if self._cancel_start or self._closing:
            pipe.stop();self.view.setText("启动已取消，输出保持停止")
        else:
            self.pipe=pipe
            try:
                pipe.start();self.view.setText("运行中…")
                if pipe.output.backend_name == "makcu": self.makcu_status.setText(f"运行中：{pipe.output.backend.port} @ {pipe.output.backend.baud}；启动握手通过。")
            except Exception as exc:
                self.stop_pipe();self.view.setText(f"启动失败，输出已停止：{exc}")

    def _pipeline_failed(self, message):
        self.view.setText(f"启动失败，输出已停止：{message}")

    def _pipeline_start_finished(self):
        thread=self._starter;self._starter=None
        self.btn_start.setEnabled(True)
        self.cb_makcu_port.setEnabled(True); self.cb_makcu_baud.setEnabled(True)
        self.cb_game.setEnabled(self._import_process is None)
        if thread is not None:thread.deleteLater()
        if self._closing:QTimer.singleShot(0,self.close)

    def stop_pipe(self) -> bool:
        self._pending_start = False
        self._keep_awake(False)
        if self._starter is not None:self._cancel_start=True
        if self.pipe is not None:
            try:self.pipe.stop()
            except Exception as exc:
                self.status.setText(f"正在安全停止：{exc}")
                return False
            self.pipe=None
            if hasattr(self, "makcu_status"): self.makcu_status.setText("运行已停止，流水线串口已释放。")
        # 停止后必须清空预览：旧画面留着会被误判成"采集卡冻结"
        try:
            self.view.setPixmap(QPixmap())
            self.view.setText("已停止（画面已清空，不是采集冻结）")
            if hasattr(self, "recoil_status"): self.recoil_status.setText("已停止；不会下压")
            if hasattr(self, "input_panel"):
                self.input_panel.update_live(None)
        except Exception:
            pass
        return True

    def _keep_awake(self, on: bool) -> None:
        if on:
            if self._caffeinate is not None:
                return
            try:
                process = QProcess(self)
                process.setProgram("/usr/bin/caffeinate")
                process.setArguments(["-d", "-i", "-w", str(os.getpid())])
                process.start()
                self._caffeinate = process
                self.status.setText("已阻止显示器休眠（运行期间不会熄屏）")
            except Exception as exc:
                self.status.setText(f"阻止休眠失败：{exc}")
        else:
            if self._caffeinate is not None:
                try:
                    self._caffeinate.kill()
                    self._caffeinate.waitForFinished(500)
                except Exception:
                    pass
                self._caffeinate = None

    def start_capture_bridge(self):
        if self._bridge_process is not None:return
        from src.runtime import task_command
        bridge=self.cfg.get("capture",{}).get("bridge",{})
        program,args=task_command("capture-server",["--source","uvc","--device-name",str(bridge.get("device_name","Live Gamer Ultra-Video")),
            "--width",str(bridge.get("width",1920)),"--height",str(bridge.get("height",1080)),
            "--fps",str(bridge.get("fps",60)),"--transport","shm",
            "--socket",str(bridge.get("socket","/tmp/dfaim_capture.sock")),"--shm",str(bridge.get("shm_path","/tmp/dfaim_frame.shm"))])
        if bridge.get("device_uid"):args += ["--device-uid",str(bridge["device_uid"])]
        self._bridge_buffer=b"";self._bridge_ready=False;self._bridge_last_error=""
        process=QProcess(self);self._bridge_process=process
        process.setWorkingDirectory(str(ROOT));process.setProcessChannelMode(QProcess.MergedChannels)
        self._bridge_log=(ROOT/"logs/capture-bridge.log");self._bridge_log.parent.mkdir(exist_ok=True)
        process.readyReadStandardOutput.connect(self._capture_bridge_log)
        process.finished.connect(self._capture_bridge_finished)
        process.errorOccurred.connect(lambda error:self._capture_bridge_finished() if error==QProcess.ProcessError.FailedToStart else None)
        process.start(program,args)
        self.capture_status.setText("采集桥启动中；目标GC553，等待真实首帧。不会改动Windows显示设置。")
        self.status.setText("采集桥启动中；不会自动授予相机权限或改用本机摄像头。")

    def _continue_pending_start(self):
        if not self._pending_start:
            return
        self._pending_start = False
        self.status.setText("采集卡首帧已到，自动开始运行…")
        QTimer.singleShot(300, self.start_pipe)

    def _capture_bridge_log(self):
        if self._bridge_process is None:return
        raw=bytes(self._bridge_process.readAllStandardOutput())
        text=raw.decode("utf-8",errors="replace")
        with self._bridge_log.open("a") as stream:stream.write(text)
        self._bridge_buffer += raw
        while b"\n" in self._bridge_buffer:
            line,self._bridge_buffer=self._bridge_buffer.split(b"\n",1)
            self._capture_bridge_event(line.decode("utf-8",errors="replace"))

    def _capture_bridge_event(self,line):
        try:event=json.loads(line)
        except (ValueError,TypeError):return
        kind=event.get("event")
        if kind=="ready":
            self._bridge_ready=True
            self._continue_pending_start()
            self.capture_status.setText(f"GC553真实首帧已到：{event['width']}×{event['height']}；可以点击顶部启动。")
        elif kind=="stats":
            self._bridge_ready=True
            self._continue_pending_start()
            fps=float(event.get('measured_fps',0))
            self.capture_status.setText(f"GC553采集实测 {fps:.2f} 帧/秒 · {event.get('frames',0)}帧 · 丢帧回调 {event.get('dropped_callbacks',0)}（不是端到端延迟）")
        elif kind in ("waiting","configured","permission"):
            if kind=="waiting":self._bridge_ready=False
            self.capture_status.setText(event.get("message","等待真实视频帧"))
        elif kind=="error":
            self._bridge_last_error=event.get("message","采集启动失败")
            self._pending_start=False
            self._bridge_ready=False;self.capture_status.setText(self._bridge_last_error)

    def _capture_bridge_finished(self,*args):
        if self._bridge_process is not None:self._capture_bridge_log()
        process=self._bridge_process;self._bridge_process=None;self._bridge_ready=False
        if process is not None:process.deleteLater()
        message=self._bridge_last_error or "采集桥已退出，未改用本机摄像头或模拟画面。"
        self.capture_status.setText(message);self.status.setText(message)

    def stop_capture_bridge(self):
        if self._bridge_process is not None:
            process=self._bridge_process;process.terminate()
            QTimer.singleShot(4000,lambda:process.kill() if self._bridge_process is process else None)

    def toggle_pause(self) -> None:
        if self.pipe:
            self.pipe.pause()

    # ------------------------------------------------------------ 刷新
    def on_tick(self) -> None:
        if self.pipe is None:
            if hasattr(self, "input_panel"):
                self.input_panel.update_live(None)
            return
        self.pipe.keys.sim_hold = self.chk_sim.isChecked() and self.pipe.output.backend_name == "null"
        res = self.pipe.read_result()
        snap = self.pipe.snapshot(res)
        if hasattr(self, "input_panel"):
            self.input_panel.update_live(snap)
        if not self.cb_curve.hasFocus() and not self.curve_strength.hasFocus() and not self.curve_duration.hasFocus(): self.refresh_curve_controls(snap["curve"])
        recoil = snap.get("recoil") or {}
        self.recoil_status.setText("补偿中：前侧键＋左键" if recoil.get("active") else
                                   ("待命：按住物理前侧键＋左键" if recoil.get("enabled") else "后坐补偿已关闭"))
        for path,value in snap.get("effective_parameters",{}).items():
            if path not in self.sliders:continue
            slider,spin=self.sliders[path]
            if slider.isSliderDown() or spin.hasFocus():continue
            row=next(row for row in SLIDERS if row[1]==path)
            slider.blockSignals(True);spin.blockSignals(True)
            slider.setValue(self._to_slider(value,row[2],row[3]));spin.setValue(value)
            slider.blockSignals(False);spin.blockSignals(False)
        self.cb_profile.blockSignals(True)
        self._select_by_data(self.cb_profile,snap.get("profile"))
        self.cb_profile.blockSignals(False)

        # Display the exact inference frame paired with the frozen detection/tracking result.
        src = res.frame
        ts = res.ts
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
            img = overlay.draw_debug(src, res.tracks, res.aim, res.zoom_state or self.pipe._zoom_state,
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
            if cap_stats.get("producer_fps") is not None:
                bridge_info += f" ｜ 采集实测 {cap_stats['producer_fps']:.2f}帧/秒"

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
        input_info = snap.get("input") or {}
        if snap.get("input_backend") == "makcu":
            held = "、".join(input_info.get("keys") or []) or "无"
            self.status.setText(self.status.text() +
                                f" ｜ 鼠标 {held}" +
                                ("" if input_info.get("fresh", True) else " ｜ 按键数据过期，输出已停"))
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
            f"目标点抖动  {snap.get('jitter_px', 0):.2f} 像素  ← 越小越稳，>3 说明在被框抖带着走",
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
            held = "、".join((snap.get("input") or {}).get("keys") or []) or "无"
            print(f"[app] 帧={snap['steps']} 处理={lat['fps']:.0f}/秒 "
                  f"预览帧龄={self._preview_age:.0f}毫秒 开镜={snap['zoom']} "
                  f"状态={snap['state']} 目标数={snap['tracks']} 已锁定={snap['target_id']} "
                  f"误差={snap['err_px']:.1f}px 目标点抖动={snap.get('jitter_px', 0):.1f}px 下发={snap['counts']} "
                  f"下发速率={snap.get('emit_rate', 0):.0f}/秒 推理={lat['detect']:.1f}毫秒 "
                  f"下发间隔P95={(snap.get('output_motion') or {}).get('interval_p95_ms')}毫秒 "
                  f"串口锁等待P95={((snap.get('output_motion') or {}).get('link') or {}).get('move_lock_wait_p95_ms')}毫秒 "
                  f"端到端={lat['total_ms']:.1f}毫秒 档位={snap['profile']} "
                  f"模式={snap.get('mode_label')} 按住={held} armed={snap['armed']} "
                  f"暂停={snap['paused']} 故障={snap.get('fault') or '无'}", flush=True)

    def closeEvent(self, ev) -> None:  # noqa: N802
        if self._makcu_worker is not None:
            self._closing = True; self._makcu_cancel = True
            ev.ignore(); return
        self._close_idle_makcu()
        if self._starter is not None:
            self._closing=True;self._cancel_start=True
            self.status.setText("加载正在取消，完成安全清理后关闭")
            ev.ignore();return
        if self._import_process is not None:
            self.status.setText("模型导入正在写入，请等待完成后关闭")
            ev.ignore()
            return
        if not self.stop_pipe():ev.ignore();return
        self.windows_input_panel.close_receiver()
        if self._bridge_process is not None:
            process=self._bridge_process;process.terminate()
            if not process.waitForFinished(4000):process.kill();process.waitForFinished(500)
        super().closeEvent(ev)


def selftest(cfg, seconds: float) -> int:
    # A self-test must never send synthetic targets to a real output device.
    import copy
    cfg=copy.deepcopy(cfg)
    for key,value in [("output.backend","null"),("hotkey.backend","none"),("trigger.enable",False),("recoil.enable",False)]:cfg.set_path(key,value)
    # 自检用固定场景，避免"目标刚好不在视野内"导致结果随机
    if str(cfg.get_path("capture.backend")) == "mock":
        cfg.set_path("capture.mock.spawn_near_center", True)
    cfg.set_path("bindings.games." + cfg.get_path("game.id", "delta_force"), {"enable": False, "rules": []})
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
    app.setStyle("Fusion")
    win = MainWindow(cfg, auto_start=not getattr(sys, "frozen", False))
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
