"""鼠标输入面板：只用 MAKCU 上的物理鼠标控制一切，不需要游戏机键盘。

面板只负责三件事：
  1. 选择输入来源（默认 MAKCU 鼠标）；
  2. 把 MAKCU 真实读到的按键状态显示出来（按下/松开/数据是否新鲜）；
  3. 告诉用户当前每个鼠标键分配到什么功能。
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel,
                               QPushButton, QGroupBox, QGridLayout, QScrollArea, QCheckBox)
from .ui_widgets import SpaciousComboBox as QComboBox

BUTTONS = [("mouse.left", "左键"), ("mouse.right", "右键"), ("mouse.middle", "中键"),
           ("mouse.back", "后侧键"), ("mouse.forward", "前侧键")]
KEY_CN = {key: cn for key, cn in BUTTONS}
SOURCE_CHOICES = [("MAKCU 鼠标（推荐，直读物理按键）", "makcu"),
                  ("Windows 游戏机（网络输入桥，备用）", "windows"),
                  ("Mac 本机键鼠", "auto"),
                  ("不读取实体输入（仅界面模拟）", "none")]

CHIP_ON = "background:#1f5f4f;border:1px solid #57d7b4;color:#b8ffe9;border-radius:8px;padding:10px 4px;font-weight:600;"
CHIP_OFF = "background:#182434;border:1px solid #2f445c;color:#7f93aa;border-radius:8px;padding:10px 4px;"
CHIP_STALE = "background:#3a2a1c;border:1px solid #9a6b31;color:#ffd9a8;border-radius:8px;padding:10px 4px;"


class MouseInputPanel(QWidget):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.chips: dict[str, QLabel] = {}
        # 放进滚动区：窗口矮的时候内容不会被压扁导致文字重叠
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QScrollArea.NoFrame)
        outer.addWidget(scroll)
        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(14)

        box = QGroupBox("输入来源")
        form = QFormLayout(box)
        form.setSpacing(12)
        self.source = QComboBox()
        for label, key in SOURCE_CHOICES:
            self.source.addItem(label, key)
        mode = str(window.cfg.get_path("hotkey.backend", "makcu")).lower()
        if mode not in ("makcu", "windows", "auto", "none"):
            mode = "makcu"
        self.source.setCurrentIndex(max(0, self.source.findData(mode)))
        form.addRow("从哪里读按键", self.source)
        self.btn_apply = QPushButton("应用输入来源（会先停止运行）")
        self.btn_apply.clicked.connect(self.apply_source)
        form.addRow(self.btn_apply)
        layout.addWidget(box)

        live = QGroupBox("MAKCU 实时按键（真实物理状态，不是界面模拟）")
        grid = QGridLayout(live)
        grid.setSpacing(8)
        for i, (key, cn) in enumerate(BUTTONS):
            chip = QLabel(f"{cn}\n—")
            chip.setAlignment(Qt.AlignCenter)
            chip.setStyleSheet(CHIP_OFF)
            chip.setMinimumHeight(54)
            self.chips[key] = chip
            grid.addWidget(chip, 0, i)
        self.live_note = QLabel("未启动。启动后这里显示真实按键；串口断开会直接变灰并停止输出。")
        self.live_note.setWordWrap(True)
        self.live_note.setObjectName("caption")
        grid.addWidget(self.live_note, 1, 0, 1, len(BUTTONS))
        layout.addWidget(live)

        extra = QGroupBox("后坐力补偿（可随时开关）")
        extra_layout = QVBoxLayout(extra)
        self.chk_recoil = QCheckBox("按住开火时自动下压（补偿枪口上扬）")
        self.chk_recoil.setChecked(bool(window.cfg.get_path("recoil.enable", False)))
        self.chk_recoil.toggled.connect(window.toggle_recoil)
        window.chk_recoil_mouse = self.chk_recoil
        extra_layout.addWidget(self.chk_recoil)
        recoil_note = QLabel("补偿是前馈：一按住就按速度往下压，不等目标被顶出画面才反应。"
                             "不同枪后坐力不同，压多了准星会往下沉，压少了还会上扬——"
                             "在 config.yaml 里调 recoil.down_px_per_s（默认 120）。")
        recoil_note.setWordWrap(True)
        recoil_note.setObjectName("caption")
        extra_layout.addWidget(recoil_note)
        layout.addWidget(extra)

        mapping = QGroupBox("鼠标功能分配（全部功能都在鼠标上）")
        map_layout = QVBoxLayout(mapping)
        self.mapping_label = QLabel("—")
        self.mapping_label.setWordWrap(True)
        self.mapping_label.setTextFormat(Qt.PlainText)
        self.mapping_label.setMinimumHeight(110)
        map_layout.addWidget(self.mapping_label)
        hint = QLabel("全部按键都从 MAKCU 读取：游戏机键盘不参与，Mac 上也不需要任何输入软件。")
        hint.setWordWrap(True)
        hint.setObjectName("caption")
        map_layout.addWidget(hint)
        layout.addWidget(mapping)
        layout.addStretch()

        self.refresh_mapping()
        self.source.currentIndexChanged.connect(lambda _: self.refresh_mapping())

    # ------------------------------------------------------------------ #
    def sync_config(self, save: bool = False) -> None:
        cfg = self.window.cfg
        cfg.set_path("hotkey.backend", self.source.currentData())
        cfg.set_path("hotkey.keys", cfg.get_path("hotkey.keys", None) or
                     ["left", "right", "middle", "ms1", "ms2"])
        cfg.set_path("hotkey.poll_ms", cfg.get_path("hotkey.poll_ms", 14))
        cfg.set_path("hotkey.full_every", cfg.get_path("hotkey.full_every", 3))
        cfg.set_path("hotkey.stale_ms", cfg.get_path("hotkey.stale_ms", 200))
        cfg.set_path("input.pause_key", "mouse.middle")
        # 侧键功能默认留空：保持用户在配置里的选择，不强行打开
        cfg.set_path("input.cycle_key", cfg.get_path("input.cycle_key", "") or "")
        cfg.set_path("input.trigger_key", cfg.get_path("input.trigger_key", "") or "")
        cfg.set_path("modes.rifle_key", "mouse.left")
        cfg.set_path("modes.sniper_key", "mouse.right")
        if save:
            cfg.save()

    def apply_source(self) -> None:
        if self.window._busy_settings():
            self.live_note.setText("正在连接或加载，请等当前任务结束再改输入来源。")
            return
        if not self.window.stop_pipe():
            return
        self.sync_config(save=True)
        mode = self.source.currentData()
        if mode == "makcu":
            if self.window.cfg.get_path("output.backend", "null") != "makcu":
                self.live_note.setText("已切到 MAKCU 输入。请到「MAKCU / 输出」页把输出方式也设为 MAKCU 串口并连接——输入和输出共用同一个端口。")
            else:
                self.live_note.setText("已切到 MAKCU 输入。点顶部「启动」，然后按一下左键看这里是否变绿。")
        elif mode == "windows":
            self.live_note.setText("已切到 Windows 网络桥。需要游戏机上运行输入桥程序，并到「Windows 桥」页启动接收。")
        else:
            self.live_note.setText("已切换输入来源。运行已停止。")

    # ------------------------------------------------------------------ #
    def refresh_mapping(self) -> None:
        cfg = self.window.cfg
        rows = []
        try:
            from .bindings import game_bindings
            doc = game_bindings(cfg)
            if doc.get("enable"):
                for rule in doc.get("rules", []):
                    if not rule.get("enabled"):
                        continue
                    key = KEY_CN.get(rule.get("key"), rule.get("key", ""))
                    action = {"aim": "锁定", "trigger": "开火",
                              "aim_trigger": "锁定+开火"}.get(rule.get("action"), rule.get("action"))
                    rows.append(f"● {key} 按住 → {action}（{rule.get('name', '')}）")
        except Exception:                                       # noqa: BLE001
            pass
        if not rows:
            rows.append("● 左键按住 → 锁定（需在「按键规则」页启用自定义按键）")
        rows.append("● 中键 单击 → 总开关（暂停 / 恢复）")
        rows.append("● 后侧键 单击 → 切换行为档位（直锁 / 均衡 / 激进）")
        rows.append("● 前侧键 单击 → 自动开火开关")
        self.mapping_label.setText("\n".join(rows))

    def update_live(self, snap: dict | None) -> None:
        if not snap:
            for chip in self.chips.values():
                chip.setStyleSheet(CHIP_OFF)
                chip.setText(chip.text().split("\n")[0] + "\n—")
            self.live_note.setText("未启动。点顶部「启动」后这里显示真实按键。")
            return
        if snap.get("input_error"):
            self.live_note.setText("输入来源不可用：" + snap["input_error"])
        info = snap.get("input") or {}
        backend = snap.get("input_backend", "none")
        fresh = bool(info.get("fresh")) and info.get("ok", False)
        keys = set(info.get("keys") or [])
        for key, chip in self.chips.items():
            name = chip.text().split("\n")[0]
            if backend != "makcu":
                chip.setStyleSheet(CHIP_OFF)
                chip.setText(f"{name}\n不适用")
            elif not fresh:
                chip.setStyleSheet(CHIP_STALE)
                chip.setText(f"{name}\n无数据")
            elif key in keys:
                chip.setStyleSheet(CHIP_ON)
                chip.setText(f"{name}\n按下")
            else:
                chip.setStyleSheet(CHIP_OFF)
                chip.setText(f"{name}\n松开")
        paused = "（已暂停，中键可恢复）" if snap.get("paused") else ""
        if backend == "makcu":
            age = info.get("age_ms", 0.0)
            state = "数据新鲜" if fresh else "数据过期 → 输出已停"
            self.live_note.setText(
                f"来源 MAKCU · {state} · {age:.0f} 毫秒前更新 · 掩码 {info.get('mask', 0)}"
                f" · 读取 {info.get('reads', 0)} 次 / 错误 {info.get('errors', 0)} {paused}")
        else:
            self.live_note.setText(f"当前来源：{backend} {paused}")
