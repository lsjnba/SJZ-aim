"""单条按键规则编辑器：键盘实按录入，鼠标明确列表选择。"""
import copy
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QFormLayout, QWidget, QLabel, QLineEdit,
                               QPushButton, QCheckBox, QDoubleSpinBox, QDialogButtonBox,
                               QGroupBox, QScrollArea)
from .ui_widgets import SpaciousComboBox as QComboBox
from .bindings import MOUSE_CHOICES, PROFILE_CHOICES, TRIGGER_LIMITS, validate_bindings
from .profiles import upgrade_parameters
from .keys import MAC_KEYCODES

class KeyCaptureButton(QPushButton):
    def __init__(self, key, parent=None, input_provider=None):
        super().__init__(parent)
        self.key = key; self.waiting = False; self.input_provider = input_provider; self._ignored = set()
        self.remote_timer = QTimer(self); self.remote_timer.timeout.connect(self._poll_remote); self.remote_timer.start(25)
        self.setFocusPolicy(Qt.StrongFocus)
        self.clicked.connect(self.begin)
        self._label()
    def _label(self): self.setText("按下一个键（Esc 取消）" if self.waiting else "点击录入：" + self.key.upper())
    def begin(self):
        self.waiting = True
        self._ignored = set(self.input_provider.snapshot()["keys"]) if self.input_provider else set()
        self._label(); self.setFocus()
        if self.input_provider: self.setText("请在 Windows 按一个键（Esc 取消）")
    def _poll_remote(self):
        if not self.waiting or self.input_provider is None: return
        keys = set(self.input_provider.snapshot()["keys"])
        self._ignored.intersection_update(keys)
        candidates = sorted(k for k in keys-self._ignored if not k.startswith("mouse.") and k != "f8")
        if candidates:
            self.key = candidates[0]; self.waiting = False; self._label()
    def keyPressEvent(self, event):
        if not self.waiting: return super().keyPressEvent(event)
        if event.isAutoRepeat(): event.accept(); return
        code = event.key()
        if code == Qt.Key_Escape:
            self.waiting = False; self._label(); event.accept(); return
        if self.input_provider is not None:
            self.setText("请在 Windows 游戏机按键，不是 Mac 键盘"); event.accept(); return
        special = {Qt.Key_Space:"space", Qt.Key_Tab:"tab", Qt.Key_Return:"enter", Qt.Key_Enter:"enter",
                   Qt.Key_Shift:"shift", Qt.Key_Control:"ctrl", Qt.Key_Alt:"alt", Qt.Key_Meta:"cmd",
                   Qt.Key_Backspace:"backspace", Qt.Key_Delete:"delete", Qt.Key_Home:"home", Qt.Key_End:"end",
                   Qt.Key_PageUp:"pageup", Qt.Key_PageDown:"pagedown", Qt.Key_Left:"left", Qt.Key_Right:"right",
                   Qt.Key_Up:"up", Qt.Key_Down:"down"}
        if Qt.Key_F1 <= code <= Qt.Key_F12: key = "f" + str(code - Qt.Key_F1 + 1)
        elif Qt.Key_A <= code <= Qt.Key_Z: key = chr(code).lower()
        elif Qt.Key_0 <= code <= Qt.Key_9: key = chr(code)
        else: key = special.get(code, event.text().lower())
        if key not in MAC_KEYCODES or key == "f8":
            self.setText("此键不支持 / F8 为暂停键，请重新按键")
        else:
            self.key = key; self.waiting = False; self._label()
        event.accept()
    def event(self, event):
        # Tab normally moves focus before keyPressEvent can see it.
        from PySide6.QtCore import QEvent
        if self.waiting and event.type() == QEvent.KeyPress:
            self.keyPressEvent(event); return True
        return super().event(event)

MAKCU_MOUSE_CHOICES = [("左键", "mouse.left"), ("右键", "mouse.right"),
                       ("中键 / 滚轮按下", "mouse.middle"), ("后侧键（按钮 4）", "mouse.back"),
                       ("前侧键（按钮 5）", "mouse.forward")]


class RuleEditor(QDialog):
    def __init__(self, rule, slider_rows, parent=None, input_provider=None, input_backend="makcu"):
        super().__init__(parent)
        rule = copy.deepcopy(rule); upgrade_parameters(rule["parameters"])
        self.rule = copy.deepcopy(rule); self.input_provider = input_provider
        self.input_backend = str(input_backend or "makcu").lower()
        self.makcu = self.input_backend == "makcu"
        self.setWindowTitle("独立按键规则")
        self.resize(680, 730)
        layout = QVBoxLayout(self)
        # 全部参数一页到底：按键、锁定参数、扳机参数、曲线都在同一屏，
        # 不再用标签页分家（用户明确要求"和默认参数一样的位置调扳机"）。
        scroll = QScrollArea(self); scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        layout.addWidget(scroll, 1)
        content = QWidget(); scroll.setWidget(content)
        page_layout = QVBoxLayout(content); page_layout.setSpacing(12)

        key_box = QGroupBox("按键与功能"); page_layout.addWidget(key_box)
        form = QFormLayout(key_box); form.setSpacing(12)
        self.name = QLineEdit(rule["name"]); self.name.setMaxLength(60); form.addRow("规则名称", self.name)
        self.enabled = QCheckBox("启用此规则"); self.enabled.setChecked(rule["enabled"]); form.addRow(self.enabled)
        self.kind = QComboBox()
        self.kind.addItem("鼠标：列表选择（MAKCU 直接读）", "mouse")
        self.kind.addItem("键盘：实按录入（需要键盘来源）", "keyboard")
        mouse_keys = [key for _l, key in (MAKCU_MOUSE_CHOICES if self.makcu else MOUSE_CHOICES)]
        want = "mouse" if (self.makcu or rule["key"] in mouse_keys) else "keyboard"
        self.kind.setCurrentIndex(max(0, self.kind.findData(want)))
        form.addRow("输入类型", self.kind)
        self.capture = KeyCaptureButton(rule["key"] if not rule["key"].startswith("mouse.") else "f", input_provider=input_provider)
        form.addRow("键盘按键", self.capture)
        self.mouse = QComboBox()
        for label, key in (MAKCU_MOUSE_CHOICES if self.makcu else MOUSE_CHOICES):
            self.mouse.addItem(label, key)
        index = self.mouse.findData(rule["key"])
        if index >= 0:
            self.mouse.setCurrentIndex(index)
        elif self.makcu:
            self.mouse.setCurrentIndex(0)
        form.addRow("鼠标按键", self.mouse)
        def kind_changed():
            mouse = self.kind.currentData() == "mouse"
            self.capture.setEnabled(not mouse); self.mouse.setEnabled(mouse)
        self.kind.currentIndexChanged.connect(kind_changed); kind_changed()
        if self.makcu:
            self.capture.setEnabled(False)
            self.capture.setText("MAKCU 模式只读物理鼠标按键，不需要键盘录入")
        self.action = QComboBox()
        self.action.addItem("只锁定（按住锁人，不开火）", "aim")
        self.action.addItem("只扳机（识别到人就开火，不拉枪）", "trigger")
        self.action.addItem("锁定 + 扳机（按住拉枪甩过去并开火）", "aim_trigger")
        self.action.setCurrentIndex(max(0, self.action.findData(rule["action"])))
        form.addRow("规则功能", self.action)
        self.trigger = QCheckBox("启用本规则扳机（仍须总开关允许）")
        self.trigger.setChecked(rule["trigger"]["enable"]); form.addRow(self.trigger)
        self.recoil = QCheckBox("本规则允许后坐力补偿（仍须总开关允许）")
        self.recoil.setChecked(rule["recoil"])
        self.recoil.hide()  # 旧逐发许可仅保留数据兼容；手动补偿统一在瞄准参数页。
        hint = QLabel("按住生效，松开释放。锁定与扳机可分别绑定不同键；多条同时按下时各取列表最靠前的规则。"
                      "仅扳机不发锁定位移。"
                      "MAKCU 模式只能绑左键/右键/中键/后侧键/前侧键这五个物理键（固件只上报这五个），"
                      "不需要键盘，也不需要 Windows 端任何程序。")
        hint.setWordWrap(True); form.addRow(hint)
        param_box = QGroupBox("锁定参数"); page_layout.addWidget(param_box)
        parameter_form = QFormLayout(param_box); parameter_form.setSpacing(9)
        self.parameters = {}
        for label, path, lo, hi, step, dp, tip in slider_rows:
            spin = QDoubleSpinBox(); spin.setDecimals(dp); spin.setRange(lo, hi); spin.setSingleStep(step)
            spin.setValue(rule["parameters"][path]); spin.setToolTip(tip)
            parameter_form.addRow(label, spin); self.parameters[path] = spin
        self.profile = QComboBox()
        for label, key in PROFILE_CHOICES: self.profile.addItem(label, key)
        self.profile.setCurrentIndex(max(0, self.profile.findData(rule["parameters"]["humanize.profile"])))
        parameter_form.addRow("独立行为档位", self.profile)
        trigger_box = QGroupBox("扳机参数（本规则要开火时才用）"); page_layout.addWidget(trigger_box)
        trigger_form = QFormLayout(trigger_box); trigger_form.setSpacing(9)
        labels = {"radius_px":"扳机半径（像素）", "err_tolerance_px":"误差容限（像素）", "settle_frames":"稳定帧数",
                  "first_shot_ms":"首发等待（毫秒）", "burst.shots":"每轮发数", "burst.interval_ms":"发射间隔（毫秒）", "burst.rest_ms":"轮间休息（毫秒）"}
        self.trigger_parameters = {}
        for path, (lo, hi) in TRIGGER_LIMITS.items():
            value = rule["trigger"]
            for key in path.split("."): value = value[key]
            spin = QDoubleSpinBox(); spin.setDecimals(0); spin.setRange(lo, hi); spin.setValue(value)
            trigger_form.addRow(labels[path], spin); self.trigger_parameters[path] = spin
        curve_box = QGroupBox("拉枪曲线"); page_layout.addWidget(curve_box)
        curve_form = QFormLayout(curve_box); curve_form.setSpacing(9)
        from .humanize import CURVE_CHOICES
        self.curve_kind = QComboBox()
        for key,label in CURVE_CHOICES:self.curve_kind.addItem(label,key)
        self.curve_kind.setCurrentIndex(max(0,self.curve_kind.findData(rule["parameters"]["humanize.curve.kind"])))
        curve_form.addRow("拉枪曲线",self.curve_kind)
        for key,label,lo,hi in (("strength","曲线强度",0,1),("duration_scale","拉枪时长倍率",.5,2)):
            spin=QDoubleSpinBox();spin.setRange(lo,hi);spin.setDecimals(2);spin.setSingleStep(.05);spin.setValue(rule["parameters"]["humanize.curve."+key])
            self.parameters["humanize.curve."+key]=spin;curve_form.addRow(label,spin)
        note=QLabel("三种进度曲线均不代表反作弊安全性。默认最小跃度；独立规则优先于通用参数。")
        note.setWordWrap(True);curve_form.addRow(note)
        self.error = QLabel(); self.error.setWordWrap(True); layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("保存规则")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject); layout.addWidget(buttons)
    def accept(self):
        rule = copy.deepcopy(self.rule)
        rule.update(name=self.name.text().strip(), enabled=self.enabled.isChecked(),
                    key=self.mouse.currentData() if self.kind.currentData() == "mouse" else self.capture.key,
                    recoil=self.recoil.isChecked())
        rule["action"] = "trigger" if self.action.currentData() == "trigger" else ("aim_trigger" if self.trigger.isChecked() else "aim")
        rule["parameters"] = {key: spin.value() for key, spin in self.parameters.items()}
        rule["parameters"]["humanize.profile"] = self.profile.currentData()
        rule["parameters"]["humanize.curve.kind"] = self.curve_kind.currentData()
        rule["trigger"]["enable"] = self.trigger.isChecked()
        for path, spin in self.trigger_parameters.items():
            parts = path.split("."); current = rule["trigger"]
            for key in parts[:-1]: current = current[key]
            current[parts[-1]] = int(spin.value())
        try: validate_bindings({"enable": True, "rules": [rule]})
        except Exception as exc: self.error.setText(str(exc)); return
        if self.makcu and rule["key"] not in [k for _l, k in MAKCU_MOUSE_CHOICES]:
            self.error.setText("MAKCU 只上报这五个物理键，请从列表里选"); return
        self.rule = rule; super().accept()
