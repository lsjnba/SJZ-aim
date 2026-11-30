"""Windows 游戏机网络输入桥面板（备用方案，不是本机默认输入）。

本机默认输入是「鼠标输入（MAKCU）」页：直接读 MAKCU 上的物理鼠标。
这一页只在用户确实要跑双机网络桥时才需要。
"""
import secrets
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QWidget, QFormLayout, QVBoxLayout, QHBoxLayout, QLabel,
                               QPushButton, QLineEdit, QDoubleSpinBox, QFileDialog, QMessageBox)
from .windows_input import acquire_remote, export_pairing, local_address


class WindowsInputPanel(QWidget):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.receiver = None
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        head = QLabel("备用：Windows 游戏机网络输入桥。当前默认输入是 MAKCU 鼠标，不需要这一页。")
        head.setWordWrap(True)
        head.setObjectName("caption")
        form.addRow(head)
        self.port = QDoubleSpinBox()
        self.port.setDecimals(0)
        self.port.setRange(1024, 65535)
        self.port.setValue(window.cfg.get_path("hotkey.remote.port", 39741))
        self.host = QLineEdit(local_address())
        self.host.setPlaceholderText("Mac 的局域网 IPv4 地址")
        self.token = QLineEdit(window.cfg.get_path("hotkey.remote.token", ""))
        self.token.setReadOnly(True)
        self.token.setEchoMode(QLineEdit.Password)
        form.addRow("Mac 接收端口（UDP）", self.port)
        form.addRow("Windows 连接此地址", self.host)
        form.addRow("配对密钥（勿公开）", self.token)
        row = QHBoxLayout()
        self.btn_token = QPushButton("生成 / 重置配对")
        self.btn_export = QPushButton("导出 Windows 包")
        self.btn_token.clicked.connect(self.generate)
        self.btn_export.clicked.connect(self.export_dialog)
        row.addWidget(self.btn_token)
        row.addWidget(self.btn_export)
        layout.addLayout(row)
        row = QHBoxLayout()
        self.btn_start = QPushButton("启动输入接收")
        self.btn_stop = QPushButton("停止输入接收")
        self.btn_start.clicked.connect(self.start_receiver)
        self.btn_stop.clicked.connect(self.stop_receiver)
        row.addWidget(self.btn_start)
        row.addWidget(self.btn_stop)
        layout.addLayout(row)
        self.status = QLabel("未接收。要用这一页，先把「鼠标输入」页的来源改成 Windows 网络桥，"
                             "再导出配对包到游戏机并手动启动输入桥。")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        note = QLabel("两台电脑须在可互通的可信网络，系统时间误差不超过5秒。只转发当前按住状态，不保存历史；"
                      "250毫秒收不到有效状态即视为全部松开。Windows桥只支持标准五键鼠标。")
        note.setWordWrap(True)
        note.setObjectName("caption")
        layout.addWidget(note)
        layout.addStretch()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(150)

    def sync_config(self, save: bool = False) -> None:
        cfg = self.window.cfg
        cfg.set_path("hotkey.remote.port", int(self.port.value()))
        cfg.set_path("hotkey.remote.bind", "0.0.0.0")
        cfg.set_path("hotkey.remote.token", self.token.text())
        cfg.set_path("hotkey.remote.stale_ms", 250)
        if save:
            cfg.save()

    def generate(self):
        if self.window._busy_settings():
            return
        if self.token.text() and QMessageBox.question(
                self, "重置配对", "旧 Windows 配对包将失效，是否继续？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        if not self.window.stop_pipe():
            return
        self.close_receiver()
        self.token.setText(secrets.token_hex(32))
        try:
            self.sync_config(save=True)
            self.status.setText("配对配置已生成。请导出包到 Windows；密钥只存本机配置，不写日志。")
        except Exception as exc:
            self.status.setText(str(exc))

    def start_receiver(self):
        if self.receiver is not None:
            return True
        if self.window._busy_settings():
            self.status.setText("请等待当前任务结束")
            return False
        try:
            if not self.token.text():
                self.token.setText(secrets.token_hex(32))
            self.sync_config(save=True)
            self.window.cfg.set_path("hotkey.backend", "windows")
            self.receiver = acquire_remote(self.window.cfg.get_path("hotkey.remote", {}))
            self.port.setEnabled(False)
            self.status.setText("接收已启动，等待有效的 Windows 状态。尚未收到输入不等于已连接。")
            return True
        except Exception as exc:
            self.status.setText(f"接收启动失败：{exc}")
            return False

    def close_receiver(self):
        if self.receiver:
            self.receiver.close()
            self.receiver = None
        self.port.setEnabled(True)

    def stop_receiver(self):
        if not self.window.stop_pipe():
            return
        self.close_receiver()
        self.status.setText("输入接收已停止，流水线已停止，按键全部释放。")

    def refresh(self):
        if self.receiver is None:
            return
        snap = self.receiver.snapshot()
        if snap["connected"]:
            names = ", ".join(k.upper() for k in snap["keys"]) or "无按键按住"
            self.status.setText(f"收到 Windows 状态：{snap['peer']} · {snap['age_ms']:.0f}毫秒前 · {names}")
        else:
            self.status.setText("等待 Windows 状态 / 数据已过期，所有键视为松开。请检查对端、地址、时钟、配对和私有网络防火墙。")

    def export_dialog(self):
        if self.window._busy_settings():
            return
        try:
            if not self.token.text():
                self.token.setText(secrets.token_hex(32))
            self.sync_config(save=True)
            path, _ = QFileDialog.getSaveFileName(self, "导出 Windows 配对包", "Windows输入桥_配对.zip", "ZIP (*.zip)")
            if not path:
                return
            result = export_pairing(path, self.host.text().strip(), self.window.cfg.get_path("hotkey.remote", {}))
            self.status.setText(f"已导出：{result}。含配对密钥，请只交给你的 Windows 游戏机，不要公开。")
        except Exception as exc:
            self.status.setText(f"未导出：{exc}")
