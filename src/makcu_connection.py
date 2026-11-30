"""MAKCU 设备枚举和零位移握手，不自动探测/打开枚举出的端口。"""
from __future__ import annotations
import copy

def list_makcu_ports():
    from serial.tools import list_ports
    return [{"port": port.device, "description": port.description or "串口设备",
             "vid": port.vid, "pid": port.pid} for port in list_ports.comports()]

def verify_connection(device):
    if not device.require_ack:
        raise ValueError("连接测试必须启用完整应答校验")
    if not device.identity_verified:
        raise RuntimeError("尚未确认 MAKCU 设备身份")
    return device.verify()

def connect_makcu(cfg):
    from .output import MakcuOutput
    cfg = copy.deepcopy(cfg)
    port = str(cfg.get("port", "")).strip()
    if not port or any(c in port for c in "*?[]\r\n"):
        raise ValueError("请选择实际串口，不能使用通配符")
    cfg["port"] = port
    cfg["require_ack"] = True
    device = MakcuOutput(cfg)
    try:
        device.open()
        ms = verify_connection(device)
        return device, ms
    except Exception:
        device.close()
        raise
