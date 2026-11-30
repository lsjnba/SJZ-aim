"""Read-only named video-device enumeration. Never open cameras to discover them."""
from __future__ import annotations
import json
import subprocess
import time
from .runtime import native_capture_path

SETTINGS_URL = "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera"

def device_metadata() -> dict:
    helper = native_capture_path()
    if not helper.is_file():
        raise RuntimeError("缺少原生采集组件；源码版请运行 bash packaging/build_capture_native.sh，安装版请重新构建安装包。")
    result = subprocess.run([str(helper), "--list-devices"], capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "设备枚举失败")
    return json.loads(result.stdout)

def list_devices(max_index: int = 4) -> list[dict]:
    # Keep the old argument, but never probe indexes or truncate device identities.
    return device_metadata()["devices"]

def camera_status() -> dict:
    try:
        meta = device_metadata()
        authorized = meta["authorization"] == "authorized"
        return {"authorized": authorized, "devices": meta["devices"],
                "hardware_visible": bool(meta["devices"]), "authorization": meta["authorization"],
                "hint": ("仅枚举设备，未打开摄像头；有设备不等于收到视频帧。" if authorized else
                         "当前采集宿主没有相机授权；如需使用，请手动在系统相机权限中授权。不会自动修改权限。")}
    except Exception as exc:
        return {"authorized": False, "devices": [], "authorization": "unknown", "hint": str(exc)}

def open_camera_settings() -> None:
    subprocess.run(["open", SETTINGS_URL])

def wait_for_camera(seconds: float = 8.0, interval: float = 0.7) -> dict:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        status = camera_status()
        if status["authorized"]:
            return status
        time.sleep(interval)
    return camera_status()
