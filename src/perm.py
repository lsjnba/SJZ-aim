"""采集权限 / 设备枚举。

macOS 的摄像头权限（TCC）是给「宿主 App」的，不是给 python 的：
    System Settings -> Privacy & Security -> Camera -> 勾上你运行 DSH 的那个 App
没授权时 OpenCV 只会打印 "not authorized to capture video"，isOpened() 一律 False。
"""
from __future__ import annotations

import subprocess
import time

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

SETTINGS_URL = "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera"


def list_devices(max_index: int = 4) -> list[dict]:
    """逐个 index 试开，返回能用的设备。没权限时返回空列表。"""
    out: list[dict] = []
    if cv2 is None:
        return out
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
        try:
            if not cap.isOpened():
                continue
            ok, frame = cap.read()
            out.append({
                "index": i,
                "w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": round(float(cap.get(cv2.CAP_PROP_FPS)), 1),
                "ok": bool(ok),
                "mean": round(float(frame.mean()), 1) if ok and frame is not None else None,
            })
        finally:
            cap.release()
    return out


def camera_status() -> dict:
    devs = list_devices()
    if devs:
        return {"authorized": True, "devices": devs, "hint": ""}
    # 没设备：可能是没授权，也可能真没插
    hw = subprocess.run(["system_profiler", "SPCameraDataType"],
                        capture_output=True, text=True).stdout
    has_cam = "Live Gamer" in hw or "FaceTime" in hw
    if has_cam:
        hint = ("系统能看到摄像头设备，但进程没有相机权限。\n"
                "打开 系统设置 → 隐私与安全性 → 相机，勾上正在运行 DSH 的 App，"
                "然后重启该 App。")
    else:
        hint = "系统里没看到任何视频设备：先确认采集卡/摄像头插好。"
    return {"authorized": False, "devices": [], "hint": hint,
            "hardware_visible": has_cam}


def open_camera_settings() -> None:
    subprocess.run(["open", SETTINGS_URL])


def wait_for_camera(seconds: float = 8.0, interval: float = 0.7) -> dict:
    """触发一次授权弹窗后轮询，用户点允许就能马上继续。"""
    deadline = time.time() + seconds
    while time.time() < deadline:
        st = camera_status()
        if st["authorized"]:
            return st
        time.sleep(interval)
    return camera_status()
