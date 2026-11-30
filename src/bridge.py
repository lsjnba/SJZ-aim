"""采集桥：把「有相机权限的终端进程」采到的帧，通过本机 Unix socket 喂给 app。

为什么需要它：
    macOS 的相机权限（TCC）只发给 App bundle。DSH 派生的 python 子进程被当成命令行
    工具，请求不会出现在「隐私与安全性 → 相机」列表里，OpenCV 只会静默失败。
    在 Terminal 里跑采集，权限就归 Terminal（它会正常出现在列表里），
    App 这边只连本地 socket 取帧。

协议（每条消息）：
    magic "DFC1" | ts_ns(uint64) | size(uint32) | fmt(uint8) | payload
    fmt: 0=raw BGR, 1=JPEG, 2=握手（payload 里是服务端 perf_counter）
"""
from __future__ import annotations

import socket
import struct
import threading
import time
import json
from pathlib import Path

import numpy as np

from .capture import CaptureBase, Frame

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

HDR = struct.Struct("<4sQIB")
MAGIC = b"DFC1"


class ShmCapture(CaptureBase):
    """共享内存取帧：额外延迟 <1ms，1080p 可跑满帧率。"""
    name = "shm"

    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.path = str(cfg.get("shm_path", "/tmp/dfaim_frame.shm"))
        self.first_frame_timeout = float(cfg.get("first_frame_timeout_s", 5.0))
        self.width = int(cfg.get("width", 1920))
        self.height = int(cfg.get("height", 1080))
        self._reader = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._frame: Frame | None = None
        self.frames = 0
        self.transit_ms = 0.0
        self._first = threading.Event()
        self._producer_status = {}
        self._status_checked_at = 0.0

    def start(self) -> None:
        from .shm import ShmReader
        deadline = time.perf_counter() + 3.0
        last = None
        while time.perf_counter() < deadline:
            try:
                self._reader = ShmReader(self.path)
                break
            except Exception as e:
                last = e
                time.sleep(0.2)
        if self._reader is None:
            raise RuntimeError(
                f"尚未建立采集画面通道 {self.path}（{last}）。请先启动采集桥；"
                f"采集桥会在收到真实首帧后创建共享内存。查看设备页/采集日志，不要据此判断主屏分辨率不支持。")
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="shm", daemon=True)
        self._thread.start()
        # 陈旧文件 / 服务端没在跑 的典型症状：连上了但永远没有新帧
        if not self._first.wait(timeout=self.first_frame_timeout):
            self.stop()
            raise RuntimeError(
                f"采集通道已存在，但没有收到新视频帧。采集桥可能仍在等待HDMI信号，"
                f"也可能已退出或被其他应用占用；请查看设备页的真实状态。"
                f"不会自动改用摄像头或模拟画面。")

    def _loop(self) -> None:
        assert self._reader is not None
        while not self._stop.is_set():
            got = self._reader.read()
            if got is None:
                time.sleep(0.001)
                continue
            img, ts_ns = got
            self.height, self.width = img.shape[:2]
            now = time.perf_counter_ns()
            dt = (now - ts_ns) / 1e6
            if 0 <= dt < 500:
                self.transit_ms = dt if not self.transit_ms else self.transit_ms * 0.8 + dt * 0.2
            self.frames += 1
            self._first.set()
            with self._lock:
                self._frame = Frame(img, ts_ns / 1e9, self.frames)

    def read(self) -> Frame | None:
        with self._lock:
            return self._frame

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._reader:
            self._reader.close()
            self._reader = None

    def stats(self) -> dict:
        now = time.monotonic()
        if now - self._status_checked_at >= 1:
            self._status_checked_at = now
            try:self._producer_status = json.loads(Path(self.path + ".status.json").read_text())
            except (OSError,ValueError):self._producer_status = {}
        status = self._producer_status
        fps = status.get("measured_fps") if status.get("event") == "stats" else None
        if status.get("event") in ("waiting","stopped","error"):fps = 0.0
        return {"shm_frames": self.frames, "shm_transit_ms": round(self.transit_ms, 2),
                "shm_path": self.path, "producer_fps": fps, "producer_state": status.get("event")}


class BridgeCapture(CaptureBase):
    name = "bridge"

    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.socket_path = str(cfg.get("socket", "/tmp/dfaim_capture.sock"))
        self.connect_timeout = float(cfg.get("connect_timeout_s", 2.0))
        self.width = int(cfg.get("width", 1920))
        self.height = int(cfg.get("height", 1080))
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._frame: Frame | None = None
        self._offset_ns: int | None = None
        self.dropped = 0
        self.frames = 0
        # 分段延迟（EMA）：服务端编码+传输、客户端解码
        self.transit_ms = 0.0
        self.decode_ms = 0.0

    # ---------------- 连接 ----------------
    def _connect(self) -> socket.socket:
        deadline = time.perf_counter() + self.connect_timeout
        last = None
        while time.perf_counter() < deadline and not self._stop.is_set():
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(1.0)
                s.connect(self.socket_path)
                s.settimeout(None)
                return s
            except Exception as e:
                last = e
                time.sleep(0.2)
        raise RuntimeError(
            f"连不上采集桥 {self.socket_path}（{last}）。\n"
            f"先在 Terminal 里双击/运行 df-aim/启动采集桥.command，等它打印 'ready'")

    def start(self) -> None:
        self._stop.clear()
        self._sock = self._connect()
        self._thread = threading.Thread(target=self._loop, name="bridge", daemon=True)
        self._thread.start()

    # ---------------- 收帧 ----------------
    def _recv_exact(self, n: int) -> bytes | None:
        assert self._sock is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                return None
            buf += chunk
        return bytes(buf)

    def _loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                head = self._recv_exact(HDR.size)
                if head is None:
                    break
                magic, ts_ns, size, fmt = HDR.unpack(head)
                if magic != MAGIC:
                    self.dropped += 1
                    continue
                payload = self._recv_exact(size) if size else b""
                if payload is None:
                    break
                now = time.perf_counter_ns()
                transit = (now - ts_ns) / 1e6
                if 0 <= transit < 500:
                    self.transit_ms = transit if not self.transit_ms else \
                        self.transit_ms * 0.8 + transit * 0.2
                if fmt == 2:      # 握手：对齐两个进程的 perf_counter
                    srv = struct.unpack("<Q", payload)[0]
                    self._offset_ns = now - srv
                    continue
                if self._offset_ns is None:
                    self._offset_ns = 0
                t_dec = time.perf_counter()
                if fmt == 1:
                    if cv2 is None:
                        continue
                    img = cv2.imdecode(np.frombuffer(payload, np.uint8),
                                       cv2.IMREAD_COLOR)
                else:
                    h, w = self.height, self.width
                    img = np.frombuffer(payload, np.uint8)
                    img = img.reshape(h, w, 3) if img.size == h * w * 3 else None
                if img is None:
                    self.dropped += 1
                    continue
                dec = (time.perf_counter() - t_dec) * 1000
                self.decode_ms = dec if not self.decode_ms else \
                    self.decode_ms * 0.8 + dec * 0.2
                ts = (ts_ns + self._offset_ns) / 1e9
                self.frames += 1
                with self._lock:
                    self._frame = Frame(img, ts, self.frames)
            except Exception:
                if self._stop.is_set():
                    break
                time.sleep(0.01)

    def read(self) -> Frame | None:
        with self._lock:
            return self._frame

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        if self._thread:
            self._thread.join(timeout=1.0)

    def stats(self) -> dict:
        return {"bridge_frames": self.frames, "bridge_dropped": self.dropped,
                "socket": self.socket_path,
                "transit_ms": round(self.transit_ms, 2),
                "decode_ms": round(self.decode_ms, 2)}
