"""采集桥服务端：在 Terminal 里跑，拿到相机权限，把帧发给 app。

    # 最简单：双击 df-aim/启动采集桥.command
    # 或手动：
    .venv/bin/python tools/capture_server.py --source uvc
    .venv/bin/python tools/capture_server.py --source mock     # 无硬件时自测

首次运行 macOS 会问「终端 想访问相机吗」——点允许。之后 Terminal 会出现在
系统设置 → 隐私与安全性 → 相机 的列表里，可以随时开关。

帧格式默认 JPEG q=92（1080p 约 200KB/帧，本地 socket 无压力）；
--raw 可关掉编码，省 3-5ms，但每帧 6MB。
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import struct
import sys
import threading
import time
import subprocess
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HDR = struct.Struct("<4sQIB")
MAGIC = b"DFC1"


class Client(threading.Thread):
    def __init__(self, conn: socket.socket):
        super().__init__(daemon=True)
        self.conn = conn
        self.q: deque = deque(maxlen=2)
        self.alive = True
        self.sent = 0
        self.dead_since = 0.0

    def push(self, item) -> None:
        self.q.append(item)

    def run(self) -> None:
        self.conn.settimeout(2.0)
        while self.alive:
            try:
                item = self.q.popleft() if self.q else None
            except IndexError:
                item = None
            if item is None:
                time.sleep(0.002)
                continue
            ts_ns, fmt, payload = item
            try:
                self.conn.sendall(HDR.pack(MAGIC, ts_ns, len(payload), fmt) + payload)
                self.sent += 1
            except Exception:
                self.alive = False

    def close(self) -> None:
        self.alive = False
        try:
            self.conn.close()
        except Exception:
            pass


def pick_index(device_name: str = "Live Gamer Ultra-Video") -> int:
    """Exact named selection only; never open cameras to discover their identities."""
    from src import perm
    matches = [d for d in perm.list_devices() if d.get("name") == device_name]
    if len(matches) != 1:
        raise RuntimeError(f"未唯一找到目标采集卡 {device_name}（{len(matches)}台）；不会回退到本机摄像头。")
    return int(matches[0]["index"])


def run_native(args) -> int:
    from src.runtime import native_capture_path
    helper = native_capture_path()
    if not helper.is_file():
        raise RuntimeError("缺少原生采集组件，请重新构建；不会回退到摄像头或模拟画面。")
    command = [str(helper), "--name", args.device_name, "--width", str(args.width),
               "--height", str(args.height), "--fps", str(args.fps), "--shm", args.shm,
               "--status", args.shm + ".status.json", "--seconds", str(args.seconds)]
    if args.device_uid:
        command += ["--uid", args.device_uid]
    child = subprocess.Popen(command)
    previous = {}
    timers = []
    def stop(signum, _frame):
        if child.poll() is None:
            child.terminate()
            timer = threading.Timer(2.5, lambda: child.kill() if child.poll() is None else None)
            timer.daemon = True; timers.append(timer); timer.start()
    try:
        for sig in (signal.SIGTERM, signal.SIGINT): previous[sig] = signal.signal(sig, stop)
        return child.wait()
    finally:
        if child.poll() is None:
            child.terminate()
            try: child.wait(timeout=3)
            except subprocess.TimeoutExpired: child.kill(); child.wait()
        for sig, handler in previous.items(): signal.signal(sig, handler)
        for timer in timers: timer.cancel()


def open_source(kind: str, index: int, w: int, h: int, fps: int, fourcc: str):
    if kind == "mock":
        from src.capture import MockCapture
        cap = MockCapture({"width": w, "height": h, "fps": fps,
                           "spawn_near_center": True})
        cap.start()
        return cap

    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        raise RuntimeError(
            "打不开采集设备。两种情况：\n"
            "  1) 终端没有相机权限 -> 系统设置 → 隐私与安全性 → 相机 → 勾上「终端」\n"
            "  2) index 不对 -> 先跑 .venv/bin/python tools/find_capture.py 看列表")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc[:4]))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print(f"[capture-bridge] 协商结果 {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ "
          f"{cap.get(cv2.CAP_PROP_FPS):.0f}fps "
          f"fourcc={int(cap.get(cv2.CAP_PROP_FOURCC))}", flush=True)
    return cap


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="uvc", choices=["uvc", "mock"])
    ap.add_argument("--index", default="auto", help="auto 或具体序号")
    ap.add_argument("--device-name", default="Live Gamer Ultra-Video")
    ap.add_argument("--device-uid", default="")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--fourcc", default="YUY2")
    ap.add_argument("--socket", default="/tmp/dfaim_capture.sock")
    ap.add_argument("--shm", default="/tmp/dfaim_frame.shm")
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--transport", default="shm", choices=["shm", "socket", "both"])
    ap.add_argument("--max-fps", type=float, default=0.0, help="0=不节流，跟随源帧率")
    ap.add_argument("--seconds", type=float, default=0.0, help=">0 时跑完自动退出（自测用）")
    args = ap.parse_args()

    if args.source == "uvc" and sys.platform == "darwin":
        if args.transport != "shm":
            raise RuntimeError("macOS原生采集目前只支持共享内存传输；不会静默回退其他设备。")
        return run_native(args)

    sock_path = Path(args.socket)
    if sock_path.exists():
        sock_path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(4)
    srv.setblocking(False)   # 不能 settimeout：accept 会每轮阻塞 0.5s，帧率直接掉到 2fps
    os.chmod(sock_path, 0o600)

    if args.source == "mock":
        index = 0
    else:
        index = pick_index() if str(args.index) == "auto" else int(args.index)
    if args.source != "mock":
        print(f"[capture-bridge] device index = {index}", flush=True)
    src = open_source(args.source, index, args.width, args.height,
                      args.fps, args.fourcc)

    shm = None
    if args.transport in ("shm", "both"):
        from src.shm import ShmWriter
        first = None
        if args.source == "mock":
            first = src.read()
        shm = ShmWriter(args.shm,
                        args.width if first is None else first.image.shape[1],
                        args.height if first is None else first.image.shape[0])
        print(f"[capture-bridge] shm ready -> {args.shm} "
              f"({args.width}x{args.height})", flush=True)
    enc = [cv2.IMWRITE_JPEG_QUALITY, args.quality]
    clients: list[Client] = []
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    t0 = time.perf_counter()
    n = 0
    enc_ms = []
    gaps = []
    last = time.perf_counter()
    print(f"[capture-bridge] ready  source={args.source} socket={sock_path} "
          f"raw={args.raw} q={args.quality}", flush=True)

    min_interval = 1.0 / args.max_fps if args.max_fps > 0 else 0.0
    last_img_id = None
    shm_w_ms: list[float] = []
    while not stop.is_set():
        loop_t = time.perf_counter()
        while True:
            try:
                conn, _ = srv.accept()
            except BlockingIOError:
                break
            except Exception:
                break
            c = Client(conn)
            c.start()
            clients.append(c)
            print(f"[capture-bridge] client connected ({len(clients)})", flush=True)

        if args.source == "mock":
            frame = src.read()
            img = None if frame is None else frame.image
            ts_ns = time.perf_counter_ns() if frame is None else int(frame.ts * 1e9)
            # mock 的 read() 会反复返回同一帧，重复发送会让"帧龄"看起来很大
            if img is not None and id(img) == last_img_id:
                time.sleep(0.002)
                continue
            last_img_id = id(img) if img is not None else last_img_id
        else:
            ok, img = src.read()
            ts_ns = time.perf_counter_ns()
            if not ok:
                time.sleep(0.002)
                continue

        if img is None:
            time.sleep(0.002)
            continue

        now = time.perf_counter()
        gaps.append((now - last) * 1000)
        last = now
        n += 1

        if shm is not None:
            _t = time.perf_counter()
            shm.write(img, ts_ns)
            shm_w_ms.append((time.perf_counter() - _t) * 1000)

        if n % 120 == 0 and n:
            dt_all = time.perf_counter() - t0
            g = gaps[-120:]
            print(f"[capture-bridge] fps={n/dt_all:.1f} "
                  f"interval p50={float(np.median(g)):.1f} p90={float(np.percentile(g,90)):.1f} "
                  f"max={max(g):.1f}ms  shm_write={shm_w_ms[-1] if shm_w_ms else 0:.1f}ms",
                  flush=True)
        if args.seconds and (time.perf_counter() - t0) > args.seconds:
            stop.set()
        if min_interval:
            slack = min_interval - (time.perf_counter() - loop_t)
            if slack > 0:
                time.sleep(slack)
        if args.transport == "shm":
            continue
        if args.raw:
            fmt, payload = 0, img.tobytes()
        else:
            t = time.perf_counter()
            okj, buf = cv2.imencode(".jpg", img, enc)
            enc_ms.append((time.perf_counter() - t) * 1000)
            if not okj:
                continue
            fmt, payload = 1, buf.tobytes()

        for c in list(clients):
            if not c.alive:
                clients.remove(c)
                continue
            c.push((ts_ns, fmt, payload))
    dur = time.perf_counter() - t0
    print(json.dumps({
        "frames": n,
        "fps": round(n / max(dur, 1e-6), 1),
        "interval_p50_ms": round(float(np.median(gaps)) if gaps else 0, 2),
        "encode_p50_ms": round(float(np.median(enc_ms)) if enc_ms else 0, 2),
        "clients": len(clients),
        "sent": sum(c.sent for c in clients),
    }, ensure_ascii=False), flush=True)
    for c in clients:
        c.close()
    srv.close()
    if shm is not None:
        shm.close()
        try:
            Path(args.shm).unlink()
            print("[capture-bridge] shm 文件已清理", flush=True)
        except Exception:
            pass
    if args.source == "mock":
        src.stop()
    else:
        src.release()
    try:
        sock_path.unlink()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
