"""采集层：mock / replay / uvc / dxcam，同一接口，可热换。

约束：
  * 只保留最新帧（queue_size=1）。120fps 采集 + 推理 80fps 时，任何队列都会累积延迟。
  * 像素坐标一律以【采集画面】为准。1080p 采集卡不是 1440p 游戏画面，
    deg_per_px 不同，别混。
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


@dataclass
class Frame:
    image: np.ndarray          # BGR
    ts: float                  # 采集时刻 perf_counter
    seq: int = 0


class CaptureBase:
    width = 1920
    height = 1080

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def read(self) -> Frame | None: ...
    def close(self) -> None:
        self.stop()

    @property
    def scene(self):
        """mock 后端暴露真值场景，供 MockDetector 闭环使用。"""
        return None


# --------------------------------------------------------------------------- #
# mock：合成场景，含移动靶、假人、准星形态随 ADS 变化
# --------------------------------------------------------------------------- #
@dataclass
class MockTarget:
    cx: float
    cy: float
    vx: float
    vy: float
    h: float
    cls: int = 0
    wobble: float = 0.0

    @property
    def w(self) -> float:
        return self.h * 0.42

    def box(self) -> tuple[float, float, float, float]:
        return (self.cx - self.w / 2, self.cy - self.h / 2,
                self.cx + self.w / 2, self.cy + self.h / 2)


class MockScene:
    """可复现的闭环场景。ads=True 时准星从大十字变成小圆点。"""

    def __init__(self, cfg: dict | None = None, seed: int = 7):
        cfg = cfg or {}
        self.width = int(cfg.get("width", 1920))
        self.height = int(cfg.get("height", 1080))
        self.fps = float(cfg.get("fps", 120))
        if self.width < 64 or self.height < 64 or not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("模拟采集尺寸至少64×64，帧率必须是有限正数")
        sx, sy = min(self.width / 1920, 1), min(self.height / 1080, 1)
        self._sx, self._sy = sx, sy
        n = int(cfg.get("targets", 3))
        decoys = int(cfg.get("decoys", 1))
        self.rng = np.random.default_rng(seed)
        near = bool(cfg.get("spawn_near_center", False))
        self.targets: list[MockTarget] = []
        for i in range(n):
            if near:
                cx = self.width / 2 + self.rng.uniform(-260, 260) * sx
                cy = self.height / 2 + self.rng.uniform(-200, 200) * sy
            else:
                cx = self.rng.uniform(260 * sx, self.width - 260 * sx)
                cy = self.rng.uniform(320 * sy, self.height - 220 * sy)
            self.targets.append(MockTarget(
                cx=cx,
                cy=cy,
                vx=self.rng.uniform(-260, 260),
                vy=self.rng.uniform(-70, 70),
                h=self.rng.uniform(150, 320) * sy,
                cls=0,
                wobble=self.rng.uniform(0, math.tau),
            ))
        for _ in range(decoys):
            self.targets.append(MockTarget(
                cx=self.rng.uniform(260 * sx, self.width - 260 * sx),
                cy=self.rng.uniform(320 * sy, self.height - 220 * sy),
                vx=self.rng.uniform(-120, 120), vy=0.0,
                h=self.rng.uniform(150, 260) * sy, cls=5))
        # 模拟时间：ADS 切换按仿真时间走，离线回放才能复现（用真实时钟会让指标随机）
        self.time = 0.0
        self.speed = float(cfg.get("speed", 1.0))
        self.ads = False
        self._ads_until = 0.0
        self._next_ads = 3.0
        self._bg = self._make_texture()
        self.occlusion = float(cfg.get("occlusion", 0.0))

    def _make_texture(self) -> np.ndarray:
        yy, xx = np.mgrid[0:self.height, 0:self.width]
        base = (38 + 26 * (xx / self.width) + 18 * (yy / self.height)).astype(np.float32)
        noise = self.rng.normal(0, 7, (self.height, self.width)).astype(np.float32)
        img = np.clip(base + noise, 0, 255).astype(np.uint8)
        return np.dstack([img, (img * 0.96).astype(np.uint8), (img * 0.88).astype(np.uint8)])

    def step(self, dt: float) -> None:
        self.time += dt
        for t in self.targets:
            t.cx += t.vx * dt * self.speed
            t.cy += t.vy * dt
            t.wobble += dt * 2.0
            if t.cx < 220 * self._sx or t.cx > self.width - 220 * self._sx:
                t.vx *= -1
                t.cx = min(max(t.cx, 220 * self._sx), self.width - 220 * self._sx)
            if t.cy < 300 * self._sy or t.cy > self.height - 200 * self._sy:
                t.vy *= -1
                t.cy = min(max(t.cy, 300 * self._sy), self.height - 200 * self._sy)
        if self.time > self._next_ads:
            self.ads = not self.ads
            self._ads_until = self.time + (2.0 if self.ads else 4.0)
            self._next_ads = self._ads_until

    def truth(self) -> list[tuple[float, float, float, float, int]]:
        out = []
        for t in self.targets:
            out.append((*t.box(), t.cls))
            # 头：body 顶部 head_slice，类 1（真实模型也会吐，但配置里被排除）
            x1, y1, x2, y2 = t.box()
            hh = (y2 - y1) * 0.22
            out.append((x1 + (x2 - x1) * 0.3, y1, x2 - (x2 - x1) * 0.3, y1 + hh, 1))
        return out

    def pan(self, dx: float, dy: float) -> None:
        """闭环模拟：把"鼠标移动"翻译成画面整体位移（相机右转 -> 目标左移）。

        null/mock 后端下必须有这一环，否则误差永远不收敛，指标全是假的。
        """
        for t in self.targets:
            t.cx -= dx
            t.cy -= dy
            if t.cx < -200:
                t.cx += self.width + 300
            elif t.cx > self.width + 200:
                t.cx -= self.width + 300
            if t.cy < -200:
                t.cy += self.height + 300
            elif t.cy > self.height + 200:
                t.cy -= self.height + 300

    def render(self) -> np.ndarray:
        img = self._bg.copy()
        for t in self.targets:
            x1, y1, x2, y2 = [int(v) for v in t.box()]
            x1,y1=max(0,x1),max(0,y1);x2,y2=min(self.width,x2),min(self.height,y2)
            if x2 <= x1 or y2 <= y1:continue
            tone = (74, 122, 196) if t.cls == 0 else (150, 120, 170)
            img[y1:y2, x1:x2] = tone
            img[y1:y2, x1:x1 + 3] = (40, 40, 40)
            img[y1:y2, x2 - 3:x2] = (40, 40, 40)
            hh = int((y2 - y1) * 0.22)
            hx1, hx2 = int(x1 + (x2 - x1) * 0.3), int(x2 - (x2 - x1) * 0.3)
            img[y1:y1 + hh, hx1:hx2] = (150, 175, 210) if t.cls == 0 else (170, 160, 200)
        if self.occlusion > 0:
            ow = int(self.width * 0.04)
            img[:, self.width // 3:self.width // 3 + ow] = (28, 28, 30)
        self._draw_crosshair(img)
        return img

    def _draw_crosshair(self, img: np.ndarray) -> None:
        cx, cy = self.width // 2, self.height // 2
        if not self.ads:      # 腰射：大十字 + 四段线，占比高
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                for k in range(8, 22):
                    x, y = cx + dx * k, cy + dy * k
                    img[y:y + 3, x:x + 3] = (245, 245, 245)
            cv2.circle(img, (cx, cy), 3, (245, 245, 245), -1) if cv2 else None
        else:                 # 开镜：红点镜形态（细圆环 + 中心点 + 四向短刻度）
            if cv2:
                cv2.circle(img, (cx, cy), 7, (245, 245, 245), 1)
                cv2.circle(img, (cx, cy), 1, (250, 250, 250), -1)
                for k in range(10, 13):
                    img[cy:cy + 1, cx + k:cx + k + 1] = (245, 245, 245)
                    img[cy:cy + 1, cx - k:cx - k + 1] = (245, 245, 245)
                    img[cy + k:cy + k + 1, cx:cx + 1] = (245, 245, 245)
                    img[cy - k:cy - k + 1, cx:cx + 1] = (245, 245, 245)


class MockCapture(CaptureBase):
    def __init__(self, cfg: dict | None = None):
        self._cfg = cfg or {}
        self._scene = MockScene(self._cfg)
        self.width, self.height = self._scene.width, self._scene.height
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame: Frame | None = None
        self._thread: threading.Thread | None = None
        self._rate = 1.0 / float(self._cfg.get("fps", 120))

    @property
    def scene(self) -> MockScene:
        return self._scene

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="mockcap", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        last = time.perf_counter()
        seq = 0
        while not self._stop.is_set():
            now = time.perf_counter()
            dt = max(now - last, 1e-4)
            last = now
            with self._lock:
                self._scene.step(dt)
                img = self._scene.render()
                self._frame = Frame(img, now, seq)
            seq += 1
            time.sleep(self._rate)

    def read(self) -> Frame | None:
        with self._lock:
            return self._frame

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)


# --------------------------------------------------------------------------- #
# 采集卡（圆刚 GC553 / 任意 UVC）
# --------------------------------------------------------------------------- #
class UvcCapture(CaptureBase):
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.index = int(cfg.get("index", 0))
        self.width = int(cfg.get("width", 1920))
        self.height = int(cfg.get("height", 1080))
        self.fps = float(cfg.get("fps", 120))
        self.fourcc = str(cfg.get("fourcc", "YUY2"))
        self._cap = None
        self._frame: Frame | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._seq = 0

    def start(self) -> None:
        if cv2 is None:
            raise RuntimeError("需要 opencv-python")
        cap = cv2.VideoCapture(self.index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"打不开采集设备 index={self.index}，先 ls /dev/cu.* / 试 ffmpeg -f avfoundation")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc[:4]))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="uvc", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        assert self._cap is not None
        while not self._stop.is_set():
            ok, img = self._cap.read()
            if not ok or img is None:
                time.sleep(0.002)
                continue
            self._seq += 1
            self._frame = Frame(img, time.perf_counter(), self._seq)

    def read(self) -> Frame | None:
        return self._frame

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None


# --------------------------------------------------------------------------- #
# Windows dxcam
# --------------------------------------------------------------------------- #
class DxcamCapture(CaptureBase):
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.monitor = int(cfg.get("monitor", 0))
        self.region = cfg.get("region")
        self._cam = None
        self._frame: Frame | None = None
        self._seq = 0
        self.width, self.height = 2560, 1440

    def start(self) -> None:
        import dxcam  # 仅 Windows
        self._cam = dxcam.create(device_idx=0, output_idx=self.monitor)
        if self._cam is None:
            raise RuntimeError("dxcam.create 失败")
        self.width, self.height = self._cam.width, self._cam.height
        self._cam.start(target_fps=144, video_mode=True)

    def read(self) -> Frame | None:
        if self._cam is None:
            return None
        img = self._cam.get_latest_frame()
        if img is None:
            return None
        self._seq += 1
        return Frame(img, time.perf_counter(), self._seq)

    def stop(self) -> None:
        if self._cam is not None:
            self._cam.stop()
            self._cam = None


# --------------------------------------------------------------------------- #
# 回放
# --------------------------------------------------------------------------- #
class ReplayCapture(CaptureBase):
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.path = Path(cfg.get("path", "samples/demo.mp4"))
        self.loop = bool(cfg.get("loop", True))
        self.speed = float(cfg.get("speed", 1.0))
        self._cap = None
        self._frame: Frame | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._seq = 0

    def start(self) -> None:
        if cv2 is None:
            raise RuntimeError("需要 opencv-python")
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="replay", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        cap = cv2.VideoCapture(str(self.path))
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        interval = 1.0 / max(src_fps * self.speed, 1.0)
        while not self._stop.is_set():
            t0 = time.perf_counter()
            ok, img = cap.read()
            if not ok:
                if not self.loop:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            self._seq += 1
            self._frame = Frame(img, time.perf_counter(), self._seq)
            slack = interval - (time.perf_counter() - t0)
            if slack > 0:
                time.sleep(slack)
        cap.release()

    def read(self) -> Frame | None:
        return self._frame

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)


# --------------------------------------------------------------------------- #
# 预处理：采集卡的 YUY2/色彩偏移是召回率的第一嫌疑人
# --------------------------------------------------------------------------- #
class Normalizer:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.enable = bool(cfg.get("enable", True))
        self.gamma = float(cfg.get("gamma", 1.0))
        self.clahe_gain = float(cfg.get("clahe", 0.0))
        self._lut = None
        self._clahe = None
        if self.enable and abs(self.gamma - 1.0) > 1e-3:
            g = 1.0 / max(self.gamma, 1e-3)
            self._lut = np.array([((i / 255.0) ** g) * 255 for i in range(256)]).astype(np.uint8)
        if self.enable and self.clahe_gain > 0 and cv2 is not None:
            self._clahe = cv2.createCLAHE(clipLimit=self.clahe_gain, tileGridSize=(8, 8))

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if not self.enable:
            return img
        out = img
        if self._lut is not None:
            out = cv2.LUT(out, self._lut)
        if self._clahe is not None:
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = self._clahe.apply(lab[:, :, 0])
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return out


def build(cfg: dict) -> CaptureBase:
    raw = cfg.get("backend")
    backend = str(raw).lower() if raw else "mock"
    if backend == "mock":
        return MockCapture(cfg.get("mock"))
    if backend == "uvc":
        return UvcCapture(cfg.get("uvc"))
    if backend == "dxcam":
        return DxcamCapture(cfg.get("dxcam"))
    if backend == "replay":
        return ReplayCapture(cfg.get("replay"))
    if backend == "bridge":
        bcfg = cfg.get("bridge") or {}
        if str(bcfg.get("transport", "shm")).lower() == "shm":
            from .bridge import ShmCapture
            return ShmCapture(bcfg)
        from .bridge import BridgeCapture
        return BridgeCapture(bcfg)
    raise ValueError(f"未知采集后端: {backend}")
