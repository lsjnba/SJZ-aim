"""检测层：OnnxDetector（直连 onnxruntime）/ YoloDetector / MockDetector。

硬约束（别推翻）：
  * 不用 torch / ultralytics；ONNX 固定输入 640x640。
  * 端到端输出 [1,300,6] = (x1,y1,x2,y2,conf,cls)，已做 NMS；
    传统 YOLO 输出 [1,4+nc,8400]。两种都解析。
  * 类别表：0敌人 1头 2友军 3人机 4倒地 5靶场假人 6靶场头
    配置过滤 [0,3,4,5]，排除 [1,2,6]。
  * Mac 必须走 CoreML EP，否则纯 CPU。
"""
from __future__ import annotations

import time
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    cls: int
    conf: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(self.w, 0.0) * max(self.h, 0.0)

    def xyxy(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max((ax2 - ax1) * (ay2 - ay1), 0) + max((bx2 - bx1) * (by2 - by1), 0) - inter
    return inter / ua if ua > 0 else 0.0


def filter_dets(dets: list[Detection], classes, exclude) -> list[Detection]:
    """类别白/黑名单。放在流水线里做，所有后端（mock/onnx/yolo）统一口径。"""
    cl = set(int(c) for c in (classes or []))
    ex = set(int(c) for c in (exclude or []))
    out = []
    for d in dets:
        if d.cls in ex:
            continue
        if cl and d.cls not in cl:
            continue
        out.append(d)
    return out


def nms(dets: list[Detection], thr: float = 0.45) -> list[Detection]:
    if not dets:
        return []
    dets = sorted(dets, key=lambda d: d.conf, reverse=True)
    keep: list[Detection] = []
    for d in dets:
        if all(iou(d.xyxy(), k.xyxy()) < thr or d.cls != k.cls for k in keep):
            keep.append(d)
    return keep


class DetectorBase:
    name = "base"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        raise NotImplementedError

    def warmup(self, n: int = 3) -> None:
        dummy = np.zeros((640, 640, 3), np.uint8)
        for _ in range(n):
            self.detect(dummy)

    def close(self) -> None: ...


# --------------------------------------------------------------------------- #
# Mock：与 MockScene 闭环，带抖动/漏检/假目标，用来验证下游全链路
# --------------------------------------------------------------------------- #
class MockDetector(DetectorBase):
    name = "mock"

    def __init__(self, scene, cfg: dict | None = None):
        cfg = cfg or {}
        self.scene = scene
        self.rng = np.random.default_rng(11)
        self.drop = float(cfg.get("drop_rate", 0.03))
        self.jitter = float(cfg.get("jitter_px", 1.6))
        self.hit = int(cfg.get("min_hits", 2))
        self._n = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self._n += 1
        out: list[Detection] = []
        if self.scene is None:
            return out
        for x1, y1, x2, y2, cls in self.scene.truth():
            if self.rng.random() < self.drop:
                continue
            j = self.jitter
            out.append(Detection(
                x1 + self.rng.normal(0, j), y1 + self.rng.normal(0, j),
                x2 + self.rng.normal(0, j), y2 + self.rng.normal(0, j),
                int(cls), float(np.clip(self.rng.normal(0.82, 0.07), 0.31, 0.99))))
        return out


# --------------------------------------------------------------------------- #
# ONNX
# --------------------------------------------------------------------------- #
class OnnxDetector(DetectorBase):
    name = "onnx"

    def __init__(self, cfg: dict | None = None, classes: Sequence[int] = (0, 3, 4, 5),
                 exclude: Sequence[int] = (1, 2, 6), merge_iou: float = 0.6):
        cfg = cfg or {}
        import onnxruntime as ort

        self.path = Path(cfg.get("path", "models/df_aim.onnx"))
        # 输入尺寸不统一：榜单里有 640 / 416，必须按模型实际 shape 来
        self.size = int(cfg.get("input_size", 640))
        self.layout_hint = str(cfg.get("layout", "auto")).lower()
        self.head = str(cfg.get("head", "auto")).lower()
        self.nc = cfg.get("nc")
        self.e2e_order = str(cfg.get("e2e_order", "xyxy_conf_cls"))
        self.coreml_option = str(cfg.get("coreml_option", "default"))
        self.conf = float(cfg.get("conf", 0.30))
        self.iou_thr = float(cfg.get("iou", 0.45))
        self.letterbox = bool(cfg.get("letterbox", True))
        self.layout = str(cfg.get("layout", "auto")).lower()
        self.classes = set(int(c) for c in classes)
        self.exclude = set(int(c) for c in exclude)
        self.merge_iou = float(merge_iou)
        self.last_ms = 0.0

        if not self.path.exists():
            raise FileNotFoundError(
                f"模型不存在: {self.path}\n"
                f"权重不进仓库。将本游戏 ONNX 放进 models/games/<游戏ID>/，\n"
                f"或使用界面的『导入 ONNX 模型』完成导入和类别确认。\n"
                f"或在界面把「检测方式」切成「模拟检测」先跑通流程")

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = int(cfg.get("intra_op_threads", 2))
        so.inter_op_num_threads = 1
        providers = [p for p in (cfg.get("providers") or ["CPUExecutionProvider"])]
        avail = ort.get_available_providers()
        use = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
        if sys.platform == "darwin" and "CoreMLExecutionProvider" not in use:
            raise RuntimeError("CoreML 不可用，已阻止静默回退 CPU；请安装包含 CoreML 的 onnxruntime")
        self.providers_used = use
        kw = {}
        if "CoreMLExecutionProvider" in use and self.coreml_option not in ("", "default"):
            opt = {"MLProgram": {"ModelFormat": "MLProgram"},
                   "mlprogram": {"ModelFormat": "MLProgram"},
                   "mlprogram+static": {"ModelFormat": "MLProgram",
                                        "RequireStaticInputShapes": "1"},
                   "static": {"RequireStaticInputShapes": "1"}}.get(self.coreml_option, {})
            if opt:
                kw["provider_options"] = [opt if p == "CoreMLExecutionProvider" else {}
                                          for p in use]
        self.sess = ort.InferenceSession(str(self.path), sess_options=so,
                                         providers=use, **kw)
        if sys.platform == "darwin" and "CoreMLExecutionProvider" not in self.sess.get_providers():
            raise RuntimeError("ONNX 会话已退回 CPU，已停止；请检查 CoreML 运行库")
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.input_shape = inp.shape
        # 用模型实际输入的 H/W，而不是配置里猜的
        try:
            shp = list(inp.shape)
            if len(shp) == 4 and isinstance(shp[2], int) and isinstance(shp[3], int):
                self.size = int(shp[2])
                self.input_hw = (int(shp[2]), int(shp[3]))
            else:
                self.input_hw = (self.size, self.size)
        except Exception:
            self.input_hw = (self.size, self.size)
        self.output_names = [o.name for o in self.sess.get_outputs()]
        self._layout = None if self.layout == "auto" else self.layout

    # ---- 预处理 ----
    def _preprocess(self, img: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
        h, w = img.shape[:2]
        ih, iw = getattr(self, "input_hw", (self.size, self.size))
        s = max(ih, iw)
        if self.letterbox:
            r = min(iw / w, ih / h)
            nw, nh = int(round(w * r)), int(round(h * r))
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            canvas = np.full((ih, iw, 3), 114, np.uint8)
            dx, dy = (iw - nw) // 2, (ih - nh) // 2
            canvas[dy:dy + nh, dx:dx + nw] = resized
        else:
            r = (iw / w, ih / h)
            dx = dy = 0
            canvas = cv2.resize(img, (iw, ih), interpolation=cv2.INTER_LINEAR)
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None]
        return np.ascontiguousarray(blob), r, (dx, dy)

    def _resolve_layout(self, arr: np.ndarray) -> str:
        if self.layout_hint in ("e2e", "yolo"):
            return self.layout_hint
        if self._layout in ("e2e", "yolo"):
            return self._layout
        if arr.ndim == 3 and arr.shape[1] <= 8 and arr.shape[2] >= 6 and arr.shape[2] > 100:
            self._layout = "yolo"     # [1, C, anchors]，C 小但 anchors 大
        elif arr.ndim == 3 and arr.shape[2] == 6:
            self._layout = "e2e"      # [1, 300, 6]
        else:
            self._layout = "yolo"
        return self._layout

    def _post(self, out: np.ndarray, r: float, pad: tuple[int, int]) -> list[Detection]:
        dx, dy = pad
        rx, ry = r if isinstance(r, tuple) else (r, r)
        arr = out[0] if out.ndim == 3 else out
        dets: list[Detection] = []
        layout = self._resolve_layout(arr)
        nc = int(self.nc) if self.nc else None

        def keep(c: int) -> bool:
            if nc is not None and not (0 <= c < nc):
                return False
            if c in self.exclude:
                return False
            return not (self.classes and c not in self.classes)

        if layout == "e2e":
            # 端到端 [1, 300, 6]：图内已做 NMS
            for row in arr.reshape(-1, arr.shape[-1]):
                if self.e2e_order == "xyxy_cls_conf":
                    x1, y1, x2, y2, cls, conf = row[:6]
                else:
                    x1, y1, x2, y2, conf, cls = row[:6]
                if conf < self.conf:
                    continue
                c = int(round(float(cls)))
                if not keep(c):
                    continue
                dets.append(Detection(
                    (float(x1) - dx) / rx, (float(y1) - dy) / ry,
                    (float(x2) - dx) / rx, (float(y2) - dy) / ry, c, float(conf)))
        else:
            # 传统 [1, 4(+1)+nc, anchors]，已转置成 [anchors, C]
            if arr.shape[0] < arr.shape[1]:
                arr = arr.T
            ch = arr.shape[1]
            head = self.head
            if head not in ("v5", "v8"):
                head = "v5" if (nc and ch == nc + 5) else "v8"
            boxes = arr[:, :4]
            if head == "v5":
                obj = arr[:, 4]
                cls_scores = arr[:, 5:]
                cls_ids = cls_scores.argmax(1)
                confs = obj * cls_scores.max(1)
            else:
                cls_scores = arr[:, 4:]
                cls_ids = cls_scores.argmax(1)
                confs = cls_scores.max(1)
            m = confs >= self.conf
            for (cx, cy, bw, bh), c, cf in zip(boxes[m], cls_ids[m], confs[m]):
                c = int(c)
                if not keep(c):
                    continue
                dets.append(Detection(
                    (float(cx) - bw / 2 - dx) / rx, (float(cy) - bh / 2 - dy) / ry,
                    (float(cx) + bw / 2 - dx) / rx, (float(cy) + bh / 2 - dy) / ry,
                    c, float(cf)))
        return nms(dets, self.merge_iou)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        t0 = time.perf_counter()
        blob, r, pad = self._preprocess(frame)
        out = self.sess.run(self.output_names, {self.input_name: blob})[0]
        dets = self._post(np.asarray(out, dtype=np.float32), r, pad)
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return dets


class YoloDetector(OnnxDetector):
    """同一套 ONNX 推理，强制按传统 YOLO 布局解析（兼容旧模型）。"""
    name = "yolo"

    def __init__(self, cfg: dict | None = None, **kw):
        cfg = dict(cfg or {})
        cfg["layout"] = "yolo"
        super().__init__(cfg, **kw)


def build(cfg: dict, scene=None) -> DetectorBase:
    raw = cfg.get("backend")
    backend = str(raw).lower() if raw else "mock"
    classes = cfg.get("classes") or [0, 3, 4, 5]
    exclude = cfg.get("exclude_classes") or [1, 2, 6]
    if backend == "mock":
        return MockDetector(scene, cfg.get("mock_detect"))
    if backend == "onnx":
        return OnnxDetector(cfg.get("onnx"), classes, exclude,
                            float(cfg.get("nms_merge_iou", 0.6)))
    if backend == "yolo":
        return YoloDetector(cfg.get("onnx"), classes=classes, exclude=exclude,
                            merge_iou=float(cfg.get("nms_merge_iou", 0.6)))
    raise ValueError(f"未知检测后端: {backend}")
