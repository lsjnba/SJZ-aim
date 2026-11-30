"""调试叠加层：框、瞄准线、视野圈、状态文字。

文字用 Pillow 渲染（cv2.putText 只支持 ASCII，中文会变问号）。
Pillow/字体缺失时自动退回英文短标签，不影响运行。
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:  # pragma: no cover
    Image = None

FONT_CANDIDATES = [
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]
_FONT_CACHE: dict[int, object] = {}

CLASS_COLORS = {
    0: (60, 220, 60), 1: (255, 200, 0), 2: (60, 60, 230), 3: (0, 200, 255),
    4: (140, 140, 140), 5: (200, 120, 255), 6: (200, 200, 120),
}

ZOOM_CN = {"hip": "腰射", "ads": "开镜", "scope2": "2倍镜", "scope4": "4倍镜",
           "scope6": "6倍镜"}
STATE_CN = {"idle": "待机", "react": "反应中", "flick": "拉枪", "track": "跟枪",
            "hold": "保持", "cool": "冷却", "wait": "节流"}


def _font(size: int):
    if Image is None:
        return None
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    for path in FONT_CANDIDATES:
        try:
            f = ImageFont.truetype(path, size)
            _FONT_CACHE[size] = f
            return f
        except Exception:
            continue
    _FONT_CACHE[size] = None
    return None


def _draw_lines(img: np.ndarray, lines: list[str], x: int, y: int, size: int = 15):
    """在 BGR 图上画多行中文（带黑描边，保证任何背景都看得清）。"""
    font = _font(size)
    if Image is None or font is None:
        # 兜底：英文缩写
        if cv2 is not None:
            for i, s in enumerate(lines):
                cv2.putText(img, s.encode("ascii", "ignore").decode(),
                            (x, y + i * (size + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, s.encode("ascii", "ignore").decode(),
                            (x, y + i * (size + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (255, 255, 255), 1, cv2.LINE_AA)
        return img
    pil = Image.fromarray(img[:, :, ::-1])
    d = ImageDraw.Draw(pil)
    step = size + 4
    for i, s in enumerate(lines):
        d.text((x, y + i * step), s, font=font, fill=(255, 255, 255),
               stroke_width=2, stroke_fill=(0, 0, 0))
    return np.array(pil)[:, :, ::-1]


def _draw_labels(img: np.ndarray, items: list[tuple[str, int, int]], size: int = 14):
    """一次性画多个框标签（PIL 只转换一次，避免每框一次转换）。"""
    font = _font(size)
    if Image is None or font is None or not items:
        if cv2 is not None:
            for text, x, y in items:
                cv2.putText(img, text.encode("ascii", "ignore").decode() or "?",
                            (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        return img
    pil = Image.fromarray(img[:, :, ::-1])
    d = ImageDraw.Draw(pil)
    for text, x, y in items:
        d.text((x, y), text, font=font, fill=(120, 255, 120),
               stroke_width=2, stroke_fill=(0, 0, 0))
    return np.array(pil)[:, :, ::-1]


def draw_debug(img: np.ndarray, tracks=None, aim=None, zoom_state=None,
               hud: dict | None = None, cfg: dict | None = None,
               names: dict | None = None, labels: dict | None = None,
               scale: float = 1.0) -> np.ndarray:
    if cv2 is None:
        return img
    out = img.copy()
    h, w = out.shape[:2]
    cx, cy = w // 2, h // 2
    sc = max(float(scale), 1e-3)
    cfg = cfg or {}

    def S(v):
        return int(round(v * sc))

    # 圆圈必须画"当前真正生效"的搜索半径：hud 里带的是流水线里的实时值。
    # 以前读 cfg["aim"]["fov_px"]，那是出厂默认，滑块怎么改圆圈都不动。
    hud_fov = (hud or {}).get("fov_px")
    if hud_fov is not None:
        fov = float(hud_fov)
    else:
        getter = getattr(cfg, "get_parameter", None)
        fov = float(getter("aim.fov_px", 300) if callable(getter)
                    else (cfg.get("aim") or {}).get("fov_px", 300))
    if (cfg.get("hud") or {}).get("show_fov", True):
        cv2.circle(out, (cx, cy), S(fov), (90, 90, 90), 1, cv2.LINE_AA)

    box_labels: list[tuple[str, int, int]] = []
    if tracks and (cfg.get("hud") or {}).get("show_tracks", True):
        for t in tracks:
            d = t.det
            color = CLASS_COLORS.get(d.cls, (255, 255, 255))
            x1, y1, x2, y2 = [S(v) for v in d.xyxy()]
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cname = (labels or {}).get(int(d.cls)) or (names or {}).get(
                int(d.cls), f"类{d.cls}")
            box_labels.append((f"#{t.id} {cname} {d.conf:.2f}", x1, max(y1 - 20, 2)))

    if aim is not None:
        px, py = S(aim.point_x), S(aim.point_y)
        cv2.line(out, (cx, cy), (px, py), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.drawMarker(out, (px, py), (0, 255, 255), cv2.MARKER_CROSS, 14, 1)
        part_cn = {"head": "头", "chest": "胸", "body": "身体"}.get(aim.part, aim.part)
        cv2.putText(out, part_cn, (px + 6, py - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

    if box_labels:
        out = _draw_labels(out, box_labels, size=14)

    if hud:
        lines: list[str] = []
        if (cfg.get("hud") or {}).get("show_latency", True):
            lat = hud.get("latency") or {}
            lines.append(
                f"端到端延迟 {lat.get('total_ms', 0):.0f} 毫秒"
                f"    修正 {hud.get('emit_rate', 0):.0f} 次/秒"
                f"    处理 {lat.get('fps', 0):.0f} 帧/秒")
            lines.append("帧龄 %.1f   推理 %.1f   下发 %.1f  （毫秒）" % (
                lat.get("capture", 0), lat.get("detect", 0), lat.get("output", 0)))
        if zoom_state is not None:
            zcn = ZOOM_CN.get(zoom_state.zoom, zoom_state.zoom)
            lines.append(f"开镜判断 {zcn}   准星臂数 {zoom_state.arms}   "
                         f"半径 {zoom_state.radial:.1f}   暗角比 {zoom_state.vignette:.2f}")
        st = STATE_CN.get(str(hud.get("state", "")), str(hud.get("state", "-")))
        tid = hud.get("target_id")
        lines.append(f"行为状态 {st}   锁定目标 {'#' + str(tid) if tid else '无'}"
                     f"   瞄准误差 {hud.get('err_px', 0):.1f} 像素")
        lines.append(f"灵敏度 {hud.get('cpp', 0):.2f} 计数/像素   "
                     f"本帧下发 ({hud.get('dx', 0)}, {hud.get('dy', 0)})")
        if hud.get("paused"):
            lines.append("已暂停")
        if hud.get("profile"):
            lines.append(f"行为档位 {hud.get('profile')}")
        out = _draw_lines(out, lines, 12, 10, size=15)
    return out
