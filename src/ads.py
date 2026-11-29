"""开镜检测（修缺陷 #1）。

思路：不要用"画面变了 = 开镜"这种脆判据，要做三路投票 + 迟滞：

  1. 准星形态（主）：腰射准星是多臂十字 / 大圆，开镜是小点或小十字。
     在屏幕中心 ROI 里阈值化亮像素，看【连通域个数】、【最大径向半径】、【面积】。
     腰射：arms>=3 或 radial>11px；开镜：comps<=2 且 radial<=9px。
  2. 暗角（倍镜）：高倍镜四周有明显黑边，中心亮度 / 外圈亮度 > 2 判为倍镜。
  3. 停留时间（兜底）：视觉分不出 2x/4x 时，用 ADS 持续时长粗判档位。

输出不是一个 bool，而是档位字符串（hip / ads / scope2 / scope4 / scope6），
因为灵敏度是按档位查表的 —— 这是 counts_per_px 能对上的前提。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


@dataclass
class ZoomState:
    zoom: str = "hip"
    ads: bool = False
    conf: float = 0.0
    arms: int = 0
    radial: float = 0.0
    area: int = 0
    vignette: float = 1.0
    centroid: float = 0.0
    center_ink: int = 0
    dwell_ms: float = 0.0
    raw: str = "hip"


@dataclass
class AdsDetector:
    roi: int = 40
    hysteresis: int = 3
    zoom_hint: dict = field(default_factory=lambda: {
        "scope2_after_ms": 400, "scope4_after_ms": 900})
    method: str = "hybrid"
    force_zoom: str | None = None
    bright_thr: int = 190
    tophat_thr: int = 32     # 顶帽变换阈值：只留"细而亮"的结构，滤掉贴脸的亮墙/身体
    max_area_ratio: float = 0.45

    _state: ZoomState = field(default_factory=ZoomState)
    _cand: str = "hip"
    _cand_n: int = 0
    _no_ev: int = 0
    _low_vig: int = 0
    _ads_since: float | None = None
    _last_ts: float = 0.0

    # ---------------- 特征 ----------------
    def _crosshair_features(self, frame: np.ndarray) -> tuple[int, float, int, float, int]:
        h, w = frame.shape[:2]
        r = max(int(self.roi) // 2, 6)
        cx, cy = w // 2, h // 2
        x1, y1 = max(cx - r, 0), max(cy - r, 0)
        x2, y2 = min(cx + r, w), min(cy + r, h)
        patch = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
        # 顶帽（white top-hat）：比周围亮、而且"细"的结构。
        # 人贴在准星上时 ROI 里是一大块亮色身体，直接阈值化会把身体识别成准星，
        # 于是每一枪都误判成开镜 —— 顶帽能把这坨大面积亮块抹掉，只留细线/小点。
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        mask = (tophat >= self.tophat_thr).astype(np.uint8)
        # 实测：三角洲腰射准星是【小绿点】，灰度 ~150 达不到亮度阈值，
        # 只靠灰度会把准星漏掉一半。这里把"高饱和 + 高亮"也算进来。
        if patch.ndim == 3:
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            colored = ((hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 140)).astype(np.uint8)
            # Broad colored bodies/walls are not crosshairs. They used to flood the mask
            # when the target covered the center, hiding the white ADS reticle entirely.
            n_color, labels_color, stats_color, _ = cv2.connectedComponentsWithStats(colored, 8)
            small = np.zeros_like(colored)
            for color_id in range(1, n_color):
                if 1 <= stats_color[color_id, cv2.CC_STAT_AREA] <= 120:
                    small[labels_color == color_id] = 1
            mask = np.maximum(mask, small)
        area = int(mask.sum())
        total = max(mask.size, 1)
        # 准星一定穿过 ROI 正中心；大厅/场景里的细亮结构不会
        ch = max(mask.shape[0] // 2, 1)
        cw = max(mask.shape[1] // 2, 1)
        center_ink = int(mask[ch - 1:ch + 2, cw - 1:cw + 2].sum())
        if area < 2 or area / total > self.max_area_ratio:
            return 0, 0.0, 0, 0.0, 0
        n, _labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        arms = 0
        radial = 0.0
        pcx, pcy = (x2 - x1) / 2.0, (y2 - y1) / 2.0
        wsum = 0.0
        cxw = cyw = 0.0
        for i in range(1, n):
            a = int(stats[i, cv2.CC_STAT_AREA])
            if a < 2:
                continue
            arms += 1
            d = float(np.hypot(cents[i][0] - pcx, cents[i][1] - pcy))
            radial = max(radial, d)
            wsum += a
            cxw += cents[i][0] * a
            cyw += cents[i][1] * a
        centroid_dist = 0.0
        if wsum > 0:
            centroid_dist = float(np.hypot(cxw / wsum - pcx, cyw / wsum - pcy))
        # Component centroids collapse an annular reticle to radius zero. Measure pixels.
        yy, xx = np.nonzero(mask)
        if len(xx):radial = float(np.percentile(np.hypot(xx - pcx, yy - pcy), 95))
        return arms, radial, area, centroid_dist, center_ink

    def _vignette(self, frame: np.ndarray) -> float:
        """中心亮度 / 外圈亮度。倍镜黑边会让比值明显 >1。

        性能注意：这里每帧都会跑，绝对不能 copy 整帧（1080p 一次 copy ≈ 2-4ms）。
        按 1/6 抽样算均值足够了 —— 这只是个投票特征，不是测量。
        """
        sub = frame[::6, ::6]
        if sub.ndim == 3 and cv2 is not None:
            gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        else:
            gray = sub.mean(axis=2) if sub.ndim == 3 else sub
        h, w = gray.shape[:2]
        ch, cw = max(int(h * 0.12), 3), max(int(w * 0.12), 3)
        cy, cx = h // 2, w // 2
        center = gray[max(cy - ch, 0):cy + ch, max(cx - cw, 0):cx + cw]
        oh, ow = max(int(h * 0.12), 2), max(int(w * 0.12), 2)
        ring = np.concatenate([
            gray[:oh].reshape(-1), gray[-oh:].reshape(-1),
            gray[:, :ow].reshape(-1), gray[:, -ow:].reshape(-1)])
        c_mean = float(center.mean()) if center.size else 0.0
        o_mean = float(ring.mean()) if ring.size else 0.0
        return c_mean / o_mean if o_mean > 1e-3 else 1.0

    # ---------------- 判定 ----------------
    def _vote(self, arms: int, radial: float, area: int, vig: float,
              centroid_dist: float = 0.0, center_ink: int = 1) -> str:
        """准星形态是主证据，暗角只是辅助证据。

        大厅/主菜单/过场里没有准星，画面上"中间亮、四周暗"会让纯暗角判据
        误判成高倍镜，灵敏度跟着切错档。所以必须同时满足：
          * 亮结构穿过 ROI 正中心（center_ink > 0）
          * 质心贴近中心（crosshair 对称，场景里的边缘不对称）
          * 尺寸/径向半径在准星量级
        """
        prev = self._state.zoom
        if area == 0 or center_ink == 0:
            return prev

        # 用"亮结构的径向半径"区分三种准星形态（实测归纳）：
        #   半径 >=14   长臂十字 -> 腰射
        #   4 ~ 13      细圆环 / 红点镜 / 短刻度 -> 开镜
        #   <=3.5       单个小圆点 -> 腰射（三角洲腰射就是小绿点）
        hip_like = arms >= 3 and radial >= 14.0 and centroid_dist < 5.0
        ring_like = (4.0 <= radial <= 13.0 and centroid_dist < 4.0
                     and area <= 220)
        dot_like = radial <= 3.5
        if hip_like or dot_like:
            return "hip"
        if ring_like:
            if vig > 2.9:
                return "scope4"
            if vig > 2.6:
                return "scope2"
            return "ads"
        return prev

    def update(self, frame: np.ndarray, ts: float) -> ZoomState:
        if self.force_zoom:
            st = self._state
            st.zoom = self.force_zoom
            st.ads = self.force_zoom != "hip"
            st.raw, st.conf = self.force_zoom, 1.0
            return st
        dt_ms = (ts - self._last_ts) * 1000.0 if self._last_ts else 0.0
        self._last_ts = ts
        arms, radial, area, centroid_dist, center_ink = self._crosshair_features(frame)
        vig = self._vignette(frame) if self.method in ("hybrid", "fov") else 1.0
        if self.method == "crosshair":
            vig = 1.0
        # 长时间没有暗角证据 -> 从高倍镜退回腰射（否则会一直卡在错档位）
        if vig < 1.6:
            self._low_vig += 1
        else:
            self._low_vig = 0
        if self._low_vig >= 60 and self._state.zoom != "hip":
            self._state.zoom = "hip"
            self._ads_since = None
            self._low_vig = 0

        # 连续看不到准星 -> 直接判腰射。
        # 大厅/主菜单/过场里本来就没有准星，任何"暗角"推断都不可信；
        # 更糟的是错判成高倍镜后会一直卡在那儿（因为拿不到新证据就不切换）。
        if area == 0 or center_ink == 0:
            self._no_ev += 1
        else:
            self._no_ev = 0
        if self._no_ev >= 5:
            if self._state.zoom != "hip":
                self._state.zoom = "hip"
                self._ads_since = None
            st = self._state
            st.raw = "hip"
            st.ads = False
            st.conf = 1.0
            st.arms, st.radial, st.area, st.vignette = arms, radial, area, vig
            st.centroid, st.center_ink = centroid_dist, center_ink
            st.dwell_ms = 0.0
            return st

        raw = self._vote(arms, radial, area, vig, centroid_dist, center_ink)

        # 档位细化：视觉只分得清 hip / ads，倍镜靠停留时间粗判
        # 档位升级只在有暗角证据时才允许。
        # 之前这里只看"停留时长"，结果腰射小圆点待够 900ms 就被判成 4 倍镜，
        # 灵敏度直接切错档 —— 这是真机上抓到的误判。
        if raw != "hip" and self._ads_since is not None and vig > 2.0:
            dwell = (ts - self._ads_since) * 1000.0
            hint = self.zoom_hint or {}
            if dwell > float(hint.get("scope4_after_ms", 900)) and vig > 2.9:
                raw = "scope4"
            elif dwell > float(hint.get("scope2_after_ms", 400)) and vig > 2.6:
                raw = "scope2"

        # 迟滞：连续 N 帧一致才切
        if raw == self._cand:
            self._cand_n += 1
        else:
            self._cand = raw
            self._cand_n = 1
        if self._cand_n >= max(int(self.hysteresis), 1) and raw != self._state.zoom:
            prev = self._state.zoom
            self._state.zoom = raw
            if prev == "hip" and raw != "hip":
                self._ads_since = ts
            elif raw == "hip":
                self._ads_since = None

        st = self._state
        st.raw = raw
        st.ads = st.zoom != "hip"
        st.conf = min(self._cand_n / max(int(self.hysteresis), 1), 1.0)
        st.arms, st.radial, st.area, st.vignette = arms, radial, area, vig
        st.centroid = centroid_dist
        st.center_ink = center_ink
        st.dwell_ms = (ts - self._ads_since) * 1000.0 if self._ads_since else 0.0
        _ = dt_ms
        return st

    def reset(self) -> None:
        self._state = ZoomState()
        self._cand, self._cand_n = "hip", 0
        self._ads_since = None
        self._no_ev = self._low_vig = 0
        self._last_ts = 0.0


FORCE_ZOOM: str | None = None      # 由 pipeline 从 config 注入：hip/ads/scope2/scope4


def build(cfg: dict | None = None) -> AdsDetector | None:
    cfg = cfg or {}
    if not cfg.get("enable", True):
        return None
    return AdsDetector(roi=int(cfg.get("roi", 40)),
                       hysteresis=int(cfg.get("hysteresis", 3)),
                       zoom_hint=cfg.get("zoom_hint") or {},
                       method=str(cfg.get("method", "hybrid")),
                       force_zoom=cfg.get("force_zoom") or None)
