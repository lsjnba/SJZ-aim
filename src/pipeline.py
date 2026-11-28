"""流水线：把七层串起来。UI 和离线测试都只跟这个类打交道。

逐帧顺序（顺序本身有讲究）：
    frame -> 预处理 -> 开镜检测 -> 检测 -> 跟踪 -> 预测 -> 选靶 -> 行为 -> 输出
开镜检测放在检测之前，因为它只用中心 40x40，很便宜，而且它的输出要参与
灵敏度查表（counts_per_px(zoom)），晚一步就会用错灵敏度。
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import ads as ads_mod
from . import capture as cap_mod
from . import detect as det_mod
from . import humanize as hum_mod
from . import models as models_mod
from . import keys as keys_mod
from . import output as out_mod
from . import target as target_mod
from . import weapons as weapons_mod
from .latency import LatencyLedger
from .predict import TrackPredictor
from .sens import Sensitivity
from .tracker import IouTracker


@dataclass
class StepResult:
    frame: np.ndarray | None = None
    ts: float = 0.0
    zoom: str = "hip"
    ads: bool = False
    dets: list = field(default_factory=list)
    tracks: list = field(default_factory=list)
    aim: Any = None
    cmd: Any = None
    counts: tuple[int, int] = (0, 0)
    firing: bool = False
    armed: bool = False
    state: str = "idle"
    hud: dict = field(default_factory=dict)


class AimPipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        cap_cfg = cfg.get("capture") or {}
        self.capture = cap_mod.build(cap_cfg)
        shape = (getattr(self.capture, "height", 1080), getattr(self.capture, "width", 1920))
        self.shape = shape
        self.normalizer = cap_mod.Normalizer(cap_cfg.get("normalize"))
        # 选中的榜单模型会覆盖路径/输入尺寸/布局/类别表（各家类别表不一样）
        dcfg, self.model = models_mod.resolve_detect_cfg(cfg.get("detect") or {},
            game_id=cfg.get_path("game.id", "delta_force"))
        self.dcfg = dcfg
        self.detector = det_mod.build(dcfg, scene=self.capture.scene)
        self.classes = dcfg.get("classes") or [0, 3, 4, 5]
        self.exclude = dcfg.get("exclude_classes") or [1, 2, 6]
        self.class_names = self.model.names() if self.model else {}
        # 有注册表时用中文类别名（身体/头/队友…），没有就退回原始类名
        self.class_labels = ({row.id: row.role_cn for row in self.model.table_rows()}
                             if self.model else {})
        self.ads = ads_mod.build(cfg.get("ads"))
        forced = (cfg.get("ads") or {}).get("force_zoom")
        ads_mod.FORCE_ZOOM = str(forced) if forced else None
        tr = cfg.get("tracker") or {}
        self.tracker = IouTracker(float(tr.get("iou_threshold", 0.3)),
                                  int(tr.get("max_age", 4)), int(tr.get("min_hits", 2)))
        self.predictor = TrackPredictor(cfg.get("predict"))
        self.sens = Sensitivity((cfg.get("aim") or {}).get("sens") or {},
                                width_px=shape[1])
        self.selector = target_mod.TargetSelector(cfg.get("aim"))
        self.selector.class_roles = ({row.id: row.role for row in self.model.table_rows()}
                                     if self.model else {})
        self.humanizer = hum_mod.Humanizer(cfg.get("humanize"))
        # 死区是"瞄准几何"参数，行为层要用到，统一从 aim 段取
        self.humanizer.cfg["deadzone_px"] = float(
            (cfg.get("aim") or {}).get("deadzone_px", 2.5))
        self.output = out_mod.build(cfg.get("output"), self.sens)
        hk = cfg.get("hotkey") or {}
        self.keys = keys_mod.HoldState(
            provider=keys_mod.build(hk),
            keys={"rifle": str(cfg.get_path("modes.rifle_key", "f")),
                  "sniper": str(cfg.get_path("modes.sniper_key", "g"))},
            pause_key=str((cfg.get("trigger") or {}).get("keys", {}).get("pause", "f8")),
        )
        self.mode: str | None = None
        self.mode_cfg: dict = {}
        self.latency = LatencyLedger(
            game_frame_ms=float((cfg.get("latency") or {}).get("game_frame_ms", 5.6)))
        self._last_seq = -1
        self._last_ts = 0.0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._watchdog_thread: threading.Thread | None = None
        self._last_frame_seen = time.perf_counter()
        self._fault = ""
        self._output_lock = threading.RLock()
        self.stale_timeout_s = float((cfg.get("safety") or {}).get("stale_frame_timeout_ms", 250)) / 1000.0
        if not np.isfinite(self.stale_timeout_s) or self.stale_timeout_s <= 0:
            raise ValueError("断流超时必须是有限正数")
        self._lock = threading.Lock()
        self.result = StepResult()
        self._zoom_state = ads_mod.ZoomState()
        self._firing = False
        self._settle = 0
        self._last_shot = 0.0
        self._shot_i = 0
        self._burst_left = 0
        self._burst_rest_until = 0.0
        self.steps = 0

    # ------------------------------------------------------------------ #
    def start(self) -> None:
        self.capture.start()
        try:
            self.detector.warmup(int((self.cfg.get("detect") or {}).get("onnx", {}).get("warmup", 3)))
        except Exception:
            pass
        self._stop.clear()
        self._fault = ""
        self._last_frame_seen = time.perf_counter()
        self._watchdog_thread = threading.Thread(target=self._watchdog, name="safety", daemon=True)
        self._watchdog_thread.start()
        self._thread = threading.Thread(target=self._loop, name="pipeline", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._watchdog_thread:
            self._watchdog_thread.join(timeout=1.0)
        if self._thread:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                self._fault = "处理线程未停止，保持暂停；不关闭仍在使用的资源"
                self.keys.paused = True
                self._release_output()
                raise RuntimeError(self._fault)
        self.humanizer.request_release()
        self.output.click(False)
        self.output.close()
        self.capture.stop()
        self.keys.provider.close()

    def set_profile(self, name: str) -> None:
        """切换行为档位（保守/均衡/激进）。"""
        self.humanizer.apply_profile(name)

    def pause(self, flag: bool | None = None) -> bool:
        self.keys.paused = (not self.keys.paused) if flag is None else bool(flag)
        return self.keys.paused

    # ------------------------------------------------------------------ #
    def _release_output(self) -> None:
        with self._output_lock:
            self._firing = False
            self._settle = 0
            self._burst_left = 0
            self.output.click(False)
            self.output.acc.reset()

    def _watchdog(self) -> None:
        while not self._stop.wait(0.01):
            self.keys.poll()
            if time.perf_counter() - self._last_frame_seen > self.stale_timeout_s:
                self._fault = "采集断流或处理超时，请排查后重新启动"
                self.keys.paused = True
            if self.output.faulted:
                self._fault = "输出指令失败，请检查设备后重新启动"
                self.keys.paused = True
            if self._fault or not self.keys.active:
                self._release_output()

    def _loop(self) -> None:
        while not self._stop.is_set():
            frame = self.capture.read()
            if frame is None or frame.seq == self._last_seq:
                time.sleep(0.001)
                continue
            self._last_seq = frame.seq
            if time.perf_counter() - frame.ts > self.stale_timeout_s:
                self._fault = "收到陈旧画面，已暂停输出"
                self.keys.paused = True
                self._release_output()
                continue
            self._last_frame_seen = time.perf_counter()
            try:
                res = self.step(frame.image, frame.ts)
                with self._lock:
                    self.result = res
            except Exception as e:  # 单帧异常不该把整条流水线带走
                self._fault = f"处理异常：{e!r}"
                self.keys.paused = True
                self._release_output()
                print(f"[pipeline] step error: {e!r}", flush=True)
                time.sleep(0.01)

    # ------------------------------------------------------------------ #
    def step(self, image: np.ndarray, ts: float | None = None) -> StepResult:
        ts = ts or time.perf_counter()
        self.steps += 1
        if self._watchdog_thread is None or not self._watchdog_thread.is_alive():
            self.keys.poll()
        now = time.perf_counter()
        # capture = 这一帧"已经放了多久"才轮到处理（帧龄），不是处理间隔。
        # 用间隔会把 total 算成两倍，看起来延迟翻倍。
        frame_age = max((now - ts) * 1000.0, 0.0)
        interval = max((ts - self._last_ts) * 1000.0, 0.0) if self._last_ts else 0.0
        self._last_ts = ts
        self.latency.add("capture", frame_age)
        if interval > 0:
            self.latency.add_frame_interval(interval)

        img = self.normalizer(image)

        # 开镜
        if self.ads is not None:
            zs = self.ads.update(img, ts)
        else:
            zs = ads_mod.ZoomState(zoom="hip")
        self._zoom_state = zs
        zoom = zs.zoom

        # 检测
        with self.latency.measure("detect"):
            dets = det_mod.filter_dets(self.detector.detect(img), self.classes, self.exclude)

        # 跟踪
        with self.latency.measure("track"):
            tracks = self.tracker.update(dets, ts)
            self.predictor.update(tracks, ts)

        # 模式：按住哪个键就用哪套参数（不重建流水线、不重载模型）
        mode = self.keys.active_mode()
        if mode != self.mode:
            if mode:
                weapons_mod.apply_live(self, mode)
            else:
                self.mode = None
                self.mode_cfg = {}
                self.humanizer.request_release()
        armed = mode is not None and not self._fault
        with self.latency.measure("target"):
            aim = self.selector.select(tracks, self.shape, ts, self.predictor,
                                       self.latency.total_ms,
                                       all_tracks=self.tracker.tracks)

        # 行为
        with self.latency.measure("humanize"):
            if armed and aim is not None:
                cmd = self.humanizer.step(aim.err_x, aim.err_y, ts, zoom, aim.track_id)
            elif armed:
                cmd = hum_mod.AimCommand()
                self.humanizer.request_release()
            else:
                cmd = hum_mod.AimCommand()
                self.humanizer.request_release()

        # 输出
        counts = (0, 0)
        with self.latency.measure("output"), self._output_lock:
            armed = armed and self.keys.active and not self._fault and not self._stop.is_set()
            if armed and cmd.active:
                max_step = self.humanizer.max_step["ads" if zoom != "hip" else "hip"]
                dx, dy = self.output.move_px(cmd.dx_px, cmd.dy_px, zoom, max_step)
                counts = (dx, dy)
                self._feed_back(dx, dy, zoom)
            firing = self._trigger(aim, ts, armed)
            if self._firing:
                counts = self._apply_recoil(counts, zoom)

        res = StepResult(frame=img, ts=ts, zoom=zoom, ads=zs.ads, dets=dets,
                         tracks=tracks, aim=aim, cmd=cmd, counts=counts,
                         firing=self._firing, armed=armed, state=cmd.state)
        res.hud = {
            "latency": self.latency.snapshot(),
            "state": cmd.state,
            "target_id": getattr(aim, "track_id", None),
            "err_px": getattr(aim, "err_px", 0.0),
            "cpp": self.sens.counts_per_px(zoom),
            "dx": counts[0], "dy": counts[1],
            "paused": self.keys.paused,
            "armed": armed,
        }
        return res

    # ------------------------------------------------------------------ #
    def _trigger(self, aim, ts: float, armed: bool) -> bool:
        cfg = (self.mode_cfg or {}).get("trigger") or (self.cfg.get("trigger") or {})
        if not (self.cfg.get("trigger") or {}).get("enable", False):
            cfg = {**cfg, "enable": False}
        if not armed or not cfg.get("enable", False) or aim is None:
            self._settle = 0
            if self._firing:
                self._firing = False
                self.output.click(False)
            return False
        radius = float(cfg.get("radius_px", 6))
        tol = float(cfg.get("err_tolerance_px", 9))
        if aim.dist_px <= radius and aim.err_px <= tol:
            self._settle += 1
        else:
            self._settle = 0
        if self._settle < int(cfg.get("settle_frames", 2)):
            return self._firing
        if ts < self._burst_rest_until:
            return self._firing
        interval = float((cfg.get("burst") or {}).get("interval_ms", 95)) / 1000.0
        if self._firing and (ts - self._last_shot) < interval:
            return True
        if not self._firing:
            self._firing = True
            self.output.click(True)
            self._last_shot = ts
            self._shot_i = 0
            self._burst_left = int((cfg.get("burst") or {}).get("shots", 3))
            return True
        # 连发中的一发
        self._last_shot = ts
        self._shot_i += 1
        self._burst_left -= 1
        if self._burst_left <= 0:
            self._firing = False
            self.output.click(False)
            self._burst_rest_until = ts + float((cfg.get("burst") or {}).get("rest_ms", 260)) / 1000.0
        return self._firing

    def _feed_back(self, dx: int, dy: int, zoom: str) -> None:
        """mock 闭环：把下发的 counts 折算回像素，反向平移合成场景。

        真机上游戏引擎做这件事；mock 里不做就没有闭环，误差永不收敛、指标全是假的。
        用 sent_px（counts 反算）而不是 cmd.dx，才能真实反映量化损失。
        """
        scene = getattr(self.capture, "scene", None)
        if scene is None or dx == 0 and dy == 0:
            return
        px, py = self.output.sent_px
        try:
            scene.pan(float(px), float(py))
        except Exception:
            pass

    def _apply_recoil(self, counts: tuple[int, int], zoom: str) -> tuple[int, int]:
        if not (self.cfg.get("recoil") or {}).get("enable", False):
            return counts
        if not (self.mode_cfg or {}).get("recoil", False):
            return counts
        cfg = self.cfg.get("recoil") or {}
        pattern = cfg.get("pattern") or []
        if not pattern:
            return counts
        sx, sy = pattern[min(self._shot_i, len(pattern) - 1)][:2]
        dx, dy = self.output.move_px(float(sx), float(sy), zoom)
        return counts[0] + dx, counts[1] + dy

    # ------------------------------------------------------------------ #
    def snapshot(self) -> dict:
        with self._lock:
            r = self.result
        lat = self.latency.snapshot()
        return {
            "steps": self.steps,
            "fault": self._fault,
            "game_id": self.cfg.get_path("game.id", "delta_force"),
            "zoom": self._zoom_state.zoom,
            "ads": self._zoom_state.ads,
            "ads_conf": self._zoom_state.conf,
            "state": r.state,
            "armed": r.armed,
            "paused": self.keys.paused,
            "target_id": getattr(r.aim, "track_id", None),
            "part": getattr(r.aim, "part", None),
            "err_px": round(getattr(r.aim, "err_px", 0.0), 2),
            "tracks": len(r.tracks),
            "dets": len(r.dets),
            "counts": r.counts,
            "firing": r.firing,
            "latency": lat,
            "cpp": round(self.sens.counts_per_px(self._zoom_state.zoom), 3),
            "sens_table": self.sens.table(),
            "output_stats": vars(self.output.stats),
            "mode": self.mode,
            "mode_label": (weapons_mod.MODES.get(self.mode or "", {}) or {}).get("label", "未按键"),
            "profile": self.humanizer.profile,
            "emit_rate": self.humanizer.emit_rate,
            "profile_stats": self.humanizer.stats,
            "model": ({
                "id": self.model.id, "rank": self.model.rank,
                "name": self.model.name, "input": self.model.input_size,
                "layout": self.model.layout, "classes": self.model.classes,
                "latency_ms": self.model.latency_ms,
            } if self.model else None),
        }
