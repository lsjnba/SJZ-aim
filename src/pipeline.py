"""流水线：把七层串起来。UI 和离线测试都只跟这个类打交道。

逐帧顺序（顺序本身有讲究）：
    frame -> 预处理 -> 开镜检测 -> 检测 -> 跟踪 -> 预测 -> 选靶 -> 行为 -> 输出
开镜检测放在检测之前，因为它只用中心 40x40，很便宜，而且它的输出要参与
灵敏度查表（counts_per_px(zoom)），晚一步就会用错灵敏度。
"""
from __future__ import annotations

import math
import threading
import copy
import queue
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
from .recoil import read_settings as recoil_settings, input_conflict as recoil_input_conflict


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
    zoom_state: Any = None


class AimPipeline:
    def __init__(self, cfg: dict):
        cfg = copy.deepcopy(cfg)
        self.cfg = cfg
        self._parameter_queue = queue.SimpleQueue()
        initial_overrides = dict(cfg.get("user_overrides") or {})
        initial_overrides.update((cfg.get("game_overrides") or {}).get(cfg.get_path("game.id","delta_force"),{}))
        self._overrides = {}
        self._binding_parameters = {}
        for path,value in initial_overrides.items():
            try:
                self.set_parameter(path,value)
            except Exception as exc:                      # noqa: BLE001
                # 单个越界的历史参数绝不能导致"程序起不来"
                print(f"[pipeline] 忽略无效参数 {path}={value!r}：{exc}", flush=True)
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
        # 独立 1kHz 瞄准控制环：位移不再跟着检测帧走
        _al_cfg = dict(cfg.get("aim_loop") or {})
        if bool(_al_cfg.get("enable", True)):
            from .aim_loop import AimLoop
            self.aim_loop = AimLoop(self.output, self.sens, _al_cfg)
            self.humanizer.direct_passthrough = True
        else:
            self.aim_loop = None
        hk = cfg.get("hotkey") or {}
        # MAKCU 输入和输出必须是同一个串口对象：一个端口只有一个读窗口。
        link = getattr(self.output.backend, "link", None)
        self._input_error = ""
        try:
            provider = keys_mod.build(hk, link=link)
        except Exception as exc:                          # noqa: BLE001
            self._input_error = f"输入来源不可用：{exc}"
            provider = keys_mod.NullKeys()
        inp = cfg.get("input") or {}
        default_pause = "mouse.middle" if str(hk.get("backend", "")).lower() == "makcu" else "f8"
        self.keys = keys_mod.HoldState(
            provider=provider,
            keys={"rifle": str(cfg.get_path("modes.rifle_key", "mouse.left")),
                  "sniper": str(cfg.get_path("modes.sniper_key", "mouse.right"))},
            pause_key=str(inp.get("pause_key") or default_pause),
            cycle_key=str(inp.get("cycle_key") or ""),
            trigger_key=str(inp.get("trigger_key") or ""),
        )
        self._profile_cycle = 0
        self._trigger_cycle = 0
        # 鼠标前侧键的静音开关：默认不静音，总开关仍以 trigger.enable 为准
        self._trigger_toggle = True
        from .bindings import game_bindings, validate_bindings
        self.keys.custom = validate_bindings(game_bindings(cfg))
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
        self._last_recover = 0.0
        self._jit_hist: list[float] = []
        self._last_point: tuple[float, float] | None = None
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
        self._recoil_token = None
        self._auto_paused = False
        self._recoil_since = 0.0
        self._recoil_out = 0.0
        self._recoil_last_ts = None
        self._recoil_inhibit = threading.Event()
        if not bool((self.cfg.get("recoil") or {}).get("enable", False)):
            self._recoil_inhibit.set()
        self._settle_since = None
        self.steps = 0
        self._prepared = False
        self._apply_pending_parameters()

    # ------------------------------------------------------------------ #
    def prepare(self) -> None:
        """May block: run capture/model initialization on the loader thread, without output loops."""
        if self._prepared:return
        self.capture.start()
        self.detector.warmup(int((self.cfg.get("detect") or {}).get("onnx", {}).get("warmup", 3)))
        self._prepared = True

    def start(self) -> None:
        self.prepare()
        # 每次启动都从"未暂停"开始：上一次的中键状态不该留到这一局
        self.keys.paused = False
        self._auto_paused = False
        self._stop.clear()
        self._fault = ""
        self._last_frame_seen = time.perf_counter()
        if self.aim_loop is not None:
            self.aim_loop.start()
        self._watchdog_thread = threading.Thread(target=self._watchdog, name="safety", daemon=True)
        self._watchdog_thread.start()
        self._thread = threading.Thread(target=self._loop, name="pipeline", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self.aim_loop is not None:
            self.aim_loop.stop()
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
        # 先停输入线程再关串口：否则输入轮询会在 close 之后把端口重新打开
        self.keys.provider.close()
        self.output.click(False)
        self.output.close()
        self.capture.stop()
        self._prepared = False

    PROFILE_ORDER = ("direct", "balanced", "aggressive")

    def _apply_mouse_switches(self) -> None:
        """鼠标侧键切档位 / 开关自动开火。不依赖任何键盘。"""
        if self.keys.profile_cycle != self._profile_cycle:
            self._profile_cycle = self.keys.profile_cycle
            order = list(self.PROFILE_ORDER)
            current = self.humanizer.profile
            nxt = order[(order.index(current) + 1) % len(order)] if current in order else order[0]
            try:
                self.set_parameter("humanize.profile", nxt)
                self._apply_pending_parameters()
            except Exception:                              # noqa: BLE001
                pass
        if self.keys.trigger_cycle != self._trigger_cycle:
            self._trigger_cycle = self.keys.trigger_cycle
            self._trigger_toggle = not self._trigger_toggle
            if not self._trigger_toggle and self._firing:
                self._release_output()

    def set_profile(self, name: str) -> None:
        """切换行为档位（保守/均衡/激进）。"""
        self.set_parameter("humanize.profile", name)

    def set_parameter(self, path: str, value) -> None:
        limits = {"humanize.curve.strength":(0,1), "humanize.curve.duration_scale":(.5,2), "detect.onnx.conf":(.05,.9), "aim.fov_px":(60,700),
                  "aim.deadzone_px":(0,12), "aim.stickiness_px":(0,200),
                  "humanize.max_step_hip":(4,80), "humanize.max_step_ads":(4,120),
                  "humanize.ease_hip":(.05,1), "humanize.ease_ads":(.05,1),
                  "humanize.reaction_mu":(.05,.6), "aim.part.aim_y_ratio_body":(0,.9),
                  "aim.sens.dpi":(400,6400), "aim.sens.cm360_hip":(8,80)}
        if path == "humanize.curve.kind":
            if value not in ("min_jerk", "cosine", "smoothstep"): raise ValueError("未知拉枪曲线")
        elif path == "humanize.profile":
            if value not in hum_mod.PROFILES:raise ValueError("未知行为档位")
        elif path not in limits or not np.isfinite(float(value)) or not limits[path][0] <= float(value) <= limits[path][1]:
            raise ValueError(f"无效参数：{path}")
        self._parameter_queue.put((path,value))

    def _apply_pending_parameters(self) -> None:
        while True:
            try:path,value=self._parameter_queue.get_nowait()
            except queue.Empty:break
            if path.startswith("recoil."):
                self.cfg.set_path(path, value)
                if path == "recoil.enable":
                    if value: self._recoil_inhibit.clear()
                    else: self._recoil_inhibit.set()
                self._recoil_since = self._recoil_out = 0.0
                self._recoil_last_ts = None
            else:
                self._overrides[path]=value
                self.cfg.set_path(path,value)
        self.apply_user_overrides()
        if hasattr(self.keys.provider, "set_priority"):
            # 许可开启时，前侧键和左键同批快查；仍保持默认3/3/3，总查询数不增加。
            enabled = bool((self.cfg.get("recoil") or {}).get("enable", False))
            self.keys.provider.set_priority(("left", "ms2") if enabled else ("left", "right"))

    def set_recoil_parameter(self, key: str, value) -> None:
        if key not in ("enable", "down_px_per_s", "ramp_ms"):
            raise ValueError("不支持的后坐参数")
        candidate = dict(self.cfg.get("recoil") or {})
        candidate[key] = value
        recoil_settings(candidate)
        if candidate.get("enable") and recoil_input_conflict(self.cfg):
            raise ValueError("前侧键已分配给暂停/切档/扳机开关，请先解除冲突")
        if key == "enable" and value is False:
            self._recoil_inhibit.set()  # UI关闭立即禁止后续补偿，不等待下一次推理结束。
        self._parameter_queue.put(("recoil." + key, value))

    def apply_user_overrides(self) -> None:
        values={**self._overrides, **self._binding_parameters}
        if "humanize.profile" in values:self.humanizer.apply_profile(values["humanize.profile"])
        for path,value in values.items():
            if path == "humanize.profile":continue
            if path.startswith("humanize.curve."):
                attribute = {"kind":"curve_kind", "strength":"curve_strength", "duration_scale":"curve_duration_scale"}[path.rsplit(".",1)[1]]
                if getattr(self.humanizer, attribute) != value:
                    setattr(self.humanizer, attribute, value); self.humanizer._flick = None
                continue
            value=float(value)
            if path == "detect.onnx.conf":self.detector.conf=value
            elif path == "aim.fov_px":self.selector.fov_px=value
            elif path == "aim.deadzone_px":
                self.selector.deadzone=value;self.humanizer.dz_exit=value
                self.humanizer.dz_enter=max(self.humanizer.dz_enter,value+1)
            elif path == "aim.stickiness_px":self.selector.stickiness=value
            elif path.startswith("humanize.max_step_"):self.humanizer.max_step[path.rsplit("_",1)[1]]=value
            elif path.startswith("humanize.ease_"):self.humanizer.ease[path.rsplit("_",1)[1]]=value
            elif path == "humanize.reaction_mu":self.humanizer.mu=value
            elif path == "aim.part.aim_y_ratio_body":
                self.selector.aim_y_ratio_body=value;self.selector.part_mode="body"
            elif path == "aim.sens.dpi":self.sens.dpi=value
            elif path == "aim.sens.cm360_hip":self.sens.cm360=value

    def pause(self, flag: bool | None = None) -> bool:
        self.keys.paused = (not self.keys.paused) if flag is None else bool(flag)
        return self.keys.paused

    # ------------------------------------------------------------------ #
    def _release_output(self) -> None:
        with self._output_lock:
            self._firing = False
            self._settle = 0
            self._burst_left = 0
            self._settle_since = None
            if self.aim_loop is not None:
                self.aim_loop.release()
            self.output.click(False)
            self.output.acc.reset()
            self._recoil_since = self._recoil_out = 0.0
            self._recoil_last_ts = None

    def _watchdog(self) -> None:
        while not self._stop.wait(0.01):
            self.keys.poll()
            if time.perf_counter() - self._last_frame_seen > self.stale_timeout_s:
                if not self._fault.startswith("采集断流"):
                    # 记住"是自动暂停的"，恢复后只解除自己造成的暂停，不动用户手动暂停
                    self._auto_paused = not self.keys.paused
                self._fault = "采集断流或处理超时，正在等待画面恢复"
                self.keys.paused = True
            elif self._auto_paused and self._fault.startswith("采集断流"):
                self._auto_paused = False
                self._fault = ""
                self.keys.paused = False
                print("[pipeline] 采集中断已恢复，自动继续", flush=True)
            if self.output.faulted:
                now = time.perf_counter()
                # 每秒最多试一次自愈；这期间仍然照常释放输出，不跳过安全逻辑
                if now - self._last_recover >= 1.0:
                    self._last_recover = now
                    if self.output.recover():
                        if self._fault.startswith("输出"):
                            self._fault = ""
                        self.keys.paused = False
                    else:
                        self._fault = "输出指令失败，正在自动重连 MAKCU"
                        self.keys.paused = True
                else:
                    self._fault = "输出指令失败，正在自动重连 MAKCU"
                    self.keys.paused = True
            if self._fault or (not self.keys.active and not self._recoil_keys_down()) or (self._firing and not self.keys.trigger_down):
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
                # Publish immutable UI geometry; tracker objects mutate on the next frame.
                res.tracks = copy.deepcopy(res.tracks)
                res.aim = copy.deepcopy(res.aim)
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
        ts = time.perf_counter() if ts is None else ts
        if image.shape[:2] != self.shape:
            self.shape = image.shape[:2]
            self.sens.width = float(self.shape[1])
            self.selector.current_id = None
        self._apply_pending_parameters()
        self._apply_mouse_switches()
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

        # Custom rules are applied before detection/selection; each rule owns its values.
        aim_rule = trigger_rule = None
        if self.keys.custom and self.keys.custom["enable"]:
            aim_rule, trigger_rule = self.keys.selected_rules()
            mode = ("custom:" + (aim_rule["id"] if aim_rule else "-") + ":" + (trigger_rule["id"] if trigger_rule else "-")) if aim_rule or trigger_rule else None
        else:
            mode = self.keys.active_mode()
        if mode != self.mode:
            self._release_output()
            self._binding_parameters = {}
            if mode and mode.startswith("custom:"):
                primary = aim_rule or trigger_rule
                weapons_mod.apply_live(self, "rifle")
                self._binding_parameters = dict(primary["parameters"])
                self.apply_user_overrides()
                self.mode_cfg = {"trigger": (trigger_rule or {}).get("trigger", {"enable": False}),
                                 "recoil": bool((trigger_rule or aim_rule or {}).get("recoil", False)),
                                 "label": " / ".join(label + rule["name"] for label, rule in (("锁定：", aim_rule), ("扳机：", trigger_rule)) if rule)}
                self.mode = mode
            elif mode:
                weapons_mod.apply_live(self, mode)
            else:
                self.mode = None; self.mode_cfg = {}
                self.apply_user_overrides()
                self.humanizer.request_release()
        armed = mode is not None and not self._fault

        # 检测
        with self.latency.measure("detect"):
            dets = det_mod.filter_dets(self.detector.detect(img), self.classes, self.exclude)

        # 跟踪
        with self.latency.measure("track"):
            # 直锁快拉会让框在相邻检测帧跨出原IoU范围；当前帧已有新框时，
            # 不再额外等第二帧确认。仍只选本帧检测，漏检不向缓存框发轨迹。
            self.tracker.min_hits = (1 if self.humanizer.direct and self.aim_loop is not None
                                     else int((self.cfg.get("tracker") or {}).get("min_hits", 2)))
            tracks = self.tracker.update(dets, ts)
            self.predictor.update(tracks, ts)

        with self.latency.measure("target"):
            aim = self.selector.select(tracks, self.shape, ts, self.predictor,
                                       self.latency.total_ms,
                                       all_tracks=self.tracker.tracks, raw_point=self.humanizer.direct)

        # 行为
        with self.latency.measure("humanize"):
            if armed and self.keys.aim_down and aim is not None:
                cmd = self.humanizer.step(aim.err_x, aim.err_y, ts, zoom, aim.track_id,
                                          vel_x=getattr(aim, "vx", 0.0),
                                          vel_y=getattr(aim, "vy", 0.0))
            elif armed:
                cmd = hum_mod.AimCommand()
                self.humanizer.request_release()
            else:
                cmd = hum_mod.AimCommand()
                self.humanizer.request_release()

        if aim is not None:
            point = (float(aim.point_x), float(aim.point_y))
            if self._last_point is not None:
                self._jit_hist.append(math.hypot(point[0] - self._last_point[0],
                                                point[1] - self._last_point[1]))
                if len(self._jit_hist) > 45:
                    self._jit_hist.pop(0)
            self._last_point = point
        else:
            self._last_point = None
            self._jit_hist.clear()

        # 输出
        counts = (0, 0)
        with self.latency.measure("output"), self._output_lock:
            ready = (not self._fault and not self.output.faulted and not self._stop.is_set() and not self.keys.paused
                     and max(time.perf_counter() - ts, 0.0) <= self.stale_timeout_s)
            armed = armed and self.keys.active_mode() == mode and ready
            lock_active = armed and self.keys.aim_down and cmd.active
            # 手动补偿是独立通道：即使无检测、无选靶或锁定处于hold，也可在明确许可下工作。
            rdx, rdy = self._recoil_hold(ts, ready)
            # 只有 direct 档的 cmd 才是"误差"；其它档 cmd 已经是位移，不能喂给控制环
            use_loop = self.aim_loop is not None and self.humanizer.direct
            if use_loop:
                # 锁定通道只更新误差模型；真实位移由 1kHz 线程按 min-jerk 弹道发出，
                # 每 tick 1~4 个 count，不再有"一帧一个 80px 台阶"。
                _vx = getattr(aim, "vx", 0.0) if aim is not None else 0.0
                _vy = getattr(aim, "vy", 0.0) if aim is not None else 0.0
                self.aim_loop.publish(cmd.dx_px, cmd.dy_px, ts, zoom,
                                      armed=lock_active, vel_x=_vx, vel_y=_vy)
                if rdx or rdy:
                    counts = self.output.move_px(rdx, rdy, zoom, None)
                    self._feed_back(counts[0], counts[1], zoom)
            else:
                if self.aim_loop is not None:
                    self.aim_loop.release()
                if lock_active or rdx or rdy:
                    max_step = self.humanizer.max_step["ads" if zoom != "hip" else "hip"]
                    dx = (cmd.dx_px if lock_active else 0.0) + rdx
                    dy = (cmd.dy_px if lock_active else 0.0) + rdy
                    dx, dy = self.output.move_px(dx, dy, zoom, max_step)
                    counts = (dx, dy)
                    if self.humanizer.direct and (dx or dy):
                        # sent_px只在后端成功应答后非零；按真实发送时刻记账。
                        self.humanizer.note_direct_output(*self.output.sent_px,
                                                         max(time.perf_counter(), ts), zoom)
                    self._feed_back(dx, dy, zoom)
            firing = self._trigger(aim, ts, armed)
            # 不再叠加旧逐发pattern：避免和手动下压重复补偿或绕过许可组合。

        res = StepResult(frame=img, ts=ts, zoom=zoom, ads=zs.ads, dets=dets,
                         tracks=tracks, aim=aim, cmd=cmd, counts=counts,
                         firing=self._firing, armed=armed, state=cmd.state,
                         zoom_state=copy.deepcopy(zs))
        res.hud = {
            "latency": self.latency.snapshot(),
            "state": cmd.state,
            "target_id": getattr(aim, "track_id", None),
            "err_px": getattr(aim, "err_px", 0.0),
            "cpp": self.sens.counts_per_px(zoom),
            "fov_px": self.selector.fov_px,
            "dx": counts[0], "dy": counts[1],
            "paused": self.keys.paused,
            "armed": armed,
        }
        return res

    # ------------------------------------------------------------------ #
    def _trigger(self, aim, ts: float, armed: bool) -> bool:
        cfg = (self.mode_cfg or {}).get("trigger") or (self.cfg.get("trigger") or {})
        if not self._trigger_toggle or not (self.cfg.get("trigger") or {}).get("enable", False):
            cfg = {**cfg, "enable": False}
        if self.keys.custom and self.keys.custom["enable"]:
            armed = armed and self.keys.trigger_down and self.keys.active_mode() == self.mode
        if not armed or not cfg.get("enable", False) or aim is None:
            self._settle = 0
            self._settle_since = None
            if self._firing:
                self._firing = False
                self.output.click(False)
            return False
        radius = float(cfg.get("radius_px", 6))
        tol = float(cfg.get("err_tolerance_px", 9))
        if aim.dist_px <= radius and aim.err_px <= tol:
            self._settle += 1
            if self._settle_since is None:self._settle_since=ts
        else:
            self._settle = 0
            self._settle_since = None
            if self._firing:self.output.click(False)
            self._firing = False
            return False
        if not self._firing and ts-self._settle_since < float(cfg.get("first_shot_ms",40))/1000:
            return False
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

    def _recoil_keys_down(self) -> bool:
        try:
            cfg = recoil_settings(self.cfg.get("recoil") or {})
            if (not cfg["enable"] or self._recoil_inhibit.is_set() or self.output.faulted
                    or self.keys.paused or self._fault or self._stop.is_set()
                    or recoil_input_conflict(self.cfg)):
                return False
            provider = self.keys.provider
            pressed = getattr(provider, "pressed_recent", provider.pressed)
            return bool(pressed("mouse.left") and pressed("mouse.forward"))
        except Exception:
            return False

    def _recoil_hold(self, ts: float, armed: bool) -> tuple[float, float]:
        """只由物理前侧键+左键许可，不依赖目标检测，不接受界面模拟按住。"""
        cfg = recoil_settings(self.cfg.get("recoil") or {})
        previous = self._recoil_last_ts
        self._recoil_last_ts = ts
        if not armed or not self._recoil_keys_down():
            self._recoil_since = self._recoil_out = 0.0
            return 0.0, 0.0
        first = self._recoil_since <= 0.0
        if first:
            self._recoil_since = ts
        held = max(ts - self._recoil_since, 0.0)
        ramp = float(cfg["ramp_ms"]) / 1000.0
        factor = min(max(held / ramp, 0.15), 1.0) if ramp > 0 else 1.0
        speed = min(float(cfg["down_px_per_s"]) * factor, float(cfg["max_px_per_s"]))
        dt = ts - previous if previous is not None else 1.0 / 60.0
        if first and (dt <= 0 or dt > 0.05):
            dt = 1.0 / 60.0  # 恢复时不补发暂停期间的下压量。
        self._recoil_out = speed * min(max(dt, 0.0), 0.05)
        return 0.0, self._recoil_out

    def _apply_recoil(self, counts: tuple[int, int], zoom: str) -> tuple[int, int]:
        """旧逐发算法回归接口；运行输出路径不再调用，避免双重下压。"""
        if not (self.cfg.get("recoil") or {}).get("enable", False):
            return counts
        if not (self.mode_cfg or {}).get("recoil", False):
            return counts
        cfg = self.cfg.get("recoil") or {}
        pattern = cfg.get("pattern") or []
        if not pattern:
            return counts
        token = (self._last_shot, self._shot_i)
        if token == self._recoil_token:return counts
        self._recoil_token = token
        sx, sy = pattern[min(self._shot_i, len(pattern) - 1)][:2]
        dx, dy = self.output.move_px(float(sx), float(sy), zoom)
        return counts[0] + dx, counts[1] + dy

    # ------------------------------------------------------------------ #
    def read_result(self):
        with self._lock:return self.result

    def snapshot(self, result=None) -> dict:
        with self._lock:
            r = self.result if result is None else result
        lat = r.hud.get("latency") or self.latency.snapshot()
        zs = r.zoom_state or self._zoom_state
        motion = self.output.motion_snapshot()
        return {
            "steps": self.steps,
            "curve": {"kind": self.humanizer.curve_kind, "strength": self.humanizer.curve_strength, "duration_scale": self.humanizer.curve_duration_scale},
            "effective_parameters": {
                "detect.onnx.conf":float(getattr(self.detector,"conf",self.dcfg.get("onnx",{}).get("conf",.3))),
                "aim.fov_px":self.selector.fov_px,"aim.deadzone_px":self.humanizer.dz_exit,
                "aim.stickiness_px":self.selector.stickiness,
                "humanize.max_step_hip":self.humanizer.max_step["hip"],"humanize.max_step_ads":self.humanizer.max_step["ads"],
                "humanize.ease_hip":self.humanizer.ease["hip"],"humanize.ease_ads":self.humanizer.ease["ads"],
                "humanize.reaction_mu":self.humanizer.mu,"aim.part.aim_y_ratio_body":self.selector.aim_y_ratio_body,
                "aim.sens.dpi":self.sens.dpi,"aim.sens.cm360_hip":self.sens.cm360},
            "fault": self._fault,
            "game_id": self.cfg.get_path("game.id", "delta_force"),
            "zoom": zs.zoom,
            "ads": zs.ads,
            "ads_conf": zs.conf,
            "state": r.state,
            "armed": r.armed,
            "paused": self.keys.paused,
            "input": (self.keys.provider.snapshot()
                      if hasattr(self.keys.provider, "snapshot") else {}),
            "input_backend": getattr(self.keys.provider, "name", "none"),
            "input_error": self._input_error,
            "pause_key": self.keys.pause_key,
            "cycle_key": self.keys.cycle_key,
            "trigger_key": self.keys.trigger_key,
            "trigger_enabled": self._trigger_toggle and bool((self.cfg.get("trigger") or {}).get("enable", False)),
            "target_id": getattr(r.aim, "track_id", None),
            "part": getattr(r.aim, "part", None),
            "err_px": round(getattr(r.aim, "err_px", 0.0), 2),
            "fov_px": round(self.selector.fov_px, 1),
            # 目标点逐帧位移的均值：越小越稳。>3px 说明框在抖或部位在跳
            "jitter_px": round(sum(self._jit_hist) / len(self._jit_hist), 2) if self._jit_hist else 0.0,
            "tracks": len(r.tracks),
            "dets": len(r.dets),
            "counts": r.counts,
            "firing": r.firing,
            "latency": lat,
            "cpp": round(self.sens.counts_per_px(zs.zoom), 3),
            "sens_table": self.sens.table(),
            "output_stats": vars(self.output.stats),
            "mode": self.mode,
            "mode_label": self.mode_cfg.get("label", (weapons_mod.MODES.get(self.mode or "", {}) or {}).get("label", "未按键")),
            "profile": self.humanizer.profile,
            "emit_rate": motion["successful_rate"],
            "output_motion": motion,
            "recoil": {"enabled": bool((self.cfg.get("recoil") or {}).get("enable", False)) and not self._recoil_inhibit.is_set(),
                       "active": bool(self._recoil_out > 0 and self._recoil_keys_down()), "down_px_per_s": float((self.cfg.get("recoil") or {}).get("down_px_per_s", 120)),
                       "hold_key": "mouse.forward"},
            "profile_stats": self.humanizer.stats,
            "model": ({
                "id": self.model.id, "rank": self.model.rank,
                "name": self.model.name, "input": self.model.input_size,
                "layout": self.model.layout, "classes": self.model.classes,
                "latency_ms": self.model.latency_ms,
            } if self.model else None),
        }
