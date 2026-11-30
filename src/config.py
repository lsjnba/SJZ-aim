"""配置加载。YAML -> dict，缺键全部走默认值，改配置不用改代码。"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "game": {"id": "delta_force"},
    "user_overrides": {},
    "game_overrides": {},
    "game_models": {},
    "profile_selection": {},
    "bindings": {"games": {}},
    "ui": {"preview_fps": 30},
    "safety": {"stale_frame_timeout_ms": 250},
    "capture": {
        "backend": "mock", "queue_size": 1, "roi": None,
        "normalize": {"enable": True, "gamma": 1.0, "clahe": 0.0},
        "uvc": {"index": 0, "width": 1920, "height": 1080, "fps": 60, "fourcc": "NV12"},
        "replay": {"path": "samples/demo.mp4", "loop": True, "speed": 1.0},
        "dxcam": {"monitor": 0, "region": None},
        "bridge": {"socket": "/tmp/dfaim_capture.sock", "connect_timeout_s": 2.0,
                   "width": 1920, "height": 1080, "fps": 60,
                   "device_name": "Live Gamer Ultra-Video", "device_uid": "",
                   "first_frame_timeout_s": 5.0},
        "mock": {"width": 1920, "height": 1080, "fps": 120, "targets": 3,
                 "decoys": 1, "occlusion": 0.0},
    },
    "detect": {
        "backend": "mock", "classes": [0, 3, 4, 5], "exclude_classes": [1, 2, 6],
        "nms_merge_iou": 0.6,
        "onnx": {"path": "models/df_aim.onnx", "input_size": 640, "layout": "auto",
                 "conf": 0.30, "iou": 0.45, "letterbox": True, "warmup": 5,
                 "num_threads": 2, "intra_op_threads": 2,
                 "providers": ["CoreMLExecutionProvider", "CPUExecutionProvider"]},
    },
    "tracker": {"iou_threshold": 0.30, "max_age": 4, "min_hits": 2},
    "predict": {"enable": True, "measure_noise": 6.0, "max_extrapolate_ms": 60,
                "bullet_speed_mps": 480, "zero_range_m": 100,
                "velocity_method": "lsq", "lsq_window": 6,
                "static_threshold_px_s": 40.0,
                "process_noise": {"pos": 12.0, "vel": 900.0}},
    "aim": {
        "fov_px": 300, "screen_edge_margin": 12, "deadzone_px": 2.5, "stickiness_px": 45,
        "min_dwell_ms": 600, "switch_margin": 0.8,
        "sens": {"dpi": 800, "cm360_hip": 26.9, "fallback_counts_per_px": 1.10,
                 "zoom_profiles": {
                     "hip": {"fov": 90.0, "mult": 1.0},
                     "ads": {"fov": 75.0, "mult": 0.85},
                     "scope2": {"fov": 55.0, "mult": 0.6},
                     "scope4": {"fov": 35.0, "mult": 0.45},
                     "scope6": {"fov": 25.0, "mult": 0.35}}},
        "part": {"mode": "auto", "head_slice": 0.22, "chest_slice": 0.45,
                 "aim_y_ratio_body": 0.15, "switch_penalty": 0.35},
        "threat": {"conf": 1.0, "size": 0.8, "center": 0.6, "lateral": 0.4,
                   "occlusion": 1.2, "edge": 1.5, "current_bonus": 0.5},
    },
    "modes": {"rifle_key": "mouse.left", "sniper_key": "mouse.right"},
    "humanize": {
        "curve": {"kind": "min_jerk", "strength": 1.0, "duration_scale": 1.0},
        "max_speed_px_s": 1500,
        "reaction_mu": 0.24, "reaction_sigma": 0.22, "reaction_floor": 0.11,
        "reaction_ceiling": 0.42, "tracking_reaction_scale": 0.45,
        "max_step_hip": 26, "max_step_ads": 38, "ease_hip": 0.30, "ease_ads": 0.34,
        "direct_gain": 0.85, "direct_smooth": 8.0,
        "direct_tau_ms": 40.0, "direct_max_speed_px_s": 3200.0,
        "direct_max_step_px": 120.0, "direct_dir_cos": 0.85,
        "direct_alpha_max": 0.5, "direct_ff": 1.0, "direct_ff_max_px_s": 1200.0,
        "direct_dir_release_px": 10.0,
        "flick": {"enable": True, "min_duration": 0.10, "max_duration": 0.30,
                  "overshoot": 1.06, "settle_ms": 60},
        "tremor": {"enable": True, "amp_px": 0.55, "freqs": [3.1, 5.7, 8.3]},
        "fatigue": {"enable": True, "half_life_min": 25, "max_penalty": 0.35},
        "miss": {"base": 0.04, "fatigue_gain": 0.30},
        "quota": {"enable": True, "max_lock_ms": 1500, "cooldown_ms": 220,
                  "per_minute": 60},
    },
    "trigger": {
        "enable": False, "radius_px": 6, "settle_frames": 2, "err_tolerance_px": 9,
        "first_shot_ms": 40, "cooldown_ms": 90,
        "burst": {"shots": 3, "interval_ms": 95, "rest_ms": 260},
        "keys": {"hold": "mouse.left", "pause": "mouse.middle"},
    },
    "recoil": {"enable": False, "hold_key": "mouse.forward", "pattern": [[0.0, 1.6]], "pattern_restart_ms": 300,
               "down_px_per_s": 120.0, "ramp_ms": 150, "max_px_per_s": 220.0},
    "ads": {"enable": True, "roi": 40, "method": "hybrid", "hysteresis": 3,
            "zoom_hint": {"scope2_after_ms": 400, "scope4_after_ms": 900}},
    "output": {
        "backend": "null", "max_step_px_hip": 26, "max_step_px_ads": 38, "subpixel": True,
        "serial": {"port": "/dev/cu.wchusbserial", "baud": 115200},
        "makcu": {"port": "/dev/cu.usbmodem", "baud": 115200, "read_timeout_ms": 60,
                  "require_ack": True},
        "kmbox": {"host": "127.0.0.1", "port": 9000},
    },
    # 输入来源：makcu = 直接读 MAKCU 上的物理鼠标（本机默认接线）；
    # windows = 游戏机网络输入桥；auto = Mac 本机键鼠；none = 不读实体输入。
    "hotkey": {"backend": "makcu",
               # 逐键查询：keys 是查询名，ms1/ms2 = 两个侧键
               "keys": ["left", "right", "middle", "ms1", "ms2"],
               "poll_ms": 14, "full_every": 3, "stale_ms": 200,
               "require": ["trigger", "pause"],
               "remote": {"bind": "0.0.0.0", "port": 39741, "token": "", "stale_ms": 250}},
    # 只用鼠标的功能键（键名与绑定规则同一套：mouse.left/right/middle/back/forward）
    # 只保留中键急停；侧键切档/切扳机默认关闭，避免误触把直锁换掉
    "input": {"pause_key": "mouse.middle", "cycle_key": "", "trigger_key": ""},
    "hud": {"show_fov": True, "show_tracks": True, "show_predict": True,
            "show_latency": True},
    "latency": {"game_frame_ms": 5.6},
    "log": {"dir": "logs", "record_overlay": False, "level": "info"},
}


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(out.get(k), dict) and v is None:
            continue
        if isinstance(out.get(k), dict) and not isinstance(v, dict):
            raise ValueError(f"配置段 {k} 必须是映射对象")
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class Config(dict):
    """dict + 点号访问：cfg.get_path('aim.sens.dpi')。"""

    path: Path | None = None

    def get_path(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self
        for part in dotted.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return default
        return cur if cur is not None else default

    def set_path(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        cur: dict = self
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = value

    def get_parameter(self, dotted: str, default=None):
        game=self.get_path("game.id","delta_force")
        scoped=(self.get("game_overrides") or {}).get(game,{})
        return scoped.get(dotted,(self.get("user_overrides") or {}).get(dotted,self.get_path(dotted,default)))

    def set_parameter(self, dotted: str, value) -> None:
        game=self.get_path("game.id","delta_force")
        self.setdefault("game_overrides",{}).setdefault(game,{})[dotted]=value

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else (self.path or Path("configs/config.yaml"))
        target.parent.mkdir(parents=True, exist_ok=True)
        from .model_catalog import atomic_yaml
        atomic_yaml(target, dict(self))
        return target


def load(path: str | Path = "configs/config.yaml") -> Config:
    from .runtime import data_root
    p = Path(path)
    if not p.is_absolute():p = data_root() / p
    raw: dict = {}
    if p.exists():
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):raise ValueError("配置顶层必须是映射对象，原文件未修改")
    cfg = Config(_deep_merge(DEFAULTS, raw))
    cfg.path = p
    import math
    fps=float(cfg.get_path("ui.preview_fps",30))
    if not math.isfinite(fps) or not 1 <= fps <= 60:raise ValueError("ui.preview_fps 必须在 1–60 之间")
    return cfg


def dump_default(path: str | Path = "configs/config.default.yaml") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(DEFAULTS, allow_unicode=True, sort_keys=False),
                 encoding="utf-8")
    return p
