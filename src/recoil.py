"""手动后坐补偿设置：物理前侧键+左键许可，不依赖模型选靶。"""
from __future__ import annotations
import math
HOLD_KEY = "mouse.forward"
DEFAULTS = {"enable": False, "hold_key": HOLD_KEY, "down_px_per_s": 120.0,
            "ramp_ms": 150.0, "max_px_per_s": 220.0}
LIMITS = {"down_px_per_s": (0.0, 220.0), "ramp_ms": (0.0, 1000.0), "max_px_per_s": (0.0, 1000.0)}

def read_settings(value):
    if not isinstance(value, dict):
        raise ValueError("后坐补偿必须为配置映射")
    cfg = {**DEFAULTS, **value}
    if type(cfg["enable"]) is not bool or cfg["hold_key"] != HOLD_KEY:
        raise ValueError("后坐补偿只接受布尔开关及物理前侧键许可")
    for key, (lo, hi) in LIMITS.items():
        v = cfg[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f"后坐参数越界：{key}")
    return cfg

def input_conflict(cfg):
    inp = cfg.get("input") or {}
    return any(inp.get(k) == HOLD_KEY for k in ("pause_key", "cycle_key", "trigger_key"))
