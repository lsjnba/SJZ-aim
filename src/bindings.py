"""可扩展按住规则：列表靠前优先，锁定与扳机分别择一，参数不污染全局。"""
import copy
import math
import uuid
from .profiles import PARAMETER_LIMITS, upgrade_parameters
from .keys import MAC_KEYCODES

MOUSE_CHOICES = [("左键", "mouse.left"), ("右键", "mouse.right"), ("中键 / 滚轮按下", "mouse.middle"),
                 ("后侧键（按钮 4）", "mouse.back"), ("前侧键（按钮 5）", "mouse.forward"),
                 ("左肩额外键（按钮 6，需独立上报）", "mouse.extra1"),
                 ("额外键（按钮 7）", "mouse.extra2"), ("额外键（按钮 8）", "mouse.extra3")]
MOUSE_IDS = {"mouse.left": 0, "mouse.right": 1, "mouse.middle": 2, "mouse.back": 3,
             "mouse.forward": 4, "mouse.extra1": 5, "mouse.extra2": 6, "mouse.extra3": 7}
TRIGGER_LIMITS = {"radius_px": (1, 100), "err_tolerance_px": (1, 100), "settle_frames": (1, 60),
                  "first_shot_ms": (0, 1000), "burst.shots": (1, 20),
                  "burst.interval_ms": (10, 2000), "burst.rest_ms": (0, 5000)}

def game_bindings(cfg):
    return copy.deepcopy(cfg.get_path("bindings.games." + cfg.get_path("game.id", "delta_force"),
                                     {"enable": False, "rules": []}))

PROFILE_CHOICES = [("直锁", "direct"), ("均衡", "balanced"), ("激进", "aggressive"), ("保守", "conservative")]


def default_mouse_rule(cfg, name="按住左键锁定", key="mouse.left", action="aim"):
    """MAKCU 单鼠标用户的默认规则：按住物理左键锁定，松开即停。"""
    return {"id": uuid.uuid4().hex, "name": name, "enabled": True, "key": key, "action": action,
            "parameters": {**{k: cfg.get_parameter(k) for k in PARAMETER_LIMITS},
                           "humanize.curve.kind": cfg.get_parameter("humanize.curve.kind", "min_jerk"),
                           "humanize.profile": "direct"},
            "trigger": {"enable": False, "radius_px": 6, "err_tolerance_px": 9, "settle_frames": 2,
                        "first_shot_ms": 40, "burst": {"shots": 3, "interval_ms": 95, "rest_ms": 260}},
            "recoil": False}


def new_rule(cfg):
    return {"id": uuid.uuid4().hex, "name": "按住左键锁定", "enabled": True, "key": "mouse.left", "action": "aim",
            "parameters": {**{key: cfg.get_parameter(key) for key in PARAMETER_LIMITS},
                           "humanize.curve.kind": cfg.get_parameter("humanize.curve.kind", "min_jerk"),
                           "humanize.profile": cfg.get_parameter("humanize.profile", "conservative")},
            "trigger": {"enable": False, "radius_px": 6, "err_tolerance_px": 9, "settle_frames": 2,
                        "first_shot_ms": 40, "burst": {"shots": 3, "interval_ms": 95, "rest_ms": 260}},
            "recoil": False}

def validate_bindings(doc):
    doc = copy.deepcopy(doc)
    if not isinstance(doc, dict) or set(doc) != {"enable", "rules"} or type(doc["enable"]) is not bool or not isinstance(doc["rules"], list):
        raise ValueError("无效的按键规则配置")
    if len(doc["rules"]) > 32: raise ValueError("每个游戏最多 32 条按键规则")
    seen = set()
    for rule in doc["rules"]:
        if not isinstance(rule, dict) or set(rule) != {"id", "name", "enabled", "key", "action", "parameters", "trigger", "recoil"}:
            raise ValueError("规则字段不完整")
        if not isinstance(rule["id"], str) or not rule["id"] or rule["id"] in seen: raise ValueError("规则 ID 重复或为空")
        seen.add(rule["id"])
        if not isinstance(rule["name"], str) or not rule["name"].strip() or len(rule["name"]) > 60: raise ValueError("规则名称须为 1–60 字")
        if type(rule["enabled"]) is not bool or type(rule["recoil"]) is not bool: raise ValueError("规则开关须为布尔值")
        if rule["key"] not in MAC_KEYCODES and rule["key"] not in MOUSE_IDS: raise ValueError("不支持此按键")
        if rule["key"] == "f8": raise ValueError("F8 保留为暂停键，不能绑定输出规则")
        if rule["action"] not in ("aim", "trigger", "aim_trigger"): raise ValueError("未知规则功能")
        params = rule["parameters"]
        if isinstance(params, dict): upgrade_parameters(params)
        if not isinstance(params, dict) or set(params) != set(PARAMETER_LIMITS) | {"humanize.profile", "humanize.curve.kind"}: raise ValueError("独立参数不完整")
        for key, (lo, hi) in PARAMETER_LIMITS.items():
            value = params[key]
            if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi: raise ValueError(f"规则参数越界：{key}")
        if params["humanize.curve.kind"] not in ("min_jerk", "cosine", "smoothstep"): raise ValueError("未知拉枪曲线")
        if params["humanize.profile"] not in ("direct", "conservative", "balanced", "aggressive"): raise ValueError("未知行为档位")
        trigger = rule["trigger"]
        if not isinstance(trigger, dict) or type(trigger.get("enable")) is not bool: raise ValueError("无效扳机配置")
        for key, (lo, hi) in TRIGGER_LIMITS.items():
            value = trigger
            for part in key.split("."):
                value = value.get(part) if isinstance(value, dict) else None
            if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi: raise ValueError(f"扳机参数越界：{key}")
            if key in ("settle_frames", "burst.shots") and int(value) != value: raise ValueError(f"必须为整数：{key}")
    return copy.deepcopy(doc)

def select_rules(doc, pressed):
    if not doc["enable"]: return None, None
    aim = trigger = None
    for rule in doc["rules"]:
        if not rule["enabled"] or not pressed(rule["key"]): continue
        if aim is None and rule["action"] in ("aim", "aim_trigger"): aim = rule
        if trigger is None and rule["action"] in ("trigger", "aim_trigger") and rule["trigger"]["enable"]: trigger = rule
    return aim, trigger
