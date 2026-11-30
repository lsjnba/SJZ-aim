"""按游戏隔离的命名参数快照；不存储/恢复设备连接或模拟触发状态。"""
from __future__ import annotations
import copy
import math
from pathlib import Path
import yaml
from .model_catalog import atomic_yaml

PARAMETER_LIMITS = {
    "humanize.curve.strength": (0, 1), "humanize.curve.duration_scale": (.5, 2),
    "detect.onnx.conf": (.05, .9), "aim.fov_px": (60, 700),
    "aim.deadzone_px": (0, 12), "aim.stickiness_px": (0, 200),
    "humanize.max_step_hip": (4, 80), "humanize.max_step_ads": (4, 120),
    "humanize.ease_hip": (.05, 1), "humanize.ease_ads": (.05, 1),
    "humanize.reaction_mu": (.05, .6), "aim.part.aim_y_ratio_body": (0, .9),
    "aim.sens.dpi": (400, 6400), "aim.sens.cm360_hip": (8, 80),
}
CURVE_DEFAULTS = {"humanize.curve.kind": "min_jerk", "humanize.curve.strength": 1.0, "humanize.curve.duration_scale": 1.0}

def upgrade_parameters(parameters):
    for key, value in CURVE_DEFAULTS.items(): parameters.setdefault(key, value)
    return parameters

SECTIONS = ("aim", "humanize", "predict", "tracker", "trigger", "recoil", "ads", "modes")

class ProfileStore:
    def __init__(self, path=None):
        from .runtime import data_root
        self.path = Path(path) if path else data_root() / "configs/profiles.yaml"

    @staticmethod
    def _name(name):
        name = str(name).strip()
        if not name or len(name) > 60 or any(ord(c) < 32 for c in name):
            raise ValueError("方案名须为 1–60 个可见字符")
        return name

    def _read(self):
        if not self.path.exists():
            return {"version": 1, "games": {}}
        try:
            doc = yaml.safe_load(self.path.read_text(encoding="utf-8"))
            if not isinstance(doc, dict) or doc.get("version") != 1 or not isinstance(doc.get("games"), dict):
                raise ValueError("不支持的方案库格式")
            for game, rows in doc["games"].items():
                if not isinstance(game, str) or not isinstance(rows, dict):
                    raise ValueError("游戏方案必须是映射")
                for name, entry in rows.items():
                    self._name(name)
                    if not isinstance(entry, dict) or not isinstance(entry.get("snapshot"), dict):
                        raise ValueError("缺少方案快照")
            return doc
        except Exception as exc:
            raise ValueError(f"方案库读取失败，原文件未修改：{exc}") from exc

    def names(self, game):
        return sorted(self._read()["games"].get(game, {}), key=str.casefold)

    def _write(self, doc):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_yaml(self.path, doc)

    def save_profile(self, cfg, name, overwrite=False):
        name = self._name(name)
        game = cfg.get_path("game.id", "delta_force")
        doc = self._read()
        rows = doc["games"].setdefault(game, {})
        if name in rows and not overwrite:
            raise FileExistsError("已有同名方案，请确认覆盖或换个名字")
        if name not in rows and len(rows) >= 100:
            raise ValueError("每个游戏最多保存 100 套方案")
        # Freeze the effective public values, including inherited manual overrides.
        parameters = {key: cfg.get_parameter(key) for key in PARAMETER_LIMITS}
        parameters["humanize.curve.kind"] = cfg.get_parameter("humanize.curve.kind", "min_jerk")
        parameters["humanize.profile"] = cfg.get_parameter("humanize.profile", "conservative")
        snapshot = {key: copy.deepcopy(cfg.get(key, {})) for key in SECTIONS}
        from .bindings import game_bindings
        snapshot["bindings"] = game_bindings(cfg)
        snapshot["parameters"] = parameters
        snapshot["detect"] = {"backend": cfg.get_path("detect.backend", "mock"),
                              "model_id": cfg.get_path("detect.model_id", "")}
        self._validate(snapshot)
        rows[name] = {"snapshot": snapshot}
        self._write(doc)
        return name

    @staticmethod
    def _validate(snapshot):
        if not isinstance(snapshot, dict) or set(snapshot) != set(SECTIONS) | {"parameters", "detect", "bindings"}:
            raise ValueError("方案字段不完整或包含设备字段")
        if any(not isinstance(snapshot[k], dict) for k in snapshot):
            raise ValueError("方案配置段必须是映射")
        from .bindings import validate_bindings
        from .recoil import read_settings
        read_settings(snapshot["recoil"])
        validate_bindings(snapshot["bindings"])
        parameters = upgrade_parameters(snapshot["parameters"])
        if set(parameters) != set(PARAMETER_LIMITS) | {"humanize.profile", "humanize.curve.kind"}:
            raise ValueError("方案参数不完整")
        for key, (lo, hi) in PARAMETER_LIMITS.items():
            value = parameters[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"方案参数越界：{key}")
        if parameters["humanize.curve.kind"] not in ("min_jerk", "cosine", "smoothstep"): raise ValueError("未知拉枪曲线")
        if parameters["humanize.profile"] not in ("direct", "conservative", "balanced", "aggressive"):
            raise ValueError("未知行为档位")
        if snapshot["ads"].get("force_zoom") not in (None, "", "hip", "ads", "scope2", "scope4"):
            raise ValueError("未知开镜档位")
        if set(snapshot["detect"]) != {"backend", "model_id"} or snapshot["detect"]["backend"] not in ("mock", "onnx", "yolo"):
            raise ValueError("未知检测方式")

    def apply(self, cfg, name):
        game = cfg.get_path("game.id", "delta_force")
        entry = self._read()["games"].get(game, {}).get(self._name(name))
        if entry is None:
            raise ValueError("当前游戏不存在此方案")
        snapshot = entry["snapshot"]
        self._validate(snapshot)
        new = copy.deepcopy(cfg)
        for key in SECTIONS:
            new[key] = copy.deepcopy(snapshot[key])
        new.setdefault("bindings", {}).setdefault("games", {})[game] = copy.deepcopy(snapshot["bindings"])
        new.setdefault("game_overrides", {})[game] = copy.deepcopy(snapshot["parameters"])
        for key, value in snapshot["parameters"].items():
            new.set_path(key, value)
        new["detect"].update(snapshot["detect"])
        new.setdefault("game_models", {})[game] = snapshot["detect"]["model_id"]
        new.setdefault("profile_selection", {})[game] = name
        # Selecting a preset must never reconnect hardware or start synthetic output.
        new.set_path("output.backend", "null")
        return new

    def rename(self, game, old, new):
        new = self._name(new); doc = self._read(); rows = doc["games"].get(game, {})
        if old not in rows: raise ValueError("方案不存在")
        if new != old and new in rows: raise FileExistsError("已有同名方案")
        rows[new] = rows.pop(old); self._write(doc)
        return new

    def delete(self, game, name):
        doc = self._read(); rows = doc["games"].get(game, {})
        if name not in rows: raise ValueError("方案不存在")
        del rows[name]; self._write(doc)
