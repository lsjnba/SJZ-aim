"""两种瞄准模式：步枪 / 狙击。**固定用同一个模型**，只切参数。

为什么不换模型：换模型要重新初始化 onnxruntime + CoreML 编译，2–4 秒，
切枪那一下就是硬卡顿。所以两个模式共用第 1 名模型，只改数值。

触发方式：
  * 按住步枪键（默认 F）→ 小范围、快跟枪，适合贴脸/中距离连发
  * 按住狙击键（默认 G）→ 大范围、慢而稳，适合开镜扫远点
  两个键同时按住时，狙击优先。
  Mac 键盘读的是这台 Mac 的键盘；等 MAKCU 到货可改成读鼠标侧键上报。

设计原则不是"最强"，而是【落在人类高手区间内】：
   反应 0.18–0.28s ｜ 拉枪 300px 用 0.15–0.25s（1200–2000px/s 峰值）
   跟枪误差 3–8px ｜ 爆头率 20–35% ｜ 单次锁定不超过 1–1.5s
"""
from __future__ import annotations

HUMAN_ENVELOPE = {
    "反应时间": "0.18–0.28 秒",
    "拉枪 300 像素": "0.15–0.25 秒（= 1200–2000 像素/秒峰值）",
    "跟枪误差": "3–8 像素",
    "爆头率（步枪）": "20–35%",
    "连续锁定同一个人": "不超过 1–1.5 秒",
}

MODES: dict[str, dict] = {
    "rifle": {
        "label": "步枪（按住 F）",
        "key": "f",
        "fov_px": 220,
        "desc": "小范围快跟枪：只在准星附近帮忙，贴脸/中距离连发用。",
        "classes": [0],
        "exclude": [1, 2, 3],
        "conf": 0.35,
        "dz_enter": 6.0, "dz_exit": 2.5, "stickiness_px": 40,
        "part": "chest",
        "profile": "balanced", "reaction_mu": 0.24,
        "max_step_hip": 16, "max_step_ads": 20,
        "ease_hip": 0.24, "ease_ads": 0.26,
        "max_speed_px_s": 1500.0,
        "quota_lock_ms": 900, "quota_cool_ms": 250,
        "trigger": {"enable": True, "radius_px": 7, "err_tolerance_px": 8,
                    "settle_frames": 2, "first_shot_ms": 60,
                    "burst": {"shots": 3, "interval_ms": 110, "rest_ms": 300}},
        "recoil": True,
    },
    "sniper": {
        "label": "狙击（按住 G）",
        "key": "g",
        "fov_px": 340,
        "desc": "大范围慢而稳：按住时搜索半径拉到 340 像素，适合开镜扫远点。",
        "classes": [0, 3, 4],
        "exclude": [1, 2],
        "conf": 0.30,
        "dz_enter": 4.5, "dz_exit": 2.0, "stickiness_px": 30,
        "part": "chest",
        "profile": "conservative", "reaction_mu": 0.30,
        "max_step_hip": 12, "max_step_ads": 10,
        "ease_hip": 0.16, "ease_ads": 0.14,
        "max_speed_px_s": 700.0,
        "quota_lock_ms": 1200, "quota_cool_ms": 400,
        "trigger": {"enable": False, "radius_px": 3, "err_tolerance_px": 4,
                    "settle_frames": 4, "first_shot_ms": 120,
                    "burst": {"shots": 1, "interval_ms": 0, "rest_ms": 600}},
        "recoil": False,
    },
}

# 优先级：狙击按住时优先（避免两个键一起按导致参数打架）
PRIORITY = ("sniper", "rifle")


def apply_live(pipe, name: str) -> bool:
    """把模式参数套到正在跑的流水线上（不重建、不重载模型）。"""
    m = MODES.get(name)
    if not m:
        return False
    pipe.humanizer.apply_profile(str(m["profile"]))
    pipe.selector.fov_px = float(m["fov_px"])
    pipe.selector.deadzone = float(m["dz_exit"])
    pipe.selector.stickiness = float(m["stickiness_px"])
    pipe.selector.part_mode = str(m["part"])
    pipe.humanizer.dz_enter = float(m["dz_enter"])
    pipe.humanizer.dz_exit = float(m["dz_exit"])
    pipe.humanizer.max_step["hip"] = float(m["max_step_hip"])
    pipe.humanizer.max_step["ads"] = float(m["max_step_ads"])
    pipe.humanizer.ease["hip"] = float(m["ease_hip"])
    pipe.humanizer.ease["ads"] = float(m["ease_ads"])
    pipe.humanizer.mu = float(m["reaction_mu"])
    pipe.humanizer.max_speed = float(m["max_speed_px_s"])
    pipe.humanizer.quota_lock = float(m["quota_lock_ms"]) / 1000.0
    pipe.humanizer.quota_cool = float(m["quota_cool_ms"]) / 1000.0
    pipe.detector.conf = float(m["conf"])
    # Class IDs belong to the selected model, never to a weapon preset.
    # Rifle targets enemy bodies; sniper may also include bots/downed if the model confirms them.
    roles = ("enemy",) if name == "rifle" else ("enemy", "bot", "downed")
    model = getattr(pipe, "model", None)
    if model is not None:
        selected = {c for role in roles for c in model.role_classes.get(role, [])}
        allowed = set(pipe.dcfg.get("classes") or [])
        pipe.classes = sorted(selected & allowed)
        all_ids = {row.id for row in model.table_rows()}
        pipe.exclude = sorted(all_ids - set(pipe.classes))
    else:
        pipe.classes = list(pipe.dcfg.get("classes") or [])
        pipe.exclude = list(pipe.dcfg.get("exclude_classes") or [])
    pipe.humanizer.profile = str(m["profile"])   # 仅用于界面显示当前档位
    pipe.mode_cfg = m
    pipe.mode = name
    if hasattr(pipe, "apply_user_overrides"):pipe.apply_user_overrides()
    return True


def describe(name: str) -> str:
    m = MODES.get(name)
    if not m:
        return ""
    t = m["trigger"]
    trig = (f"自动开火（点射 {t['burst']['shots']} 发）" if t["enable"]
            else "不开火（人自己扣）")
    return (f"{m['label']}\n{m['desc']}\n"
            f"搜索范围 {m['fov_px']} 像素　部位 {m['part']}　"
            f"单步 {m['max_step_hip']}/{m['max_step_ads']} 像素　"
            f"拉枪限速 {m['max_speed_px_s']:.0f} 像素/秒\n"
            f"档位 {m['profile']}　反应 {m['reaction_mu']} 秒　{trig}")


def summary() -> str:
    return ("两套模式共用当前游戏已选模型，只切行为参数；类别按模型语义解析。\n"
            + "\n".join(f"· {m['label']}：范围 {m['fov_px']} 像素，"
                        f"修正上限由档位决定" for m in MODES.values()))
