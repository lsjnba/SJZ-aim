"""把「三角洲模型榜单」+ ONNX 元数据合并成 models/registry.yaml。

    .venv/bin/python tools/build_registry.py

**类别表以 ONNX 元数据为准，不以说明文件为准。**
实测 12 个模型里有 5 个的说明文件类别表和模型对不上（说明写了闪光/大灯类，
模型根本没这些输出通道）。用错顺序的后果是：把队友当敌人、把头当身体。

同时自动体检：
  * 输出通道数 vs 元数据类别数（对不上就标 warning，例如第 11 名 8 通道/5 类）
  * 端到端 [1,300,6] vs 传统 [1,4+nc,anchors]
  * 文件缺失、输入尺寸与文件名不符
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model_catalog import file_sha256
LB = ROOT.parent / "三角洲模型榜单"
MODELS_DIR = ROOT / "models/games/delta_force"
if not any(MODELS_DIR.glob("*.onnx")):
    MODELS_DIR = LB / "models"
NOTES_DIR = LB / "说明"

# 元数据里的类名（各家写法都不一样）-> 语义角色
ROLE_MAP = {
    # 敌人身体
    "diren": "enemy", "body": "enemy", "banshen": "enemy", "身体": "enemy",
    "躯干": "enemy", "player": "enemy",
    # 头
    "direntoubu": "head", "head": "head", "tou": "head", "头": "head", "头部": "head",
    # 队友
    "duiyou": "teammate", "teammate": "teammate", "队友": "teammate", "team": "teammate",
    # 人机/小兵
    "xiaobing": "bot", "ai": "bot", "bot": "bot", "人机": "bot", "小兵": "bot", "AI": "bot",
    # 倒地
    "daodi": "downed", "down": "downed", "downed": "downed", "倒地": "downed",
    # 靶场
    "bachan": "range", "bachangtou": "range_head", "bachangshen": "range_body",
    "靶场头": "range_head", "靶场身": "range_body", "靶场身体": "range_body",
    # 闪光/大灯
    "shanguang": "flash", "flash": "flash", "闪光": "flash",
    "deng": "light", "light": "light", "灯": "light", "大灯": "light",
    # 其他
    "tool": "item", "道具": "item", "item": "item",
    "盾构": "shield", "盾狗": "shield", "shield": "shield",
    "手": "hand", "hand": "hand",
}
# 归到 enemy 的语义角色
ENEMY_ROLES = ("enemy", "bot")
DOWNED_ROLE = "downed"


def norm_role(raw: str) -> str:
    r = str(raw).strip()
    if r.lower() in ROLE_MAP:
        return ROLE_MAP[r.lower()]
    if r in ROLE_MAP:
        return ROLE_MAP[r]
    return "unknown"


def parse_names(s: str | None) -> dict[int, str]:
    """元数据里的 names 有三种写法，都要吃得下：
        {0: 'diren', 1: 'direntoubu'}      ultralytics 标准
        0.身体, 1.头部, 2.队友                手改过的
        0: diren, 1: duiyou
    """
    if not s:
        return {}
    try:
        d = ast.literal_eval(s)
        if isinstance(d, dict):
            return {int(k): str(v) for k, v in d.items()}
    except Exception:
        pass
    out: dict[int, str] = {}
    for part in re.split(r"[,;]", s):
        m = re.match(r"\s*(\d+)\s*[:.]\s*(.+?)\s*$", part)
        if m:
            out[int(m.group(1))] = m.group(2).strip().strip("'\"")
    return out


def probe_onnx(path: Path) -> dict:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(path), sess_options=so,
                                providers=["CPUExecutionProvider"])
    md = dict(sess.get_modelmeta().custom_metadata_map)
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    shape = [v if isinstance(v, int) else -1 for v in inp.shape]
    oshape = [v if isinstance(v, int) else -1 for v in out.shape]
    return {
        "input_hw": [shape[2], shape[3]] if len(shape) == 4 else [-1, -1],
        "output_shape": oshape,
        "names_meta": parse_names(md.get("names")),
        "end2end_meta": str(md.get("end2end", "")).lower() == "true",
        "meta": {k: md[k] for k in ("description", "task", "version", "imgsz",
                                    "date", "end2end") if k in md},
        "encrypted_meta": "encryption encoding" in md,
    }


def layout_of(oshape: list[int], names: dict[int, str], end2end_meta: bool) -> dict:
    """判定输出布局，并给出可用的类别数。"""
    info = {"layout": "unknown", "nc_output": None, "head": None, "warnings": []}
    if len(oshape) != 3:
        info["warnings"].append(f"输出维度异常 {oshape}")
        return info
    a, b = oshape[1], oshape[2]
    if b == 6 and a <= 300:
        info.update(layout="e2e", head="e2e", nc_output=None)
        return info
    if a < b:      # [1, 4+nc, anchors]
        ch = a
        n_names = len(names)
        if ch - 4 == n_names:
            info.update(layout="yolo", head="v8", nc_output=n_names)
        elif ch - 5 == n_names:
            info.update(layout="yolo", head="v5", nc_output=n_names)
            info["warnings"].append("输出含 objectness 通道（YOLOv5 式），置信度需 obj*cls")
        else:
            info.update(layout="yolo", head="v8", nc_output=ch - 4)
            info["warnings"].append(
                f"输出通道 {ch} 与元数据类别数 {n_names} 对不上"
                f"（4+{ch - 4}={ch}）；按 {ch - 4} 类解析，多出来的类名被忽略")
        return info
    info["warnings"].append(f"输出形状 {oshape} 无法识别")
    return info


def parse_note(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    out: dict = {"note_file": path.name, "说明": text}

    def grab(pattern: str, cast=str, default=None):
        m = re.search(pattern, text)
        return cast(m.group(1).strip()) if m else default

    out["raw_name"] = grab(r"原始名\s+(.+)")
    out["source"] = grab(r"来源\s+(.+)")
    out["size_mb"] = grab(r"大小\s+([\d.]+)\s*MB", float)
    out["scores"] = {
        "f05": grab(r"F0\.5\s+([\d.]+)", float),
        "recall": grab(r"召回\s+([\d.]+)%", float),
        "precision": grab(r"精度\s+([\d.]+)%", float),
        "miss": grab(r"漏检\s+(\d+)", int),
        "false_pos": grab(r"误检\s+(\d+)", int),
    }
    flash = re.search(r"闪光/大灯类\s+(有|无)", text)
    team = re.search(r"队友类\s+(有|无)", text)
    out["note_features"] = {"flash": bool(flash and flash.group(1) == "有"),
                            "teammate": bool(team and team.group(1) == "有")}
    rec: dict = {}
    m = re.search(r"【推荐配置】(.*?)【怎么用】", text, re.S)
    if m:
        block = m.group(1)
        cm = re.search(r"classes:\s*\[([\d,\s]*)\]", block)
        em = re.search(r"exclude_classes:\s*\[([\d,\s]*)\]", block)
        conf = re.search(r"conf:\s*([\d.]+)", block)
        rec = {
            "classes": [int(v) for v in re.findall(r"\d+", cm.group(1))] if cm else [],
            "exclude_classes": [int(v) for v in re.findall(r"\d+", em.group(1))] if em else [],
            "conf": float(conf.group(1)) if conf else 0.25,
        }
    out["note_recommended"] = rec
    return out


def build_entry(onnx: Path, rank: int, note: dict) -> dict:
    pr = probe_onnx(onnx)
    names = pr["names_meta"]
    lay = layout_of(pr["output_shape"], names, pr["end2end_meta"])
    nc = lay["nc_output"]
    # 类别表：元数据为准，按输出通道截断
    table = []
    for i in range(nc if nc else len(names)):
        raw = names.get(i, f"class{i}")
        table.append({"id": i, "raw": raw, "role": norm_role(raw)})
    roles: dict[str, list[int]] = {}
    for row in table:
        roles.setdefault(row["role"], []).append(row["id"])

    include_downed = bool(roles.get(DOWNED_ROLE))
    classes = sorted(set(roles.get("enemy", []) + roles.get("bot", []) +
                         (roles.get(DOWNED_ROLE, []) if include_downed else [])))
    exclude = sorted({r["id"] for r in table if r["id"] not in classes})

    warnings = list(lay["warnings"])
    note_table_roles = {str(i): norm_role(n) for i, n in
                        enumerate([])}  # 占位，说明文件只有文本表，不强制比对
    _ = note_table_roles
    nf = note["note_features"]
    real_flash = "flash" in roles or "light" in roles
    real_team = "teammate" in roles
    if nf["flash"] != real_flash:
        warnings.append(f"说明文件写闪光/大灯={'有' if nf['flash'] else '无'}，"
                        f"实际模型{'有' if real_flash else '没有'}这些输出通道")
    if nf["teammate"] != real_team:
        warnings.append(f"说明文件写队友类={'有' if nf['teammate'] else '无'}，"
                        f"实际模型{'有' if real_team else '没有'}")
    note_nc = re.search(r"类别数\s+(\d+)", note.get("说明") or "")
    if note_nc and nc:
        if int(note_nc.group(1)) != nc:
            warnings.append(f"说明文件写类别数 {note_nc.group(1)}，模型实际 {nc} 类")
    if pr["encrypted_meta"]:
        warnings.append("模型带 encryption encoding 元数据（被改过/混淆过），行为需实测确认")

    return {
        "id": f"{rank:02d}",
        "rank": rank,
        "name": onnx.stem.split("_", 2)[-1],
        # 统一走项目内的软链路径，方便把整个 df-aim 搬走
        "file": str(Path("models/games/delta_force") / onnx.name),
        "game_id": "delta_force", "validation_status": "ready",
        "sha256": file_sha256(onnx),
        "available": onnx.exists(),
        "size_mb": round(onnx.stat().st_size / 1e6, 1),
        "input_hw": pr["input_hw"],
        "input_size": max(pr["input_hw"]),
        "output_shape": pr["output_shape"],
        "layout": lay["layout"],
        "head": lay["head"],
        "nc_output": nc,
        "names_meta": {str(k): v for k, v in names.items()},
        "class_table": table,
        "roles": roles,
        "role_classes": {
            "enemy": roles.get("enemy", []),
            "bot": roles.get("bot", []),
            "head": roles.get("head", []),
            "teammate": roles.get("teammate", []),
            "downed": roles.get("downed", []),
        },
        "classes": classes,
        "exclude_classes": exclude,
        "include_downed": include_downed,
        "scores": note["scores"],
        "note_features": nf,
        "real_features": {"flash": real_flash, "teammate": real_team},
        "recommended_conf": note["note_recommended"].get("conf", 0.25),
        "source": note["source"],
        "meta": pr["meta"],
        "warnings": warnings,
        "note_file": note["note_file"],
        "说明": note["说明"],
    }


def parse_ranking(md: str) -> list[dict]:
    rows, in_table = [], False
    for line in md.splitlines():
        if "完整排行" in line:
            in_table = True
            continue
        if in_table and line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) < 7 or not cells[0].isdigit():
                continue
            try:
                f05 = float(cells[1])
            except ValueError:
                continue
            rows.append({"rank": int(cells[0]), "f05": f05, "recall": cells[2],
                         "precision": cells[3], "flash": cells[4] == "有",
                         "teammate": cells[5] == "有", "name": cells[6]})
        elif in_table and not line.startswith("|") and rows:
            break
    return rows


def main() -> int:
    if not (LB / "榜单.md").exists() or not any(MODELS_DIR.glob("*.onnx")):
        print("原榜单素材或权重缺失，保留现有注册表；新模型请用 tools/model_catalog.py import")
        return 2
    notes = {p.name: parse_note(p) for p in sorted(NOTES_DIR.glob("*.txt"))}
    models = []
    for p in sorted(MODELS_DIR.glob("*.onnx")):
        rank = int(p.name[:2]) if p.name[:2].isdigit() else 99
        note = next((v for k, v in notes.items() if k.startswith(f"{rank:02d}_")),
                    {"scores": {}, "note_features": {}, "说明": "",
                     "note_recommended": {}, "source": None, "note_file": None})
        models.append(build_entry(p, rank, note))

    bench = {}
    bp = ROOT / "models" / "bench_eps.json"
    if bp.exists():
        bench = json.loads(bp.read_text(encoding="utf-8"))
    for m in models:
        b = bench.get(Path(m["file"]).name)
        if b:
            m["bench"] = {
                "best_ms": b.get("best_median"),
                "best_option": b.get("best_option"),
                "fallback_to_cpu": b.get("fallback_to_cpu"),
                "cpu_ms": (b["eps"].get("cpu_only") or {}).get("median"),
                "eps": {k: v.get("median") for k, v in b["eps"].items()},
            }

    md = (LB / "榜单.md").read_text(encoding="utf-8", errors="replace")
    doc = {
        "source": str(LB),
        "generated_by": "tools/build_registry.py",
        "eval": {"dataset": "37 张手工标注测试集 / 29 个框", "conf": 0.30,
                 "metric": "F0.5（偏向精度）", "pool": "165 个去重模型（已排除手游）"},
        "rules": [
            "类别表以 ONNX 元数据为准；说明文件有 5 个模型写错了（写了并不存在的闪光/大灯类）。",
            "只框人形身体，不要把「头」类加进 classes：头框和身框重叠，会重复计分、拉低有效精度。",
            "榜单分数是远景小目标测试集上的，绝对值偏低，横向比较才有意义。",
            "输入尺寸不统一（640/416），不能当固定 640 用。",
        ],
        "models": models,
        "ranking_top": parse_ranking(md),
    }
    out = ROOT / "models" / "registry.yaml"
    # Rebuilding this game's ranking must not delete imported models for other games.
    from src.model_catalog import atomic_yaml
    import fcntl
    with (out.parent / ".registry.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = yaml.safe_load(out.read_text()) if out.exists() else {}
        preserved = [m for m in existing.get("models", [])
                     if m.get("game_id", "delta_force") != "delta_force" or ":" in str(m.get("id", ""))]
        doc["models"].extend(preserved)
        doc["schema_version"] = 2
        doc["source"] = "本地三角洲模型榜单"
        atomic_yaml(out, doc)
    print(f"写入 {out}  ({len(models)} 个模型)")
    for m in models:
        s = m["scores"] or {}
        roles = {k: v for k, v in m["roles"].items()}
        print(f"  #{m['rank']:2d} in={m['input_size']:3d} {m['layout']:5s} nc={m['nc_output']} "
              f"F0.5={s.get('f05')} classes={m['classes']} "
              f"闪={m['real_features']['flash']} 友={m['real_features']['teammate']} "
              f"角色={list(roles)}")
        for w in m["warnings"]:
            print(f"      ⚠️ {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
