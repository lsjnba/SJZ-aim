"""模型注册表：把榜单里的 12 个模型变成可枚举、可校验、可解释的对象。

为什么要这一层：
  * 各家类别表顺序不同（第1名 5 类、第12名 10 类、第6名 6 类）——
    写死 classes: [0,3,4,5] 在大多数模型上是错的；
  * 说明文件里 5 个模型的类别表是错的（写了并不存在的闪光/大灯类），
    必须用 ONNX 元数据 + 输出通道数交叉验证；
  * 输入尺寸不统一（640 / 416），当成固定 640 会直接跑错。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROLE_CN = {
    "enemy": "敌人身体", "bot": "人机/小兵", "head": "头", "teammate": "队友",
    "downed": "倒地", "range": "靶场", "range_head": "靶场头", "range_body": "靶场身体",
    "flash": "闪光", "light": "大灯", "item": "道具", "shield": "盾构",
    "hand": "手", "unknown": "未识别",
}


@dataclass
class ClassRow:
    id: int
    raw: str
    role: str

    @property
    def role_cn(self) -> str:
        return ROLE_CN.get(self.role, self.role)


@dataclass
class ModelEntry:
    id: str
    rank: int
    name: str
    file: str
    available: bool = True
    size_mb: float = 0.0
    input_hw: list = field(default_factory=lambda: [640, 640])
    output_shape: list = field(default_factory=list)
    layout: str = "yolo"
    head: str = "v8"
    nc_output: int | None = None
    names_meta: dict = field(default_factory=dict)
    class_table: list = field(default_factory=list)
    roles: dict = field(default_factory=dict)
    role_classes: dict = field(default_factory=dict)
    classes: list = field(default_factory=list)
    exclude_classes: list = field(default_factory=list)
    include_downed: bool = False
    scores: dict = field(default_factory=dict)
    real_features: dict = field(default_factory=dict)
    note_features: dict = field(default_factory=dict)
    recommended_conf: float = 0.25
    source: str | None = None
    meta: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    bench: dict = field(default_factory=dict)
    note_file: str | None = None
    notes: str = ""
    game_id: str = "delta_force"
    validation_status: str = "ready"
    sha256: str = ""
    archived: bool = False
    candidate_rank: int | None = None
    ranking_status: str = "awaiting_labeled_dataset"


    # ---------------- 展示 ----------------
    @property
    def input_size(self) -> int:
        return int(max(self.input_hw or [640, 640]))

    @property
    def f05(self) -> float:
        return float(self.scores.get("f05") or 0.0)

    @property
    def recall(self) -> float:
        return float(self.scores.get("recall") or 0.0)

    @property
    def precision(self) -> float:
        return float(self.scores.get("precision") or 0.0)

    @property
    def latency_ms(self) -> float | None:
        v = self.bench.get("best_ms")
        return float(v) if isinstance(v, (int, float)) else None

    @property
    def label(self) -> str:
        lat = f"{self.latency_ms:.1f}ms" if self.latency_ms else "未测"
        flag = "e2e" if self.layout == "e2e" else self.head
        return (f"#{self.rank} {self.name[:22]} · {self.input_size} · {flag} · "
                f"F0.5 {self.f05:.3f} · {lat}")

    def table_rows(self) -> list[ClassRow]:
        return [ClassRow(int(r["id"]), str(r["raw"]), str(r["role"]))
                for r in self.class_table]

    def names(self) -> dict[int, str]:
        return {int(k): v for k, v in self.names_meta.items()}

    def describe(self, with_notes: bool = False) -> str:
        s = self.scores or {}
        lines = [
            (f"历史榜单第 {self.rank} 名 · {self.name}" if self.scores else
             f"测速候选 {self.candidate_rank or '待定'} · {self.name}"),
            "=" * 52,
            f"文件      {self.file}",
            f"来源      {self.source or '-'}",
            f"游戏分类  {self.game_id}",
            f"映射状态  {'已确认' if self.validation_status == 'ready' else '待确认类别（禁止应用）'}",
            f"大小      {self.size_mb:.1f} MB",
            f"输入      {self.input_hw[0]}x{self.input_hw[1]}   "
            f"输出 {self.output_shape}   "
            f"{'端到端格式' if self.layout == 'e2e' else '标准格式'}",
            f"类别数    {self.nc_output if self.nc_output else len(self.names_meta)}",
            "",
            "【榜单成绩】37 张标注图 / 29 个目标，置信度阈值 0.30",
            f"  综合评分 {s.get('f05')}   召回 {s.get('recall')}%   "
            f"精度 {s.get('precision')}%   漏检 {s.get('miss')} 个   误检 {s.get('false_pos')} 个",
        ]
        if not self.scores:
            lines = lines[:10]
            lines.extend(["", "【评估状态】尚无该游戏的标注评测结果，不能据此声称精度或召回率。"])
        if self.bench:
            lines.append("")
            lines.append("【本机实测延迟】M1 Pro 芯片")
            lines.append(f"  最佳 {self.bench.get('best_ms')} 毫秒   "
                         f"纯处理器对照 {self.bench.get('cpu_ms')} 毫秒")
            if self.bench.get("fallback_to_cpu"):
                lines.append("  ⚠️ 疑似没走图形加速（退回处理器执行），这个模型别用")
        lines.append("")
        lines.append("【类别表 · 以 ONNX 元数据为准】")
        for r in self.table_rows():
            mark = "◀ 选靶" if r.id in self.classes else ""
            lines.append(f"  {r.id:2d}  {r.raw:<14s} → {r.role_cn:<8s} {mark}")
        lines += [
            "",
            "【推荐配置】",
            f"  参与选靶的类: {self.classes}",
            f"  排除的类: {self.exclude_classes}",
            f"  建议置信度: {self.recommended_conf}",
        ]
        lines += ["", "【当前评测】综合强度与实战精度待同游戏人工标注；测速候选不等于最终实力排名。"]
        feat = self.real_features or {}
        if feat:
            lines.append(f"  闪光/大灯类: {'有' if feat.get('flash') else '无'}   "
                         f"队友类: {'有' if feat.get('teammate') else '无'}")
        else:
            lines.append("  特殊类别语义尚未确认，不能按编号或文件名猜测")
        if self.warnings:
            lines.append("")
            lines.append("【注意】")
            for w in self.warnings:
                lines.append(f"  ⚠️ {w}")
        if with_notes and self.notes:
            lines += ["", "-" * 52, self.notes.strip()]
        return "\n".join(lines)

    def detect_override(self) -> dict:
        """喂给 detect 层的字段（路径 / 尺寸 / 布局 / 类别）。"""
        return {
            "backend": "onnx",
            "path": self.file,
            "input_size": self.input_size,
            "layout": self.layout,
            "head": self.head,
            "nc": self.nc_output if self.nc_output else len(self.names_meta),
            "classes": list(self.classes),
            "exclude_classes": list(self.exclude_classes),
            "conf": self.recommended_conf,
            "e2e_order": "xyxy_conf_cls",
            "provider_options": (self.bench.get("best_option") or ""),
        }


class Registry:
    def __init__(self, doc: dict, path: Path | None = None):
        self.doc = doc or {}
        self.path = path
        self.models: list[ModelEntry] = []
        for m in self.doc.get("models") or []:
            self.models.append(ModelEntry(
                id=str(m.get("id")), rank=int(m.get("rank", 99)),
                name=str(m.get("name")), file=str(m.get("file")),
                available=bool(m.get("available", True)),
                size_mb=float(m.get("size_mb") or 0),
                input_hw=list(m.get("input_hw") or [640, 640]),
                output_shape=list(m.get("output_shape") or []),
                layout=str(m.get("layout") or "yolo"),
                head=str(m.get("head") or "v8"),
                nc_output=m.get("nc_output"),
                names_meta=dict(m.get("names_meta") or {}),
                class_table=list(m.get("class_table") or []),
                roles=dict(m.get("roles") or {}),
                role_classes=dict(m.get("role_classes") or {}),
                classes=list(m.get("classes") or []),
                exclude_classes=list(m.get("exclude_classes") or []),
                include_downed=bool(m.get("include_downed")),
                scores=dict(m.get("scores") or {}),
                real_features=dict(m.get("real_features") or {}),
                note_features=dict(m.get("note_features") or {}),
                recommended_conf=float(m.get("recommended_conf") or 0.25),
                source=m.get("source"), meta=dict(m.get("meta") or {}),
                warnings=list(m.get("warnings") or []),
                bench=dict(m.get("bench") or {}),
                note_file=m.get("note_file"), notes=str(m.get("说明") or ""),
                game_id=str(m.get("game_id") or "delta_force"),
                validation_status=str(m.get("validation_status") or "ready"),
                sha256=str(m.get("sha256") or ""),
                archived=bool(m.get("archived", False)),
                candidate_rank=m.get("candidate_rank"),
                ranking_status=str(m.get("ranking_status") or "awaiting_labeled_dataset"),
            ))
        self.models.sort(key=lambda x: x.rank)

    # ---------------- 查询 ----------------
    def for_game(self, game_id: str, include_archived: bool = False) -> list[ModelEntry]:
        return [m for m in self.models if m.game_id == game_id and (include_archived or not m.archived)]

    def get(self, model_id: str, game_id: str | None = None) -> ModelEntry | None:
        scope = self.for_game(game_id) if game_id else self.models
        exact = [m for m in scope if m.id == str(model_id)]
        if len(exact) > 1:
            raise ValueError(f"模型 ID 重复：{model_id}")
        if exact:
            return exact[0]
        ranks = [m for m in scope if str(m.rank) == str(model_id)]
        if len(ranks) > 1:
            raise ValueError(f"模型编号不唯一，请选择游戏或完整 ID：{model_id}")
        return ranks[0] if ranks else None

    def available(self, game_id: str | None = None) -> list[ModelEntry]:
        scope = self.for_game(game_id) if game_id else self.models
        return [m for m in scope if m.available and not m.archived and m.validation_status == "ready"]

    def best(self, key: str = "f05") -> ModelEntry | None:
        ms = self.available()
        if not ms:
            return None
        if key == "latency":
            return min(ms, key=lambda m: m.latency_ms or 1e9)
        if key == "f05_per_ms":
            return max(ms, key=lambda m: m.f05 / max(m.latency_ms or 1e9, 0.1))
        return max(ms, key=lambda m: m.f05)

    def recommend(self, max_ms: float = 15.0, game_id: str | None = None) -> list[ModelEntry]:
        """在延迟上限内按 F0.5 排序 —— 这才是选模型的正确姿势。"""
        ms = [m for m in self.available(game_id)
              if m.latency_ms is None or m.latency_ms <= max_ms]
        return sorted(ms, key=lambda m: -m.f05)

    @property
    def rules(self) -> list[str]:
        return list(self.doc.get("rules") or [])

    @property
    def eval_info(self) -> dict:
        return dict(self.doc.get("eval") or {})

    @property
    def ranking_top(self) -> list[dict]:
        return list(self.doc.get("ranking_top") or [])


def load(path: str | Path = "models/registry.yaml") -> Registry:
    from .runtime import data_root
    p = Path(path)
    if not p.is_absolute():p = data_root() / p
    if not p.exists():
        return Registry({}, p)
    return Registry(yaml.safe_load(p.read_text(encoding="utf-8")) or {}, p)


def resolve_detect_cfg(detect_cfg: dict, game_id: str = "delta_force") -> tuple[dict, ModelEntry | None]:
    """把 detect 段 + 注册表里选中的模型合并成最终检测配置。

    优先级：显式 detect.onnx.* > 注册表 > 默认值。
    """
    cfg = dict(detect_cfg or {})
    model_id = cfg.get("model_id")
    reg_path = cfg.get("registry") or "models/registry.yaml"
    from .games import get_game
    get_game(game_id)
    # Mock mode is allowed to preview a not-yet-adapted game; never a real-model fallback.
    real = cfg.get("backend", "onnx") != "mock"
    if not model_id:
        if real and game_id != "delta_force":
            raise ValueError("当前游戏未绑定模型，请先导入并确认类别；不会回退到三角洲模型")
        return cfg, None
    reg = load(reg_path)
    m = reg.get(str(model_id), game_id=game_id)
    if m is None:
        if real:
            raise ValueError(f"当前游戏 {game_id} 没有模型 {model_id}，禁止跨游戏回退")
        return cfg, None
    if m.validation_status != "ready":
        if real:
            raise ValueError("模型类别角色尚未确认，禁止应用；请先完成类别映射")
        return cfg, None
    ov = m.detect_override()
    onnx = dict(cfg.get("onnx") or {})
    for k in ("path", "input_size", "layout", "head", "nc", "e2e_order"):
        if ov.get(k) not in (None, "", 0):
            onnx[k] = ov[k]
    # 用户显式覆盖类别时以用户为准
    if cfg.get("respect_model_classes", True):
        cfg["classes"] = ov["classes"]
        cfg["exclude_classes"] = ov["exclude_classes"]
        if cfg.get("use_model_conf", True):
            onnx.setdefault("conf", ov["conf"])
            if cfg.get("force_model_conf"):
                onnx["conf"] = ov["conf"]
    opt = (m.bench.get("best_option") or "").strip()
    if opt:
        onnx["coreml_option"] = opt
    onnx["backend"] = "onnx"
    weight = Path(onnx["path"])
    if not weight.is_absolute() and reg.path is not None:
        onnx["path"] = str((reg.path.resolve().parent.parent / weight).resolve())
    cfg["onnx"] = onnx
    # 不强制改 backend：UI 里选 mock 调试时应保持 mock
    return cfg, m
