## macOS 安装包（0.2.1）

在仓库 Releases 下载 `VisionConsole-0.2.1-macOS-arm64.dmg`，打开后拖入 Applications。
Apple Silicon / macOS 26.0+；仅本机 M1 Pro / macOS 27.2.1 实测。
**当前是 ad-hoc 临时签名，未 Apple 公证**，网络下载可能被 Gatekeeper 拦截；不要关闭系统保护。
不需要另装 Python。首次启动不自动运行，默认模拟/null 输出；模型和录像不随包分发。
运行数据位于 `~/Library/Application Support/视觉控制台`，升级不覆盖配置。
构建/独立包验收见 [packaging/README.md](packaging/README.md)，审计发现见 [docs/audit-20261129.md](docs/audit-20261129.md)。

# 视觉控制台 · 多游戏模型分类

采集卡 → Mac ONNX Runtime/CoreML 推理 → 可选输出设备的本地实验项目。
已盘点三角洲、Apex、守望先锋、暗区突围、CS2 共 **127 份 ONNX、106 个内容去重模型**。
目前完成体检与合成输入测速，**没有新游戏人工标注集，因此精度与综合强度仍待评测**。
主模型库只保留各游戏最多十个候选；其余模型可恢复归档，原始压缩包保留。
请仅在游戏规则允许的离线、训练或授权环境使用；不提供账号安全保证。

## 本轮已实现

- 真实主界面增加游戏筛选、模型导入、类别映射确认、配置保存。
- 原有 12 个模型均标为 `delta_force`；新模型按来源游戏分类，并按 SHA256 内容去重。
- 新模型后台检查 ONNX 元数据、复制校验、SHA256 去重；待确认类别的模型禁止应用。
- 模型选择严格按游戏隔离，不会把三角洲模型回退给空分类。
- 3 段本地三角洲录像归档（约 8 分 26 秒，1.99 GB）；目录、时长与校验和见 `replay/catalog.json`。
- 总开关约束自动开火/补偿；断流看门狗、失败输出不计成功、共享内存最新帧与关闭修复。
- 视频评估按类别匹配；没有人工标注时只报告检测统计，不声称 precision/recall。

## 界面模块

- 顶部常驻游戏选择、启动、停止、暂停/继续与急停；左侧实时预览常驻。
- 右侧四个独立页面：**瞄准参数 / 模型管理 / 设备与输入 / 运行状态**，不再共用一条长滚动面板。
- 瞄准参数细分：选靶、跟枪、灵敏度、方案/开镜；切页不重建推理流水线。
- 所有下拉列表统一为至少40px行高，左右14px、上下7px内容留白；长文字省略并可悬停查看全文。
- 1280×800窗口已验证；模型详情与状态使用各自文本区滚动，而非整个设置面板滚动。

![模型管理页面](docs/ui-models.png)

## 分游戏待评测榜（2026-11-29）

| 游戏 | 去重模型 | 主库保留 | 已归档 |
|---|---:|---:|---:|
| 三角洲行动 | 12 | 10 | 2 |
| Apex 英雄 | 53 | 10 | 43 |
| 守望先锋 | 7 | 7 | 0 |
| 暗区突围 | 10 | 10 | 0 |
| CS2 | 24 | 10 | 14 |

共保留 47 个、归档 59 个；8 份守望先锋原件去重为 7 个，不凑满十名。
3 个 Apex 文件无法加载；ApexV8_143k 与三角洲旧第12名实测只有 CPU 执行，不进入 Mac 候选。
另外 6 个 PT、4 个 RKNN 不属于本后端可运行格式，未直接加载。包内 EXE/Lua 未执行。

- 文字榜：`reports/rankings/排行榜总览.txt`，另有每游戏单独的 `.txt`。
- 完整机器可读报告：`models/rankings.json`，包含全部 106 个模型、重复别名、功能来源和未入选原因。
- 在界面点击“查看分游戏排行榜 / 体检结果”。
- 所有 precision、recall、composite_score 均为 null；不把自报置信度当准确率。
- 新游戏候选按解码兼容/CoreML 优先，再看合成输入推理 p50/p95；不是实战实力排序。
- 三角洲保留历史有标注 F0.5 的优先级作为参考，没有用速度排名推翻既有模型结论。
- 特殊类别来自 ONNX 元数据；色盲、敌我等文件名/包名声明单独标记“未实测”，不额外加分。

![分游戏待评测榜](docs/rankings-apex.png)

## 启动

```bash
bash setup_mac.sh
.venv/bin/python app_main.py --capture mock --detect mock
# 真实采集需在有相机权限的 Terminal 启动：
open 启动全部.command
```

只有界面：双击 `启动界面.command`。真实输出默认关闭（`output.backend: null`）。
没有可用模型、类别未确认或设备打开失败时保持停止，不自动转成假正常运行。

界面预览：

![当前主界面](docs/ui.png)

## 游戏、模型和录像目录

```text
configs/games.yaml                 # 游戏目录及稳定 ID
configs/config.yaml                # 当前游戏/模型与运行参数
models/registry.yaml               # 多游戏模型注册表（元数据进 Git）
models/games/
  delta_force/                     # 三角洲行动：保留 10 个
  apex/                            # Apex 英雄：保留 10 个，待标注/类别确认
  overwatch/                       # 守望先锋：保留 7 个，待标注/类别确认
  arena_breakout/                  # 暗区突围：保留 10 个，待标注/类别确认
  cs2/                             # CS2：保留 10 个，待标注/类别确认
models/archive/<game_id>/          # 未入选/不兼容模型，仅本机
models/rankings.json               # 全部模型的体检与待评测榜
replay/<game_id>/                  # 游戏实战视频，仅本机
replay/catalog.json                # 可分享的素材清单、时长、hash，无画面
replay/migration.local.json         # 本机迁移来源与目标，不进 Git
reports/local/                     # 本机推理/回放结果，不进 Git
datasets/<game_id>/<clip>/         # 抽帧与人工标注工作集，仅本机
```

GitHub **不包含**模型权重、实战录像、虚拟环境、日志和标注图片；换机器需另行复制这些素材。
不要把 `.pt` / `.engine` 直接改后缀当成 ONNX。本项目不安装 torch / ultralytics。

## 另一台机器拷来模型后

推荐：界面选择所属游戏 → 导入 ONNX → 确认类别映射 → 应用模型。
也可使用命令行：

```bash
.venv/bin/python tools/model_catalog.py list
.venv/bin/python tools/model_catalog.py import --game apex --file /path/to/model.onnx
.venv/bin/python tools/model_catalog.py import --game overwatch --file /path/to/model.onnx
.venv/bin/python tools/model_catalog.py import --game arena_breakout --file /path/to/model.onnx
```

导入不会自动猜测哪个类是敌人/队友。首次状态为 `needs_mapping`。
准备 JSON：必须覆盖 ONNX 中**全部**类别 ID，使用 `enemy/head/teammate/bot/downed/item/...` 等语义角色。
以下只示范格式，**不能照抄给真实模型**：

```json
{"0":"enemy","1":"head","2":"teammate"}
```

```bash
.venv/bin/python tools/model_catalog.py confirm --game apex --id 'apex:模型hash前12位' --roles /path/to/roles.json
# 仅当端到端模型的实际字段确实是 xyxy,conf,cls 时才额外传：
# --confirm-e2e-xyxy
```

支持固定、正方形、float32 NCHW 的单输入检测 ONNX；常见 v8/v5 与端到端输出。
不支持的动态/多输出/分割/非正方形/其他数据类型会明确拒绝，不偷偷改模型尺寸。
类别确认只是“可加载”，不是已验证精度、开镜规则和灵敏度。各游戏仍需独立录像和校准。

`tools/build_registry.py` 是历史**三角洲榜单**生成器，不是新游戏导入器；会保留其他游戏和手动导入项。
源榜单素材缺失时拒绝覆盖现有注册表。

## 视频整理与精度评估

本轮从 DSH 中发现的 3 段视频均已确认属于三角洲，并移动到 `replay/delta_force/`。
只要人工确认游戏归属后，再使用：

```bash
# 默认仅预览；--apply 执行复制，--move 在目标 hash 校验成功后移走源文件
.venv/bin/python tools/organize_media.py --source /path/to/clips --game apex
.venv/bin/python tools/organize_media.py --source /path/to/clips --game apex --apply --move
# 新录像自动按指定游戏分类
.venv/bin/python tools/record_clip.py --game delta_force --seconds 60
# 每段抽 8 张，生成 labels.template.json，null 表示尚未人工标注
.venv/bin/python tools/extract_frames.py --game delta_force --per-video 8
```

本轮已本地抽出 24 张待标注图。标注结构保留原视频帧号：

```json
{"100":[[100,200,160,380,0]],"200":[]}
```

`[]` 必须是人工确认无目标，不是未标注；删去尚未标注的帧，不要把 null 直接用于评估。
坐标是原采集画面像素；当前带标注评估禁止同时裁 ROI，避免坐标口径错误。

```bash
.venv/bin/python tools/replay_eval.py --game delta_force --model 01 \
  --video replay/delta_force/game_20261128_132351.mp4 --max-frames 120
# 有真实标注后才添加 --labels /path/to/labels.json，才计算 precision/recall
.venv/bin/python tools/session_analyze.py \
  --glob 'replay/delta_force/game_20261128_182541_p1.mp4' \
  --max-frames 24 --out reports/local/session_classified.json
```

无标注的“有框率/平均置信度”不是准确率。短片没有连续交战片段时工具退出 2，不生成假数据。

## 复现体检与未来综合评估

每模型独立进程检查输入/输出形状、元数据、有限输出，再以实际 ONNX shape、固定种子合成输入进行 2 次预热、7 次计时。
p50/p95 是**纯推理**，不包含采集、预处理、跟踪或串口；不是实战端到端延迟。提供器注册也不是全图 CoreML 的证明。
本轮还对 18 个缺少图支持日志的模型做了 ORT 执行事件 profiling，确认其中两个仅 CPU。

```bash
.venv/bin/python tools/benchmark_model.py --file /path/to/model.onnx --out reports/local/model.json
.venv/bin/python tools/model_catalog.py list --game apex --include-archived
# 全量逐模型原始结果在本机 models/benchmark.local/all_results.json
.venv/bin/python tools/build_rankings.py --results models/benchmark.local/all_results.json
# 确认后添加 --apply，重新保留候选并归档；不会删除原始压缩包
```

待有同游戏人工标注后才计算综合分：65% F0.5 + 15% recall + 15% 延迟分 + 5% 图运行稳定性。
延迟分=max(0,1-p95_ms/100)；不按类别数量、文件大小或广告名加分。没有真值时函数严格返回 null。
这是可调整的公开评分规则，不是本轮已测出的实战结论。

## 验证与已知限制

```bash
.venv/bin/python -m unittest discover -s tests -v
QT_QPA_PLATFORM=offscreen .venv/bin/python tools/ui_catalog_check.py
.venv/bin/python app_main.py --selftest 4 --capture mock --detect mock
.venv/bin/python tools/smoke_test.py --seconds 8
.venv/bin/python tools/makcu_selftest.py
.venv/bin/python tools/e2e_makcu.py
```

新增单测、真实 UI 离屏测试、基础自检和虚拟串口链路通过；真实硬件尚未联调。
2026-11-29 审计后：38 项单元测试通过，8 秒合成 smoke `zoom_acc=0.996`、PASS（原版 0.750，门槛未降低）。
手工参数及模型选择按游戏保存；已暴露参数优先于武器预设。未暴露的高级参数仍需配置文件，不代表完成所有游戏标定。
250ms 断流阈值仅做逻辑测试，需真实采集卡标定。输出设备失联时只能尝试释放，不能保证硬件收到指令。

当前说明见 `HANDOVER.md`；早期需求与交接保留在 `docs/history/`。
