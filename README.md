## macOS 本地修正版（0.2.3）

本地构建产物为 `VisionConsole-0.2.3-macOS-arm64.dmg`，打开后拖入Applications。未发布到GitHub前，历史0.2.1安装包不包含本轮采集修正。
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

## 采集基线（2026-11-29）

主屏固定2560×1440、144/180Hz，当前用户验证GC553的HDMI支路60Hz可出图。Mac采集默认1920×1080/60，不改变Windows主屏。
原生AVFoundation按采集卡名称/uniqueID选择，枚举不会打开本机摄像头；启动后重新应用帧时长，真实首帧到达才显示就绪。设备页显示实测采集FPS，与UI预览FPS、处理FPS和真实端到端延迟分开。
旧OpenCV索引1测试实际可能来自FaceTime，不能当GC553性能证据；真实120尚未验收。本轮不改模型、瞄准或MAKCU协议。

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


## 0.2.4：MAKCU、命名方案与自定义按键

- 设备与输入 → MAKCU / 输出：刷新只枚举，选择实际串口后「连接 / 校验」。只发送 `km.move(0,0)\r\n`，不移动、不点击；启动时重新打开并要求 EXECUTED。断开/停用会停止流水线，释放串口。禁止通配符端口；模拟源、模拟检测和模拟按住不能驱动真实输出。
- 本机 2026-11-29：发现 USB Single Serial（VID 1A86/PID 55D3）。115200 对零位移返回命令回显和 `>>> `；921600、4000000 未收到返回。此固件未返回项目要求的 EXECUTED，因此本版本不把真机联通标为通过，也不以回显替代指令完成确认。没有发送非零位移或点击；后续需确认固件协议/波特率初始化，再验证真实游戏机链路。
- 瞄准参数 → 方案 / 开镜：另存方案（自定义中文名称）、同名确认覆盖、使用、重命名、删除；保存在用户数据目录 `configs/profiles.yaml`。每游戏最多100套。包含参数、模型选择、开镜与自定义按键规则；不复制硬件端口或连接。使用会停止输出并切到仅观察，参数自动持久化；模型仍须存在且类别确认，不能跨游戏回退。
- 瞄准参数 → 按键规则：启用后替代旧F/G模式（关闭时仍保留旧行为）。可新增/编辑/删除/排序，每游戏最多32条；点击录入后实按一个键，鼠标从列表选择左/右/中/后侧/前侧/额外肩键。F8保留暂停；暂不支持组合键、滚轮滚动或按一下切换。
- 每条规则有独立锁定参数、行为档位、扳机半径/误差/稳定帧/首发延迟/连发参数和开关。支持仅锁定、仅扳机或锁定加扳机；仅扳机不发锁定位移。不同键可分别负责锁定、扳机；同时按下时分别选择列表最靠前的有效锁定/扳机规则，锁定参数取锁定规则，扳机参数取扳机规则。扳机与补偿仍受全局总开关限制，松开扳机即释放，不要求先松开锁定键。编辑规则会先停止运行，避免录入按键时误触发。
- 当前按键源是 **Mac本机**键盘/鼠标。MAKCU控制串口连接不等于游戏机键盘或盒子鼠标输入上报；后者尚未完成。鼠标肩键必须上报独立按钮号（6等）；硬件DPI键通常需先通过鼠标软件映射。物理侧键顺序依鼠标固件而异。Quartz支持按钮1–8；其他系统pynput一般只支持左/右/中/前后侧键。
- 这些是离线、模拟与本机UI验证，不是游戏精度或实战验收。旧采集策略保持不变，不降低主屏分辨率/刷新率。


## 0.2.5：覆盖0.2.4的输入来源说明，并增加可选曲线

用户确认快捷键读取 **Windows游戏机**。新增“设备与输入 → Windows输入”，生成配对、填写Windows可访问的Mac IPv4地址、导出配对ZIP、手动启动接收。Windows内置PowerShell运行可见控制台桥，不需管理员、不读/注入游戏进程、不自启动、不保存输入历史；只传递当前按住状态。键盘录入可直接在Windows按键；鼠标支持标准前/后侧键等五键，额外肩键/DPI键需要先映射为键盘键。不要在输入敏感内容时运行桥，不公开含密钥的配对包。

UDP默认39741，HMAC校验、时间窗、会话/序号检查；无有效帧250ms即全部松开，不回退Mac键鼠。输入桥仍需用户在实际Windows机器启动后联调，不能把本机UDP模拟验收称为跨机实测。脚本不自动修改PowerShell执行策略或关闭防火墙；按系统策略授权，仅在可信私有网络使用。

“瞄准参数 → 瞄准曲线”：最小跃度（默认）、余弦缓入缓出、平滑阶跃三种；调强度0–1与时长倍率0.5–2，实时预览，独立规则“独立曲线”页也可设置，并随命名方案保存。对应字段 humanize.curve.kind/strength/duration_scale。默认沿用既有最小跃度数学形状，新增两种是手感选择，不是反作弊规避方案或安全等级。曲线仅控制大误差拉枪时间进度，跟枪速度、滤波、单步和总限速仍照常约束。不声称任何一种最保险、最有效或不封号。

实机MAKCU仍仅确认115200命令回显；未收到EXECUTED，不启用忽略应答或将回显当完成。必须另行确认固件协议再作实际游戏机位移验收。


## 当前可用基线（2026-11-30）

用户反馈：**这一版现在用着还不错**。保存0.3.0在用版，GC553支路60Hz下仍有锁定顿感；本轮只检查、整理和存档，未修改算法。详见[诊断记录](docs/usable-baseline-20261130.md)及[脱敏参数快照](configs/known-good-20261130.yaml)。


## 2026-11-30 顿感软件修复（0.3.1）

用户授权检查并修复。已修复直锁死区吞前馈、按键慢键集中查询、恢复探测未持串口锁和应答/频率统计问题；不重调现用参数，不改2K主屏/60Hz支路。详见 docs/stutter-fix-20261130.md。真实硬件未连接，不能声称实战顿感已验收消除。


## 2026-11-30 手动后坐补偿（0.3.2）

用户选择物理前侧键＋左键许可。开关/强度/渐进已集中到「瞄准参数 → 后坐补偿」；漏识别不再卡住下压。默认关闭，普通左键不触发，菜单中不得同时按许可组合；不同枪手动保存/使用命名方案。不自动识别菜单或枪械、不宣称已按实枪标定。详见 docs/recoil-forward-left-20261130.md。


## 2026-11-30 0.3.3快速捕获修订

直锁改为大误差快拉、近点阻尼；跟枪速度实际生效；成功位移回传前做防重复预算，避免旧画面叠发。模型和用户参数不改写。仅离线/模拟验证，尚待用户靶场验收，不标注实战已好用。见 `docs/rapid-lock-20261130.md`。
