# 给编码代理（Codex/Cursor 等）的说明

这是一个**本地实验项目**：按游戏分类的视觉瞄准后端（当前只有三角洲模型），双机架构（Windows 游戏机 + Mac 推理机）。
接手时先读 `HANDOVER.md` 了解状态，再读这份约定。

## 硬约束（改代码前必须知道）

1. **不用 torch / ultralytics**。模型是 ONNX，只走 onnxruntime；Mac 上必须命中
   `CoreMLExecutionProvider`（CPU 只有 68–471ms，等于不可用）。
2. **不重新训练模型，不改模型输入尺寸**。榜单里的模型有 640 和 416 两种输入，
   代码按 ONNX 实际 shape 走，不要写死 640。
3. **类别表以 `models/registry.yaml` 为准**。12 个榜单模型的类别数和顺序各不相同，
   而且官方附带的说明文件里有 5 个是错的（写了并不存在的"闪光/大灯"类）。
4. **MAKCU 协议只用 `km.move(x,y)\r\n`**，响应以实际身份握手和完整提示符为准（见本文件末尾的纠正）。带插值的
   `km.move(x,y,steps)` 是官方确认损坏的（斜向不动），不要用。
5. **界面与叠加层全中文**。叠加层用 Pillow 渲染（`cv2.putText` 只支持 ASCII，中文会变问号）。
6. YAML 的 `null` 是 `None` 不是字符串，`output.build()` 等处已有兜底。

## 常用命令

```bash
bash setup_mac.sh                                   # 建 venv + 装依赖
.venv/bin/python app_main.py --selftest 4 --capture mock --detect mock   # 无界面自检
.venv/bin/python tools/smoke_test.py --seconds 8    # 闭环回归（开镜/预测/量化）
.venv/bin/python tools/predict_eval.py --seconds 12 # 预测收益（开环）
.venv/bin/python tools/makcu_selftest.py            # 虚拟串口验证 MAKCU 协议
.venv/bin/python tools/e2e_makcu.py                 # 触发键→开火→串口 全链路
.venv/bin/python tools/build_registry.py            # 重建模型注册表
.venv/bin/python tools/session_analyze.py --glob "replay/delta_force/game_*.mp4"  # 录像 A/B
QT_QPA_PLATFORM=offscreen .venv/bin/python tools/ui_snapshot.py          # 离屏截图
```

真机运行：双击 `启动全部.command`（终端里先起采集桥，再起界面）。
采集桥需要**终端有相机权限**（macOS TCC 只发给 App bundle，从别的进程直接开采集卡会被静默拒绝）。

## 关键实测结论（别重复试错）

- 2026-11-29用户确认：主屏保持2560×1440@144/180，当前GC553 HDMI支路60Hz可出图；不得为采集降低主屏。
- 旧“必须1080p120 YUY2”结论已撤回：旧OpenCV索引1是FaceTime，不能当GC553证据。原生按确切uniqueID的1080p60数据另行保留。
- macOS使用包内原生AVFoundation采集组件，按设备名称/uniqueID选择，启动后重新核验格式和帧时长。只读枚举绝不逐个开摄像头。实测帧率不等于配置值或端到端延迟。
- Windows 必须是**复制**显示模式；扩展模式下采集卡看到的是空桌面。
- **裁剪 ROI 无效**：裁 640/960 后 FOV 内框数 0.13→0.01/帧，推理不变快（模型按 1920→640 训练）。
- 模型默认**第 1 名**（类0 置信 0.84）。第 11 名多出来的框是小人机（置信 0.44、面积 0.9‰）。
- `conf` 在 0.20–0.45 之间对选靶无差异；`fov_px=300` 已覆盖全部可框目标。

详见 `docs/latency.md`、`models/session_report.json`、`models/sweep_report.json`。

## 代码结构

```
src/capture.py   采集（mock/replay/uvc/dxcam/bridge→shm）
src/bridge.py+shm.py  采集桥客户端与共享内存双缓冲
src/detect.py    ONNX 检测（端到端 [1,300,6] 与 yolo [1,4+nc,N] 都解析）
src/ads.py       开镜档位判定（腰射/开镜/2x/4x/6x）
src/sens.py      counts_per_px 与逐倍镜灵敏度表
src/tracker.py   IoU 跟踪（目标身份）
src/predict.py   最小二乘速度 + 延迟补偿
src/target.py    威胁打分/最短驻留/部位选择
src/humanize.py  三档行为预设（保守/均衡/激进）+ 节流/抖动/残差
src/aim_loop.py  独立 1kHz 控制环（min-jerk 弹道）；位移不再跟检测帧走，见 docs/aim-loop-20261130.md
src/output.py    null/serial/makcu/kmbox + 子像素累积
src/keys.py      双模式按键（步枪 F / 狙击 G）
src/weapons.py   两种模式的参数集（共用同一模型）
src/pipeline.py  七层串联
app_main.py      PySide6 界面（全中文）
```

## 修改约定

- 每次改完至少跑：`--selftest` + `tools/smoke_test.py`；动了检测/模型再跑 `tools/session_analyze.py`。
- 不要提交 任何游戏的录像和模型权重、`.venv/`（已在 .gitignore）。
- 新增参数要写进 `configs/config.yaml` 并注明是否实测过（界面参数面板有 ✔/○ 标记）。

## 多游戏分类约定

- 游戏 ID 以 `configs/games.yaml` 为准；现有 12 个榜单权重全部是 `delta_force`。
- 新游戏只能建立空分类，不能声称未验证的适配完成。导入 ONNX 后需确认完整类别语义；PT/engine 不直接加载。
- 模型在 `models/games/<game_id>/`，录像在 `replay/<game_id>/`；两类二进制素材都不提交。
- `tools/build_registry.py` 只重建三角洲榜单，必须保留其他游戏及手动导入模型。
- 运行 `python -m unittest discover -s tests -v` 与 `QT_QPA_PLATFORM=offscreen python tools/ui_catalog_check.py`。
- 2026-11-29 已修复 ADS：8 秒合成 smoke .996 / PASS，旧版 .75 的证据保留；不得调低通过门槛。

## 2026-11-29 待评测榜约定

- 五游戏目录包含CS2；当前106个去重ONNX，47候选、59可恢复归档。原始包不删除。
- 用户确认无新游戏测试素材，本轮仅体检/合成输入测速；precision/recall/composite_score 必须为null。
- 不把模型置信度、类别数、文件名“高精度/色盲/敌我”当实测能力或强度。功能标记必须带来源。
- `Registry.for_game` 默认排除归档，未确认类表/解码禁止真实启动；不能跨游戏回退。
- 逐模型日志位于 models/benchmark.local，不提交。公开结果在 models/rankings.json 和 reports/rankings/。
- 模型包附带EXE/Lua等从未执行，后续也不要为评测运行这些文件。

## macOS 冻结包约定

- `src/runtime.py` 是资源与可写数据路径唯一入口，不能向App bundle写配置/日志。
- frozen子任务走 `--task` 分发，不能拿App可执行文件当Python去运行源码路径。
- 模型加载/采集预热放后台 `PipelineStarter`；准备完成前不得启动输出循环，取消启动必须清理。
- 构建见 `packaging/README.md`。当前无Developer ID，仅ad-hoc签名，严禁声称已公证。
- 所带PySide绑定最低macOS26.0，仅arm64已测试；模型/录像/DMG/构建环境不进Git。

## 2026-11-29 MAKCU 物理鼠标按键（0.3.0 实测，优先级高于下面所有旧结论）

- 用户只有一个 MAKCU，游戏机键盘在 Mac 上读不到。**默认输入就是 MAKCU 物理鼠标**，
  不要再把 F/G/F8 或 Windows 网络桥当默认方案。
- `km.buttons()` 在这台固件上恒为 0，`km.buttons(1)` 事件流不推送物理键，两者都不能用。
- 可用：`km.left()/right()/middle()/ms1()/ms2()` 逐键查询，批量 5 键 14.8ms；只认物理位。
- 串口 read timeout 用 2ms；10ms 会把往返拖到 11ms。
- 输出与输入共用一个 `src/makcu_link.py`，禁止再开第二个串口对象。
- 行为档位 `direct`（直锁）是默认档：不冷却、不故意打偏、无反应延迟。
- 细节与证据见 `使用说明_鼠标版_0.3.0.txt` 与 `HANDOVER.md` 的 0.3.0 段。

## 2026-11-29 MAKCU真实协议纠正（替代旧字面EXECUTED约定）

实机USB VID1A86/PID55D3在115200对 km.version() 返回 km.MAKCU + CRLF + >>>空格；对零位移返回精确命令回显 + 完整提示符。EXECUTED在文档中是响应分类，不要求设备发同名字母串。不得再拿只返回字面EXECUTED的虚拟设备通过来冒充真机协议验收。
官方依据 https://makcu.com/en/api/ 与 https://makcu.com/en/developers/ ，2026-11-29核验。连接须确认身份，消费完整提示符；运动只允许基础 km.move(x,y)，不使用插值第三参数。无身份、错误回显、残缺提示符、ERR或超时均拒绝。不要关闭require_ack、自动刷固件或修改设备波特率。串口/零位移通过不代表游戏机位移链路通过。


## 2026-11-30 0.3.1维护约定

慢键查询分摊到各轮，不要恢复周期性5键长事务；所有完整串口事务（含verify）必须持同一_io锁。按键缺值不等于0，必须校验键回显与0..3状态。下发频率以output.motion_snapshot成功非零输出为准，不再用行为层请求数代替。死区只压静止/小速度噪声，不应吞掉超过既有死区的移动前馈。120项回归包含该行为，实机效果仍待连接设备验证。


## 2026-11-30 0.3.2后坐补偿约定

手动补偿只接受物理mouse.forward/ms2＋mouse.left，不能退回左键即下压；无需检测框、cmd.active或规则recoil许可。旧逐发pattern不再由运行循环调用；补偿与锁定合并后每帧一次输出。UI/命名方案保存recoil段，保持关闭/暂停/断流/数据过期/输出失败保护。140项单测覆盖新契约；旧hold测试使用物理组合夹具，不允许模拟按住驱动补偿。
