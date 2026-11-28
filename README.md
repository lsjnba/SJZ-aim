# df-aim · 三角洲视觉瞄准后端（Mac 推理机 + Windows 游戏机）

按「采集 / 检测 / 选靶 / 行为 / 输出」解耦，每层可单换。**不用 torch、不用 ultralytics**，
ONNX 直接走 onnxruntime（Mac 上走 CoreML EP）。

> 设计说明与"还该加什么功能"见 **[FEATURES.md](FEATURES.md)**。这份 README 只讲怎么跑。

---

## 实测结论（2026-11-28，8.2 分钟实战素材）

| 项目 | 结论 |
|---|---|
| 采集 | **1080p120 YUY2**：p50 8.4 / p90 8.7ms、0 迟到帧。1080p60 反而 24.8% 迟到（p90 54ms） |
| 显示模式 | 显卡 DP→显示器、HDMI→采集卡时，Windows 必须选**「复制」**；「扩展」会让采集卡看到空桌面 |
| 模型 | **第 1 名**：实战类0 47 个 / 置信 0.84。第 2 名又慢又瞎；第 3 名是速度备胎（15ms）；第 11 名多出来的框是大人机小点（置信 0.44、面积 0.9‰） |
| 裁剪 ROI | **不做**：裁 640/960 后 FOV 内框数 0.13→0.01/帧，推理不变快（模型按 1920→640 训练，裁剪改变目标尺度） |
| conf | 0.20–0.45 选靶无差异（框置信中位 0.84）→ 保持 0.30 |
| fov_px | 300 已覆盖全部可框目标（340 无增益）；260 锁定率减半 |
| 行为档位 | 保守 15–19 次/秒、均衡 18–25、激进 28–40（实测下发频率） |

## 克隆后第一次

模型权重（1.4G）和录像（1.9G）不在仓库里：

```bash
ln -s "$PWD/../三角洲模型榜单/models" models/榜单   # 榜单权重
# 没有权重也能跑：界面「检测方式」选「模拟检测」
```

## 快速开始（Mac）

> 榜单里 12 个模型已经接入：`models/registry.yaml` 记录每个模型的类别表、成绩、本机实测延迟；
> 界面上直接下拉选择。延迟实测见 [docs/latency.md](docs/latency.md)。


```bash
bash setup_mac.sh              # 第一次：建 venv + 装 6 个包 + 自检
open 启动全部.command          # 日常：一个终端窗口里起【采集桥 + 界面】
```

`启动全部.command` 会先起采集桥（Terminal 有相机权限），再起界面，关掉界面后自动收尾。
也可以分开：`启动采集桥.command` + `启动界面.command`。

只想验证流水线不启界面：

```bash
.venv/bin/python app_main.py --capture mock --detect mock --selftest 5
.venv/bin/python tools/smoke_test.py --seconds 12       # 闭环指标
.venv/bin/python tools/predict_eval.py --seconds 15     # 预测收益（开环）
```

---

## 目录

```
src/capture.py    采集：mock / uvc（采集卡）/ replay（录像）/ dxcam（Windows）
src/detect.py     检测：OnnxDetector / YoloDetector / MockDetector，两种输出布局都解析
src/tracker.py    IoU 跟踪 + 稳定 id（没有 id 就没法做迟滞、配额、预测）
src/predict.py    速度估计（最小二乘）+ 延迟补偿外推
src/ads.py        开镜档位检测（hip/ads/scope2/4/6），不是 bool
src/sens.py       counts_per_px 换算 + 倍镜灵敏度表
src/target.py     FOV 门限 / 威胁打分 / 最短驻留 / 部位选择
src/humanize.py   反应延迟 / min-jerk 拉枪 / 抖动 / 疲劳 / 开锁配额
src/output.py     null / serial(RP2040) / makcu / kmbox + 子像素累积
src/keys.py       全局按键（pynput / Quartz / 无），触发键与急停
src/latency.py    延迟账本（逐段 p50 + total）
src/overlay.py    调试叠加层
src/pipeline.py   七层串联，UI 和离线工具都只用这个类
app_main.py       PySide6 界面
tools/            smoke_test / predict_eval / calib_manual / replay_eval / ui_snapshot
                  build_registry（榜单→registry.yaml）/ model_probe（模型体检）
                  bench_eps（逐模型 EP 参数测延迟）/ capture_server（终端采集桥）
                  capture_probe（采集卡协商帧率）/ find_capture（找设备序号）
                  capture_bench（分辨率×帧率×像素格式矩阵）
                  makcu_selftest（用虚拟串口验证 MAKCU 协议与 ack）
                  e2e_makcu（端到端：触发键→触发→开火→串口，无需硬件）
                  record_clip / model_ab（录对局 + 同批帧比模型）
src/bridge.py     采集桥客户端（socket / shm）
src/shm.py        共享内存双缓冲传输
src/models.py     榜单模型注册表（类别表/成绩/延迟/warnings）
docs/latency.md   延迟实测报告
configs/config.yaml
```

新增的三层（相对原设计）：`tracker` 已有但你原描述里只是"消除闪烁"，这里升级成**身份层**；
`predict` 和 `ads` 是新增；`sens` 从 `aim` 里拆出来单独成层，因为它要按倍镜查表。

---

## 硬件接入

### 采集卡（圆刚 GC553 / Live Gamer Ultra）

macOS 的相机权限只发给 App bundle。从 DSH 派生的 python 子进程去开采集卡会被**静默拒绝**，
连「隐私与安全性 → 相机」列表里都不会出现。所以采集走**终端桥**：

```bash
# 1) Finder 里双击 启动采集桥.command（用 Terminal 打开，第一次会问相机权限 → 允许）
#    或手动：.venv/bin/python tools/capture_server.py --source uvc --index 1 --transport shm
# 2) app 里 采集后端 选 bridge（config: capture.backend: bridge, transport: shm）
```

- `shm` 传输额外延迟 **3.5ms**；`socket`（JPEG）要 **+18ms**，只有跨机器直采时才用。
- 设备序号：`.venv/bin/python tools/find_capture.py`（能看到 index/分辨率/帧率）。
- 实测协商帧率：`.venv/bin/python tools/capture_probe.py --seconds 5`。
- 带宽账：1080p60 YUY2 ≈ 249MB/s（USB3 够）；1080p120 YUY2 ≈ 498MB/s（超了，会掉到 60 或必须 MJPEG）。
- GC553 免驱；如果出不了图，先确认源没开 HDR/HDCP。

> 已知取舍：显卡 HDMI → GC553 IN → 显示器，没有分配器，显示器只能跑 144Hz（环出上限）。
> 另外采集画面是 **1920×1080**，游戏渲染是 **2560×1440** —— 所有像素量以采集画面为准，别混。

### MAKCU（CH343）

> 盒子没到也能先验证：`.venv/bin/python tools/makcu_selftest.py`（虚拟串口）
> 和 `tools/e2e_makcu.py`（触发键→开火→串口 全链路）。已修一个真 bug：
> ack 只读到 "EXECUTED" 就返回，剩下的 "\r\n" 留在缓冲区，导致隔一条指令失败一次。


1. 插上后 `ls /dev/cu.*` 应多出一个 `cu.wchusbserial*`；没有就装驱动：
   <https://github.com/WCHSoftGroup/ch34xser_macos>（**GitHub 仓库版**，Homebrew 那个是 Intel 版，M 系列不认）
2. `output.backend: makcu`，`output.makcu.port` 填实际设备名，`baud: 4000000`
3. 协议只发基础版 `km.move(x,y)\r\n`，等 `EXECUTED`；**不要用带插值的 `km.move(x,y,steps)`**（官方说斜向不动）
4. 三个口：左=游戏机，中=本机串口，右=物理鼠标

### 模型（榜单 12 个已接入）

```bash
.venv/bin/python tools/build_registry.py     # 从 三角洲模型榜单/ 生成 models/registry.yaml
```

之后在界面上从「榜单模型」下拉里选，或在 config 里写 `detect.model_id: "03"`。
选中后**路径 / 输入尺寸(640|416) / 输出布局 / classes / exclude_classes 全部按该模型自动覆盖**。

⚠️ 三条必须知道的：

1. **各家类别表不同**。第1名 5 类、第6名 6 类、第12名 10 类，第12名连"倒地=3"都变了。
   写死 `classes: [0,3,4,5]` 在大多数模型上是错的。
2. **说明文件有 5 个是错的**：第 1/2/5/7 名的说明写了"闪光/大灯类（7,8）"，实际模型只有 5–7 个输出通道，
   根本没有这些类；第 3 名说明写 6 类、实际 7 类。`registry.yaml` 以 ONNX 元数据为准，并标了 `warnings`。
3. **输入尺寸不统一**，别当固定 640 用；第 11 名输出 8 通道但元数据写 5 类，已按 4 类解析并标警告。

---

## 行为档位（越低越不容易被行为检测盯上）

界面上「行为档位」三选一，直接改鼠标输入的统计特征：

| 档位 | 修正次数上限 | 拉枪限速 | 死区（进/出） | 手感 |
|---|---|---|---|---|
| 保守 | 20 次/秒 | 900 像素/秒 | 6 / 2.5 像素 | 最像人，最钝 |
| 均衡 | 28 次/秒 | 1400 像素/秒 | 4.5 / 2 像素 | 日常 |
| 激进 | 40 次/秒 | 2400 像素/秒 | 3 / 1.2 像素 | 最准最跟手 |

三档同时调整：目标点平滑强度、抖动谱随机化、残差保留、过冲概率。
「修正次数」是真正发出的鼠标更新频率，「处理速度」是流水线每秒处理多少帧。

## 调参顺序（不要打乱）

1. **先标灵敏度**：`tools/calib_manual.py`，把 `aim.sens` 填到自洽（180° 转身物理距离误差 <5%）
2. **再调开镜检测**：真机录屏跑 `replay_eval`，看 `zoom` 是否跟着准星形态走
3. **再扫 conf / fov / max_step**：`tools/smoke_test.py --item sweep`
4. **最后开 triggerbot 和后坐力**：训练场对墙标 pattern

一次只动一个参数，每动一次跑一遍 `smoke_test`，看三个数：
`err_median`（稳态误差）、`switch_per_s`（换靶频率，<1）、`quant_ratio`（子像素保留，>0.95）。

---

## 已知未验证

- `capture.uvc` / `output.makcu`：代码完整，**没在真硬件上跑过**（开发机没插设备）
- ONNX 前向：双布局解析和 EP 选择都写了，**没有模型文件没实测**
- 不重新训练模型、不改 640 输入
