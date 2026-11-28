# 交接文档

最后更新：2026-11-28 23:00　｜　交接给：Codex

---

## 1. 这是什么

三角洲行动的视觉瞄准后端。**双机架构**：

```
Windows 游戏机（RTX 4070Ti / 2560x1440@180Hz / 游戏约 200fps）
   │  HDMI ──► 圆刚 GC553 采集卡 ── USB ──► MacBook Pro M1 Pro
   │  DP   ──► 显示器（1440p144）
   ▼
Mac 做推理（onnxruntime + CoreML），结果经 MAKCU 盒子（USB HID 桥）注入游戏机
```

**关键前提**：Windows 必须把两块屏设为「复制」。设成「扩展」时，游戏只画在 DP 那块屏，
采集卡那一路是一块空桌面——这个坑已经踩过一次，白录了 20 分钟。

---

## 2. 当前进度

### 已完成并实测

| 模块 | 状态 | 实测依据 |
|---|---|---|
| 采集（采集卡 → Mac） | ✅ | 1080p120 YUY2，p50 8.4ms / p90 8.7ms / 0 迟到帧（`docs/latency.md`） |
| 采集桥（终端权限 → 共享内存） | ✅ | 传输额外延迟 3.4ms；socket+JPEG 要 18ms，已弃用 |
| ONNX 检测（12 个榜单模型） | ✅ | 每种模型 actual input/shape 自适应；注册表 `models/registry.yaml` |
| 开镜档位判定 | ✅ | 腰射/开镜/2倍/4倍；真实大厅 60/60 判腰射，mock 开镜 28/30 判对 |
| 目标预测 | ✅ | 开环落点误差 −38% / −58% / −65%（16.7/33.3/50ms） |
| 选靶（打分/驻留/部位） | ✅ | 换靶 0.17 次/秒（优化前 3.9） |
| 行为层（三档 + 节流/抖动/残差） | ✅ | 保守 15–19 次/秒、均衡 18–25、激进 28–40 |
| 触发键 + triggerbot + 后坐力 | ✅ 逻辑验证 | 虚拟 MAKCU 端到端：按住 5 次开火事件，不按 0 动作 |
| MAKCU 串口协议 | ⚠️ 仅虚拟串口验证 | 修复了 ack 行缓冲 bug；4M 波特率失败会自动降到 921600/115200 |
| 界面（全中文/参数面板/模型说明） | ✅ | `docs/ui.png` |
| 双模式（步枪 F / 狙击 G，共用模型） | ✅ | 切换零卡顿；参数差异已逐项验证 |

### 未验证（硬件没到 / 缺样本）

| 项 | 卡在哪 |
|---|---|
| MAKCU 真机注入 | 盒子未到货（`/dev/cu.*` 只有蓝牙口） |
| 狙击 4/6 倍镜的实际倍率 | 需要真机开镜标定 `scope4/scope6` 的 `mult` |
| 参数扫描的统计置信 | 只有 8.2 分钟实战素材（360 帧、60 个框） |
| 后坐力 pattern | 需要按武器实测每发下压量 |

---

## 3. 怎么跑

```bash
bash setup_mac.sh                      # 首次：venv + 依赖（onnxruntime/opencv/numpy/pyserial/pyyaml/PySide6/pillow）
open 启动全部.command                  # 日常：终端里起采集桥 + 界面
```

- 桌面有 `三角洲瞄准.command` 快捷方式（指向 `启动全部.command`）。
- 采集桥**必须在终端里跑**：macOS 的相机权限只发给 App bundle，从别的进程直接开采集卡会被静默拒绝。
- 无硬件调试：`app_main.py --capture mock`，或 `--detect mock`。

### 自带验证工具（都在 `tools/`）

| 用途 | 命令 |
|---|---|
| 无界面自检 | `app_main.py --selftest 4 --capture mock --detect mock` |
| 闭环回归 | `smoke_test.py --seconds 8` |
| 预测收益 | `predict_eval.py --seconds 12` |
| MAKCU 协议 | `makcu_selftest.py` |
| 触发→开火→串口 | `e2e_makcu.py` |
| 采集模式矩阵 | `capture_bench.py`（1080p60/120 × YUY2/MJPG） |
| 录像 A/B + 裁剪对照 | `session_analyze.py --glob "replay/game_*_p*.mp4"` |
| 参数扫描 | `param_sweep.py` |
| 模型体检 | `model_probe.py` / `bench_eps.py` / `build_registry.py` |
| 录对局 | `record_clip.py --seconds 600`（**分段 + 优雅退出**，别用 kill -9） |

---

## 4. 实测数据在哪

| 文件 | 内容 |
|---|---|
| `docs/latency.md` | 延迟全量报告：模型矩阵、采集模式、端到端拆分、TCC 说明 |
| `models/registry.yaml` | 12 个模型的类别表（以 ONNX 元数据为准）、成绩、本机延迟、警告 |
| `models/session_report.json` | 544 帧实战素材的四模型对比 + 裁剪对照 |
| `models/sweep_report.json` | conf × fov 扫描结果 |
| `models/bench_eps.json` | 每个模型 × 每种 CoreML 参数的延迟 |
| `replay/game_20261128_18*_p*.mp4` | 8.2 分钟实战录像（**未进 git**，1.9GB，需单独拷） |
| `docs/ui.png` | 界面截图 |

---

## 5. 已确定的设计决定（别推翻，都有数据支撑）

1. **模型固定第 1 名**（SJZ大狗v11m 640）。实战 544 帧：类0 47 个、置信 0.84。
   - 第 2 名排除（9.7% 有框、34.8ms）。
   - 第 3 名是速度备胎（15.1ms），但实战只框到 3 个。
   - 第 11 名最快（6.5ms）但多出来的框是小人机（类3、置信 0.44、面积 0.9‰），不要用来锁人。
   - **切枪不换模型**：换模型要重编译 CoreML，2–4 秒硬卡顿。
2. **不做裁剪 ROI**：裁 640/960 后 FOV 内框数 0.13→0.01/帧，且推理不变快。
3. **采集 1080p120**：60 模式有 24.8% 迟到帧。
4. **`conf=0.30`、`fov_px=300`**：前者 0.20–0.45 无差异；后者已覆盖全部可框目标。
5. **两种模式共用模型，只切参数**（`src/weapons.py`）：步枪 220px 快跟枪、狙击 340px 慢而稳。

---

## 6. 下一步（按优先级）

1. **MAKCU 到货联调**
   - 插上后 `ls /dev/cu.*` 应出现 `cu.wchusbserial*`（CH343，需 GitHub 版驱动，别用 Homebrew 的 Intel 版）。
   - 跑 `python -c "import serial; print(serial.tools.list_ports.comports())"` 确认端口。
   - 改 `configs/config.yaml`：`output.backend: makcu`，`output.makcu.port: <实际设备>`。
   - 验 `tools/e2e_makcu.py`（把端口换成真的），再上机验一局。
   - **待定**：物理鼠标按键状态可以通过 MAKCU 串口上报，届时把 `src/keys.py` 的 provider 换成
     `makcu_serial`，就能真正实现"按住侧键"，而不是现在用 Mac 键盘的 F/G。
2. **狙击倍率标定**：进游戏开 4 倍镜，用 `tools/calib_manual.py --move-cm/--move-px` 反解
   `scope4.mult`，写回 `aim.sens.zoom_profiles`。
3. **参数复核**：再录 1–2 局（每局 ≥5 分钟交火），跑 `session_analyze.py` + `param_sweep.py`，
   复核"换靶/存活/锁定率"三个指标。
4. **后坐力 pattern**：训练场对墙连发 30 发，按弹着点纵向漂移标定 `recoil.pattern`。

---

## 7. 已知坑（踩过的，别再踩）

| 坑 | 现象 | 正确做法 |
|---|---|---|
| macOS 相机权限 | 采集卡打不开，`not authorized to capture video` | 采集桥跑在 Terminal 里（Terminal 有权限），app 只读共享内存 |
| Windows 显示模式 | 采集卡看到空桌面 | Win+P → 复制 |
| 录中断进程 | mp4 缺 moov，整段打不开 | 用 SIGTERM/关窗口（录制器已加信号处理），或 `record_clip.py` 分段 |
| 模型类别表 | 用错顺序 = 把队友当敌人 | 一律读 `models/registry.yaml`，别信榜单附带的说明 txt |
| 开镜误判 | 腰射小绿点被判成 4 倍镜 | 已按"径向半径"分形态：小点=腰射、圆环=开镜、强暗角才升级倍镜 |
| 卡尔曼滞后 | 预测点固定落后 10px | 用"最新观测 + 最小二乘速度"，不要用滤波后的位置外推 |
| 单帧漏检 | 目标"消失"→反应延迟被重置→不开枪 | `tracker.visible(max_miss=1)` + `selector.stale_grace_ms=140` |
| 1080p CLAHE | 每帧 +8ms，60fps 掉到 30fps | 默认关闭（`capture.normalize.clahe: 0`） |

---

## 8. 代码卫生

- 每次改动后至少跑：`--selftest` + `smoke_test.py`。
- 大文件（`.venv` 1.5G、`replay/*.mp4` 1.9G、`models/榜单` 1.4G 软链）都在 `.gitignore` 里。
- 界面文字保持全中文；新增参数要在参数面板标注"✔ 已实测 / ○ 待验证"。
- 提交前 `git status` 确认没有把录像/权重带进来。
