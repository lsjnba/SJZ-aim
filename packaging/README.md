# macOS 拖拽安装包

适用 Apple Silicon，包声明最低 macOS 26.0（所带 PySide 绑定的最低版本）；仅在 M1 Pro / macOS 27.2.1 验证。
不含模型、录像、Python虚拟环境和任何厂商提供的 EXE/Lua。

## 源码重建 / 替换动态库

在 Apple Silicon Mac，使用 arm64 CPython 3.12：

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r packaging/requirements-macos.txt
.venv/bin/python -m pip install --target .build-tools -r packaging/requirements-build.txt
bash packaging/build_macos.sh
```

产物：`dist.noindex/视觉控制台.app`，`release/VisionConsole-0.2.6-macOS-arm64.dmg` 和对应 `.sha256`。
脚本生成原生几何图标、打包默认元数据与第三方许可、临时签名并验证、生成只读压缩DMG并检查校验和。
`prepare.py` 会从固定上游标签下载缺失的许可文本；不下载执行代码。
PyInstaller 及其 hooks 是构建依赖，不是产品功能依赖。
Qt/PySide 动态链接，使用 LGPLv3，允许为调试库修改逆向/重链接；源码地址和重建方法随包附带。

## 安装和运行

打开DMG，将App拖到Applications，弹出DMG后启动。**未提供Developer ID，因此当前仅为ad-hoc签名，未公证**。
网络下载可能被Gatekeeper拦截；不能将它当成已经完成Apple公证的公开发行包，勿关闭系统安全保护。
首次打开不自动启动流水线；模拟采集/模拟检测/null输出，扳机与后坐力关闭。
数据在 `~/Library/Application Support/视觉控制台`，替换App不会覆盖已有配置。
界面可导入各游戏ONNX、确认类别，手动启动采集桥；权限只按用户选择授予。

## 冻结包实测

```sh
.venv/bin/python tools/verify_macos_package.py \
  --model 'models/games/delta_force/01_第1名_SJZ大狗v11m大型高精模型640.onnx'
```

测试将DMG只读挂载、将App复制到独立临时目录、弹出DMG，从无PYTHONPATH的最小环境和无关工作目录启动。
覆盖App签名、包内Python依赖、可写数据、保留用户配置、冻结目录子任务、真实CoreML推理、四页GUI、null输出和mock采集桥。
报告在 `reports/local/package_validation.json`，临时副本路径在报告内。
这些检查不等于从互联网下载后的Gatekeeper验收，不连接真实采集卡/鼠标硬件，不证明模型实战精度。

## 原生采集组件

构建机需要Xcode命令行工具/Swift编译器；安装后不需要外部Swift或Python。`build_capture_native.sh`生成arm64/macOS26组件，随App打包并签名。真实首帧前不会报告就绪；不会自动改系统权限、Windows显示或回退本机摄像头。

构建产物与DMG暂存目录使用 .noindex 后缀，避免 Spotlight/应用搜索把开发副本当成另一个正式应用。只保留 /Applications/视觉控制台.app 作为日常入口；备份保留在 .noindex 目录，不删除用户配置、模型或录像。
