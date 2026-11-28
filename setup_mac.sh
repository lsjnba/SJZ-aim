#!/usr/bin/env bash
# Mac（M1 Pro）一键环境：只装 6 个包，不引入 torch / ultralytics。
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python3}
echo "== 1. Python =="
$PY -VV
$PY - <<'EOF'
import sys
assert sys.version_info >= (3, 10), "需要 Python 3.10+（PySide6 6.x 要求）"
print("ok: python", sys.version.split()[0])
EOF

echo "== 2. venv =="
[ -d .venv ] || $PY -m venv .venv
. .venv/bin/activate
python -m pip install -q --upgrade pip setuptools wheel

echo "== 3. 依赖（6 个 + pillow 用于中文叠加层）=="
python -m pip install -q \
  "onnxruntime" "opencv-python" "numpy" "pyserial" "pyyaml" "PySide6" "pillow"
python - <<'EOF'
import platform, onnxruntime as ort, cv2, numpy, serial, yaml, PySide6
print("onnxruntime", ort.__version__, "providers:", ort.get_available_providers())
print("opencv", cv2.__version__, "| numpy", numpy.__version__,
      "| pyserial", serial.__version__, "| PySide6", PySide6.__version__)
assert "CoreMLExecutionProvider" in ort.get_available_providers(), \
    "当前 onnxruntime 没有 CoreML EP：Mac 上会掉回 CPU，6ms/帧 会变成 ~40ms/帧"
EOF

echo "== 4. 可选：全局热键 =="
read -r -p "装 pynput 做全局触发键？(y/N) " ans || ans=n
if [[ "${ans:-n}" =~ ^[Yy]$ ]]; then
  python -m pip install -q pynput || echo "pynput 装失败，可用界面上的『模拟按住』开关"
fi

echo "== 5. 设备 =="
echo "-- 串口（采集卡/MAKCU 都看这里）--"
ls /dev/cu.* || true
echo "-- USB --"
system_profiler SPUSBDataType 2>/dev/null | grep -iE "AVerMedia|GC553|CH34|USB Serial|Video" || true
echo
echo "  采集卡（GC553）：应出现 /dev/cu.usbmodem* 或 视频设备，"
echo "    验证：ffmpeg -f avfoundation -list_devices true -i \"\""
echo "    抓一帧：ffmpeg -f avfoundation -framerate 60 -video_size 1920x1080 \\"
echo "            -pixel_format uyvy422 -i \"1:none\" -frames:v 1 /tmp/gc553.png"
echo "  MAKCU（CH343）：应出现 /dev/cu.usbmodem* 之外的 /dev/cu.wchusbserial*；"
echo "    驱动用 GitHub 仓库版 https://github.com/WCHSoftGroup/ch34xser_macos ，"
echo "    别用 Homebrew 那个（Intel 版，Apple Silicon 上不认）"

echo "== 6. 模型 =="
if find models/games -name '*.onnx' -print -quit 2>/dev/null | grep -q .; then
  echo "找到分类后的 ONNX 权重；可用 python tools/model_catalog.py list 查看"
else
  echo "尚未导入权重 —— 先用 mock 后端跑界面，再按游戏导入 ONNX 并确认类别"
fi

echo "== 7. 自检 =="
python app_main.py --capture mock --detect mock --selftest 5 || true

cat <<'TIP'

下一步：
  python app_main.py                          # 界面（采集=uvc 时才是真采集卡）
  python tools/smoke_test.py --seconds 12     # 闭环指标
  python tools/predict_eval.py --seconds 15   # 预测收益
  python tools/calib_manual.py --help         # counts_per_px 标定
  python tools/replay_eval.py --video x.mp4   # 拿录像评估检测
TIP
