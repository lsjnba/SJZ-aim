#!/bin/bash
# 双击运行：一个窗口里同时起【采集桥（后台）】+【界面（前台）】。
# 这样采集桥继承 Terminal 的相机权限，界面只管显示。
cd "$(dirname "$0")" || exit 1
mkdir -p logs
if [ -f .venv/bin/activate ]; then . .venv/bin/activate; else echo "!! 没有 .venv"; read -r _; exit 1; fi
clear
echo "=== $(date '+%F %T')  采集桥 + 界面 ==="
# 残留进程清理：上次窗口被强制关掉时，桥可能还活着
pkill -f "tools/capture_server.py" 2>/dev/null && echo "（清掉了上次残留的采集桥）"
pkill -f "python app_main.py" 2>/dev/null && echo "（清掉了上次残留的界面）"
sleep 0.5
rm -f /tmp/dfaim_frame.shm
python tools/capture_server.py --source uvc --index auto --transport shm --fps 120 --max-fps 0 > logs/capture.log 2>&1 &
BRIDGE=$!
sleep 2
if kill -0 "$BRIDGE" 2>/dev/null; then
  echo "采集桥已在后台运行 (pid $BRIDGE)，日志 logs/capture.log"
  grep -E "shm ready|index|ready" logs/capture.log | head -3
else
  echo "!! 采集桥没起来，原因："
  tail -8 logs/capture.log
  echo
  echo "（最常见：终端没有被授予相机权限 —— 系统设置 → 隐私与安全性 → 相机 → 勾上『终端』）"
fi
echo
echo "启动界面……（关掉界面窗口后这个终端会自动收尾）"
python app_main.py 2>&1 | tee logs/app.log
echo "界面退出，收尾采集桥……"
kill "$BRIDGE" 2>/dev/null
wait "$BRIDGE" 2>/dev/null
echo "完成。日志: logs/app.log / logs/capture.log"
read -r -p "按回车关闭窗口 " _
