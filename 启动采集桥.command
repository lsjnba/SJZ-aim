#!/bin/bash
# 双击运行：在 Terminal 里拿相机权限，把采集卡的帧写进共享内存。
cd "$(dirname "$0")" || exit 1
mkdir -p logs
LOG="logs/capture.log"
clear
{
  echo "=== $(date '+%F %T')  采集桥 ==="
  echo "目录: $(pwd)"
  if [ -f .venv/bin/activate ]; then . .venv/bin/activate; else echo "!! 没有 .venv，先跑 bash setup_mac.sh"; fi
  python -VV
  echo
  echo "设备扫描（需要终端有相机权限）："
  python -c 'from src.perm import camera_status; import json; print(json.dumps(camera_status(),ensure_ascii=False))' || true
  echo
  echo "启动采集桥（写共享内存 /tmp/dfaim_frame.shm）…… 保持这个窗口开着"
  python tools/capture_server.py --source uvc --device-name 'Live Gamer Ultra-Video' --transport shm --fps 60 --max-fps 0
  echo
  echo "采集桥退出，退出码 $?"
} 2>&1 | tee "$LOG"
echo
echo "---- 日志已保存: $LOG"
echo "---- 把上面最后几行发给 DSH，或者直接说『桥起不来』，我能读到这个文件"
read -r -p "按回车关闭窗口 " _
