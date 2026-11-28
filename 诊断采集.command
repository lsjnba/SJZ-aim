#!/bin/bash
cd "$(dirname "$0")" || exit 1
mkdir -p logs
if [ -f .venv/bin/activate ]; then . .venv/bin/activate; fi
LOG="logs/capture_bench.log"
clear
echo "=== $(date '+%F %T')  采集模式矩阵实测 ==="
echo "会依次尝试 1080p/720p × 60/120 × YUY2/MJPG，每个 4 秒。别关窗口。"
{
python tools/capture_bench.py --seconds 4
} 2>&1 | tee "$LOG"
echo
echo "结果已存: $LOG"
read -r -p "按回车关闭窗口 " _
