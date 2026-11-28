#!/bin/bash
# 双击：录 60 秒当前画面，然后拿榜单前几名在同一批帧上做 A/B。
# 建议在"有敌人"的情况下录（训练场/实战），大厅数据参考价值低。
cd "$(dirname "$0")" || exit 1
mkdir -p logs replay/delta_force docs/ab
if [ -f .venv/bin/activate ]; then . .venv/bin/activate; fi
clear
echo "=== 录制 60 秒（现在开始动起来，最好有敌人）==="
python tools/record_clip.py --seconds 60 --fps 60 --game delta_force | tee logs/record.log
CLIP=$(ls -t replay/delta_force/game_*.mp4 | head -1)
echo
echo "=== 用 $CLIP 跑 A/B（01 / 02 / 03 / 11）==="
python tools/model_ab.py --video "$CLIP" --models 01 02 03 11 --max-frames 1800 | tee logs/ab.log
echo
echo "结果: logs/ab.log  对比图: docs/ab/"
read -r -p "按回车关闭窗口 " _
