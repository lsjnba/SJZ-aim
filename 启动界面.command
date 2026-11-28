#!/bin/bash
# 双击运行：启动 PySide6 界面（采集桥要另外开一个窗口）
cd "$(dirname "$0")" || exit 1
mkdir -p logs
if [ -f .venv/bin/activate ]; then . .venv/bin/activate; else echo "!! 没有 .venv，先跑 bash setup_mac.sh"; read -r _; exit 1; fi
python app_main.py
echo
echo "界面已退出，退出码 $?  日志: logs/app.log"
read -r -p "按回车关闭窗口 " _
