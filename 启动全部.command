#!/bin/bash
# 界面持有采集子进程；不再用全局pkill，也不删除其他实例的共享内存。
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then echo "缺少开发环境，请先按README准备"; exit 1; fi
if [ ! -x build/native/capture_native ]; then echo "请先运行 bash packaging/build_capture_native.sh"; exit 1; fi
mkdir -p logs
echo "启动界面；采集桥收到真实首帧后，在界面点击启动。主屏设置不会被修改。"
.venv/bin/python app_main.py --capture bridge 2>&1 | tee logs/app.log
