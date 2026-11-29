"""真实Qt事件循环：慢初始化期间可响应，取消后绝不启动输出循环。"""
import sys,time,json
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
from src.config import load
import app_main
app=QApplication([]);app.setQuitOnLastWindowClosed(False)
cfg=load();cfg.set_path('capture.backend','mock');cfg.set_path('detect.backend','mock');cfg.set_path('output.backend','null')
events=[];beats=[];pipes=[]
class SlowPipeline:
    def __init__(self,cfg):
        from types import SimpleNamespace
        time.sleep(.6);self.output=SimpleNamespace(open=lambda:True);self.keys=SimpleNamespace();pipes.append(self)
    def prepare(self):events.append('prepare')
    def start(self):events.append('start')
    def stop(self):events.append('stop')
window=app_main.MainWindow(cfg,auto_start=False);window.show()
timer=QTimer();timer.timeout.connect(lambda:beats.append(time.monotonic()));timer.start(20)
result={};code=[1]
def finish():
    result.update(heartbeats=len(beats),events=events,starter_finished=window._starter is None,pipe_absent=window.pipe is None,visible=window.isVisible())
    code[0]=0 if len(beats)>15 and events==['prepare','stop'] and window._starter is None and window.pipe is None else 1
    window.close();app.quit()
with patch.object(app_main,'AimPipeline',SlowPipeline):
    window.start_pipe();QTimer.singleShot(90,window.stop_pipe);QTimer.singleShot(1000,finish);app.exec()
print(json.dumps(result,ensure_ascii=False));raise SystemExit(code[0])
