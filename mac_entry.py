"""macOS App入口及冻结子任务分发。首次运行安全默认，数据不写入App包。"""
from __future__ import annotations
import argparse,io,json,os,sys,traceback
from pathlib import Path

def main():
    early=argparse.ArgumentParser(add_help=False);early.add_argument('--data-dir')
    opts,args=early.parse_known_args(sys.argv[1:])
    if opts.data_dir:os.environ['VISION_DATA_DIR']=opts.data_dir
    from src.runtime import initialize_data,data_root,is_frozen,APP_VERSION
    root=initialize_data();os.chdir(root)
    for name,fd in [('stdout',1),('stderr',2)]:
        if getattr(sys,name) is None:
            setattr(sys,name,io.TextIOWrapper(os.fdopen(os.dup(fd),'wb'),encoding='utf-8',line_buffering=True))
    if args[:1]==['--task']:
        if len(args)<2:raise ValueError('缺少子任务')
        task=args[1];sys.argv=[task,*args[2:]]
        if task=='model-catalog':from tools.model_catalog import main as task_main
        elif task=='capture-server':from tools.capture_server import main as task_main
        elif task=='onnx-check':from tools.packaging_onnx_check import main as task_main
        else:raise ValueError('未知子任务')
        return task_main()
    if args[:1]==['--packaging-check']:
        import PySide6,numpy,cv2,onnxruntime
        result={'version':APP_VERSION,'frozen':is_frozen(),'data_root':str(root),'resource_root':str(__import__('src.runtime',fromlist=['resource_root']).resource_root()),'providers':onnxruntime.get_available_providers(),'modules':{m.__name__:str(Path(m.__file__).resolve()) for m in [PySide6,numpy,cv2,onnxruntime]},'config_writable':os.access(root/'configs/config.yaml',os.W_OK)}
        Path(args[1]).write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False));return 0
    if args[:1]==['--gui-selftest']:
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import QTimer
        from src.config import load
        from app_main import MainWindow
        app=QApplication([]);app.setStyle('Fusion');cfg=load()
        for key,value in [('capture.backend','mock'),('detect.backend','mock'),('output.backend','null'),('hotkey.backend','none'),('trigger.enable',False),('recoil.enable',False)]:cfg.set_path(key,value)
        window=MainWindow(cfg,auto_start=False);window.show();window.start_pipe()
        destination=Path(args[1]);code=[1]
        def check():
            data={'visible':window.isVisible(),'pages':[window.settings_tabs.tabText(i) for i in range(window.settings_tabs.count())],'steps':window.pipe.steps if window.pipe else 0,'data_root':str(root),'output_backend':window.pipe.output.backend_name if window.pipe else None,'model_task_dispatch':'--task model-catalog','screenshot':str(destination.with_suffix('.png'))}
            window.grab().save(str(destination.with_suffix('.png')))
            code[0]=0 if data['visible'] and data['steps']>10 and data['output_backend']=='null' else 1
            destination.write_text(json.dumps(data,ensure_ascii=False,indent=2));window.close();app.quit()
        QTimer.singleShot(2400,check);app.exec();return code[0]
    sys.argv=[sys.argv[0],*args]
    if is_frozen() and not args:
        log=(root/'logs/app.log').open('a',buffering=1,encoding='utf-8');sys.stdout=log;sys.stderr=log
    from app_main import main as app_main
    return app_main()

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception:
        from src.runtime import data_root
        path=data_root()/'logs/startup-error.log';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(traceback.format_exc());raise
