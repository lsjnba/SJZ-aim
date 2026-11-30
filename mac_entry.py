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
    if args[:1]==['--makcu-check']:
        from src.config import load
        from src.makcu_connection import connect_makcu
        device=None
        try:
            cfg=load();device,ms=connect_makcu(cfg.get_path('output.makcu',{}))
            result={'version':APP_VERSION,'frozen':is_frozen(),'identity_verified':device.identity_verified,'port':device.port,'baud':device.baud,'protocol':device.protocol,'zero_probe_ms':round(ms,3),'nonzero_motion':False,'clicks':False}
            Path(args[1]).write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False));return 0
        finally:
            if device:device.close()
    if args[:1]==['--features-selftest']:
        import tempfile
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import Qt, QEvent
        from PySide6.QtGui import QKeyEvent
        from src.config import load
        from src.profiles import ProfileStore
        from src.bindings import new_rule, game_bindings, MOUSE_CHOICES
        from src.binding_editor import RuleEditor
        from src.keys import HoldState, KeyProvider
        from app_main import MainWindow, SLIDERS
        app=QApplication([]);app.setStyle('Fusion');cfg=load()
        for key,value in [('capture.backend','mock'),('detect.backend','mock'),('output.backend','null'),('hotkey.backend','none'),('trigger.enable',False),('recoil.enable',False)]:cfg.set_path(key,value)
        with tempfile.TemporaryDirectory() as td:
            cfg.path=Path(td)/'config.yaml';w=MainWindow(cfg,auto_start=False)
            w.profile_store=ProfileStore(Path(td)/'profiles.yaml')
            rule=new_rule(cfg);rule['key']='f';dialog=RuleEditor(rule,SLIDERS,w,input_backend='windows')
            dialog.capture.begin();dialog.capture.keyPressEvent(QKeyEvent(QEvent.KeyPress,Qt.Key_H,Qt.NoModifier,'h'))
            assert dialog.capture.key=='h'
            dialog.parameters['aim.fov_px'].setValue(180);dialog.accept();rule=dialog.rule
            w._commit_bindings({'enable':True,'rules':[rule]})
            assert game_bindings(load(cfg.path))['rules'][0]['parameters']['aim.fov_px']==180
            w.cfg.set_parameter('aim.fov_px',260);w.profile_store.save_profile(w.cfg,'冻结包测试方案')
            w.cfg.set_parameter('aim.fov_px',500);w.refresh_saved_profiles();w.apply_saved_profile()
            assert w.cfg.get_parameter('aim.fov_px')==260 and w.pipe is None and w.cb_output.currentData()=='null'
            assert game_bindings(w.cfg)['rules'][0]['key']=='h'
            from src.windows_input import RemoteKeys, packet, export_pairing
            from src.humanize import CURVE_CHOICES, curve_progress
            from src.binding_editor import KeyCaptureButton
            remote=RemoteKeys({'bind':'127.0.0.1','port':0,'token':'a'*64,'stale_ms':80})
            try:
                capture=KeyCaptureButton('f',input_provider=remote);capture.begin()
                remote.ingest(packet('a'*64,'b'*32,1,['j','mouse.forward']));capture._poll_remote()
                assert capture.key=='j' and remote.pressed('mouse.forward')
                capture.close()
                export_pairing(Path(td)/'pairing.zip','192.168.1.10',{'token':'a'*64,'port':39741})
            finally:remote.close()
            assert w.cb_curve.count()==3
            for kind,_ in CURVE_CHOICES:
                assert curve_progress(0,kind)==0 and curve_progress(1,kind)==1
            data={'windows_input_loopback':True,'windows_os_execution':False,'windows_keyboard_capture':'j','curves':[key for key,_ in CURVE_CHOICES],'frozen':is_frozen(),'version':APP_VERSION,'named_profile_reload':True,'custom_rules_persist':True,'independent_rule_fov':180,'keyboard_capture':'h','mouse_buttons':[key for label,key in MOUSE_CHOICES],'profile_switch_disarms':True,'hardware_opened':False}
            w.show();w.settings_tabs.setCurrentIndex(0);w.aim_tabs.setCurrentIndex(4);app.processEvents()
            destination=Path(args[1]);w.grab().save(str(destination.with_suffix('.png')));w.close()
            destination.write_text(json.dumps(data,ensure_ascii=False,indent=2));print(json.dumps(data,ensure_ascii=False));return 0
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
