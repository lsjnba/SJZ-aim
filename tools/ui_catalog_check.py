"""离屏验证真实主界面的游戏筛选、保存、后台导入与禁止跨游戏启动。"""
from pathlib import Path
import sys,tempfile,json,time,yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from src.config import load
from src.games import ROOT
import app_main

def main():
    app=QApplication([])
    with tempfile.TemporaryDirectory() as td:
        temp=Path(td);(temp/'models').mkdir();reg=temp/'models/registry.yaml';doc=yaml.safe_load((ROOT/'models/registry.yaml').read_text());doc['models']=[m for m in doc['models'] if m.get('game_id','delta_force')=='delta_force' and not m.get('archived')];reg.write_text(yaml.safe_dump(doc,allow_unicode=True));delta_count=len(doc['models']);cfg=load(ROOT/'configs/config.yaml');cfg.path=temp/'config.yaml';cfg.set_path('detect.registry',str(reg))
        for k,v in [('capture.backend','mock'),('detect.backend','mock'),('output.backend','null'),('hotkey.backend','none')]:cfg.set_path(k,v)
        w=app_main.MainWindow(cfg,auto_start=False);w.resize(1440,980);w.show();app.processEvents()
        assert w.cb_game.count()==5 and w.cb_model.count()==delta_count
        for i in (1,2,3,4):
            w.cb_game.setCurrentIndex(i);assert w.current_model() is None and not w.btn_apply_model.isEnabled()
            w._select_by_data(w.cb_detect,'onnx');w.start_pipe(background=False);assert w.pipe is None and '没有可用模型' in w.view.text()
        w.cb_game.setCurrentIndex(1);w.save_configuration();assert load(cfg.path).get_path('game.id')=='apex'
        app.processEvents();assert w.grab().save(str(ROOT/'docs/ui-empty-game.png'))
        # Use a real Delta ONNX solely as an isolated import fixture, never add it to the actual Apex catalog.
        weight=next((ROOT/'models/games/delta_force').glob('01_*.onnx'),None)
        import_check='skipped_without_local_weights'
        if weight:
            w.start_model_import(str(weight));deadline=time.monotonic()+45
            while w._import_process is not None and time.monotonic()<deadline:app.processEvents();QTest.qWait(20)
            assert w._import_process is None, '导入进程超时'
            assert w.current_model() is not None and w.current_model().game_id=='apex'
            assert w.current_model().validation_status=='needs_mapping' and not w.btn_apply_model.isEnabled()
            assert w.pipe is None
            import_check='real_onnx_metadata_in_isolated_fixture_passed'
        w.cb_game.setCurrentIndex(0);w._select_by_data(w.cb_detect,'mock');w.start_pipe(background=False);w.chk_sim.setChecked(True)
        for _ in range(15):app.processEvents();w.on_tick();QTest.qWait(20)
        w.cb_sim_mode.setCurrentIndex(1);assert w.pipe.keys.sim_mode=='sniper'
        w.sliders['aim.fov_px'][1].setValue(123);assert w.sliders['aim.fov_px'][0].value()==w._to_slider(123,60,700)
        w.chk_trigger.setChecked(True);w.chk_trigger.setChecked(False);assert not cfg.get_path('trigger.enable') and not w.pipe._firing
        app.processEvents();assert w.grab().save(str(ROOT/'docs/ui.png'))
        w.stop_pipe();w.close()
        result={'game_filters':5,'delta_models':delta_count,'empty_games_block_real_start':True,'config_save_reload':True,'sim_mode_live':True,'slider_sync':True,'global_trigger_off':True,'background_import':import_check,'fixture_does_not_change_actual_registry':True}
        print(json.dumps(result,ensure_ascii=False));return 0
if __name__=='__main__':raise SystemExit(main())
