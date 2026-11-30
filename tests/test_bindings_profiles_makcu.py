import copy, json, tempfile, time, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from src.config import load
from src.games import ROOT
from src.profiles import ProfileStore
from src.bindings import new_rule, select_rules, validate_bindings, game_bindings, MOUSE_IDS
from src.keys import KeyProvider, HoldState, QuartzKeys
from src.pipeline import AimPipeline
from src.output import MakcuOutput
from src.makcu_connection import connect_makcu

class FakeKeys(KeyProvider):
    def __init__(self): self.down = set()
    def pressed(self, key): return key in self.down

def cfg_fixture():
    cfg = load(ROOT/'configs/config.yaml')
    for key, value in [('capture.backend','mock'),('detect.backend','mock'),('output.backend','null'),('hotkey.backend','none')]: cfg.set_path(key,value)
    return cfg

class ProfileTests(unittest.TestCase):
    def test_save_reload_isolated_and_no_hardware_restored(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = cfg_fixture(); cfg.set_parameter('aim.fov_px',270); cfg.set_path('output.backend','makcu')
            rule = new_rule(cfg); cfg.set_path('bindings.games.delta_force',{'enable':True,'rules':[rule]})
            store = ProfileStore(Path(td)/'profiles.yaml'); store.save_profile(cfg,'我的步枪方案')
            store = ProfileStore(store.path); cfg.set_parameter('aim.fov_px',500)
            restored = store.apply(cfg,'我的步枪方案')
            self.assertEqual(restored.get_parameter('aim.fov_px'),270)
            self.assertEqual(restored.get_path('output.backend'),'null')
            self.assertEqual(game_bindings(restored)['rules'][0]['key'],'mouse.left')
            self.assertEqual(cfg.get_parameter('aim.fov_px'),500)
            self.assertEqual(store.names('apex'),[])
            cfg.set_path('game.id','apex')
            with self.assertRaises(ValueError): store.apply(cfg,'我的步枪方案')
    def test_conflict_rename_delete_and_unicode(self):
        with tempfile.TemporaryDirectory() as td:
            store = ProfileStore(Path(td)/'profiles.yaml'); cfg = cfg_fixture()
            store.save_profile(cfg,'步枪/远点')
            with self.assertRaises(FileExistsError): store.save_profile(cfg,'步枪/远点')
            store.save_profile(cfg,'步枪/远点',overwrite=True);store.rename('delta_force','步枪/远点','我的配置')
            self.assertEqual(store.names('delta_force'),['我的配置'])
            store.delete('delta_force','我的配置');self.assertFalse(store.names('delta_force'))
    def test_corruption_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'profiles.yaml'; path.write_text('broken: [')
            before = path.read_bytes(); store = ProfileStore(path)
            with self.assertRaises(ValueError): store.save_profile(cfg_fixture(),'x')
            self.assertEqual(path.read_bytes(),before)
    def test_invalid_profile_parameters_fail_before_write(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = cfg_fixture(); cfg.set_parameter('aim.fov_px',float('nan'))
            path=Path(td)/'profiles.yaml'
            with self.assertRaises(ValueError): ProfileStore(path).save_profile(cfg,'x')
            self.assertFalse(path.exists())

class BindingTests(unittest.TestCase):
    def rules(self):
        cfg=cfg_fixture(); a=new_rule(cfg); a.update(name='F锁',key='f');a['parameters']['aim.fov_px']=170
        b=new_rule(cfg); b.update(name='侧键扳机',key='mouse.forward',action='trigger');b['trigger']['enable']=True;b['parameters']['aim.fov_px']=370
        return {'enable':True,'rules':[a,b]}
    def test_independent_selection_and_priority(self):
        doc=self.rules(); keys=FakeKeys(); hold=HoldState(provider=keys,custom=doc)
        keys.down={'f'};self.assertTrue(hold.aim_down);self.assertFalse(hold.trigger_down)
        keys.down={'mouse.forward'};self.assertFalse(hold.aim_down);self.assertTrue(hold.trigger_down)
        keys.down={'f','mouse.forward'};self.assertEqual(hold.selected_rules(),tuple(doc['rules']))
        second=copy.deepcopy(doc['rules'][0]);second['id']='second';doc['rules'].append(second)
        self.assertIs(select_rules(doc,keys.pressed)[0],doc['rules'][0])
        hold.paused=True;self.assertFalse(hold.active)
    def test_disabled_rule_trigger_checkbox_and_empty(self):
        doc=self.rules();keys=FakeKeys();keys.down={'f','mouse.forward'}
        doc['rules'][0]['enabled']=False;doc['rules'][1]['trigger']['enable']=False
        self.assertEqual(select_rules(doc,keys.pressed),(None,None))
        self.assertIsNone(HoldState(provider=keys,custom={'enable':True,'rules':[]}).active_mode())
    def test_invalid_rules_rejected(self):
        for field, value in [('key','f8'),('key','unsupported'),('action','bad')]:
            doc=self.rules();doc['rules'][0][field]=value
            with self.assertRaises(ValueError):validate_bindings(doc)
        doc=self.rules();doc['rules'][0]['parameters']['aim.fov_px']=float('inf')
        with self.assertRaises(ValueError):validate_bindings(doc)
        doc=self.rules();doc['rules'][1]['id']=doc['rules'][0]['id']
        with self.assertRaises(ValueError):validate_bindings(doc)
    def test_pipeline_rule_values_and_trigger_only_never_aims(self):
        cfg=cfg_fixture();doc=self.rules();cfg.set_path('bindings.games.delta_force',doc);cfg.set_path('trigger.enable',True)
        pipe=AimPipeline(cfg);keys=FakeKeys();pipe.keys.provider=keys
        try:
            keys.down={'f'};pipe.step(np.zeros((1080,1920,3),np.uint8),1)
            self.assertEqual(pipe.selector.fov_px,170);self.assertFalse(pipe.keys.trigger_down);self.assertEqual(pipe.snapshot()['mode_label'],'锁定：F锁')
            keys.down={'mouse.forward'}
            with patch.object(pipe.output,'move_px',return_value=(0,0)) as move:
                result=pipe.step(np.zeros((1080,1920,3),np.uint8),1.02)
                self.assertEqual(pipe.selector.fov_px,370);self.assertFalse(result.cmd.active);move.assert_not_called()
            self.assertFalse(pipe.cfg.get('game_overrides',{}).get('delta_force',{}).get('aim.fov_px')==370)
            keys.down={'f','mouse.forward'};pipe.step(np.zeros((1080,1920,3),np.uint8),1.04)
            self.assertEqual(pipe.selector.fov_px,170);self.assertEqual(pipe.mode_cfg['trigger']['radius_px'],6)
        finally:pipe.stop()
    def test_trigger_release_does_not_require_releasing_aim(self):
        cfg=cfg_fixture();doc=self.rules();cfg.set_path('bindings.games.delta_force',doc);cfg.set_path('trigger.enable',True)
        pipe=AimPipeline(cfg);keys=FakeKeys();pipe.keys.provider=keys;keys.down={'f','mouse.forward'}
        try:
            pipe.step(np.zeros((1080,1920,3),np.uint8),1)
            aim=SimpleNamespace(dist_px=0,err_px=0)
            pipe._trigger(aim,1,True);pipe._trigger(aim,1.1,True);self.assertTrue(pipe._firing)
            keys.down={'f'};pipe._trigger(aim,1.11,True);self.assertFalse(pipe._firing);self.assertTrue(pipe.keys.aim_down)
            keys.down={'f','mouse.forward'};pipe.cfg.set_path('trigger.enable',False)
            pipe._trigger(aim,1.2,True);pipe._trigger(aim,1.3,True);self.assertFalse(pipe._firing)
        finally:pipe.stop()
    def test_mouse_button_mapping(self):
        q=QuartzKeys.__new__(QuartzKeys);q._state=1
        q._q=SimpleNamespace(CGEventSourceButtonState=lambda state,code:code in (3,4,5),CGEventSourceKeyState=lambda state,code:False)
        for key in ('mouse.back','mouse.forward','mouse.extra1'):self.assertTrue(q.pressed(key))
        self.assertFalse(q.pressed('mouse.left'))

class ConnectionTests(unittest.TestCase):
    def test_noop_handshake_closes_and_no_clicks(self):
        from tools.makcu_selftest import Sim
        sim=Sim()
        try:
            device,ms=connect_makcu({'port':sim.path,'baud':115200,'read_timeout_ms':30})
            device.close();self.assertIsNone(device.ser)
            self.assertEqual(sim.moves,[(0,0)]);self.assertEqual(sim.clicks,[]);self.assertGreaterEqual(ms,0)
        finally:sim.close()
    def test_glob_rejected_without_open(self):
        with patch.object(MakcuOutput,'open') as opened:
            with self.assertRaises(ValueError):connect_makcu({'port':'/dev/cu.usbmodem*'})
            opened.assert_not_called()
    def test_false_ack_rejected(self):
        from src.makcu_link import MakcuLink
        class Serial:
            data=bytearray(b'NOT_EXECUTED\r\n')
            timeout=0.002
            def write(self, x):return len(x)
            def read(self,n):return bytes([self.data.pop(0)]) if self.data else b''
            def reset_input_buffer(self):pass
        link=MakcuLink({'read_timeout_ms':10});link.identity_verified=True;link.ser=Serial()
        self.assertFalse(link._exchange('km.move(0,0)', expect_value=False)[0])
        self.assertGreaterEqual(link.errors,0)
    def test_connection_failure_closes_handle(self):
        with patch.object(MakcuOutput,'open'),patch('src.makcu_connection.verify_connection',side_effect=RuntimeError('timeout')),patch.object(MakcuOutput,'close') as closed:
            with self.assertRaises(RuntimeError):connect_makcu({'port':'/dev/fake'})
            closed.assert_called_once()

class BadOverrideTests(unittest.TestCase):
    """历史配置里出现越界参数时，流水线必须能起来（跳过那一项），而不是整个拒绝启动。"""

    def test_out_of_range_override_does_not_block_startup(self):
        from src.pipeline import AimPipeline
        cfg = cfg_fixture()
        cfg.set_path("game_overrides", {"delta_force": {
            "humanize.reaction_mu": 0.0,      # 直锁档曾把这个值写进配置
            "aim.fov_px": 9999.0,             # 明显越界
            "humanize.max_step_hip": 24.0,    # 正常值仍要生效
        }})
        pipe = AimPipeline(cfg)
        try:
            self.assertEqual(pipe.humanizer.max_step["hip"], 24.0)
            self.assertGreaterEqual(pipe.humanizer.mu, 0.0)
            self.assertLessEqual(pipe.selector.fov_px, 700)
        finally:
            pipe.keys.provider.close()
            pipe.output.close()


class UITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app=QApplication.instance() or QApplication([])
    def test_actual_keyboard_capture_and_mouse_list(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from src.binding_editor import RuleEditor
        from app_main import SLIDERS
        rule=new_rule(cfg_fixture());rule['key']='f'
        dialog=RuleEditor(rule,SLIDERS,input_backend='windows');dialog.show();self.app.processEvents()
        QTest.mouseClick(dialog.capture,Qt.LeftButton);QTest.keyClick(dialog.capture,Qt.Key_H)
        self.assertEqual(dialog.capture.key,'h')
        dialog.kind.setCurrentIndex(dialog.kind.findData('mouse'));dialog.mouse.setCurrentIndex(dialog.mouse.findData('mouse.extra1'))
        dialog.trigger.setChecked(True);dialog.parameters['aim.fov_px'].setValue(330);dialog.accept()
        self.assertEqual(dialog.rule['key'],'mouse.extra1');self.assertEqual(dialog.rule['action'],'aim_trigger')
        self.assertEqual(dialog.rule['parameters']['aim.fov_px'],330);dialog.close()
    def test_makcu_editor_only_offers_physical_mouse_keys(self):
        from src.binding_editor import RuleEditor, MAKCU_MOUSE_CHOICES
        from app_main import SLIDERS
        rule=new_rule(cfg_fixture());dialog=RuleEditor(rule,SLIDERS,input_backend='makcu');dialog.show();self.app.processEvents()
        offered=[dialog.mouse.itemData(i) for i in range(dialog.mouse.count())]
        self.assertEqual(offered,[key for _label,key in MAKCU_MOUSE_CHOICES])
        self.assertFalse(dialog.capture.isEnabled())
        self.assertEqual(dialog.kind.currentData(),'mouse')
        dialog.mouse.setCurrentIndex(dialog.mouse.findData('mouse.right'))
        dialog.accept()
        self.assertEqual(dialog.rule['key'],'mouse.right')
        dialog.close()

    def test_window_profiles_apply_sync_and_safe_stop(self):
        from app_main import MainWindow
        with tempfile.TemporaryDirectory() as td:
            cfg=cfg_fixture();cfg.path=Path(td)/'config.yaml';w=MainWindow(cfg,auto_start=False)
            w.profile_store=ProfileStore(Path(td)/'profiles.yaml')
            saved=copy.deepcopy(cfg);saved.set_parameter('aim.fov_px',280);saved.set_path('ads.force_zoom','scope4')
            w.profile_store.save_profile(saved,'测试');w.refresh_saved_profiles();w.chk_sim.setChecked(True)
            w.apply_saved_profile()
            self.assertEqual(w.sliders['aim.fov_px'][1].value(),280);self.assertEqual(w.cb_zoom.currentData(),'scope4')
            self.assertEqual(w.cb_output.currentData(),'null');self.assertFalse(w.chk_sim.isChecked());self.assertIsNone(w.pipe)
            self.assertEqual(load(cfg.path).get_parameter('aim.fov_px'),280)
            w.close()
    def test_binding_config_persists_and_game_isolation(self):
        from app_main import MainWindow
        with tempfile.TemporaryDirectory() as td:
            cfg=cfg_fixture();cfg.path=Path(td)/'config.yaml';w=MainWindow(cfg,auto_start=False)
            rule=new_rule(cfg);w._commit_bindings({'enable':True,'rules':[rule]})
            self.assertEqual(w.binding_table.rowCount(),1);self.assertTrue(w.chk_custom_bindings.isChecked())
            restored=load(cfg.path);self.assertEqual(game_bindings(restored)['rules'][0]['id'],rule['id'])
            restored.set_path('game.id','apex');self.assertEqual(game_bindings(restored)['rules'],[])
            w.close()
    def test_connection_worker_disconnect_cancels_and_cleans(self):
        from app_main import MainWindow
        from tools.makcu_selftest import Sim
        sim=Sim();w=MainWindow(cfg_fixture(),auto_start=False)
        try:
            w.cb_makcu_port.setEditText(sim.path);w.cb_makcu_baud.setCurrentIndex(w.cb_makcu_baud.findData(115200))
            w.connect_makcu();end=time.monotonic()+2
            while w._makcu_worker is not None and time.monotonic()<end:
                self.app.processEvents();time.sleep(.01)
            self.assertIsNone(w._makcu_worker);self.assertIsNotNone(w._makcu_device)
            w.disconnect_makcu();self.assertIsNone(w._makcu_device);self.assertEqual(w.cb_output.currentData(),'null')
            self.assertEqual(sim.moves,[(0,0)]);self.assertEqual(sim.clicks,[])
        finally:w.close();sim.close()
    def test_mock_cannot_drive_real_output(self):
        from app_main import MainWindow
        w=MainWindow(cfg_fixture(),auto_start=False)
        try:
            w._select_by_data(w.cb_output,'makcu');w.start_pipe(background=False)
            self.assertIsNone(w.pipe);self.assertIn('只允许无输出',w.status.text())
        finally:w.close()
