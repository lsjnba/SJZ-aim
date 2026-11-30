import copy,json,socket,tempfile,time,unittest,zipfile,hashlib,hmac
from pathlib import Path
from src.windows_input import RemoteKeys,packet,acquire_remote,export_pairing
from src.humanize import curve_progress,Humanizer,CURVE_CHOICES
from src.profiles import ProfileStore
from src.bindings import new_rule,game_bindings
from src.keys import HoldState
from src.config import load
from src.games import ROOT
from src.pipeline import AimPipeline
import numpy as np
TOKEN="a"*64;SESSION="b"*32

def cfg_fixture():
    cfg=load(ROOT/'configs/config.yaml')
    for k,v in [('capture.backend','mock'),('detect.backend','mock'),('output.backend','null'),('hotkey.backend','none')]:cfg.set_path(k,v)
    return cfg

class RemoteTests(unittest.TestCase):
    def server(self):return RemoteKeys({'bind':'127.0.0.1','port':0,'token':TOKEN,'stale_ms':80})
    def test_authenticated_udp_and_expiry_release(self):
        receiver=self.server();sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        try:
            sender.sendto(packet(TOKEN,SESSION,1,['f','mouse.forward']),('127.0.0.1',receiver.port))
            for _ in range(50):
                if receiver.pressed('f'):break
                time.sleep(.002)
            self.assertTrue(receiver.pressed('f'));self.assertTrue(receiver.pressed('mouse.forward'))
            self.assertTrue(receiver.snapshot()['connected']);time.sleep(.1)
            self.assertFalse(receiver.pressed('f'));self.assertFalse(receiver.snapshot()['connected'])
        finally:receiver.close();sender.close()
    def test_wrong_token_replay_bad_time_unknown_keys_and_oversize(self):
        r=self.server()
        try:
            self.assertFalse(r.ingest(packet('c'*64,SESSION,1,['f'])))
            good=packet(TOKEN,SESSION,1,['f']);self.assertTrue(r.ingest(good));self.assertFalse(r.ingest(good))
            self.assertFalse(r.ingest(packet(TOKEN,SESSION,2,['f'],int(time.time()*1000)-6000)))
            self.assertFalse(r.ingest(packet(TOKEN,SESSION,3,['mouse.extra1'])))
            self.assertFalse(r.ingest(b'x'*5000));self.assertEqual(r.snapshot()['accepted'],1)
        finally:r.close()
    def test_keyup_empty_frame_and_session_lock(self):
        r=self.server()
        try:
            self.assertTrue(r.ingest(packet(TOKEN,SESSION,1,['f'])))
            self.assertFalse(r.ingest(packet(TOKEN,'c'*32,1,['g'])))
            self.assertTrue(r.ingest(packet(TOKEN,SESSION,2,[])));self.assertFalse(r.pressed('f'))
        finally:r.close()
    def test_shared_listener_lifetime(self):
        cfg={'bind':'127.0.0.1','port':0,'token':TOKEN,'stale_ms':80}
        a=acquire_remote(cfg);b=acquire_remote(cfg);server=a.server
        self.assertIs(a.server,b.server);a.close();self.assertFalse(server._stop.is_set())
        b.close();self.assertTrue(server._stop.is_set());a.close()
    def test_windows_source_never_falls_back_to_mac(self):
        from src.keys import build
        with self.assertRaises(ValueError):build({'backend':'windows','remote':{'token':''}})
    def test_wire_signature_matches_independent_contract(self):
        doc=json.loads(packet(TOKEN,SESSION,7,['mouse.forward','f'],1234))
        body=(SESSION+'\n7\n1234\nf,mouse.forward').encode('ascii')
        self.assertEqual(doc['mac'],hmac.new(TOKEN.encode(),body,hashlib.sha256).hexdigest())
    def test_pairing_zip_actual_files_and_secret_not_in_script(self):
        with tempfile.TemporaryDirectory() as td:
            f=export_pairing(Path(td)/'bridge.zip','192.168.1.10',{'token':TOKEN,'port':39741})
            with zipfile.ZipFile(f) as z:
                self.assertIsNone(z.testzip());doc=json.loads(z.read('连接配置.json'));self.assertEqual(doc['token'],TOKEN)
                script=z.read('Windows输入桥.ps1').decode('utf-8-sig')
                self.assertNotIn(TOKEN,script);self.assertIn('GetAsyncKeyState',script);self.assertIn('HMACSHA256',script)
                self.assertNotIn('ExecutionPolicy Bypass',z.read('启动Windows输入桥.cmd').decode('utf-8'))
            self.assertEqual(f.stat().st_mode&0o777,0o600)
    def test_remote_keys_drive_independent_rules_and_expire(self):
        cfg=cfg_fixture();rule=new_rule(cfg);rule['key']='f';rule['parameters']['aim.fov_px']=190
        trig=new_rule(cfg);trig.update(key='mouse.forward',action='trigger');trig['trigger']['enable']=True
        cfg.set_path('bindings.games.delta_force',{'enable':True,'rules':[rule,trig]})
        cfg.set_path('hotkey.backend','windows');cfg.set_path('hotkey.remote',{'bind':'127.0.0.1','port':0,'token':TOKEN,'stale_ms':80})
        p=AimPipeline(cfg)
        try:
            p.keys.provider.server.ingest(packet(TOKEN,SESSION,1,['f','mouse.forward']))
            p.step(np.zeros((1080,1920,3),np.uint8),1)
            self.assertEqual(p.selector.fov_px,190);self.assertTrue(p.keys.aim_down);self.assertTrue(p.keys.trigger_down)
            time.sleep(.1);self.assertIsNone(p.keys.active_mode())
        finally:p.stop()

class CurveTests(unittest.TestCase):
    def test_all_curves_endpoints_monotonic_bounded(self):
        for key,_ in CURVE_CHOICES:
            values=[curve_progress(i/200,key) for i in range(201)]
            self.assertEqual(values[0],0);self.assertEqual(values[-1],1)
            self.assertTrue(all(0<=x<=1 for x in values));self.assertTrue(all(a<=b+1e-12 for a,b in zip(values,values[1:])))
            self.assertEqual(curve_progress(.3,key,0),.3)
    def test_minimum_jerk_endpoint_derivatives(self):
        eps=1e-5
        for end in (0,1):
            derivative=(curve_progress(min(1,end+eps))-curve_progress(max(0,end-eps)))/eps
            self.assertLess(abs(derivative),1e-6)
        self.assertAlmostEqual(curve_progress(.5),.5)
    def test_finite_outputs_step_limits_and_duration(self):
        for key,_ in CURVE_CHOICES:
            h=Humanizer({'curve':{'kind':key,'strength':1,'duration_scale':1.5}})
            for i in range(240):
                cmd=h.step(200,50,1+i/120,'hip',1)
                self.assertTrue(np.isfinite(cmd.dx_px));self.assertTrue(np.isfinite(cmd.dy_px))
                self.assertLessEqual(np.hypot(cmd.dx_px,cmd.dy_px),h.max_step['hip']+1e-7)
    def test_invalid_curves_rejected(self):
        for kind,strength in [('bad',1),('min_jerk',float('nan')),('cosine',2)]:
            with self.assertRaises(ValueError):curve_progress(.5,kind,strength)
        with self.assertRaises(ValueError):Humanizer({'curve':{'duration_scale':float('inf')}})
    def test_curve_parameters_live_rule_and_scheme_reload(self):
        cfg=cfg_fixture();r=new_rule(cfg);r['key']='f';r['parameters'].update({'humanize.curve.kind':'cosine','humanize.curve.strength':.7,'humanize.curve.duration_scale':1.4})
        cfg.set_path('bindings.games.delta_force',{'enable':True,'rules':[r]})
        p=AimPipeline(cfg)
        class Keys:
            def pressed(self,key):return key=='f'
            def close(self):pass
        p.keys.provider=Keys()
        try:
            p.step(np.zeros((1080,1920,3),np.uint8),1)
            self.assertEqual(p.humanizer.curve_kind,'cosine');self.assertEqual(p.humanizer.curve_duration_scale,1.4)
        finally:p.stop()
        cfg.set_parameter('humanize.curve.kind','smoothstep')
        with tempfile.TemporaryDirectory() as td:
            store=ProfileStore(Path(td)/'profiles.yaml');store.save_profile(cfg,'曲线方案')
            cfg.set_parameter('humanize.curve.kind','min_jerk');restored=store.apply(cfg,'曲线方案')
            self.assertEqual(restored.get_parameter('humanize.curve.kind'),'smoothstep')
            self.assertEqual(game_bindings(restored)['rules'][0]['parameters']['humanize.curve.kind'],'cosine')
    def test_legacy_scheme_upgrades_curve_fields(self):
        with tempfile.TemporaryDirectory() as td:
            import yaml
            cfg=cfg_fixture();store=ProfileStore(Path(td)/'profiles.yaml');store.save_profile(cfg,'旧版')
            doc=yaml.safe_load(store.path.read_text());params=doc['games']['delta_force']['旧版']['snapshot']['parameters']
            for key in list(params):
                if key.startswith('humanize.curve.'):del params[key]
            store.path.write_text(yaml.safe_dump(doc,allow_unicode=True));self.assertEqual(store.apply(cfg,'旧版').get_parameter('humanize.curve.kind'),'min_jerk')

class RemoteUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app=QApplication.instance() or QApplication([])
    def test_keyboard_capture_from_windows_provider_not_mac(self):
        from src.binding_editor import KeyCaptureButton
        from PySide6.QtGui import QKeyEvent
        from PySide6.QtCore import Qt,QEvent
        r=RemoteKeys({'bind':'127.0.0.1','port':0,'token':TOKEN,'stale_ms':250})
        button=KeyCaptureButton('f',input_provider=r)
        try:
            button.begin();button.keyPressEvent(QKeyEvent(QEvent.KeyPress,Qt.Key_G,Qt.NoModifier,'g'))
            self.assertEqual(button.key,'f');self.assertTrue(button.waiting)
            r.ingest(packet(TOKEN,SESSION,1,['h']));button._poll_remote();self.assertEqual(button.key,'h');self.assertFalse(button.waiting)
        finally:button.close();r.close()
    def test_curve_controls_config_and_preview(self):
        from app_main import MainWindow
        with tempfile.TemporaryDirectory() as td:
            cfg=cfg_fixture();cfg.path=Path(td)/'config.yaml';w=MainWindow(cfg,auto_start=False)
            w.cb_curve.setCurrentIndex(w.cb_curve.findData('cosine'));w.curve_strength.setValue(.6)
            self.assertEqual(cfg.get_parameter('humanize.curve.kind'),'cosine');self.assertEqual(cfg.get_parameter('humanize.curve.strength'),.6)
            self.assertEqual(w.curve_preview.kind,'cosine');w.close()


class OverlayFovTests(unittest.TestCase):
    def test_fov_circle_follows_live_hud_value(self):
        """预览里的搜索圈必须画当前生效值，不是出厂默认值。"""
        import numpy as np
        from src.overlay import draw_debug
        from src.config import Config

        cfg = Config({"aim": {"fov_px": 300}, "hud": {"show_fov": True}})

        def ring_pixels(fov):
            img = np.zeros((720, 1280, 3), np.uint8)
            out = draw_debug(img, hud={"fov_px": fov}, cfg=cfg, scale=1.0)
            gray = out[:, :, 0]
            h, w = gray.shape
            cx, cy = w // 2, h // 2
            ring = ((np.abs(np.arange(w) - cx)[None, :] ** 2 +
                     (np.abs(np.arange(h) - cy)[:, None]) ** 2) ** 0.5).astype(int)
            return int((gray[ring == int(fov)] > 0).sum())

        self.assertGreater(ring_pixels(420), 0)
        self.assertGreater(ring_pixels(180), 0)


class RecoilHoldTests(unittest.TestCase):
    """后坐力补偿：只有"按住且开了开关且规则允许"才下压，松手立刻归零。"""

    def _pipe(self, enabled=True):
        from src.pipeline import AimPipeline
        cfg = cfg_fixture()
        cfg.set_path("recoil.enable", enabled)
        cfg.set_path("recoil.down_px_per_s", 120.0)
        cfg.set_path("recoil.ramp_ms", 150)
        cfg.set_path("recoil.max_px_per_s", 220.0)
        pipe = AimPipeline(cfg)
        pipe.mode_cfg = {"recoil": True}
        class PhysicalPair:
            down = {"mouse.left", "mouse.forward"}
            def pressed(self, key): return key in self.down
            def close(self): pass
        pipe.keys.provider = PhysicalPair()
        pipe.keys.paused = False
        return pipe

    def test_pull_only_while_held(self):
        pipe = self._pipe()
        try:
            pipe.keys.sim_hold = True
            pipe.keys.sim_mode = "rifle"
            pipe._recoil_last_ts = 10.0
            dx, dy = pipe._recoil_hold(10.016, True)
            self.assertGreater(dy, 0.0)          # 往下压
            self.assertEqual(dx, 0.0)
            pipe.keys.sim_hold = False
            pipe.keys.provider.down = set()  # 物理组合松开；不依赖界面模拟开关。
            self.assertEqual(pipe._recoil_hold(10.032, True), (0.0, 0.0))
        finally:
            pipe.keys.provider.close()
            pipe.output.close()

    def test_switch_off_means_no_pull(self):
        pipe = self._pipe(enabled=False)
        try:
            pipe.keys.sim_hold = True
            pipe.keys.sim_mode = "rifle"
            pipe._recoil_last_ts = 20.0
            self.assertEqual(pipe._recoil_hold(20.016, True), (0.0, 0.0))
        finally:
            pipe.keys.provider.close()
            pipe.output.close()

    def test_ramp_and_cap(self):
        pipe = self._pipe()
        try:
            pipe.keys.sim_hold = True
            pipe.keys.sim_mode = "rifle"
            pipe._recoil_since = 0.0
            pipe._recoil_last_ts = 30.0
            first = pipe._recoil_hold(30.01, True)[1]
            pipe._recoil_last_ts = 30.5
            later = pipe._recoil_hold(30.51, True)[1]
            self.assertGreater(later, first)     # 有爬升
            self.assertLessEqual(later / 0.01 + 1e-6, 220.0 + 1e-6)  # 不超上限
        finally:
            pipe.keys.provider.close()
            pipe.output.close()
