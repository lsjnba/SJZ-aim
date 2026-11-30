import os,sys,time,unittest
from pathlib import Path
import numpy as np
from src.config import load
from src.pipeline import AimPipeline
from src.bindings import default_mouse_rule
class Keys:
    def __init__(self):self.down=set()
    def pressed(self,key):return key in self.down
    def close(self):pass
class RecoilRegression(unittest.TestCase):
    def make(self):
        cfg=load(Path('configs/config.yaml'))
        for p,v in [('capture.backend','mock'),('detect.backend','mock'),('output.backend','null'),('hotkey.backend','none'),('trigger.enable',False),('recoil.enable',True),('recoil.down_px_per_s',120.),('recoil.ramp_ms',0)]:cfg.set_path(p,v)
        rule=default_mouse_rule(cfg);rule['recoil']=True;cfg.set_path('bindings.games.delta_force',{'enable':True,'rules':[rule]})
        p=AimPipeline(cfg);p.keys.provider=Keys();p.keys.provider.down={'mouse.left','mouse.forward'};p.mode_cfg={'recoil':True};p.detector.detect=lambda image:[];return p
    def test_no_target_pair_still_compensates(self):
        p=self.make();t=time.perf_counter();counts=[]
        try:
            for i in range(4):
                r=p.step(np.zeros((1080,1920,3),np.uint8),t+(i+1)/60);self.assertIsNone(r.aim);counts.append(r.counts[1])
            self.assertGreater(sum(counts),0);self.assertEqual(p.output.stats.clicks,0)
        finally:p.stop()
    def test_left_only_never_compensates(self):
        p=self.make();p.keys.provider.down={'mouse.left'};p._recoil_last_ts=10.
        try:self.assertEqual(p._recoil_hold(10.016,True),(0.,0.))
        finally:p.stop()
    def test_releasing_forward_stops_even_while_left_is_held(self):
        p=self.make();p._recoil_last_ts=10.
        try:
            self.assertGreater(p._recoil_hold(10.016,True)[1],0.)
            p.keys.provider.down={'mouse.left'};self.assertEqual(p._recoil_hold(10.032,True),(0.,0.))
        finally:p.stop()
    def test_simulated_hold_cannot_enable_recoil(self):
        p=self.make();p.keys.provider.down=set();p.keys.sim_hold=True;p._recoil_last_ts=10.
        try:self.assertEqual(p._recoil_hold(10.016,True),(0.,0.))
        finally:p.stop()
class PermissionTests(RecoilRegression):
    # Inherit the four full-path checks and add safety, rate and scheme coverage.
    def test_forward_only_and_paused_fault_or_stop_never_compensate(self):
        for condition in ('forward_only','paused','fault','stop','output_fault'):
            p=self.make();p._recoil_last_ts=10.
            try:
                if condition=='forward_only':p.keys.provider.down={'mouse.forward'}
                elif condition=='paused':p.keys.paused=True
                elif condition=='fault':p._fault='fault'
                elif condition=='stop':p._stop.set()
                else:p.output.faulted=True
                self.assertEqual(p._recoil_hold(10.016,True),(0.,0.),condition)
            finally:p.stop()
    def test_disable_inhibits_immediately_before_queue_is_consumed(self):
        p=self.make();p._recoil_last_ts=10.
        try:
            self.assertGreater(p._recoil_hold(10.016,True)[1],0)
            p.set_recoil_parameter('enable',False)
            self.assertEqual(p._recoil_hold(10.032,True),(0.,0.))
        finally:p.stop()
    def test_strength_zero_live_update_and_no_resume_debt(self):
        p=self.make();p._recoil_last_ts=10.
        try:
            p.set_recoil_parameter('down_px_per_s',0.);p._apply_pending_parameters()
            self.assertEqual(p._recoil_hold(10.016,True),(0.,0.))
            p.set_recoil_parameter('down_px_per_s',120.);p._apply_pending_parameters()
            self.assertLessEqual(p._recoil_hold(30.,True)[1],2.00001)
            p.keys.provider.down=set();p._recoil_hold(30.016,True)
            p.keys.provider.down={'mouse.left','mouse.forward'}
            self.assertLessEqual(p._recoil_hold(50.,True)[1],2.00001)
        finally:p.stop()
    def test_no_rule_and_no_detection_still_allows_explicit_pair(self):
        p=self.make();p.keys.custom={'enable':True,'rules':[]};t=time.perf_counter()
        try:
            r=p.step(np.zeros((1080,1920,3),np.uint8),t)
            self.assertFalse(r.armed);self.assertIsNone(r.aim);self.assertGreater(r.counts[1],0)
        finally:p.stop()
    def test_stale_frame_refuses_downward_output(self):
        p=self.make()
        try:
            r=p.step(np.zeros((1080,1920,3),np.uint8),time.perf_counter()-1.)
            self.assertEqual(r.counts,(0,0));self.assertEqual(p.output.stats.moves,0)
        finally:p.stop()
    def test_pattern_path_not_called_by_runtime(self):
        from unittest.mock import patch
        p=self.make()
        try:
            with patch.object(p,'_apply_recoil',side_effect=AssertionError('double compensation')):
                p.step(np.zeros((1080,1920,3),np.uint8),time.perf_counter())
        finally:p.stop()
    def test_invalid_settings_and_forward_switch_conflicts_rejected(self):
        p=self.make()
        try:
            for key,value in [('down_px_per_s',float('nan')),('down_px_per_s',-1.),('down_px_per_s',221.),('ramp_ms',1001.),('enable','yes')]:
                with self.assertRaises(ValueError):p.set_recoil_parameter(key,value)
            p.cfg.set_path('input.trigger_key','mouse.forward')
            with self.assertRaises(ValueError):p.set_recoil_parameter('enable',True)
            self.assertEqual(p._recoil_hold(10.016,True),(0.,0.))
        finally:p.stop()
    def test_60_and_120hz_same_rate_does_not_double_strength(self):
        amounts=[]
        for fps in (60,120):
            p=self.make();p._recoil_last_ts=10.
            try:amounts.append(sum(p._recoil_hold(10.+(i+1)/fps,True)[1] for i in range(fps)))
            finally:p.stop()
        self.assertAlmostEqual(amounts[0],120.,places=5);self.assertAlmostEqual(amounts[1],120.,places=5)
    def test_recent_physical_bits_only_and_forward_is_fast_polled(self):
        import threading
        from unittest.mock import patch
        from src.keys import MakcuKeys
        with patch.object(MakcuKeys,'_start'):k=MakcuKeys(None)
        k._priority=('left','ms2');now=time.perf_counter();k._ok=True;k._last_ok=now
        for name in k.names:k._values[name]=1;k._stamp[name]=now
        self.assertTrue(k.pressed_recent('mouse.forward'))
        k._values['ms2']=2;self.assertFalse(k.pressed_recent('mouse.forward'))
        k._values['ms2']=1;k._stamp['ms2']=now-.1;self.assertFalse(k.pressed_recent('mouse.forward'))
        for i in range(3):self.assertEqual(len(k._poll_names(i)),3);self.assertIn('ms2',k._poll_names(i))
    def test_threaded_no_rule_no_target_continues_then_release_stops(self):
        p=self.make();p.keys.custom={'enable':True,'rules':[]};p.output.open()
        try:
            p.start();time.sleep(.16)
            self.assertGreater(p.output.stats.moves,0)
            self.assertIsNone(p.read_result().aim)
            p.keys.provider.down={'mouse.left'}
            time.sleep(.06);after=p.output.stats.moves
            time.sleep(.08);self.assertEqual(p.output.stats.moves,after)
        finally:p.stop()

    def test_named_gun_schemes_keep_independent_recoil(self):
        import tempfile
        from src.profiles import ProfileStore
        p=self.make()
        try:
            with tempfile.TemporaryDirectory() as td:
                store=ProfileStore(Path(td)/'profiles.yaml');cfg=p.cfg
                cfg.set_path('recoil.down_px_per_s',60.);store.save_profile(cfg,'步枪A')
                cfg.set_path('recoil.down_px_per_s',180.);store.save_profile(cfg,'步枪B')
                a=store.apply(cfg,'步枪A');b=store.apply(cfg,'步枪B')
                self.assertEqual(a.get_path('recoil.down_px_per_s'),60.)
                self.assertEqual(b.get_path('recoil.down_px_per_s'),180.)
                self.assertEqual(a.get_path('output.backend'),'null')
        finally:p.stop()

class RecoilUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app=QApplication.instance() or QApplication([])
    def test_controls_live_save_and_profile_restore(self):
        import tempfile
        from app_main import MainWindow
        from src.profiles import ProfileStore
        with tempfile.TemporaryDirectory() as td:
            cfg=load(Path('configs/config.yaml'));cfg.path=Path(td)/'config.yaml'
            for k,v in [('capture.backend','mock'),('detect.backend','mock'),('hotkey.backend','none'),('output.backend','null')]:cfg.set_path(k,v)
            w=MainWindow(cfg,auto_start=False);w.profile_store=ProfileStore(Path(td)/'profiles.yaml')
            try:
                self.assertIn('后坐补偿',[w.aim_tabs.tabText(i) for i in range(w.aim_tabs.count())])
                self.assertTrue(w.recoil_tab.isAncestorOf(w.chk_recoil))
                w.recoil_rate.setValue(75.);w.recoil_ramp.setValue(200.);w.chk_recoil.setChecked(True)
                restored=load(cfg.path);self.assertEqual(restored.get_path('recoil.down_px_per_s'),75.)
                self.assertEqual(restored.get_path('recoil.ramp_ms'),200.)
                self.assertTrue(restored.get_path('recoil.enable'))
                w.profile_store.save_profile(w.cfg,'枪A');w.recoil_rate.setValue(160.)
                w.refresh_saved_profiles('枪A');w.apply_saved_profile()
                self.assertEqual(w.recoil_rate.value(),75.);self.assertEqual(w.recoil_ramp.value(),200.)
                self.assertIsNone(w.pipe);self.assertEqual(w.cb_output.currentData(),'null')
                w.recoil_rate_slider.setValue(900);self.assertEqual(w.recoil_rate.value(),90.)
                w.recoil_status.setText('补偿中');w.stop_pipe();self.assertIn('停止',w.recoil_status.text())
            finally:w.close()

if __name__=='__main__':unittest.main(verbosity=2)
