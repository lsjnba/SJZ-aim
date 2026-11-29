from __future__ import annotations
import json,os,tempfile,unittest,copy
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np,cv2,yaml
from src.games import ROOT
from src.config import load
from src.ads import AdsDetector
from src.pipeline import AimPipeline
from src import weapons
from src.detect import OnnxDetector
from src.model_catalog import import_model

def pipeline():
    cfg=load(ROOT/'configs/config.yaml')
    for key,value in [('capture.backend','mock'),('detect.backend','mock'),('output.backend','null'),('hotkey.backend','none')]:cfg.set_path(key,value)
    return AimPipeline(cfg)

class AuditTests(unittest.TestCase):
    def test_ads_reticle_survives_large_colored_body(self):
        image=np.full((160,160,3),(74,122,196),np.uint8)
        cv2.circle(image,(80,80),7,(245,245,245),1);cv2.circle(image,(80,80),1,(250,250,250),-1)
        d=AdsDetector()
        for i in range(4):result=d.update(image,1+i/120)
        self.assertTrue(result.ads);self.assertGreater(result.radial,4)
    def test_green_hip_dot_stays_hip(self):
        image=np.full((160,160,3),60,np.uint8);cv2.circle(image,(80,80),2,(20,230,20),-1)
        d=AdsDetector()
        for i in range(10):result=d.update(image,1+i/120)
        self.assertFalse(result.ads)
    def test_forced_zoom_is_per_instance(self):
        frame=np.zeros((80,80,3),np.uint8)
        a=AdsDetector(force_zoom='scope4');b=AdsDetector(force_zoom='hip')
        self.assertEqual(a.update(frame,1).zoom,'scope4');self.assertEqual(b.update(frame,1).zoom,'hip');self.assertEqual(a.update(frame,2).zoom,'scope4')
    def test_manual_override_survives_mode_switch(self):
        p=pipeline()
        try:
            p.set_parameter('aim.fov_px',123);p._apply_pending_parameters()
            weapons.apply_live(p,'rifle');self.assertEqual(p.selector.fov_px,123)
            weapons.apply_live(p,'sniper');self.assertEqual(p.selector.fov_px,123)
        finally:p.stop()
    def test_parameter_snapshot_is_owned_by_pipeline(self):
        p=pipeline()
        try:
            old=p.selector.fov_px;p.set_parameter('aim.fov_px',155)
            self.assertEqual(p.selector.fov_px,old);p._apply_pending_parameters();self.assertEqual(p.selector.fov_px,155)
            with self.assertRaises(ValueError):p.set_parameter('aim.fov_px',float('nan'))
        finally:p.stop()
    def test_game_parameters_save_and_isolate(self):
        with tempfile.TemporaryDirectory() as td:
            cfg=load(ROOT/'configs/config.yaml');cfg.set_parameter('aim.fov_px',123)
            cfg.set_path('game.id','apex');self.assertNotEqual(cfg.get_parameter('aim.fov_px'),123)
            cfg.set_parameter('aim.fov_px',333);path=cfg.save(Path(td)/'config.yaml');restored=load(path)
            self.assertEqual(restored.get_parameter('aim.fov_px'),333);restored.set_path('game.id','delta_force');self.assertEqual(restored.get_parameter('aim.fov_px'),123)
    def test_recoil_only_once_per_logical_shot(self):
        p=pipeline()
        try:
            p.cfg.set_path('recoil.enable',True);weapons.apply_live(p,'rifle');p._last_shot=1;p._shot_i=0
            with patch.object(p.output,'move_px',return_value=(0,1)) as move:
                for _ in range(10):p._apply_recoil((0,0),'hip')
                self.assertEqual(move.call_count,1);p._shot_i=1;p._apply_recoil((0,0),'hip');self.assertEqual(move.call_count,2)
        finally:p.stop()
    def test_trigger_lost_geometry_releases(self):
        p=pipeline()
        try:
            p.cfg.set_path('trigger.enable',True);weapons.apply_live(p,'rifle')
            on=SimpleNamespace(dist_px=0,err_px=0)
            p._trigger(on,1,True);p._trigger(on,1.02,True);self.assertFalse(p._firing)
            p._trigger(on,1.1,True);self.assertTrue(p._firing)
            p._trigger(SimpleNamespace(dist_px=100,err_px=100),1.11,True);self.assertFalse(p._firing);self.assertFalse(p.output._last_click)
        finally:p.stop()
    def test_resolution_updates_center_scale(self):
        p=pipeline()
        try:p.step(np.zeros((480,640,3),np.uint8));self.assertEqual(p.shape,(480,640));self.assertEqual(p.sens.width,640)
        finally:p.stop()
    def test_mock_capture_small_resolution(self):
        from src.capture import MockScene
        for w,h in [(320,180),(640,480),(1920,1080)]:
            scene=MockScene({'width':w,'height':h});scene.step(.1)
            self.assertEqual(scene.render().shape,(h,w,3))
            self.assertTrue(all(0<t.cx<w and 0<t.cy<h for t in scene.targets))
        with self.assertRaises(ValueError):MockScene({'width':0})
    def test_snapshot_uses_frozen_zoom(self):
        from src.pipeline import StepResult
        from src.ads import ZoomState
        p=pipeline()
        try:
            result=StepResult(zoom_state=ZoomState(zoom='ads',ads=True,conf=.9))
            p._zoom_state=ZoomState(zoom='hip',ads=False)
            snapshot=p.snapshot(result)
            self.assertEqual(snapshot['zoom'],'ads');self.assertTrue(snapshot['ads'])
        finally:p.stop()
    def test_prepare_never_starts_output_loop(self):
        p=pipeline()
        try:
            p.prepare();self.assertTrue(p._prepared);self.assertIsNone(p._thread);self.assertIsNone(p._watchdog_thread)
        finally:p.stop()
    def test_rectangular_letterbox_and_stretch_coordinates(self):
        d=OnnxDetector.__new__(OnnxDetector);d.input_hw=(320,640);d.size=640;d.letterbox=True
        blob,ratio,pad=d._preprocess(np.zeros((1080,1920,3),np.uint8));self.assertEqual(blob.shape,(1,3,320,640))
        d.letterbox=False;blob,ratio,pad=d._preprocess(np.zeros((1080,1920,3),np.uint8));self.assertEqual(ratio,(640/1920,320/1080))
        d.conf=.3;d.nc=1;d.classes=set();d.exclude=set();d.layout_hint='e2e';d._layout='e2e';d.e2e_order='xyxy_conf_cls';d.merge_iou=.6
        out=np.array([[[0,0,640,320,.9,0]]],np.float32);box=d._post(out,ratio,pad)[0];self.assertAlmostEqual(box.x2,1920);self.assertAlmostEqual(box.y2,1080)
    def test_corrupt_config_rejected_not_overwritten(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'c.yaml';path.write_text('capture: 7\n')
            with self.assertRaises(ValueError):load(path)
            self.assertEqual(path.read_text(),'capture: 7\n')
            path.write_text('ui:\n  preview_fps: 0\n')
            with self.assertRaises(ValueError):load(path)
    def test_seeded_metadata_missing_binary_is_restored(self):
        info={'input_hw':[640,640],'output_shape':[1,5,8400],'layout':'yolo','head':'v8','names':{0:'body'},'nc':1}
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'models').mkdir();reg=root/'models/registry.yaml';reg.write_text('models: []\n');src=root/'fixture.onnx';src.write_bytes(b'fixture')
            with patch('src.model_catalog.probe',return_value=info):
                first=import_model(src,'apex',registry=reg);doc=yaml.safe_load(reg.read_text());target=root/doc['models'][0]['file'];target.unlink()
                second=import_model(src,'apex',registry=reg)
            self.assertTrue(second['restored_missing_file']);self.assertEqual(target.read_bytes(),src.read_bytes())
    def test_runtime_task_dispatch_does_not_recurse_gui(self):
        from src.runtime import task_command
        with patch('src.runtime.is_frozen',return_value=True):
            program,args=task_command('model-catalog',['list']);self.assertEqual(args,['--task','model-catalog','list'])
    def test_bootstrap_is_writable_and_preserves_user_config(self):
        from src.runtime import initialize_data
        with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,{'VISION_DATA_DIR':td}):
            root=initialize_data();cfg=root/'configs/config.yaml';before=cfg.read_text();self.assertIn('mock',before)
            cfg.write_text(before+'\n# user marker\n');initialize_data();self.assertIn('# user marker',cfg.read_text())
            doc=yaml.safe_load((root/'models/registry.yaml').read_text());self.assertFalse(any(row['available'] for row in doc['models']))

if __name__=='__main__':unittest.main()
