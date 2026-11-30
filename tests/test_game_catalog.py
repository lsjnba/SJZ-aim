from __future__ import annotations
import copy,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import yaml
from src.games import ROOT,get_game,load_games
from src.models import Registry,load,resolve_detect_cfg
from src.model_catalog import apply_roles,import_model,confirm_roles
from src.config import load as config_load
from src.pipeline import AimPipeline
from src.output import AimOutput,OutputBase
from src.sens import Sensitivity
from src import weapons

class CatalogTests(unittest.TestCase):
    def test_five_games(self):
        self.assertEqual([g.id for g in load_games()],['delta_force','apex','overwatch','arena_breakout','cs2'])
        with self.assertRaises(ValueError):get_game('../escape')
    def test_all_legacy_delta(self):
        reg=load(ROOT/'models/registry.yaml')
        legacy=[m for m in reg.models if m.id in [f'{i:02}' for i in range(1,13)]]
        self.assertEqual(len(legacy),12)
        self.assertTrue(all(m.game_id=='delta_force' for m in legacy))
        self.assertTrue(all(not m.archived for m in reg.for_game('delta_force')))
        self.assertEqual(Registry({'models':[{'id':'old','name':'legacy','file':'x'}]}).models[0].game_id,'delta_force')
    def test_no_cross_game_fallback(self):
        cfg=config_load(ROOT/'configs/config.yaml')['detect']
        with self.assertRaisesRegex(ValueError,'跨游戏'):resolve_detect_cfg(cfg,'apex')
        with self.assertRaisesRegex(ValueError,'未绑定'):resolve_detect_cfg({**cfg,'model_id':''},'apex')
        dcfg,model=resolve_detect_cfg({**cfg,'backend':'mock'},'apex');self.assertIsNone(model)
    def test_exact_id_precedes_rank_and_ambiguous_rank_fails(self):
        reg=Registry({'models':[{'id':'delta:abc','rank':1,'name':'d','file':'d','game_id':'delta_force'}, {'id':'apex:abc','rank':1,'name':'a','file':'a','game_id':'apex'}]})
        self.assertEqual(reg.get('apex:abc').game_id,'apex')
        self.assertEqual(reg.get('1',game_id='apex').id,'apex:abc')
        with self.assertRaises(ValueError):reg.get('1')
    def entry(self):
        return {'names_meta':{0:'body',1:'friend'},'layout':'yolo','class_table':[]}
    def test_roles_must_be_complete_and_explicit(self):
        for roles in [{0:'enemy'},{0:'enemy',1:'unknown'},{0:'enemy',1:'wrong'},{0:'head',1:'teammate'},{0:'enemy',1:'teammate',2:'bot'}]:
            with self.subTest(roles=roles),self.assertRaises(ValueError):apply_roles(self.entry(),roles)
        ready=apply_roles(self.entry(),{0:'enemy',1:'teammate'})
        self.assertEqual(ready['classes'],[0]);self.assertEqual(ready['exclude_classes'],[1])
    def test_e2e_requires_order_confirmation(self):
        entry=self.entry();entry['layout']='e2e'
        with self.assertRaisesRegex(ValueError,'端到端'):apply_roles(entry,{0:'enemy',1:'teammate'})
        self.assertEqual(apply_roles(entry,{0:'enemy',1:'teammate'},confirm_e2e=True)['validation_status'],'ready')
    def test_import_atomic_duplicate_and_pending_mapping(self):
        info={'input_hw':[640,640],'output_shape':[1,6,8400],'layout':'yolo','head':'v8','names':{0:'body',1:'friend'},'nc':2}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'models').mkdir();reg=root/'models/registry.yaml';reg.write_text('models: []\n');source=root/'test.onnx';source.write_bytes(b'metadata-probe-fixture-not-a-real-onnx')
            with patch('src.model_catalog.probe',return_value=info):
                result=import_model(source,'apex',registry=reg);second=import_model(source,'apex',registry=reg)
            self.assertEqual(result['status'],'needs_mapping');self.assertTrue(second['duplicate']);self.assertEqual(len(load(reg).models),1)
            self.assertEqual(source.read_bytes(),(root/load(reg).models[0].file).read_bytes())
            with self.assertRaisesRegex(ValueError,'尚未确认'):resolve_detect_cfg({'backend':'onnx','registry':str(reg),'model_id':result['id']},'apex')
            confirm_roles(result['id'],'apex',{0:'enemy',1:'teammate'},registry=reg)
            cfg,entry=resolve_detect_cfg({'backend':'onnx','registry':str(reg),'model_id':result['id']},'apex')
            self.assertEqual(cfg['classes'],[0]);self.assertEqual(entry.game_id,'apex');self.assertTrue(Path(cfg['onnx']['path']).is_absolute())
    def test_pt_rejected_without_loading_torch(self):
        from src.model_catalog import probe
        with self.assertRaisesRegex(ValueError,'只接受 ONNX'):probe(Path('test.pt'))
    def test_model_roles_survive_weapon_change(self):
        cfg=config_load(ROOT/'configs/config.yaml');cfg.set_path('capture.backend','mock');cfg.set_path('detect.backend','mock');cfg.set_path('hotkey.backend','none');cfg.set_path('output.backend','null')
        p=AimPipeline(cfg)
        try:
            model=load(ROOT/'models/registry.yaml').get('12');p.model=model;p.dcfg['classes']=model.classes
            weapons.apply_live(p,'sniper');self.assertEqual(p.classes,[0,3,9]);self.assertIn(8,p.exclude)
            weapons.apply_live(p,'rifle');self.assertEqual(p.classes,[0])
        finally:p.stop()

class SafetyTests(unittest.TestCase):
    def make(self):
        cfg=config_load(ROOT/'configs/config.yaml')
        for k,v in [('capture.backend','mock'),('detect.backend','mock'),('hotkey.backend','none'),('output.backend','null')]:cfg.set_path(k,v)
        return AimPipeline(cfg)
    def test_global_off_prevents_trigger_and_recoil(self):
        p=self.make()
        try:
            p.cfg.set_path('trigger.enable',False);p.cfg.set_path('recoil.enable',False);weapons.apply_live(p,'rifle')
            aim=SimpleNamespace(dist_px=0,err_px=0);p._trigger(aim,1,True);p._trigger(aim,1.1,True);self.assertFalse(p._firing)
            with patch.object(p.output,'move_px') as move:p._apply_recoil((0,0),'hip');move.assert_not_called()
        finally:p.stop()
    def test_failed_output_not_reported_as_success(self):
        class Reject(OutputBase):
            def __init__(self):super().__init__();self.calls=[]
            def move(self,x,y):self.calls.append((x,y));return False
            def click(self,down):self.calls.append(down);return False
        out=AimOutput({},Sensitivity({}));out.backend=Reject()
        self.assertEqual(out.move_px(10,0),(0,0));self.assertEqual(out.sent_px,(0,0));self.assertEqual(out.out_x,0)
        # 单次失败不再立即判死（会自愈），但绝不能算成功；连续失败到阈值才停
        self.assertFalse(out.faulted)
        for _ in range(out.fail_limit-1):out.move_px(10,0)
        self.assertTrue(out.faulted)
        out.click(True);out.click(True);self.assertEqual(out.backend.calls.count(True),0);self.assertFalse(out._last_click)
        out.click(False);out.click(False);self.assertEqual(out.backend.calls.count(False),2)
    def test_watchdog_release_without_frames(self):
        import threading,time
        p=self.make();p.stale_timeout_s=.03;p.keys.sim_hold=True;p.output.click(True);p._firing=True
        try:
            thread=threading.Thread(target=p._watchdog);thread.start();time.sleep(.1);p._stop.set();thread.join(1)
            self.assertTrue(p.keys.paused);self.assertFalse(p._firing);self.assertFalse(p.output._last_click);self.assertIn('断流',p._fault)
        finally:p.stop()
    def test_watchdog_polls_pause_key_without_frames(self):
        import threading,time
        p=self.make()
        pause=p.keys.pause_key
        class PressPause:
            def pressed(self,key):return key==pause
            def close(self):pass
        p.keys.provider=PressPause();p.stale_timeout_s=10;p.keys.sim_hold=True;p.output.click(True);p._firing=True
        try:
            # 总开关改成"长按 0.55 秒"才切换，所以要按住足够久
            thread=threading.Thread(target=p._watchdog);thread.start();time.sleep(1.0);p._stop.set();thread.join(1)
            self.assertTrue(p.keys.paused);self.assertFalse(p._firing)
        finally:p.stop()
    def test_short_pause_click_does_not_pause(self):
        import threading,time
        p=self.make()
        class PressPause:
            def pressed(self,key):return key==p.keys.pause_key
            def close(self):pass
        p.keys.provider=PressPause();p.stale_timeout_s=10
        try:
            thread=threading.Thread(target=p._watchdog);thread.start();time.sleep(.2);p._stop.set();thread.join(1)
            # 滚轮误触一下不该把整个锁定关掉
            self.assertFalse(p.keys.paused)
        finally:p.stop()

    def test_shm_latest_frame_and_close(self):
        from src.shm import ShmWriter,ShmReader
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            path=str(Path(tmp)/'shm');w=ShmWriter(path,4,3);r=ShmReader(path)
            for i in (17,43,89):w.write(np.full((3,4,3),i,np.uint8),i);self.assertEqual(int(r.read()[0][0,0,0]),i)
            r.close();w.close();self.assertTrue(w.mm.closed);self.assertIsNone(w.fd);w.close()

class EvaluationTests(unittest.TestCase):
    def test_precision_matching_checks_class(self):
        from tools.replay_eval import match_labels
        from src.detect import Detection
        dets=[Detection(10,10,30,50,2,.9)]
        self.assertEqual(match_labels(dets,[[10,10,30,50,0]]),(0,1,1))
        self.assertEqual(match_labels(dets,[[10,10,30,50,2]]),(1,0,0))
    def test_precision_matching_one_to_one_and_negative_frame(self):
        from tools.replay_eval import match_labels
        from src.detect import Detection
        dets=[Detection(10,10,30,50,0,.9),Detection(10,10,30,50,0,.8)]
        self.assertEqual(match_labels(dets,[[10,10,30,50,0]]),(1,0,1))
        self.assertEqual(match_labels(dets,[]),(0,0,2))


class RankingTests(unittest.TestCase):
    def test_missing_ground_truth_keeps_composite_empty(self):
        from src.ranking import composite_score
        self.assertIsNone(composite_score(p95_ms=4))
        self.assertIsNone(composite_score(precision=.9,p95_ms=4))
    def test_real_precision_controls_score_and_invalid_values_rejected(self):
        from src.ranking import composite_score
        self.assertGreater(composite_score(precision=.95,recall=.8,p95_ms=20),composite_score(precision=.5,recall=.8,p95_ms=20))
        with self.assertRaises(ValueError):composite_score(precision=1.5,recall=.8,p95_ms=20)
    def test_candidate_sort_is_compatibility_then_speed_not_fake_accuracy(self):
        from src.ranking import candidate_order
        rows=[{'runtime_ok':True,'app_compatible':False,'p50_ms':1,'sha256':'a'}, {'runtime_ok':True,'app_compatible':True,'p50_ms':6,'sha256':'b'}]
        self.assertEqual(candidate_order(rows)[0]['sha256'],'b')


class ArchiveAndFeatureTests(unittest.TestCase):
    def test_archived_models_do_not_leak_into_game_picker(self):
        reg=Registry({'models':[{'id':'x','name':'x','file':'x','game_id':'apex','archived':True}, {'id':'y','name':'y','file':'y','game_id':'apex'}]})
        self.assertEqual([m.id for m in reg.for_game('apex')],['y'])
        self.assertEqual(len(reg.for_game('apex',include_archived=True)),2)
        self.assertIsNone(reg.get('x',game_id='apex'))
    def test_package_claim_is_not_formatted_as_metadata(self):
        from src.ranking import format_features
        text=format_features([{'label':'色盲声明','source':'package_path_claim_only'}])
        self.assertIn('素材声明，未实测',text)
        self.assertNotIn('ONNX元数据',text)

if __name__=='__main__':unittest.main()


class StaleRecoveryTests(unittest.TestCase):
    """采集瞬断后必须自动恢复；用户手动暂停不能被自动解除。"""

    def test_stale_fault_auto_clears(self):
        import threading, time
        from src import config as cfg_mod
        from src.pipeline import AimPipeline
        cfg = cfg_mod.load(ROOT / "configs/config.yaml")
        for key, value in (("capture.backend", "mock"), ("detect.backend", "mock"),
                           ("output.backend", "null"), ("hotkey.backend", "none")):
            cfg.set_path(key, value)
        pipe = AimPipeline(cfg)
        try:
            pipe.stale_timeout_s = 0.05
            pipe._last_frame_seen = time.perf_counter() - 1.0
            thread = threading.Thread(target=pipe._watchdog, daemon=True)
            thread.start()
            time.sleep(0.15)
            self.assertTrue(pipe.keys.paused)
            self.assertIn("采集断流", pipe._fault)
            # 画面持续回来才叫恢复；只戳一次时间戳 50ms 后又会重新判定断流
            end = time.perf_counter() + 0.2
            while time.perf_counter() < end:
                pipe._last_frame_seen = time.perf_counter()
                time.sleep(0.01)
            pipe._stop.set(); thread.join(1)
            self.assertFalse(pipe.keys.paused)
            self.assertEqual(pipe._fault, "")
        finally:
            pipe.stop()
