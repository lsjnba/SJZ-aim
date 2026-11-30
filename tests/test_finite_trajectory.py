"""Finite multi-packet trajectories: exact endpoint, no restarted easing, no real devices."""
import math,time,threading,unittest
from types import SimpleNamespace
from unittest.mock import patch
from src.aim_loop import AimLoop
class FiniteTrajectoryTests(unittest.TestCase):
    def make(self):
        self.clock=10.;self.sent=[]
        def move(x,y,z):self.sent.append((x,y,z));return x,y
        self.out=SimpleNamespace(move_counts=move)
        return AimLoop(self.out,SimpleNamespace(counts_per_px=lambda z:1.35),{'view_latency_ms':150.})
    def run_plan(self,loop,x=100,y=0,step=.004):
        with patch('src.aim_loop.MONO',side_effect=lambda:self.clock):
            loop.publish(x,y,self.clock,'hip',True);started=False
            for _ in range(150):
                loop._tick(self.clock);started |= loop._plan is not None
                if started and loop._plan is None:return
                self.clock+=step
        self.fail('finite path did not complete')
    def test_endpoint_exact_and_large_pull_is_not_one_command(self):
        loop=self.make();self.run_plan(loop)
        self.assertEqual((sum(x for x,y,z in self.sent),sum(y for x,y,z in self.sent)),(135,0))
        self.assertGreaterEqual(len(self.sent),4);self.assertLessEqual(max(x for x,y,z in self.sent),35)
    def test_small20px_uses_finite_path_instead_of_slow1ms_proportional_tail(self):
        loop=self.make();self.run_plan(loop,20)
        self.assertEqual(sum(x for x,y,z in self.sent),27);self.assertLess(self.clock-10.,.15)
        self.assertGreaterEqual(len(self.sent),4)
    def test_diagonal_and_negative_endpoints_preserved(self):
        for x,y in [(100,40),(-60,20),(-100,-40)]:
            loop=self.make();self.run_plan(loop,x,y)
            self.assertEqual((sum(a for a,b,z in self.sent),sum(b for a,b,z in self.sent)),(round(x*1.35),round(y*1.35)))
    def test_late_serial_tick_does_not_discard_last_path_segment(self):
        loop=self.make();self.run_plan(loop,100,0,.025)
        self.assertEqual(sum(x for x,y,z in self.sent),135);self.assertGreaterEqual(len(self.sent),4)
    def test_new_observation_does_not_restart_current_fixed_endpoint(self):
        loop=self.make()
        with patch('src.aim_loop.MONO',side_effect=lambda:self.clock):
            loop.publish(100,0,self.clock);loop._tick(self.clock);plan=loop._plan
            self.clock+=.01;loop.publish(-50,80,self.clock);loop._tick(self.clock)
            self.assertIs(loop._plan,plan);self.assertEqual((plan['end_x'],plan['end_y']),(135,0));self.assertEqual(loop.stats['flicks'],1)
    def test_failed_write_does_not_advance_committed_position(self):
        loop=self.make()
        with patch('src.aim_loop.MONO',side_effect=lambda:self.clock):
            loop.publish(100,0,self.clock);loop._tick(self.clock);self.clock+=.02
            old=self.out.move_counts;self.out.move_counts=lambda *a:(0,0);loop._tick(self.clock)
            self.assertEqual(loop._plan['sent_x'],0);self.out.move_counts=old
            for _ in range(100):
                self.clock+=.004;loop._tick(self.clock)
                if loop._plan is None:break
        self.assertEqual(sum(x for x,y,z in self.sent),135)
    def test_release_and_stale_input_prevent_new_packets(self):
        loop=self.make()
        with patch('src.aim_loop.MONO',side_effect=lambda:self.clock):
            loop.publish(100,0,self.clock);loop._tick(self.clock);loop.release();self.clock+=.02;loop._tick(self.clock)
            self.assertFalse(self.sent);loop.publish(100,0,self.clock);self.clock+=1.;loop._tick(self.clock);self.assertFalse(self.sent)
    def test_no_new_send_begins_after_release_returns_even_with_io_inflight(self):
        loop=self.make();entered=threading.Event();finish=threading.Event()
        def blocked(x,y,z):entered.set();finish.wait(1.);self.sent.append((x,y,z));return x,y
        self.out.move_counts=blocked;start=time.perf_counter();loop.publish(100,0,start);loop._tick(start)
        worker=threading.Thread(target=loop._tick,args=(start+.03,));worker.start();self.assertTrue(entered.wait(.5))
        released=threading.Event();r=threading.Thread(target=lambda:(loop.release(),released.set()));r.start();self.assertFalse(released.wait(.01));finish.set();worker.join(1);r.join(1);self.assertTrue(released.is_set());n=len(self.sent);loop._tick(time.perf_counter());self.assertEqual(len(self.sent),n)
class FreshBoxTests(unittest.TestCase):
    def test_fast_camera_pan_does_not_create_confirmation_frame_stalls(self):
        from pathlib import Path
        import numpy as np
        from src.config import load
        from src.pipeline import AimPipeline
        from src.bindings import default_mouse_rule
        from src.detect import Detection
        cfg=load(Path('configs/config.yaml'))
        for k,v in [('capture.backend','mock'),('detect.backend','mock'),('output.backend','null'),('hotkey.backend','none'),('humanize.max_step_hip',80),('humanize.max_step_ads',110),('trigger.enable',False),('recoil.enable',False)]:cfg.set_path(k,v)
        cfg.set_path('bindings.games.delta_force',{'enable':True,'rules':[default_mouse_rule(cfg)]})
        class Held:
            def pressed(self,key):return key=='mouse.left'
            def close(self):pass
        p=AimPipeline(cfg);p.keys.provider=Held();p.output.open();base=time.perf_counter();im=np.zeros((1080,1920,3),np.uint8)
        try:
            for i,x in enumerate([1040.,995.,965.]):
                p.detector.detect=lambda image,x=x:[Detection(x-12,527,x+12,627,0,.95)]
                r=p.step(im,base+i/30)
                self.assertIsNotNone(r.aim,'fresh accurate box was unnecessarily withheld for a confirmation frame')
            p.detector.detect=lambda image:[]
            r=p.step(im,base+3/30);self.assertIsNone(r.aim);self.assertFalse(p.aim_loop._armed)
        finally:p.stop()

if __name__=='__main__':unittest.main(verbosity=2)
