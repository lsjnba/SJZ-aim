"""Same-input regression probes: no camera, real serial, movement or clicks."""
import os,sys,time,threading,unittest
from pathlib import Path
from unittest.mock import patch
from src.humanize import Humanizer
from src.keys import MakcuKeys
from src.makcu_link import MakcuLink

class Serial:
    timeout=.002
    def __init__(self,response):self.response=response;self.buf=b''
    def reset_input_buffer(self):pass
    def write(self,payload):self.buf=self.response;return len(payload)
    def read(self,n):data,self.buf=self.buf[:n],self.buf[n:];return data

class StutterRegressions(unittest.TestCase):
    def humanizer(self):
        h=Humanizer({'profile':'direct','direct_ff':1.,'direct_smooth':8.})
        h.dz_exit=1.5;h._last_ts=10.
        return h
    def test_moving_target_frontfeed_survives_position_deadzone(self):
        r=self.humanizer().step(.2,0,10.+1/60,'hip',1,vel_x=200.)
        self.assertGreater(r.dx_px,3.0)
        self.assertEqual(r.state,'track')
    def test_static_and_sub_deadzone_velocity_noise_stay_still(self):
        for speed in [0.,5.,-5.]:
            r=self.humanizer().step(.2,0,10.+1/60,'hip',1,vel_x=speed)
            self.assertEqual((r.dx_px,r.dy_px,r.state),(0.,0.,'hold'))
    def test_default_poll_spreads_slow_keys_over_three_rounds(self):
        with patch.object(MakcuKeys,'_start'):keys=MakcuKeys(None,poll_ms=6,full_every=3)
        keys._stop=threading.Event();batches=[]
        class Link:
            def poll_buttons(self,names):
                batches.append(list(names))
                if len(batches)==3:keys._stop.set()
                return {name:0 for name in names}
        keys.link=Link();keys._loop()
        self.assertLessEqual(max(map(len,batches)),3)
        self.assertEqual(set(sum(batches,[])),{'left','right','middle','ms1','ms2'})
        self.assertTrue(all('left' in b and 'right' in b for b in batches))
    def poll(self,response):
        link=MakcuLink({'port':'fake'});link.identity_verified=True;link.ser=Serial(response)
        return link.poll_buttons(['left','right'])
    def test_missing_value_is_failure_not_a_fabricated_release(self):
        self.assertIsNone(self.poll(b'km.left()\n1\r\n>>> km.right()\n>>> '))
    def test_wrong_echo_and_out_of_range_values_are_rejected(self):
        for response in [b'km.right()\n1\r\n>>> km.left()\n0\r\n>>> ',b'km.left()\n7\r\n>>> km.right()\n0\r\n>>> ']:
            self.assertIsNone(self.poll(response))
    def test_valid_physical_and_injected_bits_are_preserved(self):
        self.assertEqual(self.poll(b'km.left()\n3\r\n>>> km.right()\n2\r\n>>> '),{'left':3,'right':2})
    def test_zero_probe_cannot_read_inside_another_serial_transaction(self):
        link=MakcuLink({'port':'fake'});link.identity_verified=True
        started=threading.Event();entered=threading.Event();errors=[]
        def exchange(*args,**kwargs):entered.set();return True,[]
        def worker():
            started.set()
            try:link.verify()
            except BaseException as e:errors.append(e)
        link._exchange=exchange
        with link._io:
            t=threading.Thread(target=worker);t.start();started.wait(1)
            overlapped=entered.wait(.03)
        t.join(1)
        self.assertFalse(overlapped)
        self.assertFalse(t.is_alive());self.assertFalse(errors)
    def test_idle_request_rate_expires_without_a_new_move(self):
        h=self.humanizer();h._last_ts=0.;h._emit_times.append(time.perf_counter()-5)
        self.assertEqual(h.emit_rate,0.)

class AdditionalMotionTests(unittest.TestCase):
    def test_success_rate_ignores_zero_and_failed_writes_and_expires(self):
        from types import SimpleNamespace
        from src.output import AimOutput
        sens=SimpleNamespace(px_to_counts=lambda x,z:x,counts_to_px=lambda x,z:x)
        out=AimOutput({'backend':'null'},sens)
        with patch('src.output.time.perf_counter',return_value=10.):
            self.assertEqual(out.move_px(3,0),(3,0))
            out.move_px(0,0)
        with patch.object(out.backend,'move',return_value=False), patch('src.output.time.perf_counter',return_value=10.01):
            self.assertEqual(out.move_px(3,0),(0,0))
        with patch('src.output.time.perf_counter',return_value=10.02):
            self.assertEqual(out.motion_snapshot()['successful_rate'],1)
        with patch('src.output.time.perf_counter',return_value=12.):
            motion=out.motion_snapshot()
            self.assertEqual(motion['successful_rate'],0)
            self.assertIsNone(motion['interval_p95_ms'])
    def test_small_sample_p95_includes_the_long_gap(self):
        from src.output import AimOutput
        out=AimOutput({'backend':'null'})
        out._successful_moves.extend([10.,10.005,10.045])
        with patch('src.output.time.perf_counter',return_value=10.05):
            self.assertEqual(out.motion_snapshot()['interval_p95_ms'],40.)
        self.assertEqual(MakcuLink._p95([5.,40.]),40.)
    def test_full_every_one_preserves_full_poll_and_fast_only_is_valid(self):
        with patch.object(MakcuKeys,'_start'):
            allkeys=MakcuKeys(None,full_every=1)
            fast=MakcuKeys(None,keys=['left','right'],full_every=3)
            slow=MakcuKeys(None,keys=['middle','ms1','ms2'],full_every=3)
        for cycle in range(6):
            self.assertEqual(set(allkeys._poll_names(cycle)),set(allkeys.names))
            self.assertEqual(fast._poll_names(cycle),['left','right'])
        self.assertEqual(set(sum([slow._poll_names(i) for i in range(3)],[])),set(slow.names))
    def test_direct_frontfeed_off_still_holds_and_large_velocity_is_capped(self):
        h=StutterRegressions().humanizer();h.direct_ff=0.
        r=h.step(.2,0,10.+1/60,'hip',1,vel_x=200.)
        self.assertEqual(r.state,'hold')
        h=StutterRegressions().humanizer();h.max_step['hip']=4.
        r=h.step(.2,0,10.+1/60,'hip',1,vel_x=100000.,vel_y=100000.)
        self.assertLessEqual((r.dx_px**2+r.dy_px**2)**.5,4.000001)
    def test_corrupt_batch_does_not_renew_cached_held_key_stamp(self):
        with patch.object(MakcuKeys,'_start'):keys=MakcuKeys(None,stale_ms=40)
        keys._stop=threading.Event()
        class BadLink:
            def poll_buttons(self,names):keys._stop.set();return None
        keys.link=BadLink();keys._ok=True;keys._last_ok=time.perf_counter()-.1
        keys._values['left']=1;keys._stamp['left']=keys._last_ok
        keys._loop()
        self.assertFalse(keys.pressed('mouse.left'))
        self.assertEqual(keys._errs,1)

class ContinuousMotionTests(unittest.TestCase):
    def test_known_velocity_60_and_120hz_no_periodic_hold_static_unchanged(self):
        for fps in (60,120):
            for speed in (0.,200.,-200.):
                h=Humanizer({'profile':'direct','direct_gain':.95,'direct_tau_ms':26.,
                             'direct_alpha_max':.35,'direct_max_speed_px_s':6500.,
                             'direct_max_step_px':160.,'direct_dir_cos':1.01,
                             'direct_smooth':8.,'direct_ff':1.})
                h.dz_exit=1.5;h._last_ts=10.;camera=0.;target=30.;holds=0
                for i in range(fps*4):
                    target+=speed/fps
                    r=h.step(target-camera,0,10.+(i+1)/fps,'hip',1,vel_x=speed)
                    camera+=r.dx_px
                    if i>=fps*2 and r.state=='hold':holds+=1
                self.assertEqual(holds,fps*2 if speed==0 else 0,(fps,speed))

if __name__=='__main__':unittest.main(verbosity=2)
