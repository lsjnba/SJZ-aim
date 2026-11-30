"""Scheduling regression only; no capture, serial ports, clicks or real movement."""
import time,unittest
from types import SimpleNamespace
from unittest.mock import patch
from src.aim_loop import AimLoop
class SchedulerTests(unittest.TestCase):
    def make(self,**cfg):
        out=SimpleNamespace(move_counts=lambda x,y,z:(x,y))
        sens=SimpleNamespace(counts_per_px=lambda z:1.)
        return AimLoop(out,sens,cfg)
    def simulate(self,work):
        loop=self.make();clock=[10.];waits=[];ticks=[];reads=[0]
        class Stop:
            def is_set(self):return len(waits)>=4
            def wait(self,delay):
                waits.append(delay);clock[0]+=max(delay,0.);return False
        def mono():
            reads[0]+=1
            if reads[0]>100:raise AssertionError('scheduler busy-spins instead of waiting')
            return clock[0]
        def tick(now):ticks.append(now);clock[0]+=work
        loop._stop=Stop();loop._tick=tick
        with patch('src.aim_loop.MONO',side_effect=mono),patch('src.aim_loop._boost_thread'),patch('src.aim_loop.time.sleep',side_effect=AssertionError('use interruptible Event.wait')):
            loop._run()
        return waits,ticks
    def test_default1khz_waits_every_tick_and_releases_gil(self):
        waits,ticks=self.simulate(.0001)
        self.assertEqual(len(ticks),4)
        for dt in waits:self.assertGreater(dt,0.);self.assertLessEqual(dt,.001001)
        for a,b in zip(ticks,ticks[1:]):self.assertAlmostEqual(b-a,.001,places=7)
    def test_overrun_skips_expired_slots_instead_of_catchup_spin(self):
        waits,ticks=self.simulate(.0203)
        for dt in waits:self.assertGreater(dt,0.);self.assertLessEqual(dt,.001001)
        for a,b in zip(ticks,ticks[1:]):self.assertGreaterEqual(b-a,.0203)
    def test_exact_deadline_still_waits_for_future_slot(self):
        waits,_=self.simulate(.001)
        self.assertTrue(all(w>0 for w in waits))
    def test_stop_interrupts_a_long_configured_wait(self):
        loop=self.make();loop.dt=.25;loop.start();time.sleep(.015)
        start=time.perf_counter();loop.stop()
        self.assertFalse(loop._thread.is_alive());self.assertLess(time.perf_counter()-start,.15)
    def test_idle_thread_sends_nothing(self):
        moves=[];loop=self.make();loop.out.move_counts=lambda *v:moves.append(v) or v[:2]
        loop.start();time.sleep(.04);loop.stop()
        self.assertGreater(loop.stats['ticks'],0);self.assertFalse(moves)
if __name__=='__main__':unittest.main(verbosity=2)
