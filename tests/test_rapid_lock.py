"""Fast capture and acknowledged-displacement budget; never opens real devices."""
import math,unittest
from src.humanize import Humanizer
class RapidLockTests(unittest.TestCase):
    def make(self,speed=.9):
        h=Humanizer({'profile':'direct','ease_ads':speed,'max_step_ads':110,
                     'direct_gain':.95,'direct_alpha_max':.35,'direct_tau_ms':26,
                     'direct_max_step_px':160,'direct_max_speed_px_s':6500})
        h.dz_exit=1.5;h._last_ts=10.
        return h
    def test_large_error_uses_rapid_capture_not_legacy_alpha(self):
        r=self.make().step(100,0,10+1/60,'ads',1)
        self.assertAlmostEqual(r.dx_px,95.)
    def test_displayed_speed_changes_direct_output(self):
        a=self.make(.05).step(100,0,10+1/60,'ads',1)
        b=self.make(1.).step(100,0,10+1/60,'ads',1)
        self.assertAlmostEqual(a.dx_px,52.5);self.assertAlmostEqual(b.dx_px,100.)
    def test_legacy_filter_and_oscillation_derating_do_not_slow_capture(self):
        h=self.make();h._osc_scale=.35;h._oe_x.x_prev=-200
        self.assertAlmostEqual(h.step(100,0,10+1/60,'ads',1).dx_px,95.)
    def test_pending_success_is_not_repeated_on_delayed_picture(self):
        h=self.make();r=h.step(100,0,10+1/60,'ads',1)
        h.note_direct_output(r.dx_px,0,10+1/60,'ads')
        self.assertLess(h.step(100,0,10+2/60,'ads',1).dx_px,3.)
    def test_pending_budget_does_not_cause_reverse_correction(self):
        h=self.make();h.note_direct_output(95,0,10.,'ads')
        self.assertEqual(h.step(5,0,10+1/60,'ads',1).dx_px,0.)
        self.assertEqual(h.step(-15,0,10+2/60,'ads',1).dx_px,0.)
        self.assertLess(h.step(-15,0,10+.12,'ads',1).dx_px,0.)
    def test_failed_or_zero_movement_is_not_counted_as_inflight(self):
        h=self.make();h.note_direct_output(0,0,10.,'ads')
        self.assertEqual(len(h._direct_pending),0)
        self.assertAlmostEqual(h.step(100,0,10+1/60,'ads',1).dx_px,95.)
    def test_near_point_is_damped_and_jitter_inside_deadzone_holds(self):
        h=self.make();r=h.step(10,0,10+1/60,'ads',1)
        self.assertGreater(r.dx_px,0.);self.assertLess(r.dx_px,7.)
        h=self.make();self.assertEqual(h.step(.8,.8,10+1/60,'ads',1).state,'hold')
    def test_new_target_does_not_forget_inflight_camera_movement(self):
        h=self.make();h.note_direct_output(95,0,10.,'ads')
        self.assertLess(h.step(100,0,10+1/60,'ads',99).dx_px,3.)
    def test_release_reengage_does_not_duplicate_inflight_movement(self):
        h=self.make();h.note_direct_output(95,0,10.,'ads');h.request_release()
        self.assertLess(h.step(100,0,10+1/60,'ads',1).dx_px,3.)
    def test_reset_discards_old_feedback(self):
        h=self.make();h.note_direct_output(95,0,10.,'ads');h.reset()
        self.assertEqual(len(h._direct_pending),0)
    def test_caps_and_direction_are_preserved(self):
        h=self.make();h.max_step['ads']=20
        r=h.step(100,100,10+1/60,'ads',1)
        self.assertLessEqual(math.hypot(r.dx_px,r.dy_px),20.000001)
        self.assertGreater(r.dx_px,0);self.assertAlmostEqual(r.dx_px,r.dy_px)
    def test_nonfinite_input_and_bad_feedback_window_rejected(self):
        h=self.make();self.assertEqual(h.step(float('nan'),0,10.1,'ads',1).state,'hold')
        for v in [-1.,201.,float('nan')]:
            with self.assertRaises(ValueError):Humanizer({'direct_feedback_ms':v})
if __name__=='__main__':unittest.main(verbosity=2)
