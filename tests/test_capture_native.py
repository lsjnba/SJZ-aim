"""Capture regressions: no physical camera or mouse opened by these fixtures."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

from tools.capture_server import pick_index, run_native
from src import perm
from src.bridge import ShmCapture
from src.shm import ShmWriter


class DeviceTests(unittest.TestCase):
    def test_named_selection_not_resolution_or_native_index(self):
        rows = [dict(index=1, name="FaceTime高清相机", w=1920),
                dict(index=0, name="Live Gamer Ultra-Video", w=640)]
        with patch.object(perm, 'list_devices', return_value=rows):
            self.assertEqual(pick_index(), 0)

    def test_missing_or_ambiguous_card_never_falls_back(self):
        for rows in [[], [dict(index=1, name="FaceTime高清相机")],
                     [dict(index=i, name="Live Gamer Ultra-Video") for i in range(2)]]:
            with patch.object(perm, 'list_devices', return_value=rows):
                with self.assertRaisesRegex(RuntimeError, "不会回退"):
                    pick_index()

    def test_device_listing_does_not_open_stream(self):
        helper = Mock(); helper.is_file.return_value = True
        output = dict(authorization='authorized', devices=[], video_stream_opened=False)
        with patch.object(perm, 'native_capture_path', return_value=helper), patch.object(perm.subprocess, 'run') as run:
            run.return_value = Mock(returncode=0, stdout=json.dumps(output))
            self.assertEqual(perm.list_devices(), [])
            self.assertEqual(run.call_args.args[0][-1], '--list-devices')

    def test_authorization_not_inferred_from_frame_failure(self):
        with patch.object(perm, 'device_metadata', return_value=dict(authorization='authorized', devices=[])):
            self.assertTrue(perm.camera_status()['authorized'])

    def test_native_parent_passes_identity_not_legacy_index(self):
        from argparse import Namespace
        helper = Mock(); helper.is_file.return_value = True
        args = Namespace(device_name='Live Gamer Ultra-Video', device_uid='', width=1920,
                         height=1080, fps=60, shm='/tmp/fixture-only.shm', seconds=1)
        child = Mock(); child.wait.return_value = 0; child.poll.return_value = 0
        with patch('src.runtime.native_capture_path', return_value=helper), patch('tools.capture_server.subprocess.Popen', return_value=child) as spawn:
            self.assertEqual(run_native(args), 0)
            cmd = spawn.call_args.args[0]
            self.assertNotIn('--index', cmd)
            self.assertEqual(cmd[cmd.index('--name')+1], args.device_name)
            self.assertEqual(cmd[cmd.index('--fps')+1], '60')

    def test_no_new_frame_does_not_claim_process_exited(self):
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td)/'test.shm'); writer = ShmWriter(path, 4, 3)
            capture = ShmCapture(dict(shm_path=path, first_frame_timeout_s=.02))
            try:
                with self.assertRaisesRegex(RuntimeError, '可能仍在等待HDMI信号'):
                    capture.start()
            finally:
                capture.stop(); writer.close()

    def test_stats_uses_observation_not_request(self):
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td)/'frame.shm')
            Path(path+'.status.json').write_text(json.dumps(dict(event='stats', measured_fps=29.95)))
            self.assertEqual(ShmCapture(dict(shm_path=path)).stats()['producer_fps'], 29.95)


class BridgeUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_version_visible_in_brand_and_window_title(self):
        from src.config import load
        from src.runtime import APP_VERSION
        from PySide6.QtWidgets import QLabel
        import app_main
        window=app_main.MainWindow(load(),auto_start=False)
        try:
            self.assertIn('v'+APP_VERSION,window.windowTitle())
            self.assertIn('v'+APP_VERSION,window.findChild(QLabel,'brand').text())
        finally:window.close()

    def test_ready_requires_event_not_shm_marker(self):
        from src.config import load
        import app_main
        cfg = load()
        for key, value in [('capture.backend','mock'),('detect.backend','mock'),('output.backend','null')]: cfg.set_path(key,value)
        window = app_main.MainWindow(cfg, auto_start=False)
        try:
            window._capture_bridge_event('shm ready -> /tmp/old')
            self.assertFalse(window._bridge_ready)
            window._capture_bridge_event(json.dumps(dict(event='configured', message='等待真实首帧')))
            self.assertFalse(window._bridge_ready)
            window._capture_bridge_event(json.dumps(dict(event='ready', width=1920, height=1080)))
            self.assertTrue(window._bridge_ready)
            window._capture_bridge_event(json.dumps(dict(event='stats', measured_fps=59.98, frames=120)))
            self.assertIn('59.98', window.capture_status.text())
            window._capture_bridge_event(json.dumps(dict(event='waiting', message='等待HDMI')))
            self.assertFalse(window._bridge_ready)
        finally: window.close()

    def test_utf8_partial_json_lines(self):
        from src.config import load
        import app_main
        cfg = load(); window = app_main.MainWindow(cfg, auto_start=False)
        raw = (json.dumps(dict(event='error', message='采集卡未连接'), ensure_ascii=False)+'\n').encode()
        i = raw.index('采'.encode())+1
        with tempfile.TemporaryDirectory() as td:
            process = Mock(); process.readAllStandardOutput.side_effect = [raw[:i],raw[i:]]
            window._bridge_process=process; window._bridge_log=Path(td)/'log'
            try:
                window._capture_bridge_log(); self.assertEqual(window._bridge_last_error,'')
                window._capture_bridge_log(); self.assertEqual(window._bridge_last_error,'采集卡未连接')
            finally: window._bridge_process=None; window.close()

if __name__ == '__main__': unittest.main()
