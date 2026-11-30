"""MAKCU 协议与输入层回归。

协议事实（2026-11-29 实机）：
  km.version()  -> "km.MAKCU\\r\\n>>> "
  km.move(x,y)  -> 回显 + "\\r\\n>>> "
  km.left()     -> 回显 + "\\n<0..3>\\r\\n>>> "
  km.buttons()  -> 回显 + "\\n0\\r\\n>>> "，且这台固件恒为 0
"""
import time
import unittest
from unittest.mock import patch

from src.keys import MakcuKeys, PER_KEY
from src.makcu_link import MakcuLink


class ScriptSerial:
    """按脚本回包的虚拟串口。"""

    def __init__(self, replies, drop=0):
        self.replies = replies          # dict: command -> bytes
        self.drop = drop                # 丢弃最后 N 条应答，模拟应答不全
        self.out = bytearray()
        self.pending = []
        self.timeout = 0.002
        self.closed = False
        self.requests = []

    def write(self, data: bytes) -> int:
        for line in data.decode("ascii", "replace").split("\r\n"):
            line = line.strip()
            if not line:
                continue
            self.requests.append(line)
            self.pending.append(self.replies.get(line, b""))
        tail = self.pending[-self.drop:] if self.drop else []
        for reply in (self.pending if not self.drop else self.pending[:-self.drop]):
            self.out += reply
        if self.drop:
            self.pending = list(tail)
        return len(data)

    def read(self, n: int) -> bytes:
        if not self.out:
            return b""
        chunk = bytes(self.out[:n])
        del self.out[:n]
        return chunk

    def reset_input_buffer(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def link_with(serial_obj, **cfg):
    """直接挂上假串口并标记身份已确认，跳过真实握手（握手另有专门用例）。"""
    link = MakcuLink({"port": "fake", "baud": 115200, "read_timeout_ms": 30, **cfg})
    link.ser = serial_obj
    link.identity_verified = True
    link.identity = "km.MAKCU"
    return link


class PromptTests(unittest.TestCase):
    def send(self, response: bytes, command="km.move(0,0)", identity=True):
        link = MakcuLink({"port": "fake", "read_timeout_ms": 5})
        link.identity_verified = identity
        link.ser = ScriptSerial({command: response})
        ok, lines = link._exchange(command, expect_value=False)
        return link, ok, lines

    def test_exact_echo_and_complete_prompt(self):
        link, ok, _ = self.send(b"km.move(0,0)\r\n>>> ")
        self.assertTrue(ok)
        self.assertEqual(link.last_response, b"km.move(0,0)\r\n>>> ")

    def test_identity_with_or_without_echo(self):
        for response in (b"km.MAKCU\r\n>>> ", b"km.version()\r\nkm.MAKCU\r\n>>> "):
            link, ok, _ = self.send(response, "km.version()", identity=False)
            self.assertTrue(ok)
            self.assertTrue(link.identity_verified)

    def test_generic_echo_without_identity_rejected(self):
        _, ok, _ = self.send(b"km.move(0,0)\r\n>>> ", identity=False)
        self.assertFalse(ok)

    def test_prompt_alone_wrong_echo_error_and_truncation_rejected(self):
        for response in (b">>> ", b"km.move(1,1)\r\n>>> ", b"km.move(0,0)\r\nERR\r\n>>> ",
                         b"km.move(0,0)\r\n>>>", b"km.move(0,0)\r\n"):
            _, ok, _ = self.send(response)
            self.assertFalse(ok, response)

    def test_identity_substring_is_not_identity(self):
        _, ok, _ = self.send(b"not_km.MAKCU\r\n>>> ", "km.version()", identity=False)
        self.assertFalse(ok)

    def test_button_event_interleaved_is_ignored(self):
        """实测踩过：事件流 km.\\x03 插进应答，导致每次位移都被判失败。"""
        for response in (b"km.\x03\r\nkm.move(3,0)\r\n>>> ",
                         b"km.move(3,0)\r\nkm.\x03\r\n>>> ",
                         b"km.\x01\r\nkm.\x03\r\nkm.move(3,0)\r\n>>> "):
            _, ok, _ = self.send(response, "km.move(3,0)")
            self.assertTrue(ok, response)

    def test_event_does_not_excuse_wrong_echo(self):
        _, ok, _ = self.send(b"km.\x03\r\nkm.move(9,9)\r\n>>> ", "km.move(3,0)")
        self.assertFalse(ok)

    def test_handshake_disables_button_stream(self):
        serial = ScriptSerial({"km.version()": b"km.MAKCU\r\n>>> ",
                               "km.buttons(0)": b"km.buttons(0)\r\n>>> "})
        link = MakcuLink({"port": "fake", "baud": 115200})
        with patch("serial.Serial", return_value=serial):
            link.open()
        self.assertIn("km.buttons(0)", serial.requests)
        link.close()

    def test_wrong_baud_is_retried_on_handshake(self):
        opened = []

        def factory(port, baud, **kwargs):
            serial = ScriptSerial({} if baud != 115200 else {"km.version()": b"km.MAKCU\r\n>>> "})
            serial.baud = baud
            opened.append(serial)
            return serial

        link = MakcuLink({"port": "fake", "baud": 4000000})
        with patch("serial.Serial", side_effect=factory):
            link.open()
        self.assertEqual(link.baud, 115200)
        self.assertTrue(opened[0].closed)
        self.assertFalse(opened[1].closed)
        self.assertTrue(link.identity_verified)
        link.close()


class ButtonQueryTests(unittest.TestCase):
    def test_single_button_values(self):
        for raw, expect in ((b"km.left()\n0\r\n>>> ", 0), (b"km.left()\n1\r\n>>> ", 1),
                            (b"km.left()\n2\r\n>>> ", 2), (b"km.left()\n3\r\n>>> ", 3)):
            link = link_with(ScriptSerial({"km.left()": raw}))
            self.assertEqual(link.query_button("left"), expect)
            link.close()

    def test_batch_five_keys_one_write(self):
        replies = {"km.left()": b"km.left()\n1\r\n>>> ",
                   "km.right()": b"km.right()\n0\r\n>>> ",
                   "km.middle()": b"km.middle()\n0\r\n>>> ",
                   "km.ms1()": b"km.ms1()\n1\r\n>>> ",
                   "km.ms2()": b"km.ms2()\n0\r\n>>> "}
        serial = ScriptSerial(replies)
        link = link_with(serial)
        values = link.poll_buttons(["left", "right", "middle", "ms1", "ms2"])
        self.assertEqual(values, {"left": 1, "right": 0, "middle": 0, "ms1": 1, "ms2": 0})
        self.assertEqual(len(serial.requests), 5)
        link.close()

    def test_batch_partial_reply_rejected(self):
        replies = {"km.left()": b"km.left()\n1\r\n>>> ",
                   "km.right()": b"km.right()\n0\r\n>>> "}
        link = link_with(ScriptSerial(replies, drop=3))
        self.assertIsNone(link.poll_buttons(["left", "right", "middle", "ms1", "ms2"]))
        link.close()

    def test_buttons_mask_is_not_a_press(self):
        """这台固件 km.buttons() 恒为 0，不能把它的 0 当成"没按"或"按了"。"""
        link = link_with(ScriptSerial({"km.buttons()": b"km.buttons()\n0\r\n>>> "}))
        self.assertEqual(link.query_buttons(), 0)
        link.close()


class FakeLink:
    def __init__(self, values):
        self.values = dict(values)
        self.calls = []

    def poll_buttons(self, names):
        self.calls.append(list(names))
        return {name: self.values.get(name, 0) for name in names}


class MakcuKeysTests(unittest.TestCase):
    def test_physical_bits_only_and_mapping(self):
        fake = FakeLink({"left": 1, "right": 2, "middle": 3, "ms1": 0, "ms2": 1})
        keys = MakcuKeys(fake, poll_ms=10, full_every=1)
        try:
            end = time.time() + 1.0
            while time.time() < end and not keys.fresh:
                time.sleep(0.01)
            self.assertTrue(keys.pressed("mouse.left"))
            # 2 = 只有注入位，物理没按：不能触发，否则程序自己的点击会触发自己
            self.assertFalse(keys.pressed("mouse.right"))
            self.assertTrue(keys.pressed("mouse.middle"))
            self.assertFalse(keys.pressed("mouse.back"))
            self.assertTrue(keys.pressed("mouse.forward"))
            self.assertFalse(keys.pressed("f"))
            self.assertEqual(PER_KEY["mouse.back"], "ms1")
        finally:
            keys.close()

    def test_stale_becomes_released(self):
        fake = FakeLink({"left": 1})
        keys = MakcuKeys(fake, poll_ms=10, full_every=1, stale_ms=40)
        try:
            end = time.time() + 1.0
            while time.time() < end and not keys.fresh:
                time.sleep(0.01)
            self.assertTrue(keys.pressed("mouse.left"))
            fake.values["left"] = 1
            fake_fail = keys.link
            fake_fail.poll_buttons = lambda names: None      # 串口开始失败
            time.sleep(0.15)
            self.assertFalse(keys.pressed("mouse.left"))
            self.assertFalse(keys.fresh)
        finally:
            keys.close()


if __name__ == "__main__":
    unittest.main()
