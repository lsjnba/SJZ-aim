"""全局按键状态（触发键 / 急停）。

三种实现，自动降级：
  * pynput   —— 跨平台键盘监听，需要 macOS 辅助功能权限
  * quartz   —— CGEventSourceKeyState 轮询，不装 pynput 也能用（ctypes 调用系统 CoreGraphics，不需 pyobjc）
  * none     —— 只能用界面上的"模拟按住"开关

注意：这两个都不是硬性依赖，六个基础包里没有它们。装上就能用真键。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

MAC_KEYCODES = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
    "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28,
    "0": 29, "o": 31, "u": 32, "i": 34, "p": 35, "l": 37, "j": 38, "k": 40, "n": 45,
    "m": 46, "space": 49, "tab": 48, "esc": 53,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97,
    "f7": 98, "f8": 100, "f9": 101, "f10": 109, "f11": 103, "f12": 111,
}


class KeyProvider:
    name = "none"

    def pressed(self, key: str) -> bool:
        return False

    def close(self) -> None: ...


class NullKeys(KeyProvider):
    name = "none"


class PynputKeys(KeyProvider):
    name = "pynput"

    def __init__(self) -> None:
        from pynput import keyboard  # type: ignore
        self._down: set[str] = set()
        self._listener = keyboard.Listener(on_press=self._on, on_release=self._off)
        self._listener.daemon = True
        self._listener.start()

    @staticmethod
    def _norm(k) -> str:
        try:
            from pynput import keyboard  # type: ignore
            if isinstance(k, keyboard.Key):
                return k.name.lower()
            if isinstance(k, keyboard.KeyCode) and k.char:
                return k.char.lower()
        except Exception:
            pass
        return str(k).lower()

    def _on(self, k) -> None:
        self._down.add(self._norm(k))

    def _off(self, k) -> None:
        self._down.discard(self._norm(k))

    def pressed(self, key: str) -> bool:
        return key.lower() in self._down

    def close(self) -> None:
        try:
            self._listener.stop()
        except Exception:
            pass


class QuartzKeys(KeyProvider):
    name = "quartz"

    def __init__(self) -> None:
        import ctypes
        self._q=ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        self._q.CGEventSourceKeyState.argtypes=[ctypes.c_int,ctypes.c_uint16]
        self._q.CGEventSourceKeyState.restype=ctypes.c_bool
        self._state=1  # kCGEventSourceStateHIDSystemState
    def pressed(self,key:str) -> bool:
        code=MAC_KEYCODES.get(key.lower())
        return False if code is None else bool(self._q.CGEventSourceKeyState(self._state,code))
    def close(self) -> None:pass


def build(cfg: dict | None = None) -> KeyProvider:
    cfg = cfg or {}
    mode = str(cfg.get("backend", "auto")).lower()
    order = ["pynput", "quartz"] if mode == "auto" else [mode]
    for m in order:
        try:
            if m == "pynput":
                return PynputKeys()
            if m == "quartz":
                return QuartzKeys()
        except Exception:
            continue
    return NullKeys()


@dataclass
class HoldState:
    """把按键状态 + 界面模拟合并成"当前哪个模式生效"。"""
    provider: KeyProvider = field(default_factory=NullKeys)
    keys: dict = field(default_factory=lambda: {"rifle": "f", "sniper": "g"})
    pause_key: str = "f8"
    sim_hold: bool = False
    sim_mode: str = "rifle"
    paused: bool = False
    _pause_latch: bool = False
    _last_pause: float = 0.0

    def poll(self) -> None:
        p = False
        try:
            p = self.provider.pressed(self.pause_key)
        except Exception:
            p = False
        now = time.perf_counter()
        if p and not self._pause_latch and now - self._last_pause > 0.25:
            self.paused = not self.paused
            self._last_pause = now
        self._pause_latch = p

    def active_mode(self) -> str | None:
        """返回当前生效的模式名（sniper 优先），没有按键按下返回 None。"""
        if self.paused:
            return None
        if self.sim_hold:
            return self.sim_mode
        for mode in ("sniper", "rifle"):
            key = (self.keys or {}).get(mode)
            if not key:
                continue
            try:
                if self.provider.pressed(key):
                    return mode
            except Exception:
                continue
        return None

    @property
    def active(self) -> bool:
        return self.active_mode() is not None

    @property
    def trigger_down(self) -> bool:
        return self.active
