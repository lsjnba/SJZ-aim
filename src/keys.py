"""输入层：谁能告诉我们"现在按着哪个键"。

四类来源：
  * makcu  —— 从 MAKCU 盒子读【物理鼠标按键】（用户的实际接线：鼠标插在 MAKCU 输入口）。
              不经过游戏机键盘、不经过网络桥、不读 Mac 键盘。
  * windows —— Windows 游戏机的网络输入桥（双机方案，需要在对端跑桥程序）
  * auto   —— Mac 本机键鼠（pynput / Quartz，需要辅助功能权限）
  * none   —— 不读实体输入，只能用界面上的"模拟按住"

MAKCU 按键协议（实机 2026-11-29）：
  km.buttons()  一次返回所有键的掩码，约 4ms —— 轮询就用它。
  km.left() 等单键查询要 24–30ms，只用来诊断。
  km.left() 的值 0=无 1=物理 2=注入 3=两者；只认物理位，否则程序自己的注入会触发自己。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

MAC_KEYCODES = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
    "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28,
    "0": 29, "o": 31, "u": 32, "i": 34, "p": 35, "l": 37, "j": 38, "k": 40, "n": 45,
    "shift": (56, 60), "ctrl": (59, 62), "alt": (58, 61), "cmd": (55, 54),
    "enter": 36, "backspace": 51, "delete": 117, "home": 115, "end": 119,
    "pageup": 116, "pagedown": 121, "left": 123, "right": 124, "down": 125, "up": 126,
    "[": 33, "]": 30, "\\": 42, ";": 41, "'": 39, ",": 43, ".": 47, "/": 44, "`": 50,
    "m": 46, "space": 49, "tab": 48, "esc": 53,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97,
    "f7": 98, "f8": 100, "f9": 101, "f10": 109, "f11": 103, "f12": 111,
}

# MAKCU 能读到的物理键（固件只上报这五个；肩键/DPI 键不在 HID 报告里）
MAKCU_KEYS = ("mouse.left", "mouse.right", "mouse.middle", "mouse.back", "mouse.forward")
# MAKCU 查询命令名。back/forward 在这台固件上只有 ms1/ms2 有应答，
# side1()/side2() 会超时无回，所以侧键走 ms1/ms2。
PER_KEY = {"mouse.left": "left", "mouse.right": "right", "mouse.middle": "middle",
           "mouse.back": "ms1", "mouse.forward": "ms2"}
# 官方语义：0 无 / 1 物理 / 2 注入 / 3 两者。只认物理位，避免程序自己的注入触发自己。
PHYSICAL_BIT = 1


class KeyProvider:
    name = "none"

    def pressed(self, key: str) -> bool:
        return False

    def snapshot(self) -> dict:
        return {"keys": [], "backend": self.name, "fresh": True, "age_ms": 0.0, "ok": True}

    def close(self) -> None: ...


class NullKeys(KeyProvider):
    name = "none"


class PynputKeys(KeyProvider):
    name = "pynput"

    def __init__(self) -> None:
        from pynput import keyboard, mouse  # type: ignore
        self._down: set[str] = set()
        self._listener = keyboard.Listener(on_press=self._on, on_release=self._off)
        self._listener.daemon = True
        self._listener.start()
        self._mouse_listener = mouse.Listener(on_click=self._mouse_click)
        self._mouse_listener.daemon = True
        self._mouse_listener.start()

    @staticmethod
    def _norm(k) -> str:
        try:
            from pynput import keyboard  # type: ignore
            if isinstance(k, keyboard.Key):
                return {"ctrl_l":"ctrl", "ctrl_r":"ctrl", "shift_l":"shift", "shift_r":"shift", "alt_l":"alt", "alt_r":"alt", "cmd_l":"cmd", "cmd_r":"cmd"}.get(k.name.lower(), k.name.lower())
            if isinstance(k, keyboard.KeyCode) and k.char:
                return k.char.lower()
        except Exception:
            pass
        return str(k).lower()

    def _mouse_click(self, x, y, button, pressed):
        key = {"left": "mouse.left", "right": "mouse.right", "middle": "mouse.middle",
               "x1": "mouse.back", "x2": "mouse.forward"}.get(getattr(button, "name", ""))
        if key:
            if pressed: self._down.add(key)
            else: self._down.discard(key)

    def _on(self, k) -> None:
        self._down.add(self._norm(k))

    def _off(self, k) -> None:
        self._down.discard(self._norm(k))

    def pressed(self, key: str) -> bool:
        return key.lower() in self._down

    def snapshot(self) -> dict:
        return {"keys": sorted(self._down), "backend": self.name, "fresh": True,
                "age_ms": 0.0, "ok": True}

    def close(self) -> None:
        try:
            self._listener.stop()
            self._mouse_listener.stop()
        except Exception:
            pass


class QuartzKeys(KeyProvider):
    name = "quartz"

    def __init__(self) -> None:
        import ctypes
        self._q=ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        self._q.CGEventSourceKeyState.argtypes=[ctypes.c_int,ctypes.c_uint16]
        self._q.CGEventSourceKeyState.restype=ctypes.c_bool
        self._q.CGEventSourceButtonState.argtypes=[ctypes.c_int,ctypes.c_uint32]
        self._q.CGEventSourceButtonState.restype=ctypes.c_bool
        self._state=1  # kCGEventSourceStateHIDSystemState
    def pressed(self,key:str) -> bool:
        from .bindings import MOUSE_IDS
        key = key.lower()
        if key in MOUSE_IDS:
            return bool(self._q.CGEventSourceButtonState(self._state, MOUSE_IDS[key]))
        code = MAC_KEYCODES.get(key)
        codes = code if isinstance(code, tuple) else (() if code is None else (code,))
        return any(self._q.CGEventSourceKeyState(self._state, c) for c in codes)
    def close(self) -> None:pass


class MakcuKeys(KeyProvider):
    """从 MAKCU 逐键查询物理鼠标按键。后台单线程轮询，主线程只读缓存。

    为什么不是一次拿掩码：这台固件的 km.buttons() 恒返回 0，跟按不按键无关；
    km.buttons(1) 事件流也不推送物理按键（实测 100 秒零事件）。
    真正可用的是 km.left() / km.right() / km.middle() / km.ms1() / km.ms2() 单键查询，
    批量写一次能 14.8ms 收齐 5 个键。

    失败即视为"全部松开"：串口断了、超时了，输出必须停，不能靠陈旧状态继续推鼠标。
    """

    name = "makcu"

    def __init__(self, link, keys=None, poll_ms: float = 14.0, full_every: int = 3,
                 stale_ms: float = 200.0) -> None:
        self.link = link
        self.names = [str(n) for n in (keys or ("left", "right", "middle", "ms1", "ms2"))]
        self.poll_s = max(float(poll_ms), 6.0) / 1000.0
        self.full_every = max(int(full_every), 1)
        self.stale_s = max(float(stale_ms), 30.0) / 1000.0
        self._values = {name: 0 for name in self.names}
        self._priority = ("left", "right")
        self._stamp = {name: 0.0 for name in self.names}
        self._last_ok = 0.0
        self._ok = False
        self._errs = 0
        self._reads = 0
        self._stop = None
        self._thread = None
        self._start()

    # ---- 轮询 ----
    def _start(self) -> None:
        import threading
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="makcu-keys", daemon=True)
        self._thread.start()

    def _poll_names(self, cycle: int) -> list[str]:
        """快键每轮查询，慢键均摊到 full_every 轮，避免周期性五键长占串口。"""
        fast = [name for name in self._priority if name in self._values]
        slow = [name for name in self.names if name not in fast]
        if not slow:
            return fast
        count = max(1, (len(slow) + self.full_every - 1) // self.full_every)
        offset = (cycle * count) % len(slow)
        return fast + [slow[(offset + i) % len(slow)] for i in range(count)]

    def _loop(self) -> None:
        assert self._stop is not None
        cycle = 0
        # 默认每轮两个快键加一个轮换慢键；三轮仍覆盖全部按键，不增加总查询数。
        while not self._stop.is_set():
            t0 = time.perf_counter()
            names = self._poll_names(cycle)
            values = self.link.poll_buttons(names)
            now = time.perf_counter()
            if values:
                for name, value in values.items():
                    if name in self._values:
                        self._values[name] = int(value)
                        self._stamp[name] = now
                self._last_ok = now
                self._ok = True
                self._reads += 1
            else:
                self._errs += 1
            cycle += 1
            remain = self.poll_s - (time.perf_counter() - t0)
            if remain > 0:
                self._stop.wait(remain)

    # ---- 查询 ----
    def _age(self, name: str) -> float:
        return time.perf_counter() - self._stamp.get(name, 0.0)

    @property
    def fresh(self) -> bool:
        return self._ok and (time.perf_counter() - self._last_ok) <= self.stale_s

    def pressed(self, key: str) -> bool:
        name = PER_KEY.get(key.lower())
        if name is None or not self.fresh:
            return False
        if self._age(name) > self.stale_s:
            return False
        return bool(int(self._values.get(name, 0)) & PHYSICAL_BIT)

    def set_priority(self, names) -> None:
        self._priority = tuple(dict.fromkeys(n for n in names if n in self._values))

    def pressed_recent(self, key: str, max_age_s: float = 0.06) -> bool:
        name = PER_KEY.get(key.lower())
        return bool(name is not None and self.pressed(key) and self._age(name) <= max_age_s)

    def down_keys(self) -> list[str]:
        if not self.fresh:
            return []
        return [key for key in MAKCU_KEYS if self.pressed(key)]

    def snapshot(self) -> dict:
        age = (time.perf_counter() - self._last_ok) * 1000.0 if self._ok else 99999.0
        return {"keys": self.down_keys(), "backend": self.name, "fresh": self.fresh,
                "ok": self._ok, "age_ms": age, "reads": self._reads, "errors": self._errs,
                "raw": {name: int(self._values.get(name, 0)) for name in self.names},
                "port": getattr(self.link, "port", "")}

    def close(self) -> None:
        if self._stop is not None:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None


def build(cfg: dict | None = None, link=None) -> KeyProvider:
    cfg = cfg or {}
    mode = str(cfg.get("backend", "auto")).lower()
    if mode == "makcu":
        if link is None:
            raise RuntimeError("MAKCU 输入需要已连接的 MAKCU 串口链路")
        return MakcuKeys(link,
                         keys=cfg.get("keys") or None,
                         poll_ms=float(cfg.get("poll_ms", 14)),
                         full_every=int(cfg.get("full_every", 3)),
                         stale_ms=float(cfg.get("stale_ms", 200)))
    if mode == "windows":
        from .windows_input import acquire_remote
        return acquire_remote(cfg.get("remote") or {})
    import sys
    order = (["quartz", "pynput"] if sys.platform == "darwin" else ["pynput"]) if mode == "auto" else [mode]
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
    """把按键状态 + 界面模拟合并成"当前哪个模式生效"。

    MAKCU 模式下全部功能只靠鼠标：
      左/右键按住 -> 锁定（由 bindings 规则决定）
      中键单击     -> 总开关（暂停 / 恢复）
      后侧键单击   -> 切换行为档位
      前侧键单击   -> 切换自动开火总开关请求
    """
    provider: KeyProvider = field(default_factory=NullKeys)
    keys: dict = field(default_factory=lambda: {"rifle": "f", "sniper": "g"})
    pause_key: str = "f8"
    cycle_key: str = ""
    trigger_key: str = ""
    sim_hold: bool = False
    sim_mode: str = "rifle"
    paused: bool = False
    _pause_latch: bool = False
    _pause_hold_since: float = 0.0
    _last_pause: float = 0.0
    _cycle_latch: bool = False
    _trigger_latch: bool = False
    profile_cycle: int = 0
    trigger_cycle: int = 0
    custom: dict | None = None

    def _edge(self, key: str, latch: str, cooldown_s: float) -> bool:
        if not key:
            return False
        try:
            down = bool(self.provider.pressed(key))
        except Exception:
            down = False
        was = getattr(self, latch)
        setattr(self, latch, down)
        if not down or was:
            return False
        now = time.perf_counter()
        if now - getattr(self, "_last_edge", 0.0) < cooldown_s:
            return False
        setattr(self, "_last_edge", now)
        return True

    pause_hold_s: float = 0.55

    def poll(self) -> None:
        """总开关用【长按】切换：滚轮键太容易误触，单击就暂停会让人以为程序坏了。"""
        now = time.perf_counter()
        try:
            down = bool(self.provider.pressed(self.pause_key))
        except Exception:
            down = False
        if not down:
            self._pause_hold_since = 0.0
            self._pause_latch = False
            return
        if self._pause_hold_since == 0.0:
            self._pause_hold_since = now
        if self._pause_latch:
            return
        if now - self._pause_hold_since >= self.pause_hold_s and now - self._last_pause > 0.4:
            self.paused = not self.paused
            self._last_pause = now
            self._pause_latch = True
        # 档位 / 扳机切换用独立边沿，互不干扰
        self.profile_cycle += int(self._cycle_edge(self.cycle_key))
        self.trigger_cycle += int(self._cycle_edge(self.trigger_key))

    def _cycle_edge(self, key: str) -> bool:
        if not key:
            return False
        try:
            down = bool(self.provider.pressed(key))
        except Exception:
            down = False
        if not down:
            setattr(self, "_last_cycle_" + key.replace(".", "_"), False)
            return False
        attr = "_last_cycle_" + key.replace(".", "_")
        if getattr(self, attr, False):
            return False
        setattr(self, attr, True)
        return True

    def active_mode(self) -> str | None:
        """返回当前生效的模式名（sniper 优先），没有按键按下返回 None。"""
        if self.paused:
            return None
        if self.custom and self.custom["enable"]:
            aim, trigger = self.selected_rules()
            if aim is None and trigger is None: return None
            return "custom:" + (aim["id"] if aim else "-") + ":" + (trigger["id"] if trigger else "-")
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

    def selected_rules(self):
        from .bindings import select_rules
        if self.paused or not self.custom: return None, None
        def pressed(key):
            try: return self.provider.pressed(key)
            except Exception: return False
        return select_rules(self.custom, pressed)

    @property
    def aim_down(self):
        if self.custom and self.custom["enable"]: return self.selected_rules()[0] is not None
        return self.active

    @property
    def active(self) -> bool:
        return self.active_mode() is not None

    @property
    def trigger_down(self) -> bool:
        if self.custom and self.custom["enable"]: return self.selected_rules()[1] is not None
        return self.active
