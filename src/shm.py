"""采集桥传输层：socket(JPEG) / shm(共享内存双缓冲)。

测过的数（1080p，M1 Pro）：
    socket + JPEG q92   编码 5.8ms + 传输/解码 7.7ms  ≈ 每帧 +13-18ms，50fps
    socket + raw BGR    6MB/帧 → 6fps，直接堵死（Python 里 sendall/recv 各拷一遍）
    shm + raw BGR       写 6MB ≈ 0.3ms，额外延迟 <1ms，可跑满帧率

所以默认走 shm；跨机器（Windows 游戏机直采）时才用 socket。
"""
from __future__ import annotations

import mmap
import os
import struct
import time
from pathlib import Path

import numpy as np

HDR = struct.Struct("<4sQQIIIII")     # magic seq ts_ns w h stride fmt buf_idx
HDR_SIZE = 64
MAGIC = b"DFS1"


def _layout(w: int, h: int) -> tuple[int, int]:
    stride = w * 3
    return stride, HDR_SIZE + stride * h * 2      # 双缓冲


class ShmWriter:
    """服务端：交替写两个缓冲，用 seq 奇偶做无锁保护。"""

    def __init__(self, path: str, w: int, h: int):
        self.path = Path(path)
        stride, size = _layout(w, h)
        self.w, self.h, self.stride = w, h, stride
        if self.path.exists():
            self.path.unlink()
        self.fd = os.open(str(self.path), os.O_CREAT | os.O_RDWR, 0o666)
        os.ftruncate(self.fd, size)
        self.mm = mmap.mmap(self.fd, size)
        # 直接对 mmap 建 numpy 视图：写入只做一次 memcpy（tobytes 会多拷一遍 6MB）
        self._np = np.frombuffer(self.mm, dtype=np.uint8)
        self.seq = 0
        self.idx = 0
        self.mm[0:HDR.size] = HDR.pack(MAGIC, 0, 0, w, h, stride, 0, 0)
        os.chmod(self.path, 0o666)

    def write(self, img: np.ndarray, ts_ns: int) -> None:
        h, w = img.shape[:2]
        if (w, h) != (self.w, self.h):
            # 分辨率变了就重开
            self.close()
            self.__init__(str(self.path), w, h)
        self.seq += 1
        self.mm[4:12] = struct.pack("<Q", self.seq | 1)     # 奇数 = 正在写
        off = HDR_SIZE + self.idx * self.stride * self.h
        n = self.stride * self.h
        self._np[off:off + n] = img.reshape(-1)
        self.mm[0:HDR.size] = HDR.pack(MAGIC, self.seq + 1, ts_ns,
                                          w, h, self.stride, 0, self.idx)
        self.idx ^= 1
        self.seq += 1

    def close(self) -> None:
        view = getattr(self, "_np", None)
        if view is not None:
            del self._np
            del view
        mm = getattr(self, "mm", None)
        if mm is not None and not mm.closed:
            mm.close()
        fd = getattr(self, "fd", None)
        if fd is not None:
            os.close(fd)
            self.fd = None


class ShmReader:
    def __init__(self, path: str):
        self.path = Path(path)
        self.fd = None
        self.mm = None
        self.last_seq = 0
        self.last_ts = 0
        self.w = self.h = self.stride = 0
        self.idx = 0
        self._open()

    def _open(self) -> None:
        self.fd = os.open(str(self.path), os.O_RDONLY)
        size = os.fstat(self.fd).st_size
        self.mm = mmap.mmap(self.fd, size, prot=mmap.PROT_READ)
        # 关键：把当前 seq 当基线。陈旧的共享内存文件里还留着上一轮最后一帧，
        # 不设基线的话客户端会把它当成"新帧"，于是采集桥没在跑也显示"已启动"。
        try:
            magic, seq, ts, *_ = HDR.unpack_from(self.mm, 0)
            if magic == MAGIC and not seq % 2:
                self.last_seq, self.last_ts = seq, ts
        except Exception:
            pass

    def read(self, tries: int = 3) -> tuple[np.ndarray, int] | None:
        for _ in range(tries):
            try:
                magic, seq, ts, w, h, stride, _fmt, idx = HDR.unpack_from(self.mm, 0)
            except Exception:
                return None
            if magic != MAGIC or seq % 2 or seq == self.last_seq or ts <= self.last_ts:
                return None
            off = HDR_SIZE + idx * stride * h
            buf = self.mm[off:off + stride * h]
            magic2, seq2, *_ = HDR.unpack_from(self.mm, 0)
            if magic2 != MAGIC or seq2 != seq:
                continue
            self.last_seq = seq
            self.last_ts = ts
            img = np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
            return img, ts
        return None

    def close(self) -> None:
        try:
            if self.mm:
                self.mm.close()
            if self.fd is not None:
                os.close(self.fd)
        except Exception:
            pass
