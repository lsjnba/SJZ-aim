"""从共享内存录一段真实对局，给 A/B 用。

    .venv/bin/python tools/record_clip.py --seconds 20

产物：replay/<游戏ID>/game_YYYYmmdd_HHMMSS_pN.mp4
"""
from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.games import ROOT, get_game
from src.shm import ShmReader  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--fps", type=float, default=60.0, help="落盘帧率（源是 120，默认抽一半）")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--game", default="delta_force")
    ap.add_argument("--rotate-minutes", type=float, default=5.0,
                    help="每段多少分钟落一个文件（崩溃最多丢这一段的尾巴）")
    args = ap.parse_args()

    game = get_game(args.game)
    r = ShmReader("/tmp/dfaim_frame.shm")
    first = None
    t0 = time.time()
    while first is None and time.time() - t0 < 5:
        first = r.read()
        time.sleep(0.004)
    if first is None:
        print("没有帧：先双击『启动全部.command』")
        return 2
    h, w = first[0].shape[:2]
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / game.replay_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    stop = {"flag": False}

    def _on_signal(signum, _frame):
        stop["flag"] = True

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    interval = 1.0 / args.fps
    seg_seconds = max(args.rotate_minutes * 60.0, 10.0)
    n_total = 0
    files: list[tuple[Path, int]] = []
    t_start = time.perf_counter()
    next_t = time.perf_counter()
    t_log = time.perf_counter()
    seg_idx = 0

    def new_writer():
        nonlocal seg_idx
        seg_idx += 1
        path = out_dir / f"game_{time.strftime('%Y%m%d_%H%M%S')}_p{seg_idx}.mp4"
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (w, h))
        return path, vw, 0

    out, vw, n_seg = new_writer()
    # 静止画面不写盘：之前一次录了 20 分钟 Windows 桌面，白占 800MB
    last_sig = None
    static_since = None
    skipped = 0
    seg_t0 = time.perf_counter()
    print(f"开始录制：{out.name}（每 {args.rotate_minutes:g} 分钟分段，"
          f"Ctrl-C/关闭窗口都会正常收尾）", flush=True)

    while not stop["flag"] and (time.perf_counter() - t_start) < args.seconds:
        got = r.read()
        if got is None:
            time.sleep(0.001)
            continue
        img, _ts = got
        now = time.perf_counter()
        if now >= next_t:
            sig = img[::16, ::16].tobytes()
            still = last_sig is not None and sig == last_sig
            last_sig = sig
            if still:
                static_since = static_since or now
                if now - static_since > 3.0:
                    skipped += 1
                    next_t += interval
                    if skipped == 60:
                        print("画面静止超过 3 秒，暂停写盘（切到游戏画面会自动继续）",
                              flush=True)
                    continue
            else:
                static_since = None
            vw.write(img)
            n_seg += 1
            n_total += 1
            next_t += interval
            if now - t_log >= 10:
                t_log = now
                size = out.stat().st_size / 1e6 if out.exists() else 0
                print(f"录制中：本段 {n_seg} 帧 / 共 {n_total} 帧，"
                      f"{size:.0f}MB，{out.name}", flush=True)
            if now - seg_t0 >= seg_seconds:
                vw.release()
                files.append((out, n_seg))
                print(f"分段完成：{out.name}（{n_seg} 帧）", flush=True)
                out, vw, n_seg = new_writer()
                seg_t0 = now

    # 收尾：必须 release，否则 mp4 没有索引，整段打不开
    vw.release()
    files.append((out, n_seg))
    print(f"录制结束：共 {n_total} 帧，{len(files)} 段，跳过静止帧 {skipped}",
          flush=True)
    for path, n in files:
        size = path.stat().st_size / 1e6 if path.exists() else 0
        print(f"  {path}  {n} 帧  {size:.0f}MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
