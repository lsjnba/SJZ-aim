"""探测 ONNX 模型：输入尺寸、输出布局、类别数、精度、opset。

    .venv/bin/python tools/model_probe.py                 # 探 models/ 下全部
    .venv/bin/python tools/model_probe.py --bench          # 顺带测推理延迟
    .venv/bin/python tools/model_probe.py --ep cpu         # 只测 CPU（跟 CoreML 对比）

输出 JSON 到 models/probe.json，并打印表格。
关键：这些榜单模型输入尺寸不统一（640 / 416），不能当成固定 640 用。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def probe(path: Path, ep: str = "coreml") -> dict:
    import onnxruntime as ort

    providers = (["CoreMLExecutionProvider", "CPUExecutionProvider"]
                 if ep == "coreml" else ["CPUExecutionProvider"])
    avail = ort.get_available_providers()
    providers = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(path), sess_options=so, providers=providers)
    load_ms = (time.perf_counter() - t0) * 1000.0
    inp = sess.get_inputs()[0]
    outs = sess.get_outputs()
    shape = inp.shape
    # 动态维度用 fallback
    h = shape[2] if isinstance(shape[2], int) else 640
    w = shape[3] if isinstance(shape[3], int) else 640
    out_shape = outs[0].shape

    # 布局判定：端到端 [1,300,6] / 传统 [1,4+nc,8400]
    layout = "unknown"
    nc = None
    if len(out_shape) == 3:
        a, b = out_shape[1], out_shape[2]
        if isinstance(a, int) and a <= 8 and isinstance(b, int) and b >= 6:
            layout, nc = "e2e", None
        elif isinstance(a, int) and isinstance(b, int):
            layout, nc = "yolo", (a - 4 if a < b else b - 4)

    # 首帧（含 CoreML 编译/预热）+ 稳定延迟
    dummy = np.random.rand(1, 3, h, w).astype(np.float32)
    t_warm = time.perf_counter()
    sess.run(None, {inp.name: dummy})
    warm_ms = (time.perf_counter() - t_warm) * 1000.0
    ts = []
    for _ in range(10):
        t = time.perf_counter()
        sess.run(None, {inp.name: dummy})
        ts.append((time.perf_counter() - t) * 1000.0)
    return {
        "file": path.name,
        "size_mb": round(path.stat().st_size / 1e6, 1),
        "input": [int(v) if isinstance(v, int) else str(v) for v in shape],
        "input_hw": [h, w],
        "output": [int(v) if isinstance(v, int) else str(v) for v in out_shape],
        "layout": layout,
        "nc_from_shape": nc,
        "providers": providers,
        "load_ms": round(load_ms, 1),
        "first_run_ms": round(warm_ms, 1),
        "infer_ms_median": round(float(np.median(ts)), 2),
        "infer_ms_p90": round(float(np.percentile(ts, 90)), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="models")
    ap.add_argument("--ep", default="coreml", choices=["coreml", "cpu"])
    args = ap.parse_args()
    files = sorted(Path(args.dir).glob("*.onnx"))
    if not files:
        print(f"{args.dir}/ 下没有 .onnx")
        return 2
    rows = []
    for f in files:
        try:
            r = probe(f, args.ep)
            rows.append(r)
            print(f"{f.name[:46]:48s} {r['input_hw'][0]:4d} "
                  f"{r['layout']:7s} nc={r['nc_from_shape']} "
                  f"load {r['load_ms']:6.1f}ms first {r['first_run_ms']:7.1f}ms "
                  f"steady {r['infer_ms_median']:6.2f}ms p90 {r['infer_ms_p90']:6.2f}ms")
        except Exception as e:
            print(f"{f.name}: 失败 {e!r}")
    out = Path("models") / f"probe_{args.ep}.json"   # 不往榜单目录里写文件
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
