"""逐模型逐 EP 参数测延迟（每个组合独立子进程，避免 CoreML 编译缓存/内存互相污染）。

    .venv/bin/python tools/bench_eps.py                # 全部模型 × 4 组参数
    .venv/bin/python tools/bench_eps.py --only 01 12   # 只测指定名次

产物：models/bench_eps.json
字段：median / p90 / first_run / cpu_ms（对照，用来判断有没有悄悄掉回 CPU）
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models" / "榜单"

RUNNER = r"""
import json, statistics, sys, time
import numpy as np
import onnxruntime as ort
path, size, opt_json = sys.argv[1], int(sys.argv[2]), sys.argv[3]
opt = json.loads(opt_json)
so = ort.SessionOptions(); so.log_severity_level = 3
so.intra_op_num_threads = 2
providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
kw = {"provider_options": [opt, {}]} if opt else {}
t0 = time.perf_counter()
try:
    sess = ort.InferenceSession(path, sess_options=so, providers=providers, **kw)
except Exception as e:
    print(json.dumps({"error": str(e)[:200]})); raise SystemExit(0)
load_ms = (time.perf_counter() - t0) * 1000
shape = sess.get_inputs()[0].shape
h = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else size
w = shape[3] if len(shape) == 4 and isinstance(shape[3], int) else size
x = np.random.rand(1, 3, h, w).astype(np.float32)
n = sess.get_inputs()[0].name
t = time.perf_counter(); sess.run(None, {n: x}); first = (time.perf_counter() - t) * 1000
ts = []
for _ in range(15):
    t = time.perf_counter(); sess.run(None, {n: x}); ts.append((time.perf_counter() - t) * 1000)
print(json.dumps({
    "load_ms": round(load_ms, 1),
    "first_run_ms": round(first, 1),
    "median": round(statistics.median(ts), 2),
    "p90": round(float(np.percentile(ts, 90)), 2),
    "providers": sess.get_providers(),
}))
"""

OPTIONS = {
    "default": {},
    "mlprogram": {"ModelFormat": "MLProgram"},
    "mlprogram+static": {"ModelFormat": "MLProgram", "RequireStaticInputShapes": "1"},
    "cpu_only": None,          # 特殊：只给 CPU provider
}


def run_one(path: Path, size: int, name: str, opt) -> dict:
    py = str(ROOT / ".venv" / "bin" / "python")
    if opt is None:
        code = RUNNER.replace(
            'providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]',
            'providers = ["CPUExecutionProvider"]').replace(
            'kw = {"provider_options": [opt, {}]} if opt else {}', "kw = {}")
        args = [py, "-c", code, str(path), str(size), "{}"]
    else:
        args = [py, "-c", RUNNER, str(path), str(size), json.dumps(opt)]
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=300)
        line = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
        if not line:
            return {"error": (out.stderr or out.stdout)[-200:]}
        d = json.loads(line[-1])
        d["option"] = name
        return d
    except Exception as e:
        return {"error": repr(e)[:200], "option": name}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="名次前缀，如 01 12")
    ap.add_argument("--out", default="models/bench_eps.json")
    args = ap.parse_args()

    files = sorted(MODELS.glob("*.onnx"))
    if args.only:
        files = [f for f in files if f.name[:2] in args.only]
    results = {}
    for f in files:
        # 输入尺寸以模型自身 shape 为准；文件名里的数字不可靠（"0520" 里有 "052"）
        size = 640
        entry = {"file": f.name, "input": size, "eps": {}}
        for name, opt in OPTIONS.items():
            r = run_one(f, size, name, opt)
            entry["eps"][name] = r
            got = f"{r.get('median', 'ERR')}"
            print(f"{f.name[:34]:36s} {name:18s} {got:>8} ms  "
                  f"{('cpu_ref' if name == 'cpu_only' else '')}", flush=True)
        # 判定有没有悄悄掉回 CPU
        coreml = [v.get("median") for k, v in entry["eps"].items()
                  if k != "cpu_only" and isinstance(v.get("median"), (int, float))]
        cpu = entry["eps"].get("cpu_only", {}).get("median")
        entry["best_option"] = None
        if coreml:
            best = min(coreml)
            entry["best_median"] = best
            if cpu and best > cpu * 0.8:
                entry["fallback_to_cpu"] = True
            else:
                entry["fallback_to_cpu"] = False
            for k, v in entry["eps"].items():
                if k != "cpu_only" and v.get("median") == best:
                    entry["best_option"] = k
                    break
        results[f.name] = entry

    out = ROOT / args.out
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")
    print(f"\n{'模型':36s} {'最佳ms':>8} {'参数':22s} {'CPU对照':>9} 掉CPU")
    for name, e in results.items():
        print(f"{name[:34]:36s} {str(e.get('best_median')):>8} "
              f"{str(e.get('best_option')):22s} {str(e['eps'].get('cpu_only', {}).get('median')):>9} "
              f"{'是' if e.get('fallback_to_cpu') else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
