#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT/build/native"
xcrun swiftc -O -target arm64-apple-macos26.0 "$ROOT/native/capture_native.swift" -o "$ROOT/build/native/capture_native"
"$ROOT/build/native/capture_native" --self-test
