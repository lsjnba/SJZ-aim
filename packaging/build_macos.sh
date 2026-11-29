#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY=${PY:-"$ROOT/.venv/bin/python"}
"$PY" packaging/prepare.py
PYTHONPATH="$ROOT/.build-tools${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m PyInstaller --noconfirm --clean packaging/visual_console.spec
APP="$ROOT/dist/视觉控制台.app"
codesign --verify --deep --strict --verbose=2 "$APP"
STAGE="$ROOT/build/dmg-stage"
rm -rf "$STAGE";mkdir -p "$STAGE" "$ROOT/release"
ditto "$APP" "$STAGE/视觉控制台.app"
ln -s /Applications "$STAGE/Applications"
cp packaging/安装说明.txt "$STAGE/安装说明.txt"
cp -R packaging/generated/default_resources/licenses "$STAGE/第三方许可"
DMG="$ROOT/release/VisionConsole-0.2.0-macOS-arm64.dmg"
hdiutil create -ov -volname '视觉控制台 0.2.0' -srcfolder "$STAGE" -format UDZO "$DMG"
hdiutil verify "$DMG"
(cd "$ROOT/release"; shasum -a 256 "$(basename "$DMG")") | tee "$DMG.sha256"
printf '\nDMG: %s\n' "$DMG"
