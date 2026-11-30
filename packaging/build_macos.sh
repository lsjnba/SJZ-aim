#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PY=${PY:-"$ROOT/.venv/bin/python"}
"$PY" packaging/prepare.py
PYTHONPATH="$ROOT/.build-tools${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m PyInstaller --noconfirm --clean --distpath "$ROOT/dist.noindex" --workpath "$ROOT/build/pyinstaller.noindex" packaging/visual_console.spec
APP="$ROOT/dist.noindex/视觉控制台.app"
codesign --verify --deep --strict --verbose=2 "$APP"
STAGE="$ROOT/build/dmg-stage.noindex"
rm -rf "$STAGE";mkdir -p "$STAGE" "$ROOT/release"
ditto "$APP" "$STAGE/视觉控制台.app"
ln -s /Applications "$STAGE/Applications"
cp packaging/安装说明.txt "$STAGE/安装说明.txt"
cp -R packaging/generated/default_resources/licenses "$STAGE/第三方许可"
VERSION=$("$PY" -c 'from src.runtime import APP_VERSION; print(APP_VERSION)')
DMG="$ROOT/release/VisionConsole-$VERSION-macOS-arm64.dmg"
hdiutil create -ov -volname "视觉控制台 $VERSION" -srcfolder "$STAGE" -format UDZO "$DMG"
hdiutil verify "$DMG"
(cd "$ROOT/release"; shasum -a 256 "$(basename "$DMG")") | tee "$DMG.sha256"
printf '\nDMG: %s\n' "$DMG"
