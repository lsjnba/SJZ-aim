# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_dynamic_libs
root=Path(SPECPATH).parent
name='视觉控制台'
import re as _re
_ver=_re.search(r"APP_VERSION='([^']+)'", (root/'src/runtime.py').read_text()).group(1)
a=Analysis([str(root/'mac_entry.py')],pathex=[str(root)],
 binaries=collect_dynamic_libs('onnxruntime')+[(str(root/'build/native/capture_native'),'native')],
 datas=[(str(root/'packaging/generated/default_resources'),'default_resources')],
 hiddenimports=['tools.model_catalog','tools.capture_server','tools.packaging_onnx_check','serial.tools.list_ports_osx','PIL._tkinter_finder'],
 excludes=['torch','ultralytics','matplotlib','scipy','pandas','tkinter','IPython','pytest','onnx','PySide6.QtWebEngineCore','PySide6.QtWebEngineWidgets','PySide6.QtQml','PySide6.QtQuick','PySide6.QtNetwork','PySide6.QtOpenGL','PySide6.QtOpenGLWidgets','PySide6.QtTest','PySide6.QtSql','PySide6.QtXml','PySide6.QtMultimedia','PySide6.QtMultimediaWidgets'],
 noarchive=False)
pyz=PYZ(a.pure)
exe=EXE(pyz,a.scripts,[],exclude_binaries=True,name=name,debug=False,bootloader_ignore_signals=False,strip=False,upx=False,console=False,target_arch='arm64',codesign_identity=None,entitlements_file=None)
coll=COLLECT(exe,a.binaries,a.datas,strip=False,upx=False,name=name)
app=BUNDLE(coll,name=name+'.app',icon=str(root/'packaging/generated/AppIcon.icns'),bundle_identifier='com.lsjnba.sjzaim',
 info_plist={'CFBundleName':name,'CFBundleDisplayName':name,'CFBundleShortVersionString':_ver,'CFBundleVersion':'11','LSMinimumSystemVersion':'26.0','NSHighResolutionCapable':True,'NSAppSleepDisabled':True,'LSUIElement':False,'NSCameraUsageDescription':'用于读取您选择的采集卡画面，进行本机视觉分析；不自动录制或上传。','NSHumanReadableCopyright':'Local experimental visual console; third-party licenses included.','LSApplicationCategoryType':'public.app-category.utilities'})
