"""Generate a code-native app icon, safe defaults and dependency notices."""
import importlib.metadata as metadata,json,shutil,subprocess,sys,urllib.request
from pathlib import Path
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'packaging/generated';OUT.mkdir(parents=True,exist_ok=True)
subprocess.run(['bash',str(ROOT/'packaging/build_capture_native.sh')],check=True)
icons=OUT/'AppIcon.iconset';icons.mkdir(exist_ok=True)
for size in [16,32,128,256,512]:
 for scale in [1,2]:
  n=size*scale;image=Image.new('RGBA',(n,n));d=ImageDraw.Draw(image);u=n/1024
  box=lambda pts:tuple(round(x*u) for x in pts)
  d.rounded_rectangle(box((30,30,994,994)),radius=round(210*u),fill='#121d30')
  d.rounded_rectangle(box((152,216,872,808)),radius=round(110*u),fill='#1d3650',outline='#4ed6cc',width=max(1,round(18*u)))
  d.ellipse(box((332,332,692,692)),outline='#7ce5da',width=max(1,round(25*u)))
  d.ellipse(box((475,475,549,549)),fill='#e4faf7')
  for pts in [(512,270,512,376),(512,648,512,754),(270,512,376,512),(648,512,754,512)]:d.line(box(pts),fill='#7ce5da',width=max(1,round(22*u)))
  image.save(icons/f'icon_{size}x{size}{"@2x" if scale==2 else ""}.png')
subprocess.run(['iconutil','-c','icns',str(icons),'-o',str(OUT/'AppIcon.icns')],check=True)
resources=OUT/'default_resources'
for rel in ['configs/config.yaml','configs/games.yaml','models/registry.yaml','models/rankings.json','windows/Windows输入桥.ps1','windows/启动Windows输入桥.cmd','windows/使用说明.txt']:
 target=resources/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,target)
licenses=resources/'licenses';licenses.mkdir(exist_ok=True);rows=[]
for name in ['onnxruntime','opencv-python','numpy','PySide6','PySide6_Essentials','shiboken6','PyYAML','pyserial','Pillow']:
 dist=metadata.distribution(name);folder=licenses/name;folder.mkdir(exist_ok=True)
 (folder/'METADATA.txt').write_text(dist.read_text('METADATA') or '')
 for f in dist.files or []:
  if any(x in str(f).lower() for x in ['license','copying']) and dist.locate_file(f).is_file():
   target=folder/str(f);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(dist.locate_file(f),target)
 rows.append({'name':name,'version':dist.version,'license':dist.metadata.get('License') or dist.metadata.get('License-Expression')})
# Wheels omit some upstream texts. Fetch pinned upstream license texts only, not executable content.
texts={'LGPL-3.0.txt':'https://raw.githubusercontent.com/qt/qtbase/v6.10.0/LICENSES/LGPL-3.0-only.txt',
       'GPL-3.0.txt':'https://raw.githubusercontent.com/qt/qtbase/v6.10.0/LICENSES/GPL-3.0-only.txt',
       'pyserial.txt':'https://raw.githubusercontent.com/pyserial/pyserial/v3.5/LICENSE.txt',
       'Python.txt':'https://raw.githubusercontent.com/python/cpython/v3.12.14/LICENSE'}
for name,url in texts.items():
 target=licenses/name
 if not target.exists():
  with urllib.request.urlopen(url,timeout=30) as response:target.write_bytes(response.read())
(licenses/'inventory.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
(licenses/'README.txt').write_text('Third-party notices; libraries are dynamically linked and unmodified. Qt for Python is used under LGPLv3.\nBuild/relink instructions: https://github.com/lsjnba/SJZ-aim/tree/main/packaging\nQt source: https://code.qt.io/cgit/pyside/pyside-setup.git/ (v6.12.0); https://code.qt.io/cgit/qt/qtbase.git/ (v6.12.0)\nORT: https://github.com/microsoft/onnxruntime/tree/v1.32.0\nOpenCV: https://github.com/opencv/opencv-python (5.1.0.95)\nNo DRM or restrictions on debugging library modifications are imposed by this application.\n')
print(json.dumps(rows,ensure_ascii=False))
