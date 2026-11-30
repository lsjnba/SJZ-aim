"""Mount DMG, copy its App and verify isolated runtime/catalog/CoreML/GUI/bridge.
Run on macOS with a source Delta01 ONNX only as a local test input (not bundled).
"""
import subprocess,os,json,sys,plistlib,shutil,tempfile,time,hashlib,argparse
from pathlib import Path
root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--dmg',type=Path,default=root/'release/VisionConsole-0.2.6-macOS-arm64.dmg')
parser.add_argument('--model',type=Path,required=True,help='local Delta01 fixture, five classes: enemy/head/teammate/bot/downed')
parser.add_argument('--out',type=Path,default=root/'reports/local/package_validation.json')
args=parser.parse_args();args.out=args.out.resolve();args.out.parent.mkdir(parents=True,exist_ok=True)
records=[];result={};mount=None
scratch=Path(tempfile.mkdtemp(prefix='vc-install-',suffix='.noindex',dir='/tmp'));data=scratch/'data';data.mkdir();env={'HOME':str(Path.home()),'PATH':'/usr/bin:/bin','TMPDIR':'/tmp'}
def run(args,timeout=120,expected=0):
 p=subprocess.run(list(map(str,args)),cwd='/tmp',env=env,text=True,capture_output=True,timeout=timeout)
 records.append({'command':list(map(str,args)),'cwd':'/tmp','env':env,'stdout':p.stdout,'stderr':p.stderr,'exit_status':p.returncode});print(args[0],args[-2:],p.returncode,flush=True)
 if p.returncode!=expected:raise RuntimeError(p.stderr or p.stdout)
 return p
try:
 dmg=args.dmg.resolve()
 run(['hdiutil','verify',dmg]);p=run(['hdiutil','attach','-readonly','-nobrowse','-plist',dmg]);doc=plistlib.loads(p.stdout.encode());mount=Path(next(x['mount-point'] for x in doc['system-entities'] if 'mount-point' in x))
 assert (mount/'Applications').is_symlink() and os.readlink(mount/'Applications')=='/Applications'
 app=scratch/'Applications/视觉控制台.app';app.parent.mkdir();run(['ditto',mount/'视觉控制台.app',app]);run(['codesign','--verify','--deep','--strict',app]);run(['hdiutil','detach',mount]);mount=None
 # Check every native binary, not just QtCore or the main executable.
 native=[]
 for path in app.rglob('*'):
  if not path.is_file() or path.is_symlink():continue
  with path.open('rb') as stream:magic=stream.read(4)
  if magic in [b'\xcf\xfa\xed\xfe',b'\xfe\xed\xfa\xcf',b'\xca\xfe\xba\xbe']:native.append(path)
 import re
 scan=subprocess.run(['otool','-arch','arm64','-l',*map(str,native)],capture_output=True,text=True,check=True)
 versions=[];kind=None
 for line in scan.stdout.splitlines():
  line=line.strip()
  if line.startswith('cmd '):kind=line[4:]
  if (kind=='LC_BUILD_VERSION' and line.startswith('minos ')) or (kind=='LC_VERSION_MIN_MACOSX' and line.startswith('version ')):
   value=line.split()[1];parts=tuple(map(int,value.split('.')));versions.append(parts+(0,)*(3-len(parts)))
 declared=plistlib.loads((app/'Contents/Info.plist').read_bytes())['LSMinimumSystemVersion'];parts=tuple(map(int,declared.split('.')));minimum=parts+(0,)*(3-len(parts))
 assert versions and max(versions)<=minimum,f'Native binary minimum {max(versions)} exceeds declared {minimum}'
 result['compatibility']={'declared_minimum':declared,'observed_maximum':'.'.join(map(str,max(versions))),'native_files_checked':len(native)}
 binary=app/'Contents/MacOS/视觉控制台';base=[binary,'--data-dir',data]
 helper=app/'Contents/Frameworks/native/capture_native'
 assert helper.is_file(),'Missing native capture helper'
 p=run([helper,'--self-test']);native_check=json.loads(p.stdout);assert native_check['shared_memory_selftest'] and not native_check['camera_opened'];result['native_capture_helper']=native_check
 run(base+['--packaging-check',data/'check.json']);check=json.loads((data/'check.json').read_text());assert check['frozen'] and check['config_writable'] and all(str(app) in p for p in check['modules'].values());result['independent_runtime']=check
 config=data/'configs/config.yaml';config.write_text(config.read_text()+'\n# verification upgrade marker\n');config_hash=hashlib.sha256(config.read_bytes()).hexdigest();run(base+['--packaging-check',data/'check2.json']);assert hashlib.sha256(config.read_bytes()).hexdigest()==config_hash;result['user_config_preserved']=True
 run(base+['--task','model-catalog','list']);model=args.model.resolve(strict=True)
 run(base+['--task','model-catalog','import','--game','delta_force','--file',model]);roles=data/'roles.json';roles.write_text(json.dumps({'0':'enemy','1':'head','2':'teammate','3':'bot','4':'downed'}));run(base+['--task','model-catalog','confirm','--game','delta_force','--id','01','--roles',roles]);result['catalog_task_import_confirm']=True
 run(base+['--task','onnx-check','--file',model,'--out',data/'onnx.json']);result['onnx']=json.loads((data/'onnx.json').read_text());assert 'CoreMLExecutionProvider' in result['onnx']['providers']
 run(base+['--gui-selftest',data/'gui.json']);result['gui']=json.loads((data/'gui.json').read_text());assert len(result['gui']['pages'])==4;shutil.copy2(data/'gui.png',args.out.with_suffix('.png'))
 bridge_args=base+['--task','capture-server','--source','mock','--width','320','--height','180','--fps','30','--transport','shm','--shm',scratch/'frame.shm','--socket',scratch/'capture.sock']
 process=subprocess.Popen(list(map(str,bridge_args)),cwd='/tmp',env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 try:
  for _ in range(100):
   if (scratch/'frame.shm').exists():break
   if process.poll() is not None:break
   time.sleep(.1)
  assert (scratch/'frame.shm').exists();time.sleep(.8)
  sys.path.insert(0,str(root));from src.shm import ShmReader
  reader=ShmReader(str(scratch/'frame.shm'));frame=None
  for _ in range(40):
   frame=reader.read()
   if frame is not None:break
   time.sleep(.025)
  reader.close();assert frame is not None
  result['capture_bridge']={'frame_shape':list(frame[0].shape),'timestamp_ns':frame[1],'socket_mode':oct((scratch/'capture.sock').stat().st_mode & 0o777)}
 finally:
  process.terminate();stdout,stderr=process.communicate(timeout=10);records.append({'command':list(map(str,bridge_args)),'stdout':stdout,'stderr':stderr,'exit_status':process.returncode})
 assert process.returncode==0;result['app']=str(app);result['data']=str(data);result['dmg_sha256']=hashlib.sha256(dmg.read_bytes()).hexdigest();result['dmg_bytes']=dmg.stat().st_size;result['passed']=True
except Exception as error:
 result['passed']=False;result['error']=str(error);raise
finally:
 if mount:run(['hdiutil','detach',mount])
 if 'app' in locals() and app.exists():run(['/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister','-u',app])
 args.out.write_text(json.dumps({'result':result,'commands':records},ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))
