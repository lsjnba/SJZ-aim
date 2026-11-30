"""源代码与冻结App共用的资源/数据路径；App本体永不写入运行数据。"""
from __future__ import annotations
import json,os,shutil,sys,tempfile
from pathlib import Path

APP_NAME='视觉控制台'
APP_VERSION='0.3.6'
BUNDLE_ID='com.lsjnba.sjzaim'
SOURCE_ROOT=Path(__file__).resolve().parents[1]

def is_frozen():return bool(getattr(sys,'frozen',False))
def resource_root():return Path(getattr(sys,'_MEIPASS',SOURCE_ROOT)) / 'default_resources' if is_frozen() else SOURCE_ROOT
def data_root():
    override=os.environ.get('VISION_DATA_DIR')
    if override:return Path(override).expanduser().resolve()
    return Path.home()/'Library/Application Support'/APP_NAME if is_frozen() else SOURCE_ROOT

def initialize_data():
    root=data_root()
    if root==SOURCE_ROOT and not is_frozen():return root
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    for rel in ['configs','models','logs','runtime','replay','reports']:(root/rel).mkdir(exist_ok=True)
    # Copy only metadata/defaults; never overwrite user imports, parameters or reports on upgrade.
    for rel in ['configs/games.yaml','models/registry.yaml','models/rankings.json']:
        source=resource_root()/rel;target=root/rel
        if not target.exists() and source.exists():shutil.copy2(source,target)
    config=root/'configs/config.yaml'
    if not config.exists():
        import yaml
        doc=yaml.safe_load((resource_root()/'configs/config.yaml').read_text())
        doc['capture']['backend']='mock';doc['detect']['backend']='mock';doc['output']['backend']='null'
        doc['trigger']['enable']=False;doc['recoil']['enable']=False
        doc['capture']['bridge'].update(shm_path=str(root/'runtime/frame.shm'),socket=str(root/'runtime/capture.sock'))
        doc['detect']['registry']=str(root/'models/registry.yaml');doc['log']['dir']=str(root/'logs')
        config.write_text(yaml.safe_dump(doc,allow_unicode=True,sort_keys=False))
    # Seeded metadata is not proof that the corresponding binary was installed.
    registry=root/'models/registry.yaml'
    if registry.exists() and not (root/'.bootstrap_v1').exists():
        import yaml
        doc=yaml.safe_load(registry.read_text())
        for row in doc.get('models',[]):row['available']=(root/row['file']).is_file() and not row.get('archived',False)
        registry.write_text(yaml.safe_dump(doc,allow_unicode=True,sort_keys=False));(root/'.bootstrap_v1').write_text('1\n')
    return root

def task_command(task:str,args:list[str]):
    if task not in ('model-catalog','capture-server','onnx-check'):raise ValueError('未知应用子任务')
    if is_frozen():return sys.executable,['--task',task,*args]
    script={'model-catalog':'model_catalog.py','capture-server':'capture_server.py','onnx-check':'packaging_onnx_check.py'}[task]
    return sys.executable,[str(SOURCE_ROOT/'tools'/script),*args]

def native_capture_path():
    """Only locate our built helper; never compile/download executables at runtime."""
    return (Path(sys._MEIPASS)/'native/capture_native' if is_frozen()
            else SOURCE_ROOT/'build/native/capture_native')
