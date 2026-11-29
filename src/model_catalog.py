"""按游戏导入 ONNX。只读取模型元数据，不训练、不推理、不加载 PT。"""
from __future__ import annotations
import ast
import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
import fcntl
import yaml
from .games import ROOT, get_game
from .models import ROLE_CN


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_yaml(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            yaml.safe_dump(doc, stream, allow_unicode=True, sort_keys=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def probe(path: Path) -> dict:
    if path.suffix.lower() != '.onnx':
        raise ValueError('只接受 ONNX；.pt/.engine 不能直接运行。请在另一台机器导出 ONNX，保留模型实际输入尺寸')
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.log_severity_level = 3
    # CPU here is metadata inspection only, not the Mac inference backend.
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError('当前只支持单输入、单检测输出模型；多输入/分割模型需单独适配')
    shape, out = inputs[0].shape, outputs[0].shape
    if len(shape) != 4 or shape[0] != 1 or shape[1] != 3 or not all(isinstance(x,int) and x>0 for x in shape):
        raise ValueError(f'需要固定 [1,3,H,W] 输入，实际为 {shape}；动态输入需单独适配')
    if shape[2] != shape[3]:
        raise ValueError('当前运行预处理仅验证了正方形输入；非正方形模型需适配后再导入，不会修改模型尺寸')
    if inputs[0].type != 'tensor(float)':
        raise ValueError(f'当前预处理要求 float32 输入，实际 {inputs[0].type}；请保留原模型，另行适配')
    raw = session.get_modelmeta().custom_metadata_map.get('names','')
    try:
        names = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        try:
            names = json.loads(raw)
        except (ValueError, TypeError):
            names = {}
    if isinstance(names,list):
        names = dict(enumerate(names))
    if not isinstance(names,dict) or not names:
        raise ValueError('ONNX 缺少可解析 names 元数据，不能猜测类别顺序；请补充元数据后导入')
    names = {int(k):str(v) for k,v in names.items()}
    nc = len(names)
    if sorted(names) != list(range(nc)):
        raise ValueError('类别 ID 必须连续且从 0 开始')
    if len(out) != 3 or out[0] != 1 or not all(isinstance(x,int) and x>0 for x in out):
        raise ValueError(f'不支持的检测输出：{out}')
    if out[2] == 6:
        # Six fields alone cannot tell xyxy/conf/cls ordering: explicit confirmation is required below.
        layout, head = 'e2e', 'v8'
    elif out[1] in (nc+4,nc+5) or out[2] in (nc+4,nc+5):
        channels = out[1] if out[1] in (nc+4,nc+5) else out[2]
        layout,head = 'yolo',('v5' if channels==nc+5 else 'v8')
    else:
        raise ValueError(f'输出通道与 {nc} 个类别不一致：{out}')
    return {'input_hw':shape[2:4],'output_shape':out,'layout':layout,'head':head,'names':names,'nc':nc}


def apply_roles(entry: dict, roles: dict, *, confirm_e2e: bool = False) -> dict:
    entry = copy.deepcopy(entry)
    expected = {int(k) for k in entry['names_meta']}
    try:
        mapping = {int(k):str(v) for k,v in roles.items()}
    except (ValueError, AttributeError):
        raise ValueError('类别映射必须是 JSON 对象：类 ID → 角色') from None
    if set(mapping) != expected:
        raise ValueError('必须明确映射全部类别；不能遗漏、增加或猜测类别 ID')
    if any(role not in ROLE_CN or role=='unknown' for role in mapping.values()):
        raise ValueError('存在未知角色；允许角色：'+', '.join(k for k in ROLE_CN if k!='unknown'))
    if not any(role=='enemy' for role in mapping.values()):
        raise ValueError('至少需要一个明确的 enemy 身体类别')
    if entry['layout']=='e2e' and not confirm_e2e:
        raise ValueError('端到端输出需 --confirm-e2e-xyxy 明确确认字段顺序为 xyxy,conf,cls')
    groups = {}
    entry['class_table'] = []
    for cid in sorted(mapping):
        role = mapping[cid]
        groups.setdefault(role,[]).append(cid)
        raw = entry['names_meta'].get(cid,entry['names_meta'].get(str(cid)))
        entry['class_table'].append({'id':cid,'raw':raw,'role':role})
    entry['role_classes'] = groups
    entry['real_features'] = {'flash':'flash' in groups,'teammate':'teammate' in groups}
    entry['classes'] = sorted(cid for cid,role in mapping.items() if role in ('enemy','bot'))
    entry['exclude_classes'] = sorted(expected-set(entry['classes']))
    entry['validation_status'] = 'ready'
    entry['warnings'] = ['类别映射已由操作者确认；本游戏精度、开镜和灵敏度尚未真机验证']
    return entry


def import_model(file: str | Path, game_id: str, *, registry: str | Path | None = None,
                 roles: dict | None = None, confirm_e2e: bool = False) -> dict:
    game = get_game(game_id)
    source = Path(file).resolve(strict=True)
    info = probe(source)
    digest = file_sha256(source)
    reg = Path(registry) if registry else ROOT/'models/registry.yaml'
    project = reg.resolve().parent.parent
    safe_name = re.sub(r'[^\w.\-]','_',source.name)
    destination = project/game.model_dir/f'{digest[:12]}_{safe_name}'
    destination.parent.mkdir(parents=True,exist_ok=True)
    with (reg.parent/'.registry.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        doc = yaml.safe_load(reg.read_text()) if reg.exists() else {'schema_version':2,'models':[]}
        for row in doc['models']:
            if row.get('game_id')==game_id and row.get('sha256')==digest:
                if row.get('archived'):raise ValueError('该模型已在归档中，未重复导入；请通过完整体检报告和重新筛选恢复')
                expected=project/row['file']
                if expected.is_absolute() and not expected.resolve().is_relative_to((project/'models').resolve()):
                    raise ValueError('注册表模型路径越界')
                restored=False
                if not expected.exists():
                    expected.parent.mkdir(parents=True,exist_ok=True)
                    fd,temp=tempfile.mkstemp(prefix='.restore-',dir=expected.parent);os.close(fd)
                    try:
                        shutil.copy2(source,temp)
                        if file_sha256(Path(temp))!=digest:raise OSError('恢复模型校验失败')
                        os.replace(temp,expected);restored=True
                    finally:
                        if os.path.exists(temp):os.unlink(temp)
                elif file_sha256(expected)!=digest:raise ValueError('本机同名模型内容损坏，未覆盖；请先移走损坏文件')
                row['available']=True
                atomic_yaml(reg,doc)
                return {'id':row['id'],'game_id':game_id,'status':row.get('validation_status'),'duplicate':True,'restored_missing_file':restored}
        entry = {'id':f'{game_id}:{digest[:12]}','rank':99,'game_id':game_id,'name':source.stem,
                 'file':destination.relative_to(project).as_posix(),'available':True,'sha256':digest,
                 'size_mb':round(source.stat().st_size/1024**2,2),'input_hw':info['input_hw'],
                 'output_shape':info['output_shape'],'layout':info['layout'],'head':info['head'],
                 'nc_output':info['nc'],'names_meta':info['names'],
                 'class_table':[{'id':k,'raw':v,'role':'unknown'} for k,v in info['names'].items()],
                 'classes':[],'exclude_classes':sorted(info['names']),'role_classes':{},
                 'recommended_conf':.30,'validation_status':'needs_mapping',
                 'warnings':['类别角色未确认，禁止应用；仅建立游戏分类，不代表已完成游戏适配']}
        if roles is not None:
            entry = apply_roles(entry,roles,confirm_e2e=confirm_e2e)
        if destination.exists():
            if file_sha256(destination)!=digest:
                raise ValueError('目标存在不同内容，禁止覆盖')
        else:
            fd,temp = tempfile.mkstemp(prefix='.import-',dir=destination.parent)
            os.close(fd)
            try:
                shutil.copy2(source,temp)
                if file_sha256(Path(temp))!=digest:
                    raise OSError('复制校验失败')
                os.replace(temp,destination)
            finally:
                if os.path.exists(temp):os.unlink(temp)
        doc['models'].append(entry)
        atomic_yaml(reg,doc)
    return {'id':entry['id'],'game_id':game_id,'status':entry['validation_status'],'duplicate':False}


def confirm_roles(model_id: str, game_id: str, roles: dict, *, registry=None, confirm_e2e=False) -> dict:
    get_game(game_id)
    reg = Path(registry) if registry else ROOT/'models/registry.yaml'
    with (reg.parent/'.registry.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        doc = yaml.safe_load(reg.read_text())
        for i,row in enumerate(doc['models']):
            if row['id']==model_id and row.get('game_id')==game_id:
                doc['models'][i] = apply_roles(row,roles,confirm_e2e=confirm_e2e)
                atomic_yaml(reg,doc)
                return {'id':model_id,'game_id':game_id,'status':'ready'}
    raise ValueError('所选游戏下不存在该完整模型 ID')
