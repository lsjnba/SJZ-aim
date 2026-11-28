"""单模型隔离体检与合成输入测速：不执行包内脚本，不测无标注精度。"""
from __future__ import annotations
import argparse,ast,json,time,platform,tempfile,collections
from pathlib import Path
import numpy as np
import onnxruntime as ort

def names_from_meta(raw):
    if not isinstance(raw,str) or len(raw)>20000:return {}
    try:value=ast.literal_eval(raw)
    except (ValueError,SyntaxError):
        try:value=json.loads(raw)
        except (ValueError,TypeError):return {}
    if isinstance(value,list):value=dict(enumerate(value))
    if not isinstance(value,dict):return {}
    try:return {int(k):str(v) for k,v in value.items()}
    except (ValueError,TypeError):return {}

def feature_tags(names,filename):
    groups={'身体类别':['body','player','diren','身体','胸'], '头部类别':['head','头','toubu'],'队友类别':['team','friend','队友','duiyou','友军'],
            '倒地类别':['down','knock','倒地','daodi'],'人机类别':['bot','ai','xiaobing','小兵','人机'],
            '闪光/灯类别':['flash','light','闪光','大灯'],'阵营类别':['counter','terror','ct_','t_','ct','t','警','匪']}
    tags=[]
    for feature,tokens in groups.items():
        ids=[cid for cid,name in names.items() if any((name.lower().strip() == t if t in ('ai','ct','t') else t in name.lower()) for t in tokens)]
        if ids:tags.append({'label':feature,'source':'onnx_class_metadata','class_ids':ids,'verified_in_game':False})
    if '色盲' in filename:tags.append({'label':'色盲画面适配声明','source':'filename_claim_only','verified_in_game':False})
    if '敌我' in filename:tags.append({'label':'敌我区分声明','source':'filename_claim_only','verified_in_game':False})
    if '警' in filename or '匪' in filename:tags.append({'label':'CT/T阵营区分声明','source':'filename_claim_only','verified_in_game':False})
    return tags

def benchmark(path:Path):
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1;options.enable_cpu_mem_arena=False
    providers=[x for x in ['CoreMLExecutionProvider','CPUExecutionProvider'] if x in ort.get_available_providers()]
    start=time.perf_counter();session=ort.InferenceSession(str(path),sess_options=options,providers=providers);load_ms=(time.perf_counter()-start)*1000
    ins,outs=session.get_inputs(),session.get_outputs();metadata=session.get_modelmeta().custom_metadata_map;names=names_from_meta(metadata.get('names',''))
    result={'status':'metadata_only','load_ms':round(load_ms,2),'input_shapes':[i.shape for i in ins], 'input_types':[i.type for i in ins],'output_shapes':[o.shape for o in outs],'providers':session.get_providers(),'names_meta':names,'features':feature_tags(names,path.name),'precision':None,'recall':None,'composite_score':None,'evaluation_status':'awaiting_labeled_dataset','benchmark_input':'fixed-seed synthetic tensor at the actual ONNX input shape; NOT gameplay accuracy','runtime_ok':False,'app_compatible':False}
    if len(ins)!=1 or len(ins[0].shape)!=4:return {**result,'reason':'多输入或非 NCHW，待适配'}
    shape=ins[0].shape
    if not all(isinstance(n,int) and n>0 for n in shape) or shape[0]!=1 or shape[1]!=3:return {**result,'reason':'动态输入或非 [1,3,H,W]，未修改模型输入尺寸'}
    types={'tensor(float)':np.float32,'tensor(float16)':np.float16}
    if ins[0].type not in types:return {**result,'reason':'当前测速不支持该输入类型'}
    # Identical deterministic distribution for every model; do not compare detection counts across games.
    blob=np.random.default_rng(20261129).random(shape,dtype=np.float32).astype(types[ins[0].type]);feeds={ins[0].name:blob}
    t=time.perf_counter();first=session.run(None,feeds);result['first_inference_ms']=round((time.perf_counter()-t)*1000,2)
    for _ in range(2):session.run(None,feeds)
    samples=[]
    for _ in range(7):
        t=time.perf_counter();values=session.run(None,feeds);samples.append((time.perf_counter()-t)*1000)
        if not all(np.all(np.isfinite(v)) for v in values):return {**result,'status':'failed','reason':'检测输出包含非有限值'}
    result.update(status='benchmarked',runtime_ok=True,p50_ms=round(float(np.median(samples)),3),p95_ms=round(float(np.percentile(samples,95)),3),samples_ms=[round(x,3) for x in samples],actual_output_shapes=[list(v.shape) for v in first])
    nc=len(names);out=first[0].shape if len(first)==1 else ()
    e2e=len(out)==3 and out[-1]==6
    yolo=len(out)==3 and bool(nc) and (out[1] in (nc+4,nc+5) or out[2] in (nc+4,nc+5))
    result['layout']='e2e' if e2e else 'yolo' if yolo else 'unverified'
    if yolo:
        ch=out[1] if out[1] in (nc+4,nc+5) else out[2];result['head']='v5' if ch==nc+5 else 'v8'
    else:result['head']='auto'
    result['app_compatible']=ins[0].type=='tensor(float)' and shape[2]==shape[3] and len(first)==1 and (e2e or yolo) and bool(nc)
    result['reason']='输入输出形状可兼容，类别语义/输出顺序仍待确认' if result['app_compatible'] else '图可运行，但缺少类表或输入/解码器尚未适配'
    return result

def profile_provider(path:Path):
    with tempfile.TemporaryDirectory() as td:
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        options.enable_profiling=True;options.profile_file_prefix=str(Path(td)/"provider")
        session=ort.InferenceSession(str(path),sess_options=options,providers=["CoreMLExecutionProvider","CPUExecutionProvider"])
        inp=session.get_inputs()[0];dtype=np.float16 if inp.type=="tensor(float16)" else np.float32
        session.run(None,{inp.name:np.zeros(inp.shape,dtype=dtype)})
        events=json.loads(Path(session.end_profiling()).read_text())
        providers=collections.Counter(event.get("args",{}).get("provider") for event in events if event.get("args",{}).get("provider"))
        return {"executed_provider_events":dict(providers),"coreml_execution_observed":providers["CoreMLExecutionProvider"]>0,"cpu_execution_observed":providers["CPUExecutionProvider"]>0}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--file',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--profile-only',action='store_true');args=p.parse_args()
    try:result=profile_provider(args.file) if args.profile_only else benchmark(args.file)
    except Exception as exc:result={'status':'failed','runtime_ok':False,'app_compatible':False,'precision':None,'recall':None,'composite_score':None,'reason':f'{type(exc).__name__}: {exc}'}
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps({'status':result.get('status','profiled'),'p50_ms':result.get('p50_ms'),'reason':result.get('reason')},ensure_ascii=False));return 0
if __name__=='__main__':raise SystemExit(main())
