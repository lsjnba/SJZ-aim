"""由隔离体检结果生成分游戏待评测榜；--apply 才移动候选，其余可恢复归档。"""
from __future__ import annotations
import argparse,copy,json,shutil,sys,fcntl
from collections import Counter
from pathlib import Path
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.games import ROOT,load_games
from src.model_catalog import atomic_yaml,file_sha256
from src.ranking import candidate_order
from tools.benchmark_model import feature_tags

def build(results:Path,apply=False):
    rows=json.loads(results.read_text());registry=ROOT/'models/registry.yaml';previous=yaml.safe_load(registry.read_text());by_key={(m.get('game_id','delta_force'),m.get('sha256')):m for m in previous['models']}
    games=[];entries=[];journal=[];counts=Counter(r['game_id'] for r in rows)
    report={'schema_version':1,'date':'2026-11-29','hardware':'Apple M1 Pro','protocol':'onnx_synthetic_v1_2warmup_7timed_actual_shape_2threads','scope':'体检、合成输入推理耗时与待评测候选；不是实战精度或最终综合实力榜','accuracy_status':'awaiting_labeled_dataset_user_confirmed','composite_policy':{'weights':{'f0.5':.65,'recall':.15,'latency':.15,'runtime_stability':.05},'latency_score':'max(0,1-p95_ms/100)','missing_ground_truth':'composite_score=null; never substitute confidence','extra_classes_or_marketing':'no automatic bonus'},'raw_onnx_files':sum(len(r.get('aliases',[])) for r in rows),'unique_onnx_models':len(rows),'duplicate_aliases':sum(len(r.get('aliases',[]))-1 for r in rows),'unsupported_package_formats':{'pt':6,'rknn':4},'games':games}
    for game in load_games():
        group=[copy.deepcopy(r) for r in rows if r['game_id']==game.id]
        for r in group:
            r['coreml_ok']=bool(r.get('coreml_supported_nodes',0)>0 or r.get('provider_profile',{}).get('coreml_execution_observed'))
        eligible=[r for r in group if r.get('runtime_ok') and r['coreml_ok']]
        if game.id=='delta_force':
            # Preserve the previously measured accuracy ordering rather than replace it with speed-only selection.
            eligible.sort(key=lambda r:(not r.get('app_compatible',False),-float((by_key.get((game.id,r['sha256']),{}).get('scores') or {}).get('f05',0)),r.get('p50_ms',float('inf'))))
            basis='优先兼容与CoreML；三角洲沿用历史有标注F0.5顺序保留，不宣称本轮重测精度'
        else:
            eligible=candidate_order(eligible);basis='优先解码兼容与CoreML，再按本次合成输入推理p50、p95排序；综合强度待标注'
        selected=eligible[:10];positions={r['sha256']:i+1 for i,r in enumerate(selected)}
        public=[];all_public=[]
        for r in group:
            old=copy.deepcopy(by_key.get((game.id,r['sha256']),{}));keep=r['sha256'] in positions;name=Path(r['source']).name
            source=Path(r['source'])
            if not source.exists() and old:source=ROOT/old['file']
            if not source.is_file():raise FileNotFoundError(f'找不到来源或已归档模型：{name}')
            legacy=bool(old.get('scores'))
            basename=name if legacy else r['sha256'][:12]+'_'+name
            destination=ROOT/('models/games' if keep else 'models/archive')/game.id/basename
            if apply:
                destination.parent.mkdir(parents=True,exist_ok=True)
                if source.resolve()!=destination.resolve():
                    if destination.exists():
                        if file_sha256(destination)!=r['sha256']:raise ValueError(f'目标碰撞，禁止覆盖：{destination}')
                    else:shutil.move(str(source),str(destination))
                if file_sha256(destination)!=r['sha256']:raise ValueError('归档/候选校验失败')
                journal.append({'sha256':r['sha256'],'game_id':game.id,'source':str(source),'destination':str(destination),'retained':keep})
            names={int(k):str(v) for k,v in (r.get('names_meta') or {}).items()}
            features=feature_tags(names,name)
            if game.id=='cs2' and any('/v26m/' in alias.lower() for alias in r.get('aliases',[])):
                features.append({'label':'CT/T头身分类说明（警头/警身/匪头/匪身）','source':'sidecar_claim_only','verified_in_game':False,'evidence':'CS2原包 v26m/类目.txt；仅说明文件，未做游戏验证'})
            if any('色盲' in alias for alias in r.get('aliases',[])) and not any('色盲' in f['label'] for f in features):features.append({'label':'色盲画面适配声明','source':'package_path_claim_only','verified_in_game':False})
            if r.get('layout')=='e2e':features.append({'label':'端到端输出结构（字段顺序待确认）','source':'onnx_output_shape','verified_in_game':False})
            warnings=[r.get('reason',''), '本轮无同游戏人工标注，precision/recall/综合强度不可计算']
            if not r['coreml_ok']:warnings.append('未观察到CoreML执行或图支持，不纳入Mac候选')
            entry=old or {'id':f"{game.id}:{r['sha256'][:12]}",'rank':99,'game_id':game.id,'name':Path(name).stem,'class_table':[{'id':cid,'raw':raw,'role':'unknown'} for cid,raw in sorted(names.items())],'classes':[],'exclude_classes':sorted(names),'role_classes':{},'recommended_conf':.3,'names_meta':names,'nc_output':len(names)}
            status=entry.get('validation_status','needs_mapping') if legacy else ('needs_mapping' if r.get('app_compatible') else 'needs_metadata' if not names else 'needs_decoder')
            entry.update(game_id=game.id,sha256=r['sha256'],archived=not keep,candidate_rank=positions.get(r['sha256']),ranking_status='awaiting_labeled_dataset',file=destination.relative_to(ROOT).as_posix(),available=keep and r.get('runtime_ok',False),validation_status=status)
            if not legacy:
                entry.update(input_hw=(r.get('input_shapes') or [[1,3,640,640]])[0][-2:] if r.get('input_shapes') else [640,640],output_shape=(r.get('actual_output_shapes') or [[]])[0],layout=r.get('layout','auto'),head=r.get('head','auto'),size_mb=round(r['bytes']/1024**2,2),warnings=warnings,source='用户本机模型包；仅导入并体检，未实战验证')
                entry['bench']={'best_ms':r.get('p50_ms'),'best_option':'default','protocol':report['protocol']}
            entry.setdefault('bench',{}).update(healthcheck_p50_ms=r.get('p50_ms'),healthcheck_p95_ms=r.get('p95_ms'),healthcheck_status=r['status'])
            entry['evaluation']={'precision':None,'recall':None,'composite_score':None,'status':'awaiting_labeled_dataset','features':features}
            entries.append(entry)
            reason='保留候选' if keep else 'ONNX加载失败' if not r.get('runtime_ok') else '纯CPU/无CoreML证据' if not r['coreml_ok'] else '解码/元数据未适配或暂未进入前十'
            row={'id':entry['id'],'name':entry['name'],'sha256':r['sha256'],'candidate_rank':positions.get(r['sha256']),'file':entry['file'],'retained':keep,'status':r['status'],'app_compatible':bool(r.get('app_compatible')),'coreml_ok':r['coreml_ok'],'coreml_graph_supported_nodes':r.get('coreml_supported_nodes'),'provider_profile':r.get('provider_profile'),'input_shapes':r.get('input_shapes'),'input_types':r.get('input_types'),'output_shapes':r.get('actual_output_shapes') or r.get('output_shapes'),'class_count':len(names),'names_meta':names,'p50_ms':r.get('p50_ms'),'p95_ms':r.get('p95_ms'),'precision':None,'recall':None,'composite_score':None,'accuracy_status':'待同游戏人工标注','features':features,'reason':reason,'details':str(r.get('reason','')).replace(str(ROOT),'PROJECT'),'alias_filenames':[Path(a).name for a in r.get('aliases',[])]}
            all_public.append(row)
            if keep:public.append(row)
        public.sort(key=lambda r:r['candidate_rank'])
        games.append({'game_id':game.id,'name':game.name,'unique_models':counts[game.id],'runtime_ok':sum(bool(r.get('runtime_ok')) for r in group),'retained_count':len(public),'archived_count':len(group)-len(public),'selection_basis':basis,'retained':public,'all_models':all_public})
    if apply:
        previous['models']=entries;previous['schema_version']=2
        if 'historical_evaluations' not in previous:previous['historical_evaluations']={'delta_force':previous.pop('eval',{})}
        if 'ranking_top' in previous:previous['historical_delta_ranking_top']=previous.pop('ranking_top')
        previous['eval']={'status':'awaiting_labeled_dataset','scope':'all_five_games_current_run','precision':None,'recall':None}
        previous['source']='既有三角洲注册表 + 用户本机模型包；本轮精度待人工标注'
        previous['generated_by']='tools/build_rankings.py'
        atomic_yaml(registry,previous)
        report_path=ROOT/'models/rankings.json';report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2))
        (ROOT/'models/archive').mkdir(exist_ok=True);journal_path=ROOT/'models/archive/retention.local.json';history=json.loads(journal_path.read_text()) if journal_path.exists() else [];journal_path.write_text(json.dumps(history+journal,ensure_ascii=False,indent=2))
        directory=ROOT/'reports/rankings';directory.mkdir(parents=True,exist_ok=True)
        lines=['分游戏模型体检与待评测榜','日期：2026-11-29；设备：Apple M1 Pro',report['scope'],'全部精度/召回率/综合分：待同游戏人工标注；不以置信度替代。',f"原始ONNX {report['raw_onnx_files']}份；去重{len(rows)}个；重复别名{report['duplicate_aliases']}份。",'附带PT/RKNN未加载，EXE/Lua/教程文件未执行。','']
        for g in games:
            text=[g['name'],f"去重{g['unique_models']}个 / 可运行{g['runtime_ok']}个 / 保留{g['retained_count']}个 / 归档{g['archived_count']}个",g['selection_basis'],'候选序 | 模型 | 推理p50(ms) | p95(ms) | 精度 | 综合强度 | 特殊功能']
            for r in g['retained']:
                features='；'.join(f['label']+('（素材声明，未实测）' if f['source'].endswith('claim_only') else '（ONNX元数据，未做游戏验证）') for f in r['features']) or '未确认'
                text.append(f"{r['candidate_rank']} | {r['name']} | {r['p50_ms']} | {r['p95_ms']} | 待标注 | 待标注 | {features}")
            text+=['','完整体检及未入选原因见 models/rankings.json 的 all_models。','不把类别多、模型文件大或广告名字当实力加分。']
            (directory/f"{g['game_id']}.txt").write_text('\n'.join(text)+'\n');lines.extend(text+[''])
        (directory/'排行榜总览.txt').write_text('\n'.join(lines).rstrip()+'\n')
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,default=ROOT/'models/benchmark.local/all_results.json');p.add_argument('--apply',action='store_true');args=p.parse_args()
    with (ROOT/'models/.registry.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        report=build(args.results,args.apply)
    print(json.dumps({'applied':args.apply,'unique_models':report['unique_onnx_models'],'games':[{k:g[k] for k in ['game_id','unique_models','retained_count','archived_count']} for g in report['games']]},ensure_ascii=False,indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
