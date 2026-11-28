"""按游戏列出/导入模型、确认类别；不会推理或连接输出硬件。"""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.games import ROOT,load_games
from src.models import load
from src.model_catalog import import_model,confirm_roles

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry',default=str(ROOT/'models/registry.yaml'))
    sub=parser.add_subparsers(dest='command',required=True)
    ls=sub.add_parser('list');ls.add_argument('--game');ls.add_argument('--include-archived',action='store_true')
    imp=sub.add_parser('import');imp.add_argument('--game',required=True);imp.add_argument('--file',required=True);imp.add_argument('--roles');imp.add_argument('--confirm-e2e-xyxy',action='store_true')
    confirm=sub.add_parser('confirm');confirm.add_argument('--game',required=True);confirm.add_argument('--id',required=True);confirm.add_argument('--roles',required=True);confirm.add_argument('--confirm-e2e-xyxy',action='store_true')
    args=parser.parse_args()
    try:
        if args.command=='list':
            reg=load(args.registry);result=[{'id':g.id,'name':g.name,'models':[{'id':m.id,'name':m.name,'status':m.validation_status,'archived':m.archived,'file':m.file} for m in reg.for_game(g.id,include_archived=args.include_archived)]} for g in load_games() if not args.game or g.id==args.game]
            if not result:raise ValueError('未知游戏分类')
        else:
            roles=json.loads(Path(args.roles).read_text()) if args.roles else None
            if args.command=='import':result=import_model(args.file,args.game,registry=args.registry,roles=roles,confirm_e2e=args.confirm_e2e_xyxy)
            else:result=confirm_roles(args.id,args.game,roles,registry=args.registry,confirm_e2e=args.confirm_e2e_xyxy)
        print(json.dumps(result,ensure_ascii=False,indent=2));return 0
    except Exception as e:
        print(f'模型目录操作失败：{e}',file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
