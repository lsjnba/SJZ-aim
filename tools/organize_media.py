"""按显式游戏分类整理录像；默认仅预览，--apply 落盘，--move 校验后移走源文件。"""
from __future__ import annotations
import argparse,hashlib,json,os,shutil,sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.games import ROOT,get_game
from src.model_catalog import file_sha256
EXTENSIONS={'.mp4','.mov','.mkv','.avi','.m4v'}
def sha(path):
    return file_sha256(path)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--game',required=True)
    parser.add_argument('--apply',action='store_true');parser.add_argument('--move',action='store_true')
    args=parser.parse_args()
    try:
        import cv2
        game=get_game(args.game);destination=ROOT/game.replay_dir;destination.mkdir(parents=True,exist_ok=True)
        sources=[args.source] if args.source.is_file() else sorted(args.source.rglob('*'))
        files=[p for p in sources if p.is_file() and not p.is_symlink() and p.suffix.lower() in EXTENSIONS and destination.resolve() not in p.resolve().parents]
        manifest=ROOT/'replay/catalog.json';doc=json.loads(manifest.read_text()) if manifest.exists() else {'schema_version':1,'videos':[]}
        journal=[]
        for source in files:
            digest=sha(source);target=destination/source.name
            if target.exists() and sha(target)!=digest:
                target=destination/f'{source.stem}_{digest[:12]}{source.suffix.lower()}'
            if target.exists() and sha(target)!=digest:raise ValueError(f'目标碰撞，未覆盖：{target.name}')
            cap=cv2.VideoCapture(str(source))
            try:
                fps=cap.get(cv2.CAP_PROP_FPS);frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));ok,img=cap.read()
                if not cap.isOpened() or not ok:raise ValueError(f'录像不可读取，未移动：{source.name}')
                entry={'game_id':game.id,'path':target.relative_to(ROOT).as_posix(),'filename':target.name,'sha256':digest,'bytes':source.stat().st_size,'fps':fps,'frames':frames,'duration_s':round(frames/fps,3) if fps else None,'width':img.shape[1],'height':img.shape[0],'labels':None,'precision_status':'unlabeled','classification':'explicit_operator_game'}
            finally:cap.release()
            if args.apply:
                if not target.exists():
                    fd,temp=tempfile.mkstemp(prefix='.moving-',dir=destination);os.close(fd)
                    try:
                        shutil.copy2(source,temp)
                        if sha(Path(temp))!=digest:raise OSError('录像复制校验失败，源文件保留')
                        os.replace(temp,target)
                    finally:
                        if os.path.exists(temp):os.unlink(temp)
                if sha(target)!=digest:raise OSError('目标校验失败，源文件保留')
                doc['videos']=[row for row in doc['videos'] if row['path']!=entry['path']];doc['videos'].append(entry)
                # Commit catalog first; delete original only after both media and catalog are durable.
                temp_manifest=manifest.with_suffix('.tmp');temp_manifest.write_text(json.dumps(doc,ensure_ascii=False,indent=2));os.replace(temp_manifest,manifest)
                if args.move:source.unlink()
            journal.append({'source':str(source.resolve()),'target':str(target),'sha256':digest,'applied':args.apply,'moved':args.apply and args.move})
        if args.apply:
            journal_path=ROOT/'replay/migration.local.json';history=json.loads(journal_path.read_text()) if journal_path.exists() else []
            journal_path.write_text(json.dumps(history+journal,ensure_ascii=False,indent=2))
        print(json.dumps({'files':len(journal),'bytes':sum(Path(row['target']).stat().st_size for row in journal) if args.apply else None,'operations':journal},ensure_ascii=False,indent=2));return 0
    except Exception as exc:
        print(f'录像整理失败：{exc}',file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
