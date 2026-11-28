"""按游戏抽取人工标注帧；未标注用 null，不把空标注冒充负样本。"""
from pathlib import Path
import argparse,json,sys
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.games import ROOT,get_game

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--game',required=True);p.add_argument('--per-video',type=int,default=8);args=p.parse_args()
    game=get_game(args.game)
    if args.per_video<1 or args.per_video>1000:p.error('--per-video 需在 1–1000')
    rows=[]
    for video in sorted((ROOT/game.replay_dir).glob('*.mp4')):
        out=ROOT/'datasets'/game.id/video.stem;images=out/'images';images.mkdir(parents=True,exist_ok=True)
        cap=cv2.VideoCapture(str(video));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS);frames={}
        try:
            for i in range(args.per_video):
                index=min(count-1,int((i+.5)*count/args.per_video));cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,img=cap.read()
                if not ok:continue
                image=images/f'{index:08d}.jpg'
                if not image.exists() and not cv2.imwrite(str(image),img):raise OSError(f'抽帧写入失败：{image}')
                frames[str(index)]=None
            template=out/'labels.template.json'
            if not template.exists():template.write_text(json.dumps(frames,ensure_ascii=False,indent=2))
            metadata={'game_id':game.id,'video':video.relative_to(ROOT).as_posix(),'fps':fps,'frame_count':count,'sampled_indices':[int(k) for k in frames],'annotation_status':'unlabeled','note':'null 必须完成人工标注；[] 只用于人工确认无目标；评估时保持原视频帧号'}
            (out/'samples.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2));rows.append({'video':video.name,'frames':len(frames),'output':str(out)})
        finally:cap.release()
    print(json.dumps({'game':game.id,'videos':len(rows),'sampled_frames':sum(r['frames'] for r in rows),'samples':rows},ensure_ascii=False,indent=2));return 0 if rows else 2
if __name__=='__main__':raise SystemExit(main())
