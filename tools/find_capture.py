"""只读枚举设备并按名称选择，不逐个打开摄像头。--write仅显式保存采集卡名称。"""
from __future__ import annotations
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import config as cfg_mod,perm

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',default='configs/config.yaml');ap.add_argument('--write',action='store_true')
    ap.add_argument('--wait',type=float,default=0);ap.add_argument('--name',default='Live Gamer Ultra-Video')
    ap.add_argument('--index',type=int,default=None,help='仅用于核对元数据，不允许回退其他摄像头')
    args=ap.parse_args();st=perm.wait_for_camera(args.wait) if args.wait else perm.camera_status()
    print('授权状态:',st.get('authorization'));print(st['hint'])
    for d in st['devices']:print(f"{d['name']} | {d['uniqueID']} | 元数据编号{d['index']} | 未开流")
    matches=[d for d in st['devices'] if d['name']==args.name and (args.index is None or d['index']==args.index)]
    if len(matches)!=1:print('未唯一匹配目标采集卡；不会回退本机摄像头。');return 2
    print('选中:',matches[0]['name'],'（有设备不等于已收到视频）')
    if args.write:
        cfg=cfg_mod.load(args.config);cfg.set_path('capture.backend','bridge')
        cfg.set_path('capture.bridge.device_name',args.name);cfg.set_path('capture.bridge.device_uid','');cfg.save()
        print('已按显式--write保存采集卡名称；未保存随USB插口变化的设备编号。')
    return 0
if __name__=='__main__':raise SystemExit(main())
