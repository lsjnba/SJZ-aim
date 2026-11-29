"""在冻结App中执行一次真实ONNX推理（不采集、不输出鼠标）。"""
from pathlib import Path
import argparse,json,time,sys
import numpy as np

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--file',required=True);parser.add_argument('--out',required=True);args=parser.parse_args()
    from src.detect import OnnxDetector
    detector=OnnxDetector({'path':args.file,'layout':'auto','providers':['CoreMLExecutionProvider','CPUExecutionProvider']})
    image=np.zeros((1080,1920,3),np.uint8);times=[]
    for _ in range(4):
        start=time.perf_counter();ds=detector.detect(image);times.append(round((time.perf_counter()-start)*1000,2))
    result={'input_shape':detector.input_shape,'providers':detector.sess.get_providers(),'times_ms':times,'detections':len(ds),'hardware_output_used':False}
    Path(args.out).write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False));return 0
if __name__=='__main__':raise SystemExit(main())
