按游戏分的本机标注工作集。
tools/extract_frames.py --game GAME_ID 会按原录像帧号生成 images 和 labels.template.json。
null=未标注；[] 只代表人工确认无目标；完成后复制为 labels.json 并移除未标注帧。
每个框必须是 [x1,y1,x2,y2,cls]，坐标使用原视频像素、类别使用所选 ONNX 的真实编号。
游戏截图与标注工作集默认不提交到 GitHub。
