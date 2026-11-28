运行评估输出写入 reports/local/，不提交机器路径、日志或游戏画面。
无人工标注只能产生检测统计，不能把有框率/置信度当 precision/recall。
历史评测元数据仍保留在 models/*.json，避免丢失既有证据。

reports/rankings/ 是可提交的体检与待评测榜；完整数据见 models/rankings.json。精度与综合分尚未测量。
