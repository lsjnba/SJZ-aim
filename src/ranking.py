"""评测口径：缺少真值时综合分为空，候选序不冒充精度榜。"""
from __future__ import annotations
import math

def composite_score(*, precision=None, recall=None, p95_ms=None, failure_rate=0.0):
    if precision is None or recall is None or p95_ms is None:
        return None
    values=(precision,recall,p95_ms,failure_rate)
    if not all(math.isfinite(x) for x in values) or not 0<=precision<=1 or not 0<=recall<=1 or p95_ms<0 or not 0<=failure_rate<=1:
        raise ValueError('综合评分输入超出有效范围')
    beta2=.25
    f05=(1+beta2)*precision*recall/(beta2*precision+recall) if precision+recall else 0.0
    latency=max(0.,1.-p95_ms/100.)
    # Extra class counts / marketing names do not automatically improve a score.
    return round(100*(.65*f05+.15*recall+.15*latency+.05*(1-failure_rate)),3)

def candidate_order(rows):
    """Compatibility first, then measured latency; explicitly NOT a combat-quality ranking."""
    return sorted(rows,key=lambda r:(not r.get('runtime_ok',False),not r.get('app_compatible',False),(r.get('p50_ms') or float('inf')),(r.get('p95_ms') or float('inf')),r.get('sha256','')))


def format_features(features):
    descriptions=[]
    for feature in features:
        source=feature.get('source','')
        suffix='素材声明，未实测' if source.endswith('claim_only') else 'ONNX元数据，未实战验证'
        descriptions.append(f"{feature['label']}（{suffix}）")
    return '；'.join(descriptions) or '未确认特殊类别'
