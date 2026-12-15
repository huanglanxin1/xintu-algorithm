# -*- coding: utf-8 -*-
"""输出字段组装  [指南 7.7]。"""
from __future__ import annotations

from typing import Dict, Optional

from ..config import Config
from .._hooks import resolve
from ..preprocess.wafer_encoder import Wafer, mask_d_mask
from .bounds import composite_distance as _default_composite_distance
from .bounds import similarity_score as _default_similarity_score


def _result_fields(q: Wafer, x: Wafer, ot_cost: Optional[float], distance: float,
                   upper: float, lower: float, composite_lower: float, mode: str,
                   pruned: int, total: int, cfg: Config,
                   runtime_ms: float, peak_bytes: int,
                   projection_lower: Optional[float] = None) -> Dict:
    """按指南 7.7 组装字段：纯 OT 距离与综合距离 D 分开保存。"""
    composite_distance = resolve("composite_distance", _default_composite_distance)
    similarity_score = resolve("similarity_score", _default_similarity_score)
    return {
        "candidate_id": x.uid or x.label or "?",
        "label": x.label,
        # 仅实际调用精确 OT 后填写；近似/零失效路径为 None，不用上界冒充精确值。
        "ot_cost_exact": (float(ot_cost) if ot_cost is not None else None),
        "ot_cost_kr_upper": float(upper),                  # KR-like 可行计划代价上界
        "ot_cost_marginal_lower": float(lower),            # 行列边际下界
        "ot_cost_projection_lower": (float(projection_lower)
                                     if projection_lower is not None else None),  # 可选投影下界
        "composite_distance": float(distance),             # 实际用于排序与相似度的 D
        "composite_distance_lower": float(composite_lower),
        "composite_distance_upper": float(composite_distance(upper, q.fail_rate,
                                                             x.fail_rate,
                                                             mask_d_mask(q.mask, x.mask), cfg)),
        "similarity_score": float(similarity_score(distance, cfg.tau)),
        "fail_rate_query": float(q.fail_rate),
        "fail_rate_candidate": float(x.fail_rate),
        "retrieval_mode": mode,
        "pruned_count": int(pruned),
        "pruning_ratio": float(pruned / max(total, 1)),
        "runtime_ms": float(runtime_ms),
        "memory_mb": float(peak_bytes / 1024 / 1024),
    }
