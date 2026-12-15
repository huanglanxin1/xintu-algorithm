# -*- coding: utf-8 -*-
"""分支定界 Top-K 检索  [指南 7.5.3]。"""
from __future__ import annotations

import heapq
import time
import tracemalloc
from typing import Dict, List, Optional, Tuple

import numpy as np

from .._hooks import resolve
from ..config import DEFAULT_CONFIG, Config, _OT_OK as _DEFAULT_OT_OK, _max_grid_distance
from ..ot.kr_plan import kr_upper_bound as _default_kr_upper_bound
from ..ot.kr_plan import manhattan_cost_matrix
from ..ot.exact_ot import exact_ot_cost as _default_exact_ot_cost
from ..preprocess.wafer_encoder import Wafer, mask_d_mask
from .bounds import composite_distance as _default_composite_distance
from .bounds import projection_lower_bound as _default_projection_lower_bound
from .index import WaferIndex, _zero_fail_distance
from .result_fields import _result_fields as _default_result_fields


def branch_bound_topk(query: Wafer, index: WaferIndex,
                      cfg: Config = DEFAULT_CONFIG) -> Dict:
    """
    Top-K 分支定界检索（指南 7.5.3）：
      预处理 → ① 全体仅用预计算 CDF 算廉价下界 L_D（不构造 KR 计划/上界）
      → ② 按 L_D 升序，维护 Top-K 堆
      → ③ 仅对下界 ≤ 当前第 K 名阈值的候选求精确 OT；否则安全剪枝。
      KR 上界不再随粗排全量计算：精确路径只对最终 Top-K 补算，近似路径用于排序。

    关键（指南原文）：安全排除条件是「下界大于当前第 K 名的精确距离阈值」，
    不能因为某候选上界较大就直接剪枝。

    所有依赖通过 resolve() 读取，兼容单文件时代 algorithm.py 上的 monkeypatch。
    """
    kr_upper_bound = resolve("kr_upper_bound", _default_kr_upper_bound)
    exact_ot_cost = resolve("exact_ot_cost", _default_exact_ot_cost)
    composite_distance = resolve("composite_distance", _default_composite_distance)
    projection_lower_bound = resolve("projection_lower_bound", _default_projection_lower_bound)
    _result_fields = resolve("_result_fields", _default_result_fields)
    ot_ok = resolve("_OT_OK", _DEFAULT_OT_OK)

    tracemalloc.start()
    t0 = time.perf_counter()
    cost_M = manhattan_cost_matrix(query.grid_size)
    mu_q = query.measure

    if query.zero_fail:
        # 指南 7.6：查询无失效 Die，走单独分支，不做 OT
        results = []
        for i, x in enumerate(index.wafers):
            d = _zero_fail_distance(query, x, cfg)
            results.append((d, i, ("zero-fail" if x.zero_fail else "no-defect-mass")))
        results.sort(key=lambda t: t[0])
        top = results[:cfg.top_k]
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return {
            "results": [_result_fields(query, index.wafers[i], None, d, d, d, d, mode,
                                       len(index) - len(top), len(index), cfg,
                                       (time.perf_counter() - t0) * 1000, peak)
                        for d, i, mode in top],
            "pruned_count": len(index) - len(top),
            "pruning_ratio": (len(index) - len(top)) / max(len(index), 1),
            "retrieval_mode": "zero-fail-branch",
        }

    d_mask_list = [mask_d_mask(query.mask, x.mask) for x in index.wafers]

    # ① 粗排只算廉价下界：使用索引预存的行/列边际 CDF，不构造 KR 计划、不算上界。
    # 查询的 CDF 只算一次；每个非零候选的边际下界为 O(G)，投影增强为可选项。
    q_row_cdf = np.cumsum(mu_q.sum(axis=1))
    q_col_cdf = np.cumsum(mu_q.sum(axis=0))
    norm = _max_grid_distance(query.grid_size)
    lower_ot: List[float] = []       # 纯 OT 下界 L_norm（含可选投影增强）
    lower: List[float] = []          # 综合下界 L_D，用于排序与安全剪枝
    for i, x in enumerate(index.wafers):
        if x.zero_fail:
            l = 0.0
            ld = 1.0                  # 与查询有/无失效质量不同，排到后面
        else:
            l_raw = float(np.abs(q_row_cdf - index.row_cdf[i]).sum()
                          + np.abs(q_col_cdf - index.col_cdf[i]).sum())
            l = l_raw / norm
            if cfg.use_projection:
                l = max(l, projection_lower_bound(mu_q, x.measure, normalized=True))
            ld = composite_distance(l, query.fail_rate, x.fail_rate,
                                    d_mask_list[i], cfg)
        lower_ot.append(l)
        lower.append(ld)

    order = np.argsort(lower)                 # ② 按下界升序
    # 堆项：(-综合距离D, 索引, KR上界U_R或None, 纯精确OT或None, 检索模式)
    # 第二项索引唯一，避免堆比较继续落到 Optional/str 字段。
    top_heap: List[Tuple[float, int, Optional[float], Optional[float], str]] = []
    pruned = 0
    evaluated = 0

    for i in order:
        i = int(i)
        x = index.wafers[i]
        ld = lower[i]
        if len(top_heap) >= cfg.top_k:
            kth = -top_heap[0][0]             # 当前第 K 名综合距离阈值
            if ld > kth:                      # ③ 安全剪枝
                pruned += 1
                continue
        if x.zero_fail:
            D = 1.0
            upper = 1.0
            ot_cost = None                    # 零失效候选没有 OT 距离
            mode = "heuristic-approximate"
        else:
            if cfg.exact_certified and ot_ok:
                ot_cost = exact_ot_cost(mu_q, x.measure, cost_M, normalized=True)
                ranking_ot = ot_cost           # 纯 W_exact，仅用于排序，不改写字段语义
                upper = None                   # U_R 只对最终 Top-K 输出补算，避免重复构造 π_R
                mode = "exact-certified"
            else:
                ot_cost = None                 # 未实际求精确 OT，按指南 7.7 不伪造精确值
                upper = kr_upper_bound(mu_q, x.measure, cost_M, normalized=True)
                ranking_ot = upper             # 近似路径用 U_R 排序
                mode = "heuristic-approximate"
            D = composite_distance(ranking_ot, query.fail_rate, x.fail_rate,
                                   d_mask_list[i], cfg)
        evaluated += 1
        item = (-D, i, upper, ot_cost, mode)
        if len(top_heap) < cfg.top_k:
            heapq.heappush(top_heap, item)
        elif D < -top_heap[0][0]:
            heapq.heapreplace(top_heap, item)

    top_heap.sort(key=lambda t: -t[0])        # 综合距离 D 升序
    elapsed = (time.perf_counter() - t0) * 1000
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    results = []
    for neg_D, i, upper, ot_cost, mode in top_heap:
        D = -neg_D
        x = index.wafers[i]
        if x.zero_fail:
            l, ld = 0.0, 0.0
            upper = 1.0 if upper is None else upper
        else:
            l, ld = lower_ot[i], lower[i]      # 直接复用粗排下界，不重复计算
            if upper is None:
                # 精确路径在评估阶段只算 W_exact；这里仅为最终 Top-K 补齐 U_R。
                upper = kr_upper_bound(mu_q, x.measure, cost_M, normalized=True)
        results.append(_result_fields(query, x, ot_cost, D, upper, l, ld, mode,
                                      pruned, len(index), cfg, elapsed, peak,
                                      projection_lower=None))
    return {
        "results": results,
        "pruned_count": pruned,
        "pruning_ratio": pruned / max(len(index), 1),
        "evaluated_count": evaluated,
        "retrieval_mode": "exact-certified" if (cfg.exact_certified and ot_ok)
                          else "heuristic-approximate",
    }
