# -*- coding: utf-8 -*-
"""检索演示（指南 7.5.3 分支定界 Top-K + 7.7 输出字段）。"""
from __future__ import annotations

from ..config import Config
from ..retrieval.branch_bound import branch_bound_topk
from .synthetic import demo_wafers


def demo_retrieval() -> None:
    """演示：Top-K 检索 + 7.7 输出字段。"""
    print()
    print("=" * 72)
    print("检索演示（指南 7.5.3 分支定界 Top-K）")
    print("=" * 72)
    wafers, index = demo_wafers(n_per_class=4, g=9)
    cfg = Config(top_k=4, alpha=0.7, beta=0.3, gamma=0.0, tau=0.15)
    for kind in ["Center", "EdgeRing", "Scratch", "Normal"]:
        q = next(w for w in wafers if w.label == kind and not w.zero_fail) \
            if kind != "Normal" else next(w for w in wafers if w.zero_fail)
        out = branch_bound_topk(q, index, cfg)
        print(f"\n查询: {kind}  (模式={out['retrieval_mode']}, "
              f"剪枝={out['pruned_count']}/{len(index)}, "
              f"比例={out['pruning_ratio']:.0%})")
        for r in out["results"]:
            w = r["ot_cost_exact"]
            w_txt = f"{w:.4f}" if w is not None else "—"
            print(f"  {r['label']:9s} D={r['composite_distance']:.4f}  W={w_txt}  "
                  f"区间[{r['composite_distance_lower']:.4f},{r['composite_distance_upper']:.4f}]  "
                  f"sim={r['similarity_score']:.1f}  "
                  f"L={r['ot_cost_marginal_lower']:.4f} U={r['ot_cost_kr_upper']:.4f}")
