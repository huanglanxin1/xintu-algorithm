# -*- coding: utf-8 -*-
"""内置单元测试  [指南 7.2 / 7.5 / 7.7]。"""
from __future__ import annotations

from ..config import Config
from ..ot.composition import check_zeta_feasible, composition_ind, composition_kr
from ..ot.exact_ot import exact_ot_cost
from ..ot.kr_plan import kr_upper_bound, manhattan_cost_matrix
from ..retrieval.bounds import marginal_lower_bound, projection_lower_bound
from ..retrieval.branch_bound import branch_bound_topk
from .synthetic import demo_wafers


def unit_tests() -> None:
    """指南要求的单元测试：ζ 可行性、上下界夹逼、投影下界、0 失效分支。"""
    print("=" * 72)
    print("单元测试（指南 7.2 / 7.5）")
    print("=" * 72)
    g = 9
    M = manhattan_cost_matrix(g)
    wafers, index = demo_wafers(g=g)
    a = next(w for w in wafers if w.label == "Center").measure
    b = next(w for w in wafers if w.label == "EdgeRing").measure

    # ① ζ 可行性
    for name, zeta in [("R_KR", composition_kr(a, b)), ("R_ind", composition_ind(a, b))]:
        chk = check_zeta_feasible(zeta, a, b)
        print(f"[ζ 可行性 {name}] passed={chk['passed']}  "
              f"质量残差={chk['mass_residual']:.2e}  "
              f"列残差={chk['col_marginal_residual']:.2e}  "
              f"行残差={chk['row_marginal_residual']:.2e}")
        assert chk["passed"], f"{name} 生成的 ζ 不满足边际约束"

    # ② 上下界夹逼 L ≤ W ≤ U
    l = marginal_lower_bound(a, b, normalized=False)
    u = kr_upper_bound(a, b, M, normalized=False)
    w = exact_ot_cost(a, b, M, normalized=False)
    lp = projection_lower_bound(a, b, normalized=False)
    print(f"[上下界] L={l:.4f}  L_proj={lp:.4f}  W_exact={w:.4f}  U_R={u:.4f}")
    assert l <= w + 1e-8, "边际下界违反 L ≤ W"
    assert lp <= w + 1e-8, "投影下界违反 L ≤ W"
    assert w <= u + 1e-8, "KR 上界违反 W ≤ U"
    print("  ✓ L ≤ W_exact ≤ U_R 成立；L_proj ≤ W_exact 成立")

    # ③ 0 失效分支
    z = next(w for w in wafers if w.zero_fail)
    assert z.measure is None and z.zero_fail
    print(f"[0 失效分支] 正常片 zero_fail={z.zero_fail}, measure=None  ✓")

    # ④ 输出字段完整性
    res = branch_bound_topk(next(w for w in wafers if w.label == "Center"), index,
                            Config(top_k=3))
    fields = ["ot_cost_exact", "ot_cost_kr_upper", "ot_cost_marginal_lower",
              "composite_distance", "composite_distance_lower", "composite_distance_upper",
              "similarity_score", "fail_rate_query", "fail_rate_candidate",
              "retrieval_mode", "pruned_count", "runtime_ms", "memory_mb"]
    missing = [f for f in fields if f not in res["results"][0]]
    print(f"[7.7 输出字段] {len(fields)} 项，缺失={missing}  ✓")
    assert not missing
