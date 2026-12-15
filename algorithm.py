# -*- coding: utf-8 -*-
"""
芯图智鉴 · 算法兼容入口
================================================================================
原单文件实现已按《芯图智鉴_系统总体方案与技术实施指南.docx》10.2「后端模块划分」
物理拆分为 xintu_alg/ 包。本文件保留为入口，重新导出全部符号，确保：

    python algorithm.py                 仍执行自检 + 检索演示
    import algorithm as alg; alg.w1_1d(...) 等既有调用方式不变
    py -m pytest test_w1_1d.py          现有测试全部通过

模块划分见 xintu_alg/__init__.py 顶部说明。核心理论链：

    L = W₁(μ⁽¹⁾,ν⁽¹⁾) + W₁(μ⁽²⁾,ν⁽²⁾)  ≤  W₁(μ,ν)  ≤  U_R = Σ c(a,b)·π_R(a,b)
    D(q,x) = α·Ū_R + β|r_q−r_x| + γ·d_mask,  α+β+γ=1
    Similarity(q,x) = 100 × exp[−D(q,x)/τ]   （展示分数，不是概率）
================================================================================
"""
from xintu_alg import *  # noqa: F401,F403
from xintu_alg import (  # noqa: F401
    Config, DEFAULT_CONFIG, _max_grid_distance, _OT_OK, ot,
    Wafer, disk_mask, encode_wafer, mask_d_mask,
    w1_1d, one_d_opt_plan, _normalize,
    composition_kr, composition_ind, check_zeta_feasible,
    manhattan_cost_matrix, kr_plan, kr_upper_bound, exact_ot_cost,
    marginal_lower_bound, projection_lower_bound, composite_distance,
    composite_bounds, similarity_score,
    WaferIndex, _zero_fail_distance, _result_fields, branch_bound_topk,
    local_transport_explanation,
    _demo_wafers, _unit_tests, _demo_retrieval,
)


if __name__ == "__main__":
    _unit_tests()
    _demo_retrieval()
    print("\n全部自检通过。依赖状态：POT", "可用" if _OT_OK else "缺失(使用近似)")
