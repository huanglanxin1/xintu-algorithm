# -*- coding: utf-8 -*-
"""
芯图智鉴 · 算法包（指南 10.2 后端模块划分）
================================================================================
按指南第 7 章实现的确定性 OT 检索链，模块对应：

    config.py                       全局配置与 POT 软依赖
    preprocess/wafer_encoder.py     晶圆编码         [指南 3.2 / 6.x / 7.6]
    ot/one_dimensional.py           一维 W1 / 1dOPT  [指南 7.3 / Alg.1]
    ot/composition.py               ζ 组合规则       [指南 4.2 / 7.2]
    ot/kr_plan.py                   π_R / 曼哈顿代价 / U_R [指南 7.2 / 7.5.2]
    ot/exact_ot.py                  精确 EMD 基线    [指南 3.3 / 7.5.2]
    retrieval/index.py              图库索引与零失效分支 [指南 7.5.3 / 7.6]
    retrieval/bounds.py             边际/投影下界与综合距离 [指南 7.5.1/7.5.4/7.1]
    retrieval/result_fields.py      输出字段组装     [指南 7.7]
    retrieval/branch_bound.py       分支定界 Top-K   [指南 7.5.3]
    explain/transport_summary.py    局部传输解释     [指南 7.4]
    selftest/                       合成数据 / 单元测试 / 演示

兼容入口 algorithm.py 重新导出本包全部符号，保证 `python algorithm.py` 与
既有测试 import algorithm 的调用方式不变。
"""
from .config import Config, DEFAULT_CONFIG, _max_grid_distance, _OT_OK, ot
from .preprocess.wafer_encoder import (Wafer, disk_mask, encode_wafer,
                                        mask_d_mask)
from .ot.one_dimensional import w1_1d, one_d_opt_plan, _normalize
from .ot.composition import (composition_kr, composition_ind,
                              check_zeta_feasible)
from .ot.kr_plan import (manhattan_cost_matrix, kr_plan, kr_upper_bound)
from .ot.exact_ot import exact_ot_cost
from .retrieval.bounds import (marginal_lower_bound, projection_lower_bound,
                                composite_distance, composite_bounds,
                                similarity_score)
from .retrieval.index import WaferIndex, _zero_fail_distance
from .retrieval.result_fields import _result_fields
from .retrieval.branch_bound import branch_bound_topk
from .explain.transport_summary import local_transport_explanation
from .selftest.synthetic import demo_wafers as _demo_wafers
from .selftest.tests import unit_tests as _unit_tests
from .selftest.demo import demo_retrieval as _demo_retrieval

__all__ = [
    "Config", "DEFAULT_CONFIG", "_max_grid_distance", "_OT_OK", "ot",
    "Wafer", "disk_mask", "encode_wafer", "mask_d_mask",
    "w1_1d", "one_d_opt_plan", "_normalize",
    "composition_kr", "composition_ind", "check_zeta_feasible",
    "manhattan_cost_matrix", "kr_plan", "kr_upper_bound", "exact_ot_cost",
    "marginal_lower_bound", "projection_lower_bound", "composite_distance",
    "composite_bounds", "similarity_score",
    "WaferIndex", "_zero_fail_distance", "_result_fields", "branch_bound_topk",
    "local_transport_explanation",
    "_demo_wafers", "_unit_tests", "_demo_retrieval",
]
