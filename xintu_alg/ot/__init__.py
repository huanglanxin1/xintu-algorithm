# -*- coding: utf-8 -*-
"""最优传输核心子包  [指南 7.2 / 7.3 / 7.5.2]。"""
from .one_dimensional import w1_1d, one_d_opt_plan, _normalize
from .composition import composition_kr, composition_ind, check_zeta_feasible
from .kr_plan import manhattan_cost_matrix, kr_plan, kr_upper_bound
from .exact_ot import exact_ot_cost

__all__ = [
    "w1_1d", "one_d_opt_plan", "_normalize",
    "composition_kr", "composition_ind", "check_zeta_feasible",
    "manhattan_cost_matrix", "kr_plan", "kr_upper_bound", "exact_ot_cost",
]
