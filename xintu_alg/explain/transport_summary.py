# -*- coding: utf-8 -*-
"""局部传输解释  [指南 7.4]。"""
from __future__ import annotations

from typing import Dict

import numpy as np

from ..ot.kr_plan import kr_plan


def local_transport_explanation(mu: np.ndarray, zeta: np.ndarray, nu: np.ndarray,
                                cost_matrix: np.ndarray) -> Dict[str, np.ndarray]:
    """
    局部可解释检索（指南 7.4）：
      ȳ(a) = [Σ_b y_b·π(a,b)] / μ_a        目标端加权质心
      Δ(a) = ȳ(a) − x_a                    局部位移（源图上画箭头）
      C_A  = Σ_{a∈A,b} c(a,b)π(a,b) / Σ_{a∈A} μ_a   区域平均传输代价

    注意：π_R 是 KR-like 可行计划，不是最优计划；即使 μ=ν，Δ(a) 也不保证为 0。
    这里解释的是所选可行计划的局部搬运，而不是最优传输的唯一位移场。
    """
    pi = kr_plan(mu, zeta, nu)
    g = mu.shape[0]
    M = np.asarray(cost_matrix, float).reshape(g, g, g, g)
    yy, xx = np.mgrid[0:g, 0:g]
    grid = np.stack([xx, yy], axis=-1).astype(float)             # x_a, G×G×2

    # pi 维度 [i1,i2,j1,j2] = [a,b,c,d]；grid 维度 [j1,j2,2] = [c,d,e]
    # 目标坐标在 π 下的加权平均：ȳ(a) = Σ_{j1,j2} grid[j1,j2,:]·π[a,b,j1,j2] / μ_a
    numer = np.einsum("abcd,cde->abe", pi, grid)                   # [i1,i2,2]
    denom = np.maximum(pi.sum(axis=(2, 3)), 1e-12)                 # μ_a, [i1,i2]
    y_bar = numer / denom[..., None]                               # [i1,i2,2]
    delta = y_bar - grid                                           # Δ(a), [i1,i2,2]

    # 区域平均传输代价 C_A = Σ_{a∈A,b} c(a,b)π(a,b) / Σ_{a∈A} μ_a
    local_cost = np.einsum("abcd,abcd->ab", pi, M)                 # [i1,i2]
    return {
        "y_bar": y_bar,
        "delta": delta,
        "local_cost_heatmap": local_cost,
        "region_cost_CA": lambda A: float(local_cost[A].sum() / max(mu[A].sum(), 1e-12)),
    }
