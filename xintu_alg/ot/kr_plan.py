# -*- coding: utf-8 -*-
"""KR-like 可行计划与代价  [指南 7.2 / 7.5.2]。"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..config import _max_grid_distance
from .composition import composition_kr
from .one_dimensional import one_d_opt_plan


def manhattan_cost_matrix(grid_size: int) -> np.ndarray:
    """二维网格曼哈顿地面代价 M[(i1,i2),(j1,j2)] = |i1−j1| + |i2−j2|（指南 7.5.1）。"""
    idx = np.arange(grid_size, dtype=np.float64)
    xx, yy = np.meshgrid(idx, idx, indexing="ij")
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1)     # (n,2), n=G²
    diff = np.abs(pts[:, None, :] - pts[None, :, :])
    return diff.sum(axis=-1)


def kr_plan(mu: np.ndarray, zeta: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """
    由中间测度 ζ 构造可行运输计划 π_R ∈ Π(μ,ν)（指南 7.2 / 4.3，Algorithm 2）。
      γ⁽ⁱ²⁾ = 1dOPT( μ|:i2 , ζ|:i2 )
      γ⁽ʲ¹⁾ = 1dOPT( ζ|j1: , ν|j1: )
      π[i1,i2,j1,j2] = f1[i1,i2,j1]·f2[i2,j1,j2] / ζ[j1,i2]
    π_R 满足源/目标边际约束，因此其代价 U_R 是 W₁ 的一个上界。
    """
    mu, zeta, nu = np.asarray(mu, float), np.asarray(zeta, float), np.asarray(nu, float)
    g = mu.shape[0]
    mu_col, nu_row = mu.sum(axis=0), nu.sum(axis=1)

    f1 = np.zeros((g, g, g), dtype=float)   # [i1, i2, j1]
    for i2 in range(g):
        if mu_col[i2] > 1e-12:
            gm = one_d_opt_plan(mu[:, i2] / mu_col[i2], zeta[:, i2] / mu_col[i2])
            f1[:, i2, :] = gm * mu_col[i2]

    f2 = np.zeros((g, g, g), dtype=float)   # [i2, j1, j2]
    for j1 in range(g):
        if nu_row[j1] > 1e-12:
            gm = one_d_opt_plan(zeta[j1, :] / nu_row[j1], nu[j1, :] / nu_row[j1])
            f2[:, j1, :] = gm * nu_row[j1]

    z_inv = 1.0 / np.clip(zeta, 1e-10, None)            # [j1, i2]
    pi = f1[:, :, :, None] * f2[None, :, :, :] * z_inv.T[None, :, :, None]
    # 广播维度: [i1, i2, j1, j2]；z_inv.T[i2,j1] = 1/ζ[j1,i2]
    pi = np.nan_to_num(pi, nan=0.0, posinf=0.0, neginf=0.0)
    if pi.sum() > 1e-12:
        pi /= pi.sum()
    return pi


def kr_upper_bound(mu: np.ndarray, nu: np.ndarray, cost_matrix: np.ndarray,
                   zeta: Optional[np.ndarray] = None,
                   normalized: bool = True) -> float:
    """
    上界 U_R = ΣₐΣᵦ c(xₐ,yᵦ)·π_R(a,b)（指南式 12 / 7.5.2）。
    normalized=True 时返回 Ū_R = U_R / [2(n−1)]（指南 7.1）。
    """
    if zeta is None:
        zeta = composition_kr(mu, nu)
    pi = kr_plan(mu, zeta, nu)
    g = mu.shape[0]
    M = np.asarray(cost_matrix, float).reshape(g, g, g, g)
    u = float(np.sum(pi * M))
    return u / _max_grid_distance(g) if normalized else u
