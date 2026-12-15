# -*- coding: utf-8 -*-
"""下界与综合距离  [指南 7.5.1 / 7.5.2 / 7.5.4 / 7.1]。"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from .._hooks import resolve
from ..config import DEFAULT_CONFIG, Config, _max_grid_distance
from ..ot.kr_plan import kr_upper_bound as _default_kr_upper_bound
from ..ot.kr_plan import manhattan_cost_matrix
from ..ot.one_dimensional import w1_1d


def marginal_lower_bound(mu: np.ndarray, nu: np.ndarray,
                         normalized: bool = True) -> float:
    """
    边际下界 L = W₁(μ⁽¹⁾,ν⁽¹⁾) + W₁(μ⁽²⁾,ν⁽²⁾) ≤ W₁(μ,ν)（指南式 19）。
    只依赖两组一维边际，单次比较 O(n)，远低于求解完整二维 OT。
    """
    g = mu.shape[0]
    mu, nu = np.asarray(mu, float), np.asarray(nu, float)
    l = w1_1d(mu.sum(axis=1), nu.sum(axis=1)) + w1_1d(mu.sum(axis=0), nu.sum(axis=0))
    return l / _max_grid_distance(g) if normalized else l


def projection_lower_bound(mu: np.ndarray, nu: np.ndarray,
                           directions: Sequence[Tuple[int, int]] = ((1, 0), (0, 1), (1, 1), (1, -1)),
                           normalized: bool = True) -> float:
    """
    投影增强下界 L_enh = max{L_marginal, max_u W₁(φ_u#μ, φ_u#ν)}（指南 7.5.4 式 26）。
    φ_u(x)=u·x 是 1-Lipschitz 映射（||u||∞≤1），多个投影距离取最大值而非相加。
    """
    g = mu.shape[0]
    mu, nu = np.asarray(mu, float), np.asarray(nu, float)
    yy, xx = np.mgrid[0:g, 0:g]
    best = marginal_lower_bound(mu, nu, normalized=False)
    for u in directions:
        proj = u[0] * xx + u[1] * yy
        bins = np.arange(proj.min(), proj.max() + 1)
        p_mu = np.bincount(np.searchsorted(bins, proj.ravel()), weights=mu.ravel(),
                           minlength=len(bins))
        p_nu = np.bincount(np.searchsorted(bins, proj.ravel()), weights=nu.ravel(),
                           minlength=len(bins))
        best = max(best, w1_1d(p_mu, p_nu))
    return best / _max_grid_distance(g) if normalized else best


def composite_distance(ot_cost: float, fail_rate_q: float, fail_rate_x: float,
                       d_mask: float, cfg: Config = DEFAULT_CONFIG) -> float:
    """
    综合距离 D(q,x) = α·Ū_R + β|r_q−r_x| + γ·d_mask（指南式 13 / 7.1），
    α+β+γ=1 且均非负。第一阶段 γ=0，仅用 OT 空间代价与失效率差异。
    """
    return (cfg.alpha * ot_cost
            + cfg.beta * abs(fail_rate_q - fail_rate_x)
            + cfg.gamma * d_mask)


def composite_bounds(mu: np.ndarray, nu: np.ndarray, fail_rate_q: float,
                     fail_rate_x: float, d_mask: float,
                     cfg: Config = DEFAULT_CONFIG) -> Tuple[float, float, float, float]:
    """
    返回 (L, U_R, L_D, U_D)（指南 7.5.2 式 20/21）：
        L_D = α·L_norm + β|r_q−r_x| + γ·d_mask
        U_D = α·Ū_R    + β|r_q−r_x| + γ·d_mask
    只要 α,β,γ≥0 且 L_norm/Ū_R 用同一代价尺度，便有 L_D ≤ D_exact ≤ U_D。
    """
    l = marginal_lower_bound(mu, nu, normalized=True)
    if cfg.use_projection:
        l = max(l, projection_lower_bound(mu, nu, normalized=True))
    kr_upper_bound = resolve("kr_upper_bound", _default_kr_upper_bound)
    u = kr_upper_bound(mu, nu, manhattan_cost_matrix(mu.shape[0]), normalized=True)
    extra = cfg.beta * abs(fail_rate_q - fail_rate_x) + cfg.gamma * d_mask
    return l, u, cfg.alpha * l + extra, cfg.alpha * u + extra


def similarity_score(distance: float, tau: Optional[float] = None) -> float:
    """
    展示分数 Similarity = 100×exp(−D/τ)（指南 7.1）。
    注意：该分数用于排序展示，不是概率，不能解释为「同根因的百分比」。
    """
    tau_v = float(tau or DEFAULT_CONFIG.tau)
    return float(100.0 * np.exp(-distance / tau_v))
