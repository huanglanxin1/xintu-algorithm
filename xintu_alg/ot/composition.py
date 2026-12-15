# -*- coding: utf-8 -*-
"""组合规则 ζ  [指南 4.2 / 7.2]。"""
from __future__ import annotations

from typing import Dict

import numpy as np

from .one_dimensional import one_d_opt_plan


def composition_kr(mu: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """
    R_KR：KR 组合规则生成中间测度 ζ（指南 7.2 步骤 2）。
    对 μ 的列边际 μ⁽²⁾ 与 ν 的行边际 ν⁽¹⁾ 做一维 OT，得 ζ[j₁,i₂]：
      ζ 的列边缘 = μ⁽²⁾，ζ 的行边缘 = ν⁽¹⁾。
    ζ 满足两个指定边际约束，是构造可行计划 π_R 的基础。
    """
    mu, nu = np.asarray(mu, float), np.asarray(nu, float)
    g = mu.shape[0]
    mu_col = mu.sum(axis=0)      # μ⁽²⁾
    nu_row = nu.sum(axis=1)      # ν⁽¹⁾
    plan = one_d_opt_plan(mu_col, nu_row)   # [i2, j1]
    zeta = plan.T.copy()                    # ζ[j1, i2]
    return zeta / zeta.sum() if zeta.sum() > 1e-15 else zeta


def composition_ind(mu: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """
    R_ind：独立组合规则 ζ[j₁,i₂] = ν⁽¹⁾[j₁] · μ⁽²⁾[i₂]（指南 4.4 组合规则表）。
    同样满足边际约束，作为 R_KR 的对照。
    """
    mu, nu = np.asarray(mu, float), np.asarray(nu, float)
    zeta = np.outer(nu.sum(axis=1), mu.sum(axis=0))
    return zeta / zeta.sum() if zeta.sum() > 1e-15 else zeta


def check_zeta_feasible(zeta: np.ndarray, mu: np.ndarray, nu: np.ndarray,
                        tol: float = 1e-6) -> Dict[str, float]:
    """
    中间测度可行性检查（指南 7.2：非负性、总质量=1、两个边际约束残差）。
    返回各项残差与 passed 标志，可作为单元测试断言。
    """
    zeta, mu, nu = np.asarray(zeta, float), np.asarray(mu, float), np.asarray(nu, float)
    col_res = float(np.abs(zeta.sum(axis=0) - mu.sum(axis=0)).max())  # ζ 列边缘 vs μ⁽²⁾
    row_res = float(np.abs(zeta.sum(axis=1) - nu.sum(axis=1)).max())  # ζ 行边缘 vs ν⁽¹⁾
    neg = float(np.maximum(-zeta.min(), 0.0))
    mass = float(abs(zeta.sum() - 1.0))
    return {
        "nonnegative_residual": neg,
        "mass_residual": mass,
        "col_marginal_residual": col_res,
        "row_marginal_residual": row_res,
        "passed": bool(neg <= tol and mass <= tol and col_res <= tol and row_res <= tol),
    }
