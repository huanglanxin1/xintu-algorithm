# -*- coding: utf-8 -*-
"""一维 W1 与 1dOPT  [指南 7.3 / 附录 A.5]。"""
from __future__ import annotations

import numpy as np


def _normalize(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    s = a.sum()
    return a / s if s > 1e-15 else np.ones_like(a) / a.size


def w1_1d(a: np.ndarray, b: np.ndarray, delta: float = 1.0) -> float:
    """
    一维离散 W1 闭式解：W₁(a,b) = Δ·Σ_{k=0}^{n−2}|F_a(k)−F_b(k)|（指南式 18 / 7.3）。
    复杂度 O(n)，无需构造 n×n 二维运输矩阵，是边际下界的关键。
    """
    a, b = _normalize(a), _normalize(b)
    n = max(a.size, b.size)
    if a.size < n:
        a = np.pad(a, (0, n - a.size))
    if b.size < n:
        b = np.pad(b, (0, n - b.size))
    return float(delta * np.abs(np.cumsum(a) - np.cumsum(b)).sum())


def one_d_opt_plan(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    一维最优运输计划（指南 Algorithm 1 / 1dOPT），O(n+m) 贪心推进。
    返回 γ[n,m]，γ[i,j] 表示 a_i → b_j 的质量。
    """
    a, b = _normalize(a), _normalize(b)
    n, m = a.size, b.size
    gamma = np.zeros((n, m), dtype=np.float64)
    i = j = 0
    ca, cb = a[0], b[0]
    while i < n and j < m:
        t = min(ca, cb)
        gamma[i, j] = t
        ca -= t
        cb -= t
        if ca <= 1e-15:
            i += 1
            if i < n:
                ca = a[i]
        if cb <= 1e-15:
            j += 1
            if j < m:
                cb = b[j]
    return gamma
