# -*- coding: utf-8 -*-
"""精确 OT 基线  [指南 3.3 / 7.5.2]。"""
from __future__ import annotations

import numpy as np

from .._hooks import resolve
from ..config import _OT_OK as _DEFAULT_OT_OK, _max_grid_distance, ot
from .one_dimensional import _normalize


def exact_ot_cost(mu: np.ndarray, nu: np.ndarray, cost_matrix: np.ndarray,
                  normalized: bool = True) -> float:
    """
    精确 W₁(μ,ν) = min_{π∈Π(μ,ν)} Σ c·π（指南式 9 / 7.5.2），作为精度参照真值。
    使用 POT 的 network simplex；无 POT 时退化为 KR 上界（此时结果非 certified）。

    依赖可替换：调用点通过 resolve() 读取 algorithm 兼容入口上的 _OT_OK /
    kr_upper_bound，保持单文件时代的 monkeypatch 可测试性。
    """
    g = mu.shape[0]
    a, b = _normalize(np.asarray(mu).ravel()), _normalize(np.asarray(nu).ravel())
    M = np.asarray(cost_matrix, float)
    ot_ok = resolve("_OT_OK", _DEFAULT_OT_OK)
    if ot_ok and ot is not None:
        w = float(ot.emd2(a, b, M, numItermax=1_000_000))
    else:  # pragma: no cover
        kr_upper_bound = resolve("kr_upper_bound", None)
        if kr_upper_bound is None:
            from .kr_plan import kr_upper_bound as _kr
            kr_upper_bound = _kr
        w = kr_upper_bound(mu, nu, M, normalized=False)
    return w / _max_grid_distance(g) if normalized else w
