# -*- coding: utf-8 -*-
"""全局配置与依赖状态（指南 7.1 / 7.5.3）。"""
from __future__ import annotations

from dataclasses import dataclass

try:
    import ot
    _OT_OK = True
except ImportError:  # pragma: no cover
    ot = None
    _OT_OK = False


@dataclass(frozen=True)
class Config:
    """综合距离与检索配置（指南 7.1、7.5.3）。"""
    alpha: float = 0.7        # OT 空间代价权重
    beta: float = 0.3         # 失效率差异权重
    gamma: float = 0.0        # 掩膜差异权重（第一阶段先设 0，指南 7.1）
    tau: float = 0.15         # 相似度温度，需在验证集标定（指南 7.1）
    top_k: int = 5
    use_projection: bool = True   # 是否启用投影增强下界（指南 7.5.4）
    exact_certified: bool = True  # 是否对入围候选求精确 OT（否则用 U_R 近似）

    def __post_init__(self):
        s = self.alpha + self.beta + self.gamma
        if s <= 0:
            raise ValueError("alpha+beta+gamma 必须大于 0")
        # α+β+γ=1（指南要求），做归一化容错
        if abs(s - 1.0) > 1e-9:
            object.__setattr__(self, "alpha", self.alpha / s)
            object.__setattr__(self, "beta", self.beta / s)
            object.__setattr__(self, "gamma", self.gamma / s)


DEFAULT_CONFIG = Config()


def _max_grid_distance(grid_size: int) -> float:
    """n×n 网格上曼哈顿距离的最大值 = 2(n−1)（指南 7.1 归一化分母）。"""
    return max(float(2 * (grid_size - 1)), 1e-12)
