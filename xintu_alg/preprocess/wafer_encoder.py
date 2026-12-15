# -*- coding: utf-8 -*-
"""晶圆数据编码  [指南 3.2 / 6.x / 7.6]。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


def disk_mask(grid_size: int, radius_ratio: float = 0.95) -> np.ndarray:
    """晶圆有效区域掩膜 V：以网格中心为圆心的圆盘。"""
    c = (grid_size - 1) / 2.0
    yy, xx = np.mgrid[0:grid_size, 0:grid_size]
    return ((xx - c) ** 2 + (yy - c) ** 2) <= (c * radius_ratio) ** 2


@dataclass
class Wafer:
    """
    一张晶圆编码后的统一对象（指南 6.4「保留额外特征」、7.7 输出字段）。
      mask      : 圆盘有效区域布尔图
      fail_map  : 失效 Die 布尔图（仅圆内）
      measure   : 归一化失效分布 μ；0 失效样本为 None
      fail_rate : r = N_fail / N_valid
      zero_fail : 是否无失效 Die（指南 7.6 单独分支）
      row_marginal / col_marginal : μ⁽¹⁾ / μ⁽²⁾
      label     : 类别标签（有监督时）
    """
    mask: np.ndarray
    fail_map: np.ndarray
    measure: Optional[np.ndarray]
    fail_rate: float
    zero_fail: bool
    row_marginal: Optional[np.ndarray] = None
    col_marginal: Optional[np.ndarray] = None
    label: Optional[str] = None
    uid: str = ""

    @property
    def grid_size(self) -> int:
        return self.mask.shape[0]


def encode_wafer(fail_map: np.ndarray,
                 mask: Optional[np.ndarray] = None,
                 label: Optional[str] = None,
                 uid: str = "") -> Wafer:
    """
    晶圆失效图 → 概率测度 μ + 失效率 + 掩膜（指南 3.2、6.3、7.6）。

    输入约定：fail_map 是已提取的布尔失效图（True=失效），不是原始 0/1/2 矩阵。
    若持有原始编码 M，请先按指南转换：mask=(M!=0)，fail_map=(M==2)；
    0=晶圆外部/空白，1=通过测试的正常 Die，2=失效 Die。

    μᵢⱼ = 1/N_fail（失效 Die 且圆内），其余为 0。
    若 N_fail=0 → zero_fail=True, measure=None，进入单独分支（指南 7.6），
    不按失效 Die 归一化，避免除零与伪分布。
    """
    fail_map = np.asarray(fail_map)
    g = fail_map.shape[0]
    if mask is None:
        mask = disk_mask(g)
    mask = np.asarray(mask, dtype=bool)

    # 仅保留圆内失效点；输入必须是布尔/0-1 失效图，不能直接传原始 0/1/2 编码。
    fail_map = (fail_map > 0) & mask
    n_valid = int(mask.sum())
    n_fail = int(fail_map.sum())
    r = n_fail / n_valid if n_valid else 0.0

    if n_fail == 0:
        return Wafer(mask=mask, fail_map=fail_map, measure=None,
                     fail_rate=0.0, zero_fail=True, label=label, uid=uid)

    mu = fail_map.astype(np.float64) / n_fail
    return Wafer(mask=mask, fail_map=fail_map, measure=mu,
                 fail_rate=r, zero_fail=False,
                 row_marginal=mu.sum(axis=1),      # μ⁽¹⁾ = 第 1 坐标边际
                 col_marginal=mu.sum(axis=0),      # μ⁽²⁾ = 第 2 坐标边际
                 label=label, uid=uid)


def mask_d_mask(m1: np.ndarray, m2: np.ndarray) -> float:
    """掩膜差异 d_mask = 1 − Jaccard(V_q, V_x)（指南 7.1，仅统一网格且掩膜可靠时启用）。"""
    a, b = np.asarray(m1, bool), np.asarray(m2, bool)
    if a.shape != b.shape:
        return 1.0
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return 1.0 - (inter / union if union else 0.0)
