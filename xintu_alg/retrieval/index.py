# -*- coding: utf-8 -*-
"""图库索引与零失效分支  [指南 7.5.3 预处理 / 7.6]。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np

from ..config import Config
from ..preprocess.wafer_encoder import Wafer, mask_d_mask


@dataclass
class WaferIndex:
    """
    图库索引：预存每张晶圆的行/列边际 CDF、失效率、掩膜摘要、标签（指南 7.5.3 预处理）。
    预处理一次，检索时只算廉价下界，避免重复构造。
    """
    wafers: List[Wafer] = field(default_factory=list)
    row_cdf: List[np.ndarray] = field(default_factory=list)
    col_cdf: List[np.ndarray] = field(default_factory=list)

    @classmethod
    def build(cls, wafers: Sequence[Wafer]) -> "WaferIndex":
        idx = cls(wafers=list(wafers))
        for w in idx.wafers:
            if w.zero_fail:
                idx.row_cdf.append(np.array([1.0]))
                idx.col_cdf.append(np.array([1.0]))
            else:
                idx.row_cdf.append(np.cumsum(w.row_marginal))
                idx.col_cdf.append(np.cumsum(w.col_marginal))
        return idx

    def __len__(self) -> int:
        return len(self.wafers)


def _zero_fail_distance(q: Wafer, x: Wafer, cfg: Config) -> float:
    """0 失效样本分支（指南 7.6）：按掩膜与元数据比较，不与有失效样本混淆。"""
    d = cfg.gamma * mask_d_mask(q.mask, x.mask)
    return d + (0.0 if q.zero_fail == x.zero_fail else 1.0)
