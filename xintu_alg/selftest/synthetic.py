# -*- coding: utf-8 -*-
"""合成晶圆生成器（自检与演示用）。"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..preprocess.wafer_encoder import Wafer, disk_mask, encode_wafer
from ..retrieval.index import WaferIndex


def demo_wafers(n_per_class: int = 3, g: int = 9) -> Tuple[List[Wafer], WaferIndex]:
    """生成合成晶圆做演示：中心型 / 边缘环 / 划痕 / 正常（0 失效）。"""
    rng = np.random.default_rng(2027)
    c = (g - 1) / 2.0
    yy, xx = np.mgrid[0:g, 0:g]
    rad = np.sqrt((xx - c) ** 2 + (yy - c) ** 2)
    mask = disk_mask(g)
    wafers = []
    kinds = ["Center", "EdgeRing", "Scratch", "Normal"]
    for k, kind in enumerate(kinds):
        for s in range(n_per_class):
            jx = int(rng.integers(-1, 2))
            jy = int(rng.integers(-1, 2))
            if kind == "Center":
                fm = rad <= 2.0 + 0.3 * s
            elif kind == "EdgeRing":
                fm = (rad >= c - 1.6) & (rad <= c)
            elif kind == "Scratch":
                fm = np.abs((xx + jx) - (yy + jy)) <= 0.6
            else:
                fm = np.zeros((g, g), bool)
            fm &= mask
            wafers.append(encode_wafer(fm, mask, label=kind, uid=f"{kind}_{s}"))
    return wafers, WaferIndex.build(wafers)
