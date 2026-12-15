# -*- coding: utf-8 -*-
"""运行时符号解析：让兼容入口 algorithm.py 上的 monkeypatch 能穿透到子模块。

背景：拆包后 branch_bound_topk / exact_ot_cost 定义在子模块中，而现有测试用
``monkeypatch.setattr(alg, "_OT_OK", False)`` 等方式替换兼容入口上的符号。
若子模块直接引用自己的绑定，替换不会生效。本模块在调用点优先读取
``sys.modules["algorithm"]`` 上的同名符号，从而保持单文件时代的可测试性。
"""
from __future__ import annotations

import sys
from typing import Any


def resolve(name: str, default: Any) -> Any:
    """优先从 algorithm 兼容入口读取同名符号；不存在时回退到子模块默认值。"""
    mod = sys.modules.get("algorithm")
    if mod is not None:
        value = getattr(mod, name, None)
        if value is not None:
            return value
    return default
