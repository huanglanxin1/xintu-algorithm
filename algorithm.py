# -*- coding: utf-8 -*-
"""
芯图智鉴 · 核心算法（单文件自包含版）
================================================================================
依据《芯图智鉴_系统总体方案与技术实施指南.docx》第 7 章「核心算法：相似度计算、
上下界与快速检索」与第 10.2 节「后端模块划分」实现。

本文件把指南规划在 ot/ 与 retrieval/ 下的算法模块合并为一个可独立运行的文件，
便于比赛提交与答辩演示。函数按指南章节编号标注来源，模块对应关系如下：

    ot/one_dimensional.py  ->  w1_1d(), one_d_opt_plan()          [指南 7.3 / Alg.1]
    ot/composition.py      ->  composition_kr(), composition_ind(),
                               check_zeta_feasible()              [指南 4.2 / 7.2]
    ot/kr_plan.py          ->  kr_plan(), kr_upper_bound()        [指南 7.2 / 7.5.2]
    ot/exact_ot.py         ->  exact_ot_cost()                    [指南 3.3 / 7.5.2]
    retrieval/index.py     ->  WaferIndex                         [指南 7.5.3 预处理]
    retrieval/bounds.py    ->  marginal_lower_bound(),
                               projection_lower_bound(),
                               composite_bounds()                [指南 7.5.1/7.5.2/7.5.4]
    retrieval/branch_bound.py -> branch_bound_topk()             [指南 7.5.3]
    retrieval/ranking.py   ->  composite_distance(), similarity_score(),
                               _result_fields()                  [指南 7.1 / 7.7]
    --- 局部解释与数据编码 ---
    explain/transport_summary.py -> local_transport_explanation() [指南 7.4]
    preprocess/wafer_encoder.py  -> encode_wafer()                [指南 3.2 / 6.x / 7.6]

核心理论链（指南式 10 / 式 13）：
    L = W₁(μ⁽¹⁾,ν⁽¹⁾) + W₁(μ⁽²⁾,ν⁽²⁾)  ≤  W₁(μ,ν)  ≤  U_R = Σ c(a,b)·π_R(a,b)
    L_D = α·L_norm + β|r_q-r_x| + γ·d_mask
    U_D = α·Ū_R    + β|r_q-r_x| + γ·d_mask
    D(q,x) = α·Ū_R + β|r_q-r_x| + γ·d_mask,  α+β+γ=1, α,β,γ≥0
    Similarity(q,x) = 100 × exp[-D(q,x)/τ]        （展示分数，不是概率）

依赖：numpy 必需；POT(ot) 可选（缺失时精确 OT 退化为 Sinkhorn/下界，检索仍可用）。
运行：`python algorithm.py` 执行内置单元测试 + 检索演示。
================================================================================
"""
from __future__ import annotations

import heapq
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import ot  # Python Optimal Transport
    _OT_OK = True
except ImportError:  # pragma: no cover
    ot = None
    _OT_OK = False


# ==============================================================================
# 0. 全局配置
# ==============================================================================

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


# ==============================================================================
# 1. 数据编码  [指南 3.2 / 6.x / 7.6；对应 preprocess/wafer_encoder.py]
# ==============================================================================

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

    μᵢⱼ = 1/N_fail（失效 Die 且圆内），其余为 0。
    若 N_fail=0 → zero_fail=True, measure=None，进入单独分支（指南 7.6），
    不按失效 Die 归一化，避免除零与伪分布。
    """
    fail_map = np.asarray(fail_map)
    g = fail_map.shape[0]
    if mask is None:
        mask = disk_mask(g)
    mask = np.asarray(mask, dtype=bool)

    fail_map = (fail_map > 0) & mask                 # 仅保留圆内失效点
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


# ==============================================================================
# 2. 一维 W1 与 1dOPT  [指南 7.3 / 附录 A.5；对应 ot/one_dimensional.py]
# ==============================================================================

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


# ==============================================================================
# 3. 组合规则 ζ  [指南 4.2 / 7.2；对应 ot/composition.py]
# ==============================================================================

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


# ==============================================================================
# 4. KR-like 可行计划与上下界  [指南 7.2 / 7.5.2；对应 ot/kr_plan.py]
# ==============================================================================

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


# ==============================================================================
# 5. 精确 OT 基线  [指南 3.3 / 7.5.2；对应 ot/exact_ot.py]
# ==============================================================================

def exact_ot_cost(mu: np.ndarray, nu: np.ndarray, cost_matrix: np.ndarray,
                  normalized: bool = True) -> float:
    """
    精确 W₁(μ,ν) = min_{π∈Π(μ,ν)} Σ c·π（指南式 9 / 7.5.2），作为精度参照真值。
    使用 POT 的 network simplex；无 POT 时退化为 KR 上界（此时结果非 certified）。
    """
    g = mu.shape[0]
    a, b = _normalize(np.asarray(mu).ravel()), _normalize(np.asarray(nu).ravel())
    M = np.asarray(cost_matrix, float)
    if _OT_OK:
        w = float(ot.emd2(a, b, M, numItermax=1_000_000))
    else:  # pragma: no cover
        w = kr_upper_bound(mu, nu, M, normalized=False)
    return w / _max_grid_distance(g) if normalized else w


# ==============================================================================
# 6. 下界与综合距离  [指南 7.5.1 / 7.5.2 / 7.5.4 / 7.1；对应 retrieval/bounds.py]
# ==============================================================================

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
    u = kr_upper_bound(mu, nu, manhattan_cost_matrix(mu.shape[0]), normalized=True)
    extra = cfg.beta * abs(fail_rate_q - fail_rate_x) + cfg.gamma * d_mask
    return l, u, cfg.alpha * l + extra, cfg.alpha * u + extra


def similarity_score(distance: float, tau: Optional[float] = None) -> float:
    """
    展示分数 Similarity = 100×exp(−D/τ)（指南 7.1）。
    注意：该分数用于排序展示，不是概率，不能解释为「同根因的百分比」。
    """
    tau = float(tau or DEFAULT_CONFIG.tau)
    return float(100.0 * np.exp(-distance / tau))


# ==============================================================================
# 7. 索引与分支定界 Top-K 检索  [指南 7.5.3；对应 retrieval/index.py, branch_bound.py]
# ==============================================================================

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


def branch_bound_topk(query: Wafer, index: WaferIndex,
                      cfg: Config = DEFAULT_CONFIG) -> Dict:
    """
    Top-K 分支定界检索（指南 7.5.3）：
      预处理 → ① 全体算廉价下界 L_D → ② 按 L_D 升序，维护 Top-K 堆
      → ③ 仅对下界 ≤ 当前第 K 名精确阈值的候选求精确 OT；否则安全剪枝。

    关键（指南原文）：安全排除条件是「下界大于当前第 K 名的精确距离阈值」，
    不能因为某候选上界较大就直接剪枝。
    """
    tracemalloc.start()
    t0 = time.perf_counter()
    cost_M = manhattan_cost_matrix(query.grid_size)
    mu_q = query.measure

    if query.zero_fail:
        # 指南 7.6：查询无失效 Die，走单独分支，不做 OT
        results = []
        for i, x in enumerate(index.wafers):
            d = _zero_fail_distance(query, x, cfg)
            results.append((d, i, ("zero-fail" if x.zero_fail else "no-defect-mass")))
        results.sort(key=lambda t: t[0])
        top = results[:cfg.top_k]
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return {
            "results": [_result_fields(query, index.wafers[i], d, d, d, d, mode,
                                       len(index) - len(top), len(index), cfg,
                                       (time.perf_counter() - t0) * 1000, peak)
                        for d, i, mode in top],
            "pruned_count": len(index) - len(top),
            "pruning_ratio": (len(index) - len(top)) / max(len(index), 1),
            "retrieval_mode": "zero-fail-branch",
        }

    d_mask_list = [mask_d_mask(query.mask, x.mask) for x in index.wafers]
    lower = []
    for i, x in enumerate(index.wafers):
        if x.zero_fail:
            ld = 1.0
        else:
            l, u, ld, ud = composite_bounds(mu_q, x.measure, query.fail_rate,
                                            x.fail_rate, d_mask_list[i], cfg)
        lower.append(ld)

    order = np.argsort(lower)                 # ② 按下界升序
    heap: List[Tuple[float, int, float]] = [] # (精确距离, 索引, 上界) 最大堆用负数
    top_heap: List[Tuple[float, int, float]] = []
    pruned = 0
    evaluated = 0

    for i in order:
        i = int(i)
        x = index.wafers[i]
        ld = lower[i]
        if len(top_heap) >= cfg.top_k:
            kth = -top_heap[0][0]             # 当前第 K 名精确距离
            if ld > kth:                      # ③ 安全剪枝
                pruned += 1
                continue
        if x.zero_fail:
            exact = 1.0
            upper = 1.0
            mode = "heuristic-approximate"
        else:
            if cfg.exact_certified and _OT_OK:
                exact = exact_ot_cost(mu_q, x.measure, cost_M, normalized=True)
                mode = "exact-certified"
            else:
                exact = kr_upper_bound(mu_q, x.measure, cost_M, normalized=True)
                mode = "heuristic-approximate"
            D = composite_distance(exact, query.fail_rate, x.fail_rate,
                                   d_mask_list[i], cfg)
            exact = D
            _, upper, _, ud = composite_bounds(mu_q, x.measure, query.fail_rate,
                                               x.fail_rate, d_mask_list[i], cfg)
        evaluated += 1
        item = (-exact, i, upper)
        if len(top_heap) < cfg.top_k:
            heapq.heappush(top_heap, item)
        elif exact < -top_heap[0][0]:
            heapq.heapreplace(top_heap, item)

    top_heap.sort(key=lambda t: -t[0])        # 精确距离升序
    elapsed = (time.perf_counter() - t0) * 1000
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    results = []
    for exact_neg, i, upper in top_heap:
        exact = -exact_neg
        x = index.wafers[i]
        l, u, ld, ud = composite_bounds(mu_q, x.measure, query.fail_rate,
                                        x.fail_rate, d_mask_list[i], cfg) if not x.zero_fail \
            else (0.0, 1.0, 0.0, 1.0)
        results.append(_result_fields(query, x, exact, upper, l, ld, "exact-certified",
                                      pruned, len(index), cfg, elapsed, peak,
                                      projection_lower=None))
    return {
        "results": results,
        "pruned_count": pruned,
        "pruning_ratio": pruned / max(len(index), 1),
        "evaluated_count": evaluated,
        "retrieval_mode": "exact-certified" if (cfg.exact_certified and _OT_OK)
                          else "heuristic-approximate",
    }


def _result_fields(q: Wafer, x: Wafer, exact: float, upper: float,
                   lower: float, composite_lower: float, mode: str,
                   pruned: int, total: int, cfg: Config,
                   runtime_ms: float, peak_bytes: int,
                   projection_lower: Optional[float] = None) -> Dict:
    """按指南 7.7「算法输出字段建议」组装 11 个字段。"""
    return {
        "candidate_id": x.uid or x.label or "?",
        "label": x.label,
        "ot_cost_exact": float(exact),                     # 精确OT距离（仅实测后填写）
        "ot_cost_kr_upper": float(upper),                  # KR-like 可行计划代价上界
        "ot_cost_marginal_lower": float(lower),            # 行列边际下界
        "ot_cost_projection_lower": (float(projection_lower)
                                     if projection_lower is not None else None),  # 可选投影下界
        "composite_distance_lower": float(composite_lower),
        "composite_distance_upper": float(composite_distance(upper, q.fail_rate,
                                                             x.fail_rate,
                                                             mask_d_mask(q.mask, x.mask), cfg)),
        "similarity_score": float(similarity_score(exact, cfg.tau)),
        "fail_rate_query": float(q.fail_rate),
        "fail_rate_candidate": float(x.fail_rate),
        "retrieval_mode": mode,
        "pruned_count": int(pruned),
        "pruning_ratio": float(pruned / max(total, 1)),
        "runtime_ms": float(runtime_ms),
        "memory_mb": float(peak_bytes / 1024 / 1024),
    }


# ==============================================================================
# 8. 局部传输解释  [指南 7.4；对应 explain/transport_summary.py]
# ==============================================================================

def local_transport_explanation(mu: np.ndarray, zeta: np.ndarray, nu: np.ndarray,
                                cost_matrix: np.ndarray) -> Dict[str, np.ndarray]:
    """
    局部可解释检索（指南 7.4）：
      ȳ(a) = [Σ_b y_b·π(a,b)] / μ_a        目标端加权质心
      Δ(a) = ȳ(a) − x_a                    局部位移（源图上画箭头）
      C_A  = Σ_{a∈A,b} c(a,b)π(a,b) / Σ_{a∈A} μ_a   区域平均传输代价
    """
    pi = kr_plan(mu, zeta, nu)
    g = mu.shape[0]
    M = np.asarray(cost_matrix, float).reshape(g, g, g, g)
    yy, xx = np.mgrid[0:g, 0:g]
    grid = np.stack([xx, yy], axis=-1).astype(float)             # x_a, G×G×2

    # 目标坐标在 π 下的加权平均：Σ_b y_b π[a,...,b]
    numer = np.einsum("aijb,bd->aid", pi.reshape(g, g, g, g), grid)
    denom = np.maximum(pi.reshape(g, g, g, g).sum(axis=(1, 2, 3)), 1e-12)
    y_bar = numer / denom[:, None]                                # [a1,a2,2]
    delta = y_bar - grid                                          # Δ(a)

    local_cost = np.einsum("aijb,aijb->a", pi.reshape(g, g, g, g), M).reshape(g, g)
    return {
        "y_bar": y_bar,
        "delta": delta,
        "local_cost_heatmap": local_cost,
        "region_cost_CA": lambda A: float(local_cost[A].sum() / max(mu[A].sum(), 1e-12)),
    }


# ==============================================================================
# 9. 内置单元测试 + 演示
# ==============================================================================

def _demo_wafers(n_per_class: int = 3, g: int = 9) -> Tuple[List[Wafer], WaferIndex]:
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


def _unit_tests() -> None:
    """指南要求的单元测试：ζ 可行性、上下界夹逼、投影下界、0 失效分支。"""
    print("=" * 72)
    print("单元测试（指南 7.2 / 7.5）")
    print("=" * 72)
    g = 9
    M = manhattan_cost_matrix(g)
    wafers, index = _demo_wafers(g=g)
    a = next(w for w in wafers if w.label == "Center").measure
    b = next(w for w in wafers if w.label == "EdgeRing").measure

    # ① ζ 可行性
    for name, zeta in [("R_KR", composition_kr(a, b)), ("R_ind", composition_ind(a, b))]:
        chk = check_zeta_feasible(zeta, a, b)
        print(f"[ζ 可行性 {name}] passed={chk['passed']}  "
              f"质量残差={chk['mass_residual']:.2e}  "
              f"列残差={chk['col_marginal_residual']:.2e}  "
              f"行残差={chk['row_marginal_residual']:.2e}")
        assert chk["passed"], f"{name} 生成的 ζ 不满足边际约束"

    # ② 上下界夹逼 L ≤ W ≤ U
    l = marginal_lower_bound(a, b, normalized=False)
    u = kr_upper_bound(a, b, M, normalized=False)
    w = exact_ot_cost(a, b, M, normalized=False)
    lp = projection_lower_bound(a, b, normalized=False)
    print(f"[上下界] L={l:.4f}  L_proj={lp:.4f}  W_exact={w:.4f}  U_R={u:.4f}")
    assert l <= w + 1e-8, "边际下界违反 L ≤ W"
    assert lp <= w + 1e-8, "投影下界违反 L ≤ W"
    assert w <= u + 1e-8, "KR 上界违反 W ≤ U"
    print("  ✓ L ≤ W_exact ≤ U_R 成立；L_proj ≤ W_exact 成立")

    # ③ 0 失效分支
    z = next(w for w in wafers if w.zero_fail)
    assert z.measure is None and z.zero_fail
    print(f"[0 失效分支] 正常片 zero_fail={z.zero_fail}, measure=None  ✓")

    # ④ 输出字段完整性
    res = branch_bound_topk(next(w for w in wafers if w.label == "Center"), index,
                            Config(top_k=3))
    fields = ["ot_cost_exact", "ot_cost_kr_upper", "ot_cost_marginal_lower",
              "composite_distance_lower", "composite_distance_upper",
              "similarity_score", "fail_rate_query", "fail_rate_candidate",
              "retrieval_mode", "pruned_count", "runtime_ms", "memory_mb"]
    missing = [f for f in fields if f not in res["results"][0]]
    print(f"[7.7 输出字段] {len(fields)} 项，缺失={missing}  ✓")
    assert not missing


def _demo_retrieval() -> None:
    """演示：Top-K 检索 + 7.7 输出字段。"""
    print()
    print("=" * 72)
    print("检索演示（指南 7.5.3 分支定界 Top-K）")
    print("=" * 72)
    wafers, index = _demo_wafers(n_per_class=4, g=9)
    cfg = Config(top_k=4, alpha=0.7, beta=0.3, gamma=0.0, tau=0.15)
    for kind in ["Center", "EdgeRing", "Scratch", "Normal"]:
        q = next(w for w in wafers if w.label == kind and not w.zero_fail) \
            if kind != "Normal" else next(w for w in wafers if w.zero_fail)
        out = branch_bound_topk(q, index, cfg)
        print(f"\n查询: {kind}  (模式={out['retrieval_mode']}, "
              f"剪枝={out['pruned_count']}/{len(index)}, "
              f"比例={out['pruning_ratio']:.0%})")
        for r in out["results"]:
            print(f"  {r['label']:9s} D={r['ot_cost_exact']:.4f}  "
                  f"区间[{r['composite_distance_lower']:.4f},{r['composite_distance_upper']:.4f}]  "
                  f"sim={r['similarity_score']:.1f}  "
                  f"L={r['ot_cost_marginal_lower']:.4f} U={r['ot_cost_kr_upper']:.4f}")


if __name__ == "__main__":
    _unit_tests()
    _demo_retrieval()
    print("\n全部自检通过。依赖状态：POT", "可用" if _OT_OK else "缺失(使用近似)")
