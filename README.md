# 芯图智鉴 · 核心算法（xintu-algorithm）

基于高效最优传输的半导体晶圆缺陷模式检索与辅助诊断系统 —— **算法部分独立仓库**。

本仓库只存放核心算法代码，与 Web 系统解耦，可独立运行自检与检索演示。完整系统（Flask 前后端、真实数据接入）请见项目主仓库。

## 理论背景

论文 CEMK9641（AAMAS 2026）提出 KRo-Net：不直接求解 G⁴ 个变量的运输耦合 π，而是学习组合规则 ζ = R(μ,ν)（G² 变量），再用两段一维最优传输把 ζ 还原为可行耦合。本实现依据《芯图智鉴_系统总体方案与技术实施指南》第 7 章，进一步加入**边际/投影下界 + KR 上界 + 分支定界 Top-K**，形成可证明安全的剪枝检索。

核心不等式（指南式 10 / 式 13）：

```
L = W₁(μ⁽¹⁾,ν⁽¹⁾) + W₁(μ⁽²⁾,ν⁽²⁾)  ≤  W₁(μ,ν)  ≤  U_R = Σ c(a,b)·π_R(a,b)

L_D = α·L_norm + β|r_q−r_x| + γ·d_mask
U_D = α·Ū_R    + β|r_q−r_x| + γ·d_mask
D(q,x) = α·Ū_R + β|r_q−r_x| + γ·d_mask,   α+β+γ=1
Similarity(q,x) = 100·exp[−D(q,x)/τ]
```

## 文件结构

| 文件 | 说明 |
|---|---|
| `algorithm.py` | 自包含核心算法（738 行），含全部函数、单元测试与检索演示 |
| `run_algorithm.bat` | Windows 双击运行脚本（自动选择可用 Python 解释器） |
| `requirements.txt` | 依赖清单 |
| `README.md` | 本说明 |

`algorithm.py` 内部按指南 10.2 的模块划分标注了对应关系：

| 指南规划模块 | 本文件对应函数 | 指南章节 |
|---|---|---|
| `ot/one_dimensional.py` | `w1_1d()`, `one_d_opt_plan()` | 7.3 / Alg.1 |
| `ot/composition.py` | `composition_kr()`, `composition_ind()`, `check_zeta_feasible()` | 4.2 / 7.2 |
| `ot/kr_plan.py` | `kr_plan()`, `kr_upper_bound()` | 7.2 / 7.5.2 |
| `ot/exact_ot.py` | `exact_ot_cost()` | 3.3 / 7.5.2 |
| `retrieval/index.py` | `WaferIndex` | 7.5.3 预处理 |
| `retrieval/bounds.py` | `marginal_lower_bound()`, `projection_lower_bound()`, `composite_bounds()` | 7.5.1 / 7.5.2 / 7.5.4 |
| `retrieval/branch_bound.py` | `branch_bound_topk()` | 7.5.3 |
| `retrieval/ranking.py` | `composite_distance()`, `similarity_score()`, `_result_fields()` | 7.1 / 7.7 |
| `explain/transport_summary.py` | `local_transport_explanation()` | 7.4 |
| `preprocess/wafer_encoder.py` | `encode_wafer()` | 3.2 / 6.x / 7.6 |

## 快速开始

### 环境要求

- Python 3.9+
- `numpy`（必需）
- `POT`（Python Optimal Transport，可选；安装后精确 OT 可给出真值，否则退化为近似）

```bash
pip install -r requirements.txt
```

### 运行自检 + 演示

Windows 用户直接**双击 `run_algorithm.bat`**即可，脚本会自动选择 `py` 或 `python`。

命令行运行：

```bash
python algorithm.py
```

注意：部分 Windows 系统的 `python` 命令指向 Microsoft Store 占位程序（运行后无任何输出）。如遇此情况，改用 `py algorithm.py`，或双击 bat 脚本。

输出包含两部分：

1. **单元测试**：ζ 可行性、上下界夹逼 `L ≤ W_exact ≤ U_R`、投影下界、0 失效分支、7.7 输出字段完整性
2. **检索演示**：四类合成晶圆（Center / EdgeRing / Scratch / Normal）的分支定界 Top-4 结果

实测输出示例：

```
[ζ 可行性 R_KR] passed=True  质量残差=2.22e-16  列残差=1.53e-16  行残差=5.55e-17
[上下界] L=2.6282  L_proj=2.6282  W_exact=2.6282  U_R=3.6923
  ✓ L ≤ W_exact ≤ U_R 成立；L_proj ≤ W_exact 成立
[0 失效分支] 正常片 zero_fail=True, measure=None  ✓
[7.7 输出字段] 12 项，缺失=[]  ✓
```

### 作为模块调用

```python
import numpy as np
import algorithm as alg

# 1) 构造查询晶圆：True 表示失效 die
mask = alg.disk_mask(24)
fail_map = np.zeros((24, 24), dtype=bool)
fail_map[10:14, 10:14] = True
q = alg.encode_wafer(fail_map, mask, label="Center", uid="q1")

# 2) 构建图库索引（候选晶圆同样用 encode_wafer 生成）
wafers = [...]                          # 你的候选晶圆列表
index = alg.WaferIndex.build(wafers)

# 3) 分支定界 Top-K 检索
out = alg.branch_bound_topk(q, index, alg.Config(top_k=5))
for r in out["results"]:
    print(r["label"], r["similarity_score"], r["ot_cost_exact"])
```

只想快速试内置合成数据：

```python
wafers, index = alg._demo_wafers(n_per_class=4, g=9)
```

## 输出字段（指南 7.7）

`branch_bound_topk()` 的每个结果包含：

`ot_cost_exact`、`ot_cost_kr_upper`、`ot_cost_marginal_lower`、`composite_distance_lower`、`composite_distance_upper`、`similarity_score`、`fail_rate_query`、`fail_rate_candidate`、`retrieval_mode`、`pruned_count`、`runtime_ms`、`memory_mb`

顶层还包含 `pruning_ratio`、`retrieval_mode` 等汇总信息。

## 算法要点

- **安全剪枝**：候选的下界大于当前第 K 名的精确距离阈值时才剪枝；不能因某候选上界较大就剪枝
- **0 失效样本**：单独分支（`zero_fail=True`），不参与 OT 距离计算，按掩膜与元数据比较
- **综合距离**：α·Ū_R + β|r_q−r_x| + γ·d_mask，权重由 `Config` 归一化保证 α+β+γ=1
- **复杂度**：一维 OT 为 O(n)；分支定界只对入围候选求精确 OT，实测剪枝率 62%~75%

## 许可

比赛作品，仅供学习与答辩演示。引用请注明论文 CEMK9641 与《芯图智鉴_系统总体方案与技术实施指南》。
