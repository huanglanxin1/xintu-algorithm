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

算法已按指南 10.2「后端模块划分」**物理拆分为 Python 包**，`algorithm.py` 保留为兼容入口（重新导出全部符号）。

```
algorithm.py                          兼容入口：import 全部符号 + 运行自检/演示
run_algorithm.bat                     Windows 双击运行脚本
requirements.txt                      依赖清单
README.md                             本说明
xintu_alg/
├── __init__.py                       聚合导出全部 API
├── config.py                         全局配置 Config / POT 软依赖      [7.1 / 7.5.3]
├── _hooks.py                         运行时符号解析（保持可测试性）
├── preprocess/
│   └── wafer_encoder.py              晶圆编码 encode_wafer()          [3.2 / 6.x / 7.6]
├── ot/
│   ├── one_dimensional.py            w1_1d() / one_d_opt_plan()       [7.3 / Alg.1]
│   ├── composition.py                ζ 组合规则 + 可行性检查           [4.2 / 7.2]
│   ├── kr_plan.py                    kr_plan() / kr_upper_bound()     [7.2 / 7.5.2]
│   └── exact_ot.py                   exact_ot_cost()                  [3.3 / 7.5.2]
├── retrieval/
│   ├── index.py                      WaferIndex / 零失效分支          [7.5.3 / 7.6]
│   ├── bounds.py                     边际/投影下界 / 综合距离          [7.5.1 / 7.5.4 / 7.1]
│   ├── branch_bound.py               branch_bound_topk()              [7.5.3]
│   └── result_fields.py              输出字段组装                     [7.7]
├── explain/
│   └── transport_summary.py          local_transport_explanation()    [7.4]
└── selftest/
    ├── synthetic.py                  四类合成晶圆生成器
    ├── tests.py                      内置单元测试
    └── demo.py                       Top-K 检索演示
```

四人分工可按包目录直接切分：`config + preprocess`（编码/配置）、`ot/`（OT 核心）、`retrieval/`（检索工程）、`explain + selftest`（解释/验证），互不阻塞。

说明：`algorithm.py` 与 `xintu_alg/` 包的调用完全等价；拆包后 `python algorithm.py`、`import algorithm as alg` 及 14 项 pytest 全部保持通过。

> **关于测试文件**：`test_w1_1d.py`（14 项 pytest，含 scipy 对拍与指南回归测试）位于 Web 系统主仓 `xintu/` 下，**不在本算法仓**。在本仓根目录运行 `python algorithm.py` 即可执行等价的内置自检（见下节）；如需跑完整 pytest，请把 `test_w1_1d.py` 复制到本仓根目录，它 `import algorithm` 的方式无需改动。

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
[7.7 输出字段] 13 项，缺失=[]  ✓
```

### 作为模块调用

```python
import numpy as np
import algorithm as alg

# 1) 构造查询晶圆：fail_map 是布尔失效图，True 表示失效 die
mask = alg.disk_mask(24)
fail_map = np.zeros((24, 24), dtype=bool)
fail_map[10:14, 10:14] = True
q = alg.encode_wafer(fail_map, mask, label="Center", uid="q1")

# 若持有指南规定的原始 0/1/2 编码矩阵 M（0=外部/空白，1=正常，2=失效），
# 必须先转换，不能把 M 直接传给 encode_wafer（否则正常的 1 会被当成失效）：
#   mask = (M != 0)
#   fail_map = (M == 2)
#   q = alg.encode_wafer(fail_map, mask)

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

`ot_cost_exact`、`ot_cost_kr_upper`、`ot_cost_marginal_lower`、`composite_distance`、`composite_distance_lower`、`composite_distance_upper`、`similarity_score`、`fail_rate_query`、`fail_rate_candidate`、`retrieval_mode`、`pruned_count`、`runtime_ms`、`memory_mb`

其中 `ot_cost_exact` 只保存纯精确 OT 距离，综合距离单独放在 `composite_distance`；未安装 POT 或使用近似路径时，`ot_cost_exact=None`，且 `retrieval_mode=heuristic-approximate`，不会用 KR 上界冒充精确 OT。

顶层还包含 `pruning_ratio`、`retrieval_mode` 等汇总信息。

## 算法要点

- **安全剪枝**：候选的下界大于当前第 K 名的精确距离阈值时才剪枝；不能因某候选上界较大就剪枝
- **0 失效样本**：单独分支（`zero_fail=True`），不参与 OT 距离计算，按掩膜与元数据比较
- **综合距离**：α·Ū_R + β|r_q−r_x| + γ·d_mask，权重由 `Config` 归一化保证 α+β+γ=1
- **两级检索**：粗排用索引预存的行/列边际 CDF 只算 O(G) 廉价下界（`use_projection` 时叠加投影增强），不构造 KR 计划；KR 上界只对入围候选或最终 Top-K 补算
- **复杂度**：一维 OT 为 O(n)；分支定界只对入围候选求精确 OT。16 张合成晶圆做 Top-4 时，KR 上界调用由 22 次降至 4 次，耗时由约 104 ms 降至约 15 ms，剪枝数保持 10/16 不变。README 中提到的 62%~75% 剪枝率是这 16 张合成图的结果，不是 902 张真实数据的结果

## 团队分工与开发需求

算法包已完成基线实现，四人**按模块认领**，并行开发、互不阻塞。交接接口为现有函数签名（见上文「作为模块调用」），**不得跨模块修改他人文件**。

| 角色 | 认领文件 | 本轮要完成的需求 | 交付物 | 自检命令 |
|---|---|---|---|---|
| **A 编码与基础** | `config.py`、`_hooks.py`、`preprocess/`、`ot/one_dimensional.py` | 维护 `Config` 口径；用验证集标定 `tau`（当前 0.15 为默认值）并写回 | `encode_wafer()`、`w1_1d()`、τ 标定脚本 | `pytest -k "w1_1d or encode"` |
| **B OT 核心** | `ot/composition.py`、`kr_plan.py`、`exact_ot.py` | 把 `check_zeta_feasible()` 接进 ζ / π_R 构造路径：检查不通过即抛错，不得进入排序（指南 7.2 硬要求） | ζ 组合、π_R 上界、精确 EMD | `python algorithm.py` 看 L≤W≤U 与 ζ 残差 |
| **C 检索工程** | `retrieval/index.py`、`bounds.py`、`branch_bound.py`、`result_fields.py` | 维护 CDF 粗排与安全剪枝；核对 7.7 字段在近似/零失效路径不伪造精确值 | `branch_bound_topk()` + 15 项输出字段 | `pytest -k "branch_bound"` |
| **D 解释与验证** | `explain/`、`selftest/`、`algorithm.py` 入口、`__init__.py` | 把 `delta` / `local_cost_heatmap` 用 matplotlib 画成箭头图与热力图；维护测试与文档 | 可视化函数、14 项测试、README | `pytest -q` + `demo.py --no-png` |

### 待补需求（指南逐条核对后未达标项）

按指南附录 B.4 + 第 7 章逐项实测 **24 项 19 通过 / 5 未通过**；剔除属于 Web 系统层的两项后，算法包范围 **22 项 19 通过 / 3 未通过**。核心 OT 数学链已通过数值验证，但**尚不能宣称「完全符合指南」**。

算法包内 3 项（对应上表 A / B / D）：

| 需求 | 指南依据 | 现状 | 验收标准 |
|---|---|---|---|
| τ 验证集标定 | 7.1 | `tau=0.15` 是默认值，无标定脚本 | 给出验证集上最优 τ，写回 `Config.tau` |
| ζ / π_R 自动拦截 | 7.2 | 检查函数只在自检调用，检索路径不检查 | 构造后自动检查，残差超限抛错，不进入排序 |
| 局部可视化 | 7.4 | 只有数组输出，无绘图函数 | 由 `delta` 画箭头图、`local_cost_heatmap` 画热力图，且 `C_A(all)=U_R` |

系统层 2 项（不在本仓，由 Web 系统组负责）：

- **B.4.9 多标签阈值验证集标定**：指南 8.4 范畴，独立算法包不含投票模块。
- **B.4.10 版本/种子/设备随结果保存**：需在系统输出层补 `seed` / `code_version` / `device` 字段。

### 数值验收基线（合并后必须保持）

以下为当前实测值，合并各分支后不得退化：

```
ζ 双边际残差            = 8.33e-17
π_R 源/目标边际残差     = 4.16e-17 / 4.86e-17
U_R=5.689693 ≥ W=1.243269 ≥ L=0.937261   (未归一化)
投影下界 L_proj ≤ W_exact               (不越界)
一维 W1 与 scipy 对拍 30 组最大误差 = 7.99e-15
20 个查询的快速 Top-K 与全量精确检索集合一致
局部解释 C_A(all) = U_R = 5.689693
字段分离 W=0.088462 / D=0.115256
```

### 协作约定

1. **接口冻结**：跨模块调用只走现有函数签名，改签名须四人同步确认。
2. **各建分支**：从 `main`（当前提交 `d7a4bdb`）切出 `feat/tau-calib`、`feat/zeta-guard`、`feat/retrieval`、`feat/explain-viz`，各自提交后合回。
3. **集成顺序**：A → B → C 为依赖链，D 全程可并行（解释函数只读 B 的 π_R）。按此顺序 merge 冲突最少。
4. **答辩口径**：代码是已完成基线，各人做的是标定 / 加校验 / 加可视化增强，不是从零重写。

## 许可

比赛作品，仅供学习与答辩演示。引用请注明论文 CEMK9641 与《芯图智鉴_系统总体方案与技术实施指南》。
