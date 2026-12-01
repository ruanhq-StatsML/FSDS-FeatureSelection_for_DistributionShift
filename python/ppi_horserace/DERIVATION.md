# 各策略的计算论证 (oracle 方差 vs 模拟)

`python theory.py` 在固定 pool 上直接用真值 y 算每个策略的设计方差, 预测相对宽度 `sqrt(V / V_human)`, 与 `results/*.csv` 里 200 次抽样模拟的宽度比对 (`results/theory_check.csv`)。
结果: 8 个 (任务, 预算) x 11-14 个策略, 预测与模拟之差 mean |gap| = 0.006, max = 0.025。下面每条结论都是这个公式算出来的, 不是事后解释。

## 1. 统一估计量
pool 共 N 条, 目标 theta = mean(y)。设审计示性 xi_i, 已知入样概率 pi_i > 0, 替代预测 g_i 不依赖本次审计 (history 训练, 或 cross-fit), 残差 r_i = y_i - g_i。

    theta_hat = mean(g) + (1/N) sum_i xi_i r_i / pi_i                    (HT; 代码里用 Hajek 版本: 权重归一化)
    E[theta_hat] = mean(g) + mean(r) = theta     对任意 g、任意 pi 成立 (设计无偏, 不需要模型正确, 也不需要无漂移)
    Var (Poisson)  = N^-2 sum (1 - pi_i) (r_i - rbar)^2 / pi_i
    Var (SRS, n=B) = (1 - B/N) S_r^2 / B,      S_r^2 = Var_pool(y - g)

所以 **g 和 pi 只改变方差, 不改变有效性**; 区间宽度 ∝ sqrt(V), 同宽度所需审计数 ∝ V。

## 2. 各策略
记 sigma_Y, sigma_J, rho = corr(Y,J), s = sigma_J/sigma_Y。V_human = (1-f) sigma_Y^2 / B。

**Human-only**: g = 0, V = V_human, 基准 1.00。

**PPI** (g = J): V/V_human = Var(Y-J)/Var(Y) = 1 - 2 rho s + s^2。仅当 s < 2 rho 时优于 Human-only。
**PPI++** (g = lambda J): V(lambda) 对 lambda 二次, lambda* = rho/s, V/V_human = 1 - rho^2, 不会比 Human-only 差。

| task | rho | s | PPI 预测 sqrt(1-2rho s+s^2) | 模拟 | PPI++ 预测 sqrt(1-rho^2) | 模拟 |
|---|---|---|---|---|---|---|
| chrono_time | 0.539 | 0.606 | 0.845 | 0.84-0.85 | 0.842 | 0.83-0.84 |
| emotion_length | 0.609 | 0.705 | 0.799 | 0.80 | 0.793 | 0.79 |
| arena_time | 0.089 | 0.880 | 1.272 | 1.26-1.28 | 0.996 | 0.99 |
| arena_prompt_len | 0.037 | 0.845 | 1.285 | 1.29 | 0.999 | 0.99-1.00 |

Arena 上 rho 近 0 且 s ~ 0.9 > 2 rho, 所以原始 PPI 必然更宽 (1.27-1.29x), 这是算术结果; PPI++ 只能退回 lambda ~ 0。

**MultiPPI** (g = a + b1 J1 + b2 J2): V/V_human = 1 - R^2(Y ~ J1, J2)。Arena 上两个 judge 合起来 R^2 仅 ~ 0.02, 预测 0.99, 模拟 0.96-0.98。

**RePPI / Meta-RePPI** (g = m(J, feats)): V/V_human = Var(Y-m)/Var(Y) (lambda 调好后 ~ 1 - R^2_m)。
- `[hist]`: m 在独立 history 上训练, 与审计无关, V 不依赖审计数 B (除 fpc): chrono 的 Meta-RePPI[hist] 预测 0.75 (模拟 0.74-0.75), RePPI[hist] 0.82 (0.81-0.82); 即 meta/emb 把 R^2 从 ctx 的 ~ 0.33 抬到 ~ 0.44。
- `[cv]`: m 只能用 B 条当前审计估计, 多出估计误差项 (~ 与 d/B 同阶, d = 1 + 10 + 31); chrono B=100: 0.85, B=300: 0.81, [hist] 为 0.74-0.75。差距随 B 缩小, 但没有按 1/B 缩小 (ridge 在起作用)。**所以 Meta-RePPI 的 25% 增益是用 5-6k 条 history 标签买的, 没有 history 时只有 PPI++ 水平。**

**OOD-RePPI** (g 里再加 S): 文档 6A: 方差差 ∝ E[(m1 - m0)^2]。算出 E[(m1-m0)^2] / Var(Y-m0) = 0.017 / 0.020 / 0.035 / 0.051 (chrono / emotion / arena_time / arena_prompt)。这是**上界** (m1, m0 是两次独立 HistGB 拟合, 含拟合噪声), 对应宽度最多缩小 ~ 1-2.5%; 模拟的差 <= 0.01。同时 corr(S, 残差^2) = -0.01 ~ 0.04, S 对残差大小也几乎无信息。结论: 在这些数据上 S 是 emb/meta 的函数, 没有新信息 (oracle 公式里 S 为 Z 的确定函数时增益恰为 0)。

**StratPPI** (按 S 分 K=4 层): V = sum_k W_k^2 (1 - f_k) Var_k(Y - lambda_k J) / n_k。
- 比例分配: V ∝ sum_k W_k sigma_k^2 = Var(r) - Var_between(层均值); Neyman: V ∝ (sum_k W_k sigma_k)^2 <= 前者 (Jensen), 差距 = 层间 sigma_k 的方差。
- 算出 比例/总方差 = 0.99 / 1.00 / 0.99 / 0.99, Neyman/总方差 = 0.99 / 1.00 / 0.99 / 0.99 (chrono / emotion / arena x2): 按 S 分层没有压低层内方差, 层间 sigma_k 也几乎相等, 所以 StratPPI = PPI++ (0.84 / 0.79 / 0.99), 且 Neyman = 比例。预测与模拟一致。

**Robust-Active PPI / Active OOD-RePPI** (Poisson, pi ∝ v_hat^(1/2) 混 0.5 均匀, 后者再乘 1 + 0.5 x OOD 秩): V = N^-2 sum (1-pi)(r - rbar)^2 / pi。最优 pi ∝ |r|; 实际用残差 sd 模型估计。把"替代模型"和"抽样"分开 (design effect = V_active / V_SRS, 同一个 g):

| task | Robust 整体 | OOD-tilt 整体 | Robust top-20% | OOD-tilt top-20% |
|---|---|---|---|---|
| chrono_time | 0.95-0.96 | 0.96 | 0.95 | **0.86-0.87** |
| emotion_length | 0.91 | 0.92 | 0.90 | **0.82-0.84** |
| arena_time | 1.00 | 1.01 | 1.00 | **0.89-0.91** |
| arena_prompt_len | 1.00 | 1.00 | 0.99 | **0.90-0.91** |

- 抽样设计本身在整体上只省 4-9% 的方差 (宽度 2-5%), 在 arena 上为 0; 文本任务上 Active 的 0.73 里, 0.75 来自 history 替代模型 (Meta/OOD-RePPI[hist]), 其余 ~ 0.02 来自抽样。
- OOD 倾斜的代价: 整体方差 +0.7-1%; 收益: top-20% OOD 子群方差再降 8-14 个点。粗算: 子群的 pi 相对均值抬高 (1+0.5 x 0.9)/(1+0.5 x 0.5) = 1.16, V_G ∝ 1/pi, 1/1.16 = 0.86, 与表中 0.82-0.91 一致 (混均匀会稀释)。
- **纠正上一版的解释**: arena 上 Active 整体偏宽 (1.02-1.09) 不是抽样分配的问题 (design effect ~ 1.00), 而是 Active 用 lambda = 1 的 history 替代模型, 而 Var(y - g)/Var(y) = 1.02-1.09 (g 在漂移后的 pool 上有偏且几乎无信息); 对照 [hist] + 调 lambda 的 Meta-RePPI 为 0.99-1.00。可行修复: 用 history 上固定的 lambda_hist (审计前确定, 不破坏无偏) — 本版未实现。

## 3. 折算成审计条数
固定替代模型时宽度 ∝ n^(-1/2), 同宽度所需审计数 ∝ rel_width^2, 节省比例 = 1 - rel_width^2:

| 策略 (文本任务, B=100-300) | rel_width | 等价节省 |
|---|---|---|
| PPI | 0.84-0.85 | 28-29% |
| PPI++ / StratPPI | 0.79-0.84 | 29-38% |
| Meta-RePPI[hist] / OOD-RePPI[hist] | 0.73-0.76 | 42-47% |
| Robust-Active / Active OOD-RePPI | 0.72-0.74 | 45-48% |
| 以上, arena (judge 无用) | 0.96-1.29 | -66% ~ 8% |

文本任务的数字有两个前提: judge 是 history 上训练的探针 (不是真 LLM judge); [hist] 需要 5-6k 条已有标签。Arena 是唯一真实 judge, 增益 ~ 0 (最好 MultiPPI 2-4%), 且原始 PPI 反而要多 66% 的审计。
