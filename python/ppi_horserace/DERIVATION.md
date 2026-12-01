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
- OOD 倾斜的代价: 整体方差 +0.7-1%; 收益: top-20% OOD 子群方差再降 7-10 个点。机理见第 4 节 (子群 pi 平均抬高 1.09 倍, 再叠加 v_hat 与 |r| 的正相关)。
- **纠正上一版的解释**: arena 上 Active 整体偏宽 (1.02-1.09) 不是抽样分配的问题 (design effect ~ 1.00), 而是 Active 用 lambda = 1 的 history 替代模型, 而 sqrt(Var(y - g)/Var(y)) = 1.02-1.09 (g 在漂移后的 pool 上有偏且几乎无信息); 对照 [hist] + 调 lambda 的 Meta-RePPI 为 0.99-1.00。可行修复: 用 history 上固定的 lambda_hist (审计前确定, 不破坏无偏) — 本版未实现。

## 3. 折算成审计条数
固定替代模型时宽度 ∝ n^(-1/2), 同宽度所需审计数 ∝ rel_width^2, 节省比例 = 1 - rel_width^2:

| 策略 (文本任务, B=100-300) | rel_width | 等价节省 |
|---|---|---|
| PPI | 0.80-0.85 | 28-36% |
| PPI++ / StratPPI | 0.79-0.84 | 29-38% |
| Meta-RePPI[hist] / OOD-RePPI[hist] | 0.73-0.76 | 42-47% |
| Robust-Active / Active OOD-RePPI | 0.72-0.74 | 45-48% |
| 以上, arena (judge 无用) | 0.96-1.29 | -66% ~ 8% |

文本任务的数字有两个前提: judge 是 history 上训练的探针 (不是真 LLM judge); [hist] 需要 5-6k 条已有标签。Arena 是唯一真实 judge, 增益 ~ 0 (最好 MultiPPI 2-4%), 且原始 PPI 反而要多 66% 的审计。

## 4. 主动抽样 / OOD-RePPI 的逻辑 (`python active_knobs.py`, B=100)
设计由三个部件组成, 都只用 X (history 与 pool 的协变量), 在审计抽样前固定, 所以无偏性不受影响:
1. 替代模型 g: history 上拟合的 HistGB (OOD-RePPI 里多一列 S)。
2. 残差尺度模型 v_hat: history 上 5 折 OOF 残差平方 (y - g)^2 做 RF 回归, 取 sqrt。
3. 入样概率 pi_i = B (alpha/N + (1-alpha) w_i / sum w), w_i = v_hat_i (1 + lambda rank(S_i)), alpha = 0.5, 再截断到 [floor B/N, 1]。

只有第 3 部件里的 `1 + lambda rank(S)` 是 OOD 特有的; Robust-Active 即 lambda = 0。

**(a) v_hat 起的作用 (效率)**: Poisson 下最优 pi ∝ |r|。v_hat 与 |r| 的相关: chrono 0.29, emotion 0.54, arena_time 0.15, arena_prompt 0.27。因此只拿到最优的一小部分: 整体 design effect (V/V_SRS) 0.96 / 0.92 / 1.00 / 1.00; 若 pi ∝ 真 |r| (oracle, alpha=0.5) 则为 0.62 / 0.58 / 0.76 / 0.78, alpha=0 为 0.53 / 0.47 / 0.66 / 0.70。**上限很大, 瓶颈是残差尺度模型, 不是抽样公式**, 下一步该投入的是更好的 v_hat (更多 history、把 g 本身放进特征、分位数回归)。

**(b) alpha (均匀混合) 是对 v_hat 不准的保险**: 整体 design effect (chrono / emotion / arena_time / arena_prompt), lambda = 0.5:

| alpha | 0 | 0.25 | 0.5 (用的) | 0.75 | 1 (=SRS) |
|---|---|---|---|---|---|
| chrono | 0.965 | 0.960 | 0.964 | 0.977 | 1.00 |
| emotion | 0.906 | 0.907 | 0.924 | 0.954 | 1.00 |
| arena_time | 1.046 | 1.024 | 1.010 | 1.002 | 1.00 |
| arena_prompt | 1.006 | 1.000 | 0.997 | 0.997 | 1.00 |

v_hat 好时 (emotion) alpha 越小越好, v_hat 差时 (arena_time, 相关 0.15) alpha = 0 会比 SRS 差 4.6%。alpha = 0.5 在文本上损失 <= 0.02, 在 arena 上避免 +4.6%, 并保证 pi >= 0.5 B/N, 即最大权重只有 SRS 权重的 1.2-1.5 倍, Hajek 方差估计稳定。

**(c) lambda (OOD 倾斜强度) 只是在整体与子群之间挪样本**: (整体 / top-20% 子群) design effect:

| lambda | 0 | 0.5 (用的) | 1 | 2 |
|---|---|---|---|---|
| chrono | 0.959 / 0.946 | 0.964 / 0.870 | 0.971 / 0.825 | 0.986 / 0.776 |
| emotion | 0.920 / 0.908 | 0.924 / 0.835 | 0.930 / 0.793 | 0.943 / 0.745 |
| arena_time | 1.003 / 1.039 | 1.010 / 0.940 | 1.020 / 0.882 | 1.038 / 0.817 |
| arena_prompt | 0.996 / 1.003 | 0.997 / 0.906 | 1.003 / 0.849 | 1.016 / 0.785 |

这里要诚实的两点:
- **在这些数据上 OOD 区域的残差并不更大**: top-20% 与其余的真实残差 sd 之比为 1.00 / 1.02 / 1.02 / 1.05, v_hat 给出的比值 1.03 / 1.02 / 1.04 / 1.01, 都接近 1。所以倾斜不是在"抽方差更大的点", 而是在子群里多放样本 (pi 子群均值 / 全体均值 = 1.08-1.10), 整体几乎不亏 (残差方差在各区域均匀时, 目标函数在均匀分配附近是平的), 子群方差按 ~ 1/pi 下降 (chrono: 1/1.09 ~ 0.92, 再乘 v_hat 与 |r| 的正相关带来的 ~ 0.95, 约 0.87, 与表一致)。
- 子群 "top-20%" 本身是按 S 的秩定义的, 倾斜也用 S 的秩, 所以子群收益在构造上就成立; 它说明的是"想保证哪个子群的精度就能买到", 不是 S 发现了更难的样本。真正的价值情景是 y|x 在 OOD 区域漂移 (history 训练的 g 和 v_hat 在那里都外推失效): 此时 v_hat 看不到残差变大, 只有倾斜能兜底。这些数据没有那种漂移, 本版没有验证这一点。

**覆盖率**: 子群 SRS 平均只有 B x 20% = 20 条审计点, 子群 CI 的 t 近似差, 覆盖 0.85-0.93; 倾斜后子群审计点多约 9%, 同时区间更窄, 覆盖 ~ 0.95。无偏性来自 HT/Hajek 加权, 与 v_hat 好坏无关。
