# spaCy meta-features 对冻结 embedding 有没有帮助

对应 `Embedding_Information_Audit_Notes.md` 的 E1/E2/E4。数据与 ModaSense 同构的公开文本任务
(rotten_tomatoes 情感、emotion 的负面情绪 sadness/anger/fear vs 其余 (ModaSense 的目标)、CoLA 语法可接受性),
3 个冻结 embedding (MiniLM / bge-small / mpnet), n=8000, 5 折 OOF, paired bootstrap 95% CI。
meta-features = `text_meta` 的 31 个特征: surface 14 + spaCy syntax 11 + VADER 6; 全部做 label-free 的 rank-normal 变换。

```
python prepare.py --n 8000     # 下载、算 meta-features 与 embedding (缓存到 data/)
python run_audit.py --jobs 3   # E1/E2/E4/逐特征筛选 -> results/*.csv
python sens_c.py               # 对线性头 C、CV 种子的稳健性
python summarize.py            # 汇总 -> results/summary.md (全部表格)
```

## 论证链

问题: M 是否带有 Z 里没有的、对任务有用的信息? 用 "M 对 Z 的条件增量" 回答, 而不是 "M 本身有没有信号"。

1. **M 自己有没有任务信号 (必要条件)**: spaCy 的 M (25 维) 单独 skill 约 0–2%, 与 null 几乎一样; 加上 VADER 后 emotion 0.40、rotten_tomatoes 0.11。信号几乎全在 VADER。
2. **M 能否从 Z 里读出来 (E1, 把 M 当 Y 做回归)**: 长度类 U≈0.85, 句法深度 ≈0.6, VADER ≈0.5-0.7 (非线性探针, 核岭回归), 计数/hedge 类接近 0。
   即 embedding 已经含有大部分 "结构" 信息, 但并非全部; 非线性探针的 U 普遍高于线性 (VADER 在 cola 上 0.51→0.74), 说明线性读不出来不等于没有。
   **但可恢复性不能预测有没有用**: Spearman(U_j, Δ_j) 在 −0.31–0.63 之间, 不稳定。所以 E1 只能说明 "冗余度", 不能代替 E2。
3. **条件增量 Δ(M|Z) (E2, 核心证据)**: 同一折、同一探针下比较 Z 与 Z+M 的 held-out logloss, 并配三个对照: 打乱行的 M (噪声对照, 应为 ≤0)、
   按 surface / syntax / vader 分块消融、逐特征 stacked 筛选。结果:
   - **spaCy (surface+syntax)**: 线性头下增量最多 0.7% (emotion/minilm、bge_small, CI 排除 0), cola ≤0.4%, rotten_tomatoes≈0 (CI 全含 0)。
     逐特征筛选里 spaCy 类 0 个稳定显著。绝对量级 ≤3e-3 logloss, 与 打乱 M 的 −1e-3 同一量级。
   - **VADER**: emotion 上 5–12.5% (Δ=20–51e-3, CI 远离 0), rotten_tomatoes/minilm 1.4%, 其余基本为 0。增益几乎完全来自 vader_neg / polar_gap / compound / pos。
   - 结论: 帮助 embedding 的不是 spaCy 的结构特征, 而是 VADER 这个**外部词典知识**。
4. **增益对 embedding 弱点是否敏感 (E2 非线性头)**: 用 `build_X` 同款 PCA-30(Z)+M 的 HistGB, Z+M_all 在 emotion 上 +57/+118/+137e-3 (15–28%), 说明 PCA 压缩会丢掉情感极性信息, 而显式 M 把它补回; spaCy-only 仍只有 ≤1%。
5. **标注效率 (E4)**: emotion 上 Z+VADER 1000 条标注的 logloss 好于 Z 用 6400 条 (minilm); mpnet 约 3.6×。Z+spaCy 的 "标签等价" ≈ 预算本身 (无节省)。
6. **稳健性**: 线性头 C ∈ {0.003, 0.01, 0.03, 0.1} 与 3 个 CV 种子下, emotion 的 VADER 增益都在 (中位数 41–46e-3); spaCy 增量在 C 大时变为 0 或负
   (大 C = 更弱正则, 加噪声特征更容易过拟合), 方向一致地不显著。

## 主要结果 (线性头, Δ x1000 logloss, 正值 = M 有帮助)

| task / model | Z+M_spacy | Z+vader | Z+M_all | 打乱 M 对照 |
|---|---|---|---|---|
| emotion / minilm | 2.9 [1.2, 4.6] | 42.3 [36.3, 48.4] | 45.9 [39.5, 52.4] | −0.3 |
| emotion / bge_small | 2.3 [0.7, 3.9] | 17.1 [13.0, 21.3] | 19.9 [15.8, 24.2] | −0.9 |
| emotion / mpnet | 0.7 [−0.8, 2.3] | 49.0 [42.1, 56.2] | 51.1 [44.2, 58.4] | −0.7 |
| rotten_tomatoes / minilm | 0.4 [−1.0, 1.8] | 7.3 [4.5, 10.0] | 7.2 [4.0, 10.2] | −1.5 |
| cola / mpnet | 2.2 [0.7, 3.8] | 0.0 [−0.7, 0.6] | 1.6 [0.0, 3.2] | −1.1 |

完整表 (3 任务 x 3 模型、非线性头、E1 逐特征、E4 标签等价、C/种子敏感性) 见 `results/summary.md`。

## 局限

- VADER 不属于 spaCy; 若只看 spaCy 流水线, 结论是 "几乎没有帮助"。
- 线性头固定 C (未逐视图调参), 用 C 扫描检验了方向稳定性, 不保证最优。
- 探针增量不等价于互信息; 只是 "给定该探针族, 在该数据量下的可用信息"。弱探针 → 低估。
- 数据是 ModaSense 的公开同构任务 (非 ModaSense 本身); 未测试图像/视频/音频的 meta-features 与检索对齐 (E5)。
- `upper_ratio`、`sent_count` 在部分任务上近乎退化, E1 中已按 test_var>0.05 过滤。
