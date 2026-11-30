# spaCy meta-features 对冻结 embedding 有没有帮助

对应 `Embedding_Information_Audit_Notes.md` 的 E1/E2/E4。数据与 ModaSense 同构的公开文本任务
(rotten_tomatoes 情感、emotion 的负面情绪 sadness/anger/fear vs 其余 (ModaSense 的目标)、CoLA 语法可接受性),
3 个冻结 embedding (MiniLM / bge-small / mpnet), n=8000, 5 折 OOF, paired bootstrap 95% CI。
meta-features = `text_meta` 的 31 个特征: surface 14 + spaCy syntax 11 + VADER 6; 全部做 label-free 的 rank-normal 变换。


**报告**: `report/report.pdf` (源文件 `report/report.tex`, 图和表由 `legacy/make_figures.py` 从 `results*/` 生成)。一键复现: `legacy/run_all.sh`。**新工作请直接用 `../meta_embed/` (单文件, 约 160 行), 本目录是研究记录。**

| 文件 | 作用 |
|---|---|
| `legacy/embedding_audit.py` | 共用核心: 探针、OOF 风险、paired/cluster bootstrap、可恢复性、学习曲线 |
| `legacy/text_meta.py` | 31 个 meta-features (surface 14 / spaCy syntax 11 / VADER 6) |
| `legacy/prepare.py`, `run_audit.py`, `sens_c.py`, `summarize.py` | 公开任务 (rotten_tomatoes / emotion / CoLA) |
| `legacy/modasense_audit.py`, `summarize_modasense.py` | ModaSense 文本模态 |
| `legacy/chronoberg_prepare.py`, `chronoberg_audit.py`, `chronoberg_screen.py`, `summarize_chrono.py` | ChronoBerg valence 回归 |
| `make_figures.py`, `report/` | 图、总表、报告 |

```
python legacy/prepare.py --n 8000     # 下载、算 meta-features 与 embedding (缓存到 data/)
python legacy/run_audit.py --jobs 3   # E1/E2/E4/逐特征筛选 -> results/*.csv
python legacy/sens_c.py               # 对线性头 C、CV 种子的稳健性
python legacy/summarize.py            # 汇总 -> results/summary.md (全部表格)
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

## ModaSense (`ModaSense/emotion`, 文本模态)

```
hf download ModaSense/emotion --repo-type dataset --include 'data/*.parquet' --local-dir data/modasense
python modasense_audit.py --jobs 3 && python summarize_modasense.py     # -> results_modasense/summary.md
```

设置同 `ModaSense.py`: X=`text_propositional`, Y=`text_label ∈ {fear,sad,angry,disgust}`。embedding 用 MiniLM/bge-small/mpnet (没有 LCO-omni, 图像/音频的 meta/embedding 未做)。

数据本身的几个事实 (决定了怎么评估):
- 只有 500 行 (只有 test split), 且文本是模板句 ("The mood of the person is in fear."), 仅 116 个不同字符串, 情感词直接出现在句子里。
- 三个模态的标签彼此 **0% 一致** (text/image/audio 标签两两总是不同), 这是跨模态冲突基准; 以 text_label 为 Y、文本为 X 的任务实际上是 "读情感关键词"。

评估设计 (小样本、有重复文本):
- 20 次重复 5 折; 两种切分: `random` (与 ModaSense.py 相同的随机切分) 和 `grouped` (按文本字符串分组, 测试集是没见过的字符串)。
- 每个增量用按文本字符串聚类的 paired bootstrap 做 CI; 配打乱 M 的对照; 学习曲线每个预算 20 次重复。

结果 (完整表见 `results_modasense/summary.md`):

| | Z 单独 | + spaCy (surface+syntax) | + VADER |
|---|---|---|---|
| 线性头 logloss / acc | 0.011–0.037 / 100% | Δ≈0 (CI 全含 0, 与打乱 M 无差别) | Δ=0.1–2.2e-3 (CI>0 的有 minilm、bge-small、mpnet), 相对 0.8–6% |
| PCA-30(Z)+HistGB (grouped) | 0.036–0.196 | Δ≈0 (CI 含 0) | Δ=36–156e-3, CI 排除 0, logloss 降到 ≈0 |

解读:
1. **任务饱和**: 冻结 Z 的线性探针已经 100% 准确, logloss 0.01–0.04。任何 M 的增量最多 2e-3, 没有实际意义。该基准无法区分 "M 有没有用"。
2. **spaCy 结构特征: 0**。线性/非线性、random/grouped、学习曲线 (小预算时甚至为负: 10 条标注时 −2 到 −3e-3) 全都没有收益。
3. **VADER 有增益, 属于业务逻辑**: VADER 词典直接包含 happy/sad/angry/fear/disgust, 作为特征就是有效的 (`M_vader` 单独就几乎能无误预测标签)。在 `build_X` 的 PCA-30 压缩下, 它把 logloss 从 0.04–0.2 拉到 ≈0。这里不需要用信息论框架解释。
4. 注意两处会误导的数: (a) 非线性头 random 切分下 Z 的 logloss 已经 ≈1e-3, "相对增益 93%" 是分母接近 0 的假象, 看绝对差; (b) 非线性头只用 `M_spacy` 在 random 切分下 logloss 0.42, grouped 下 0.88 (比 null 还差): 这是 spaCy 特征充当了 "文本指纹", 在重复文本间记忆了标签, 属于泄漏, 说明 random 切分对这个数据集过于乐观, 应以 grouped 为准。
5. E1 (M 当 Y, grouped 5 折平均): 线性 U 中位数 surface 0.91 / syntax 0.90 / vader 0.86 (VADER compound 0.96)。n≈400 时核岭回归不如线性 (非线性 U 0.59–0.78), 与大数据集上的趋势相反; 16 个特征在模板句里是常数 (如 hedge、question), 已置为 NaN。

## ChronoBerg (本地其他 embedding 数据, 回归任务)

本地 `real_data/yearly_extracted_batch/*.npy` (Leaf 384 维 / EmbeddingGemma 768 维, 每年 200 行) **只有向量, 没有原文也没有 id, 且数值经过了未知的缩放**
(范数约 0.2, 与 `mdbr-leaf-ir` 直接编码的单位范数向量对不上), 所以无法给它们算 spaCy 特征; `FMoW`、`tabular_datasets` 是图像/表格, 也没有文本。
`google/embeddinggemma-300m` 是 gated 模型, 在这里取不到。

做法: 从 HF 上的 ChronoBerg 标注文件 (`dataset/Chronoberg_annotated.jsonl`, 按年份排序, 13.5GB) 做多点 range 读取, 取 9000 句 (12 个年份点 x 3 个文本块, 1808–1934, 4–80 词),
用 `MongoDB/mdbr-leaf-ir` (768 维, 与本地 Leaf 同一模型族) 和 `all-mpnet-base-v2` (代替 gemma) 编码。Y = 数据集自带的词典 valence `score` (连续值)。

```
python chronoberg_prepare.py                 # 抽样 + text_meta + embedding -> data/chrono_*
python chronoberg_audit.py --reps 6          # E1/E2/E4 -> results_chrono/*.csv
python chronoberg_screen.py                  # 逐特征筛选
python summarize_chrono.py                   # -> results_chrono/summary.md
```

评估: (a) `block`: 按 50 句连续块分组的 5 折 (同一书籍区域的句子不跨折), 6 次重复; (b) `temporal`: 用前 8 个年份点训练、后 4 个年份点测试;
CI 为按块聚类的 paired bootstrap; 配打乱 M 的对照; 线性头 RidgeCV, 非线性头 PCA-30(Z)+M 的 HistGB。

结果: **这里 spaCy 特征有明确收益**, 而且在 VADER 之上仍有增量 (MSE 降幅 x1e-4, 括号为相对 Z 的 %):

| 协议 / 头 | embedding | Z+spaCy | Z+VADER | Z+VADER+spaCy | spaCy 在 Z+VADER 之上 |
|---|---|---|---|---|---|
| block / 线性 | leaf | 25.3 [20.3, 30.3] (7.4%) | 17.6 (5.1%) | 43.0 (12.5%) | 25.4 [21.0, 29.9] |
| block / 线性 | mpnet | 47.3 [40.1, 54.7] (12.8%) | 23.1 (6.3%) | 67.6 (18.3%) | 44.5 [38.5, 50.8] |
| block / 非线性 | leaf | 57.8 [46.7, 70.4] (14.1%) | 37.5 (9.1%) | 101.8 (24.8%) | 64.3 [52.8, 77.2] |
| block / 非线性 | mpnet | 84.7 [71.4, 99.1] (19.2%) | 53.8 (12.2%) | 129.7 (29.4%) | 75.8 [63.3, 89.5] |
| temporal / 线性 | leaf | 21.4 [11.6, 32.4] (6.0%) | 15.5 (4.3%) | 40.9 (11.4%) | 25.4 [17.3, 35.0] |
| temporal / 线性 | mpnet | 46.9 [31.1, 64.2] (12.3%) | 21.2 (5.6%) | 70.0 (18.4%) | 48.8 [36.2, 63.1] |
| temporal / 非线性 | leaf | 58.2 [37.0, 85.2] (14.2%) | 34.4 (8.4%) | 102.3 (24.9%) | 67.8 [47.1, 94.7] |
| temporal / 非线性 | mpnet | 83.4 [60.1, 114.5] (19.6%) | 42.9 (10.1%) | 122.7 (28.8%) | 79.8 [56.9, 111.0] |

- 打乱 spaCy 的对照: 增量 −0.0 到 −1.9 (≈0), 说明不是多加特征带来的假象。
- 拆块: surface (长度/标点) 3–7%, syntax 5–8% (线性, block); 两者都有贡献。
- 逐特征 (给定 Z-only 线性预测): 最大的是 `vader_neg`、`polar_gap`、`neg_ratio` (spaCy 的否定依存, 与 valence 相关 −0.30)、`vader_compound`, 其次 `avg_dep_distance`、`punct_ratio`、`token_count`。显著特征 leaf 6/30, mpnet 16/30。
- 学习曲线 (线性): 3000 条标注时 Z+spaCy 比 Z 的 MSE 低 21e-4 (leaf) / 47e-4 (mpnet); 50 条时也为正 (10 / 7e-4)。Z+VADER+spaCy 在每个预算上都最优。
- 弱一点的 embedding (mpnet, 这里没有针对情感训练) 受益更大; 非线性头 (PCA-30 压缩 Z) 受益更大。
- E1 (M 当 Y): 长度 U≈0.9, 依存深度 ≈0.69, VADER ≈0.35–0.4, hedge/sent_count/sentiment_std ≈0。

注意: (1) Y 是词典 valence 分数, 不是人工标注; 结论是 "spaCy 特征能帮助 embedding 预测这个分数"。(2) 样本是我重建的 9000 句 (36 个文本块, 1808–1934 的 24 个年份值), 不是本地的 200 句/年向量。
(3) 时间切分只有 12 个年份点。(4) 本地向量如果能提供原文 (或 id), 可用同一脚本直接替换 `data/chrono.parquet` 与 `data/chrono_{model}.npy`。
