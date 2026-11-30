# meta_embed: 手工 text meta-features 对冻结 embedding 的条件增量

两个文件: `meta_embed.py` (全部逻辑) 和 `fetch_data.py` (下载数据)。

```
pip install -r requirements.txt && python -m spacy download en_core_web_sm
python fetch_data.py emotion chronoberg                      # -> data/*.parquet (text, y, [group], [time])
python meta_embed.py data/emotion.parquet --model minilm bge_small mpnet
python meta_embed.py data/chronoberg.parquet --reg --model leaf --heads rf xgb mlp   # 用 ModelRegistry 的 RF / XGB / MLP
python meta_embed.py data/chronoberg.parquet --reg --model leaf mpnet            # 回归, 按 group 分折
python meta_embed.py data/chronoberg.parquet --reg --model leaf --t0 8           # 前向时间切分: time<8 训练, >=8 测试
```

输出每个 (embedding, head, view) 的 held-out 损失 (二分类 logloss / 回归 MSE)、Δ = R(Z) - R(view)、paired cluster bootstrap 95% CI、相对增益 rel。
view: `Z`, `Z+spacy`, `Z+vader`, `Z+vader+spacy`, 以及 `Z+spacy_shuffled` (行打乱的噪声对照, 应 ≈ 0)。

## 改哪里 (meta_embed.py)

| 函数 | 作用 |
|---|---|
| `text_meta` | 31 个特征: surface 14 / spaCy syntax 11 / VADER 6 (列名在 `SURFACE/SYNTAX/VADER`) |
| `embed`, `MODELS` | 冻结 embedding (别名 -> HF id) |
| `views` | 组合哪些特征块 |
| `head`, `Registry` | 预测头: `linear` (LogReg C=0.01 / RidgeCV)、`nonlinear` (PCA-30(Z)+M -> HistGB)、`rf` / `xgb` / `mlp` (同样的 PCA-30(Z)+M 输入, 模型来自 `../model_registry_class.py` 的 ModelRegistry, 超参同 benchmark_config) |
| `folds`, `cv_loss` | 分折 (有 group 则 GroupKFold) 与 OOF 损失 |
| `increment` | paired cluster bootstrap |

缓存: `data/{name}_meta.parquet`, `data/{name}_{model}.npy` (删掉即重算)。

已核对: ChronoBerg/Leaf (线性块分折、非线性、`--t0 8`) 与 emotion/minilm (线性) 的数值与旧的 `../embedding_audit` 结果逐位一致。

## PPI + OOD-score 审计 (ppi_audit.py)

把 `../ood_eval/ood_audit.py` (Poisson IPW-PPI + OOD 倾斜抽样, 原样 import) 接到 embedding / meta-features 上:
`TextAudit(model, blocks=("emb","meta")).fit(hist, pool)` -> `.draw(budget, lam)` 选要人工审计的 pool 位置 -> `.estimate(idx, y)` 给出 pool 均值及 top-20% OOD 子群的 CI; `.shift_report()` 用 meta-features 做 domain classifier, 看哪些特征承载了 pool 相对 history 的偏移。
评估器 f 默认是 Z 上的 ridge / logistic (history 上 cross-fit), 也可以在 `hist`/`pool` 里自带 `f` 列 (你的 judge 分数)。

```
python ppi_audit.py data/chronoberg.parquet --reg --t0 8 --model minilm --budgets 100 300   # pool = time>=8
python ppi_audit.py data/emotion.parquet --model minilm --budgets 100 300                  # pool = 最长 40% 文本
```
固定 pool、300 次重复审计抽样, 对比 SRS (均匀审计, 常数 proxy) 与 PPI[f] / [f+emb] / [f+meta] / [f+emb+meta], lam=0 vs 0.5。结果在 `results/ppi_*.csv`。

95% CI 宽度相对 SRS (budget 100 / 300, lam=0), 覆盖率 0.93-0.97:

| | PPI[f] | +emb | +meta | +emb+meta |
|---|---|---|---|---|
| ChronoBerg, forward in time | 0.85 / 0.85 | 0.83 / 0.84 | 0.73 / 0.73 | 0.73 / 0.73 |
| emotion, 长度偏移 | 0.78 / 0.78 | 0.78 / 0.78 | 0.73 / 0.73 | 0.73 / 0.73 |

- 增益来自 meta-features 进入 proxy / 残差模型; embedding 本身几乎无增益 (f 已经来自 Z)。
- OOD 倾斜 (lam=0.5) 不改变整体宽度; top-20% OOD 子群的宽度再降 2-4 个点 (ChronoBerg 0.73 -> 0.69-0.71)。
- 注意: emotion 的偏移是按长度人为构造的, domain AUC=1.0, 平凡; ChronoBerg 的 AUC=0.64, 偏移由句长 / 平均词长 / 大写比例等承载。
