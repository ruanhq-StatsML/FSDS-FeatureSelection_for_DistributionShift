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
