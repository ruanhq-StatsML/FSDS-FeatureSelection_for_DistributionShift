# nanoGPT (BPE + TokenMixer)

Karpathy-style stack with the pasted bugs fixed (`Lineaer`→`Linear`, `att@V`→`att@v`), plus FineWeb/Wiki/TinyStories prep and a mixture sampler.

## 速成 (CPU 几分钟, 已跑通)

```bash
./run_speedrun.sh
# 等价于:
python prepare_data.py --out data/mix --sources stories --token-budget 2000000
python train_bpe.py config/speedrun.py
```

产出:
- `out/speedrun.pk` — pickle(`model` state_dict, `model_args`, `best_val_loss`, …)
- `out/speedrun/ckpt.pt` — 同内容的 `torch.save`

本机实测 (CPU): 7.2M params, 500 iter, val CE **10.83 → 3.70**, TinyStories 2M BPE tokens.

```python
import pickle, torch
from model import GPT, GPTConfig
ckpt = pickle.load(open("out/speedrun.pk", "rb"))
m = GPT(GPTConfig(**ckpt["model_args"]))
m.load_state_dict(ckpt["model"])
```

## 完整 124M (需要 GPU)

```bash
python prepare_data.py --out data/mix --sources web wiki stories --token-budget 50000000
python train_bpe.py config/gpt2_124m.py
# 多卡:
# torchrun --standalone --nproc_per_node=8 train_bpe.py config/gpt2_124m.py
```

| 文件 | 作用 |
|---|---|
| `prepare_data.py` | 流式拉 FineWeb-edu / Wikipedia / TinyStories → GPT-2 BPE `.bin` |
| `mixer.py` | `TokenMixer` + per-source val CE |
| `model.py` | GPT |
| `train_bpe.py` | 训练循环 (DDP / GradScaler / cosine LR / `.pk` dump) |
| `config/speedrun.py` | 速成超参 |
| `config/gpt2_124m.py` | 124M 超参 |
| `train.py` | 更早的 char-level Tiny Shakespeare 烟测 |

`data/mix/` 的 `.bin` 和大型 `.pk` 不入库 (embedding 矩阵太大)。本地跑 `./run_speedrun.sh` 会生成 `out/speedrun.pk`。
