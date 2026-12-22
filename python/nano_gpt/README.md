# nanoGPT (BPE + TokenMixer + drift-aware finance/gen mix)

Karpathy-style stack with the pasted bugs fixed (`Lineaer`→`Linear`, `att@V`→`att@v`), plus FineWeb/Wiki/TinyStories/Finance prep, a mixture sampler, and a **drift-aware data-mix gate** for post-training.

## Finance + generative 配比 (推荐先跑这个)

```bash
cd python/nano_gpt
python prepare_data.py --out data/mix --sources finance stories --token-budget 200000 --synthetic
python run_mix_demo.py config/finance_gen_mix.py
# optional short train (CPU):
python train_bpe.py config/finance_gen_mix.py --max-iters 80 --device cpu
```

`config/finance_gen_mix.py` 里两件关键事：

```python
sources = {"finance": "data/mix/finance", "stories": "data/mix/stories"}
weights = {"finance": 0.55, "stories": 0.45}   # 基础配比
drift_aware = {
    "enable": True,
    "benign_passthrough": True,   # benign shift 不改配比
    "target_source": "finance",   # concept drift 时压缩 finance 权重
    "gamma": 0.40,
    "update_every": 25,
}
```

逻辑：用金融 tabular panel（bank32nh 或 quant toy）做 RFPerm + residual/R-risk 探针 → 判定 benign vs concept → 只在 concept 时改 TokenMixer 配比，并可选 `refresh_gate`。

### DeepSeek reward（已 polish）

```bash
python finetune_deepseek.py config/finance_gen_mix.py --backend heuristic --shift concept --dry-run
```

`r_syn = rank(r_base) - λ_c · concept · 1[finance] · φ + λ_i · invariance`  
concept 下 finance 权重 mass 约 **0.92 → 0.71**（Δ≈-0.21），DPO finance-win **0.81 → 0.67**；benign/null 不罚。`backend=api|hf_local` 可换成真 DeepSeek。

## 速成 (CPU 几分钟, stories only)

```bash
./run_speedrun.sh
# 等价于:
python prepare_data.py --out data/mix --sources stories --token-budget 2000000
python train_bpe.py config/speedrun.py
```

产出:
- `out/speedrun.pk` — pickle(`model` state_dict, `model_args`, `best_val_loss`, …)
- `out/speedrun/ckpt.pt` — 同内容的 `torch.save`

## 完整 124M (需要 GPU)

```bash
python prepare_data.py --out data/mix --sources web wiki stories --token-budget 50000000
python train_bpe.py config/gpt2_124m.py
```

| 文件 | 作用 |
|---|---|
| `prepare_data.py` | FineWeb / Wiki / TinyStories / Finance → GPT-2 BPE `.bin`（`--synthetic` 可离线） |
| `mixer.py` | `TokenMixer` + `DriftAwareTokenMixer` |
| `drift_aware.py` | benign/concept 门控 + mix/sample 权重合成 |
| `finance_panel.py` | quant toy / bank32nh 漂移探针 |
| `run_mix_demo.py` | 配比 + 检测 + 效率 prototype（无 GPU） |
| `config/finance_gen_mix.py` | 金融+生成配比 + drift_aware 配置 |
| `train_bpe.py` | 训练循环（已挂 drift-aware reweight） |
| `config/speedrun.py` | 速成超参 |
| `config/gpt2_124m.py` | 124M 超参 |

`data/mix/` 的 `.bin` 和大型 `.pk` 不入库。
