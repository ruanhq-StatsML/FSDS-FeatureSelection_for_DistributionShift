"""DeepSeek post-training with drift-aware synthesized rewards.

Modes:
  - weighted_sft : CE loss weighted by softmax(r_syn) (heuristic / API / HF)
  - dpo          : preference pairs from r_syn ranking
  - dry_run      : no model load; dumps rewards + pairs + mix weights (CPU smoke)

Usage:
  python finetune_deepseek.py config/finance_gen_mix.py --backend heuristic --max-steps 20
  DEEPSEEK_API_KEY=... python finetune_deepseek.py config/finance_gen_mix.py --backend api
  python finetune_deepseek.py config/finance_gen_mix.py --backend hf_local --device cuda
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from deepseek_reward import (
    DeepSeekDriftRewardSynthesizer,
    DeepSeekRewardConfig,
    RewardSample,
)
from drift_aware import DriftAwareRewardSynthesizer, DriftConfig
from finance_panel import QuantWorld
from prepare_data import FINANCE_TEMPLATES, STORY_TEMPLATES

HERE = Path(__file__).resolve().parent


def load_config(path: Path) -> dict:
    g = {"__file__": str(path)}
    exec(compile(path.read_text(), str(path), "exec"), g)
    return {k: v for k, v in g.items() if not k.startswith("_") and k != "__builtins__"}


def _fill(template: str, rng: np.random.Generator, kind: str) -> str:
    if kind == "finance":
        return template.format(
            verb=rng.choice(["rose", "fell", "stabilized", "widened"]),
            move=rng.choice(["rallied", "slumped", "drifted", "jumped"]),
            action=rng.choice(["raised", "cut", "held"]),
            sector=rng.choice(["tech", "banks", "energy"]),
            event=rng.choice(["CPI print", "payrolls", "FOMC minutes"]),
            macro=rng.choice(["inflation", "growth", "liquidity"]),
            outlook=rng.choice(["hawkish", "dovish", "neutral"]),
            factor=rng.choice(["momentum", "value", "quality"]),
            ccy=rng.choice(["JPY", "EUR", "CNH"]),
            pct=f"{rng.uniform(0.1, 4.5):.1f}",
            bps=int(rng.integers(5, 75)),
            level=f"{rng.uniform(1.5, 120):.2f}",
            fx=f"{rng.uniform(0.7, 160):.3f}",
        )
    return template.format(
        animal=rng.choice(["cat", "fox", "bird"]),
        thing=rng.choice(["map", "key", "book"]),
        place=rng.choice(["river", "hill", "forest"]),
    )


def build_corpus(n: int, finance_ratio: float, seed: int) -> List[RewardSample]:
    rng = np.random.default_rng(seed)
    n_fin = int(round(n * finance_ratio))
    samples: List[RewardSample] = []
    for i in range(n_fin):
        t = FINANCE_TEMPLATES[i % len(FINANCE_TEMPLATES)]
        text = _fill(t, rng, "finance")
        samples.append(RewardSample("Summarize the market move.", text, "finance"))
    for i in range(n - n_fin):
        t = STORY_TEMPLATES[i % len(STORY_TEMPLATES)]
        text = _fill(t, rng, "stories")
        samples.append(RewardSample("Continue the story.", text, "stories"))
    rng.shuffle(samples)
    return samples


def run_dry(
    samples: List[RewardSample],
    syn: DeepSeekDriftRewardSynthesizer,
    report,
    local,
    method: str,
) -> dict:
    t0 = time.perf_counter()
    out = syn.synthesize(samples, report=report, local_drift=local)
    w = out.sample_weights
    pairs = syn.preference_pairs(samples, out.r_syn)
    # Toy objectives on bag-of-words features (no LLM weights needed).
    vocab: Dict[str, int] = {}
    for s in samples:
        for tok in s.completion.lower().split():
            vocab.setdefault(tok, len(vocab))
    X = np.zeros((len(samples), max(1, len(vocab))), dtype=np.float64)
    for i, s in enumerate(samples):
        for tok in s.completion.lower().split():
            X[i, vocab[tok]] += 1.0
    X = X / (X.sum(1, keepdims=True) + 1e-8)
    y = np.array([1.0 if s.source == "finance" else 0.0 for s in samples])
    b = np.zeros(X.shape[1])
    for _ in range(40):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -20, 20)))
        grad = X.T @ (w * (p - y)) / len(y) + 1e-2 * b
        b -= 0.5 * grad
    p = 1 / (1 + np.exp(-np.clip(X @ b, -20, 20)))
    sft_loss = float(np.mean(w * (-(y * np.log(p + 1e-8) + (1 - y) * np.log(1 - p + 1e-8)))))
    # Toy DPO: logistic on reward margins of same-prompt pairs (proxy without LLM).
    if pairs:
        dpo_loss = float(np.mean([-np.log(1 / (1 + np.exp(-m))) for m in (p["margin"] for p in pairs)]))
    else:
        dpo_loss = None
    loss = dpo_loss if method == "dpo" and dpo_loss is not None else sft_loss
    # Effect metrics: does concept shrink finance mass vs a no-penalty baseline?
    base_only = syn.cfg.lambda_concept
    syn.cfg.lambda_concept = 0.0
    out_nop = syn.synthesize(samples, report=report, local_drift=local)
    syn.cfg.lambda_concept = base_only
    return {
        "mode": "dry_run",
        "method": method,
        "n": len(samples),
        "backend": out.backend,
        "reward": out.to_dict(),
        "finance_weight_mass": out.finance_weight_mass,
        "finance_weight_mass_raw": out.finance_weight_mass_raw,
        "finance_weight_mass_no_penalty": out_nop.finance_weight_mass_raw,
        "finance_mass_delta": out.finance_weight_mass_raw - out_nop.finance_weight_mass_raw,
        "n_pairs": len(pairs),
        "pairs_preview": pairs[:5],
        "pair_finance_win_rate": float(np.mean([p["source_win"] == "finance" for p in pairs])) if pairs else None,
        "toy_weighted_sft_loss": sft_loss,
        "toy_dpo_loss": dpo_loss,
        "active_loss": loss,
        "seconds": time.perf_counter() - t0,
        "concept": None if report is None else report.concept,
        "benign": None if report is None else report.benign,
        "strength": None if report is None else report.strength,
    }


def run_hf_lora(cfg: dict, samples, rewards, args, method: str = "weighted_sft", pairs=None) -> dict:
    """Optional real DeepSeek LoRA SFT/DPO when transformers+peft+GPU/CPU allow."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = args.model or cfg.get("deepseek", {}).get("model")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
    try:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(r=args.lora_r, lora_alpha=16, lora_dropout=0.05,
                       bias="none", task_type="CAUSAL_LM",
                       target_modules=["q_proj", "v_proj"]),
        )
        lora = True
    except Exception:
        lora = False

    device = torch.device(args.device if args.device != "auto"
                         else ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    w = np.asarray(rewards, dtype=np.float64)
    w = w / (w.mean() + 1e-12)
    pad_id = tok.pad_token_id

    def _encode(text: str):
        enc = tok(text, truncation=True, max_length=256, padding="max_length", return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in enc.items()}
        labels = item["input_ids"].clone()
        labels[item["attention_mask"] == 0] = -100
        # also ignore pure pad ids if pad==eos leaked into content mask edge cases
        labels[item["input_ids"] == pad_id] = -100
        item["labels"] = labels
        return item

    class Txt(Dataset):
        def __len__(self): return len(samples)
        def __getitem__(self, i):
            text = f"{samples[i].prompt}\n{samples[i].completion}"
            return _encode(text), float(w[i])

    class Pref(Dataset):
        def __init__(self, pairs):
            self.pairs = pairs or []
        def __len__(self): return max(1, len(self.pairs))
        def __getitem__(self, i):
            if not self.pairs:
                # fallback dummy
                z = _encode("empty")
                return z, z, 0.0
            p = self.pairs[i % len(self.pairs)]
            chosen = _encode(f"{p['prompt']}\n{p['chosen']}")
            rejected = _encode(f"{p['prompt']}\n{p['rejected']}")
            return chosen, rejected, float(p.get("margin", 1.0))

    def _token_nll(batch):
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        logits = out.logits[:, :-1].contiguous()
        labels = batch["labels"][:, 1:].contiguous()
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            reduction="none",
            ignore_index=-100,
        ).view(labels.size(0), -1)
        # mean over non-ignored tokens per sample
        mask = (labels != -100).float()
        denom = mask.sum(1).clamp_min(1.0)
        return (loss * mask).sum(1) / denom

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    step, losses = 0, []
    t0 = time.perf_counter()
    if method == "dpo":
        loader = DataLoader(Pref(pairs), batch_size=1, shuffle=True)
        beta = 0.1
        while step < args.max_steps:
            for chosen, rejected, _margin in loader:
                chosen = {k: v.to(device) for k, v in chosen.items()}
                rejected = {k: v.to(device) for k, v in rejected.items()}
                nll_w = _token_nll(chosen)
                nll_l = _token_nll(rejected)
                # higher reward => lower NLL for chosen; DPO-style logistic on -NLL gap
                loss = -F.logsigmoid(beta * ((-nll_w) - (-nll_l))).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss.detach().cpu()))
                step += 1
                if step >= args.max_steps:
                    break
    else:
        loader = DataLoader(Txt(), batch_size=args.batch_size, shuffle=True)
        while step < args.max_steps:
            for batch, bw in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                bw = bw.to(device).float() if torch.is_tensor(bw) else torch.tensor(bw, device=device).float()
                if bw.ndim == 0:
                    bw = bw.unsqueeze(0)
                per = _token_nll(batch)
                loss = (per * bw).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss.detach().cpu()))
                step += 1
                if step >= args.max_steps:
                    break
    out_dir = HERE / cfg.get("out_dir", "out/finance_gen_mix") / "deepseek_lora"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return {
        "mode": "hf_local",
        "method": method,
        "lora": lora,
        "model": model_id,
        "steps": step,
        "loss_last": losses[-1] if losses else None,
        "loss_mean": float(np.mean(losses)) if losses else None,
        "seconds": time.perf_counter() - t0,
        "out_dir": str(out_dir),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="config/finance_gen_mix.py")
    ap.add_argument("--backend", choices=["heuristic", "api", "hf_local"], default=None)
    ap.add_argument("--method", choices=["weighted_sft", "dpo"], default=None)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--model", default=None)
    ap.add_argument("--shift", choices=["none", "benign", "concept"], default="concept")
    ap.add_argument("--dry-run", action="store_true",
                    help="Force CPU dry-run even if backend=hf_local")
    a = ap.parse_args()

    cfg_path = Path(a.config)
    if not cfg_path.is_absolute():
        cfg_path = HERE / cfg_path
    C = load_config(cfg_path)
    ds_raw = dict(C.get("deepseek") or {})
    if a.backend:
        ds_raw["backend"] = a.backend
    ft = dict(ds_raw.get("finetune") or {})
    method = a.method or ft.get("method", "weighted_sft")
    max_steps = a.max_steps if a.max_steps is not None else int(ft.get("max_steps", 20))
    a.max_steps = max_steps
    a.lora_r = int(ft.get("lora_r", a.lora_r))

    ds_cfg = DeepSeekRewardConfig.from_mapping(ds_raw)
    drift_cfg = DriftConfig.from_mapping(C.get("drift_aware"))
    finance_ratio = float(C.get("weights", {}).get("finance", 0.55))

    # Drift probe on a shared quant world
    world = QuantWorld(p=24, seed=ds_cfg.seed)
    X0, y0, X1, y1 = world.draw_pair(n=400, shift=a.shift)
    detector = DriftAwareRewardSynthesizer(drift_cfg).fit_reference(X0, y0)
    report = detector.score_batch(X1, y1)
    local = detector.local_attribution(X1)

    samples = build_corpus(a.n, finance_ratio=finance_ratio, seed=ds_cfg.seed + 7)
    # Align local drift length to corpus via resampling mean chunks
    if len(local) != len(samples):
        local = np.interp(
            np.linspace(0, 1, len(samples)),
            np.linspace(0, 1, len(local)),
            local,
        )

    syn = DeepSeekDriftRewardSynthesizer(ds_cfg, drift_cfg)

    use_hf = ds_cfg.backend == "hf_local" and not a.dry_run
    if use_hf:
        try:
            reward = syn.synthesize(samples, report=report, local_drift=local)
            pairs = syn.preference_pairs(samples, reward.r_syn) if method == "dpo" else None
            result = run_hf_lora(
                C, samples, reward.sample_weights, a, method=method, pairs=pairs
            )
            result["reward"] = reward.to_dict()
            result["finance_weight_mass"] = reward.finance_weight_mass
            result["n_pairs"] = 0 if pairs is None else len(pairs)
            result["concept"] = report.concept
            result["benign"] = report.benign
        except Exception as e:
            result = run_dry(samples, syn, report, local, method)
            result["hf_error"] = repr(e)
            result["fallback"] = "dry_run"
    else:
        result = run_dry(samples, syn, report, local, method)

    result["config_backend"] = ds_cfg.backend
    result["finance_ratio"] = finance_ratio
    result["shift"] = a.shift

    out = HERE / C.get("out_dir", "out/finance_gen_mix") / "deepseek_finetune.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in result if k != "pairs_preview"}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
