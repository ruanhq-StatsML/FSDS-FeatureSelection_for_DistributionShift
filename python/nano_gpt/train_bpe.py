"""BPE nanoGPT trainer over TokenMixer shards. Dumps ckpt.pt + .pk.

  # 速成 (CPU ok)
  python prepare_data.py --out data/mix --sources stories --token-budget 2000000
  python train_bpe.py config/speedrun.py

  # 124M (GPU)
  python prepare_data.py --out data/mix --sources web wiki stories --token-budget 50000000
  python train_bpe.py config/gpt2_124m.py
"""
from __future__ import annotations
import argparse, math, os, pickle, time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from model import GPT, GPTConfig
from mixer import TokenMixer, DriftAwareTokenMixer, evaluate_sources
from finance_panel import make_quant_panel, load_bank_panel

HERE = Path(__file__).resolve().parent


def load_config(path: Path) -> dict:
    g = {"__file__": str(path)}
    exec(compile(path.read_text(), str(path), "exec"), g)
    return {k: v for k, v in g.items() if not k.startswith("_") and k != "__builtins__"}


def get_lr(it, learning_rate, warmup_iters, lr_decay_iters, min_lr, decay_lr):
    if not decay_lr:
        return learning_rate
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="config/speedrun.py")
    ap.add_argument("--max-iters", type=int, default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    cfg_path = Path(a.config)
    if not cfg_path.is_absolute():
        cfg_path = HERE / cfg_path
    C = load_config(cfg_path)
    if a.max_iters is not None:
        C["max_iters"] = a.max_iters
    if a.device is not None:
        C["device"] = a.device

    # DDP
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        init_process_group(backend=C.get("backend", "nccl"))
        ddp_rank = int(os.environ["RANK"])
        ddp_local_rank = int(os.environ["LOCAL_RANK"])
        ddp_world_size = int(os.environ["WORLD_SIZE"])
        device = f"cuda:{ddp_local_rank}"
        torch.cuda.set_device(device)
        master = ddp_rank == 0
        seed_offset = ddp_rank
        assert C["gradient_accumulation_steps"] % ddp_world_size == 0
        C["gradient_accumulation_steps"] //= ddp_world_size
    else:
        master, seed_offset, ddp_world_size = True, 0, 1
        want = C.get("device", "cuda")
        device = want if (want == "cpu" or torch.cuda.is_available()) else "cpu"
        if want.startswith("cuda") and device == "cpu":
            print("CUDA unavailable → falling back to CPU", flush=True)

    out_dir = HERE / C.get("out_dir", "out/run")
    if master:
        out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(C.get("seed", 1337) + seed_offset)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device_type = "cuda" if "cuda" in device else "cpu"
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[C.get("dtype", "float32")]
    if device_type == "cpu":
        ptdtype = torch.float32
    ctx = nullcontext() if device_type == "cpu" else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

    # resolve source paths relative to HERE
    sources = {k: str((HERE / v) if not Path(v).is_absolute() else v) for k, v in C["sources"].items()}
    drift_cfg = C.get("drift_aware") or {}
    mixer_kwargs = dict(
        sources=sources, weights=C["weights"],
        block_size=C["block_size"], batch_size=C["batch_size"],
        device=device, seed=C.get("seed", 1337),
    )
    if drift_cfg.get("enable"):
        mixer = DriftAwareTokenMixer(drift_cfg=drift_cfg, **mixer_kwargs)
        # Attach a finance tabular panel as the drift probe (bank32nh if present, else quant toy).
        try:
            X0, y0, X1, y1, feat = load_bank_panel(seed=C.get("seed", 1337))
            panel_name = "bank32nh"
        except Exception:
            X0, y0, X1, y1 = make_quant_panel(n=600, p=24, seed=C.get("seed", 1337), shift="none")
            feat, panel_name = [f"f{i}" for i in range(X0.shape[1])], "quant_toy"
        mixer.attach_finance_panel(X0, y0, feature_names=feat)
        mixer._drift_probe = (X1, y1)  # refreshed externally / reused online
        if master:
            print(f"drift-aware ON  panel={panel_name}  base_weights={C['weights']}", flush=True)
    else:
        mixer = TokenMixer(**mixer_kwargs)
        mixer._drift_probe = None
    tokens_per_iter = C["gradient_accumulation_steps"] * ddp_world_size * C["batch_size"] * C["block_size"]
    print(f"tokens/iter={tokens_per_iter:,} device={device} sources={list(sources)}", flush=True)

    model_args = dict(
        n_layer=C["n_layer"], n_head=C["n_head"], n_embd=C["n_embd"],
        block_size=C["block_size"], bias=C.get("bias", False),
        vocab_size=C.get("vocab_size", 50304), dropout=C.get("dropout", 0.0),
    )
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf).to(device)
    use_fp16 = C.get("dtype") == "float16" and device_type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16) if device_type == "cuda" else torch.amp.GradScaler("cpu", enabled=False)
    optimizer = model.configure_optimizers(
        C.get("weight_decay", 0.1), C["learning_rate"],
        (C.get("beta1", 0.9), C.get("beta2", 0.95)), device_type,
    )
    if C.get("compile") and hasattr(torch, "compile") and device_type == "cuda":
        print("compiling…", flush=True)
        model = torch.compile(model)
    if ddp:
        model = DDP(model, device_ids=[ddp_local_rank])
    raw = model.module if ddp else model

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ("train", "val"):
            losses = torch.zeros(C.get("eval_iters", 20))
            for k in range(len(losses)):
                X, Y = mixer.get_batch(split)
                with ctx:
                    _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    iter_num, best_val = 0, 1e9
    X, Y = mixer.get_batch("train")
    t0 = time.time()
    while True:
        lr = get_lr(iter_num, C["learning_rate"], C.get("warmup_iters", 0),
                    C.get("lr_decay_iters", C["max_iters"]), C.get("min_lr", C["learning_rate"] / 10),
                    C.get("decay_lr", True))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Drift-aware mix reweight: probe finance panel, then set TokenMixer weights.
        if isinstance(mixer, DriftAwareTokenMixer) and mixer._drift_probe is not None:
            Xp, yp = mixer._drift_probe
            # Mild online concept injection every 100 steps so the gate is observable in smoke runs.
            if drift_cfg.get("demo_inject_concept") and iter_num > 0 and iter_num % 100 == 0:
                _, _, Xp, yp = make_quant_panel(
                    n=len(yp), p=Xp.shape[1], seed=C.get("seed", 1337) + iter_num, shift="concept"
                )
                mixer._drift_probe = (Xp, yp)
            rep = mixer.maybe_reweight(iter_num, Xp, yp)
            if rep is not None and master:
                print(
                    f"drift step {iter_num}: concept={rep.concept} benign={rep.benign} "
                    f"strength={rep.strength:.3f} refresh={rep.refresh} "
                    f"p_tree={rep.p_tree:.3f} p_rrisk={rep.p_rrisk:.3f} weights={rep.weights}",
                    flush=True,
                )

        if iter_num % C.get("eval_interval", 100) == 0 and master:
            losses = estimate_loss()
            src = evaluate_sources(raw, mixer, batches=min(10, C.get("eval_iters", 20)))
            print(f"step {iter_num}: train {losses['train']:.4f} val {losses['val']:.4f} "
                  f"macro_ce {src['macro_ce']:.4f} {src['per_source']}", flush=True)
            if losses["val"] < best_val or C.get("always_save_checkpoint", True):
                best_val = min(best_val, losses["val"])
                if iter_num > 0 or C["max_iters"] == 0:
                    ckpt = {
                        "model": raw.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "model_args": model_args,
                        "iter_num": iter_num,
                        "best_val_loss": best_val,
                        "config": {k: C[k] for k in C if isinstance(C[k], (int, float, bool, str, dict))},
                        "observed_weights": mixer.observed_weights(),
                        "source_eval": src,
                    }
                    torch.save(ckpt, out_dir / "ckpt.pt")
                    # .pk is the slim reloadable payload (no optimizer — keeps GitHub-friendly size)
                    slim = {k: ckpt[k] for k in ("model", "model_args", "iter_num", "best_val_loss",
                                                   "config", "observed_weights", "source_eval")}
                    pk = HERE / C.get("pk_path", out_dir / "model.pk")
                    pk.parent.mkdir(parents=True, exist_ok=True)
                    with open(pk, "wb") as f:
                        pickle.dump(slim, f, protocol=pickle.HIGHEST_PROTOCOL)
                    print(f"saved {out_dir/'ckpt.pt'} and {pk} ({pk.stat().st_size/1e6:.1f} MB)", flush=True)

        if iter_num >= C["max_iters"]:
            break

        for micro in range(C["gradient_accumulation_steps"]):
            if ddp:
                model.require_backward_grad_sync = (micro == C["gradient_accumulation_steps"] - 1)
            with ctx:
                _, loss = model(X, Y)
                loss = loss / C["gradient_accumulation_steps"]
            X, Y = mixer.get_batch("train")
            scaler.scale(loss).backward()
        if C.get("grad_clip", 0.0) > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), C["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        t1 = time.time()
        if iter_num % C.get("log_interval", 10) == 0 and master:
            print(f"iter {iter_num}: loss {loss.item()*C['gradient_accumulation_steps']:.4f} "
                  f"lr {lr:.2e} dt {(t1-t0)*1000:.0f}ms", flush=True)
        t0 = t1
        iter_num += 1

    if ddp:
        destroy_process_group()
    if master:
        print(f"done. best_val={best_val:.4f} weights={mixer.observed_weights()}", flush=True)


if __name__ == "__main__":
    main()
