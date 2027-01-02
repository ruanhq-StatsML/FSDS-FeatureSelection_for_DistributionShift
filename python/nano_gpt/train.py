"""Train a tiny char-level nanoGPT on Tiny Shakespeare and dump a .pk checkpoint.

CPU-friendly defaults. Usage:
  python train.py --iters 800 --out out/nano_gpt.pk
"""
from __future__ import annotations
import argparse, pickle, time
from pathlib import Path
import numpy as np
import torch
from model import GPT, GPTConfig

HERE = Path(__file__).resolve().parent


def load_data(path: Path, block_size: int, val_frac: float = 0.1):
    text = path.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    data = np.fromiter((stoi[c] for c in text), dtype=np.int64)
    n = int(len(data) * (1 - val_frac))
    return {"train": data[:n], "val": data[n:], "stoi": stoi, "itos": itos, "vocab_size": len(chars), "block_size": block_size}


def get_batch(split, data, block_size, batch_size, device):
    x = data[split]
    ix = torch.randint(len(x) - block_size - 1, (batch_size,))
    xb = torch.stack([torch.from_numpy(x[i:i + block_size].copy()) for i in ix])
    yb = torch.stack([torch.from_numpy(x[i + 1:i + 1 + block_size].copy()) for i in ix])
    return xb.to(device), yb.to(device)


@torch.no_grad()
def estimate_loss(model, data, block_size, batch_size, device, eval_iters=40):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split, data, block_size, batch_size, device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=HERE / "data" / "input.txt")
    ap.add_argument("--out", type=Path, default=HERE / "out" / "nano_gpt.pk")
    ap.add_argument("--iters", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--n-layer", type=int, default=2)
    ap.add_argument("--n-head", type=int, default=2)
    ap.add_argument("--n-embd", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    data = load_data(a.data, a.block_size)
    conf = GPTConfig(
        block_size=a.block_size, vocab_size=data["vocab_size"],
        n_layer=a.n_layer, n_head=a.n_head, n_embd=a.n_embd, dropout=0.0, bias=False,
    )
    model = GPT(conf).to(a.device)
    opt = model.configure_optimizers(0.1, a.lr, (0.9, 0.99), a.device)
    print(f"device={a.device} vocab={data['vocab_size']} train_tokens={len(data['train'])}")

    t0, best = time.time(), 1e9
    for it in range(a.iters + 1):
        if it % 100 == 0:
            losses = estimate_loss(model, data, a.block_size, a.batch_size, a.device)
            print(f"iter {it}: train {losses['train']:.4f} val {losses['val']:.4f} ({time.time()-t0:.1f}s)", flush=True)
            best = min(best, losses["val"])
        if it == a.iters:
            break
        xb, yb = get_batch("train", data, a.block_size, a.batch_size, a.device)
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    # sample a short string for the checkpoint metadata
    ctx = torch.zeros((1, 1), dtype=torch.long, device=a.device)
    sample_ids = model.generate(ctx, max_new_tokens=200, temperature=0.8, top_k=40)[0].tolist()
    sample = "".join(data["itos"][i] for i in sample_ids)
    print("--- sample ---\n", sample[:400], flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "config": conf.__dict__,
        "stoi": data["stoi"],
        "itos": data["itos"],
        "best_val_loss": best,
        "iters": a.iters,
        "sample": sample,
        "meta": {"data": str(a.data), "device": a.device, "seed": a.seed},
    }
    with open(a.out, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"wrote {a.out} ({a.out.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
