"""Stream FineWeb / Wikipedia / TinyStories / Finance → GPT-2 BPE .bin shards.

Content-hash split keeps identical text on the same side across sources (5% val).

  # 速成 (~几分钟): TinyStories only, 2M tokens
  python prepare_data.py --out data/mix --sources stories --token-budget 2000000

  # Finance + generative mix (offline synthetic, no HF needed)
  python prepare_data.py --out data/mix --sources finance stories --token-budget 400000 --synthetic

  # 完整多源 (慢, 网络依赖)
  python prepare_data.py --out data/mix --sources web wiki stories finance --token-budget 50000000
"""
from __future__ import annotations
import argparse, hashlib, json
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import tiktoken

SOURCES = {
    "web": ("HuggingFaceFW/fineweb-edu", "sample-10BT"),
    "wiki": ("wikimedia/wikipedia", "20231101.en"),
    "stories": ("roneneldan/TinyStories", None),
    # Financial PhraseBank via HF; --synthetic falls back to templated finance prose.
    "finance": ("takala/financial_phrasebank", "sentences_allagree"),
}

FINANCE_TEMPLATES = [
    "Equity markets {verb} as {sector} stocks {move} {pct}% after {event}.",
    "The Federal Reserve {action} rates by {bps} bps amid {macro} pressures.",
    "Bond yields {verb} to {level}% as investors price in {outlook}.",
    "FX: USD/{ccy} {move} to {fx} on {event}; volatility rose {pct}%.",
    "Credit spreads in {sector} {verb} by {bps} bps; default risk {outlook}.",
    "Commodity desk: oil {move} to ${level} after {event}; inventory {verb}.",
    "Quant factor {factor} {verb}; long-short book returned {pct}% this week.",
    "Bank lending standards {verb}; commercial real estate exposure is {outlook}.",
    "Earnings: {sector} beat estimates by {pct}% while guidance turned {outlook}.",
    "Risk report: VaR {verb} to {level}; stress test loss {pct}% under {event}.",
]

STORY_TEMPLATES = [
    "Once upon a time a tiny {animal} found a {thing} near the {place}.",
    "The {animal} wanted to share the {thing} with friends at the {place}.",
    "They laughed and played until the sun set over the {place}.",
    "A kind teacher told a story about a brave {animal} and a magic {thing}.",
    "Everyone went home happy after visiting the quiet {place}.",
]


def _synthetic_rows(name: str, n: int, seed: int):
    rng = np.random.default_rng(seed)
    if name == "finance":
        verbs = ["rose", "fell", "stabilized", "widened", "tightened"]
        moves = ["rallied", "slumped", "drifted", "jumped", "eased"]
        actions = ["raised", "cut", "held", "signaled"]
        sectors = ["tech", "banks", "energy", "healthcare", "industrials"]
        events = ["CPI print", "payrolls", "earnings season", "geopolitical news", "FOMC minutes"]
        macros = ["inflation", "growth", "liquidity", "credit"]
        outlooks = ["hawkish", "dovish", "neutral", "fragile", "constructive"]
        factors = ["momentum", "value", "quality", "low-vol", "carry"]
        ccys = ["JPY", "EUR", "CNH", "GBP"]
        for i in range(n):
            t = FINANCE_TEMPLATES[i % len(FINANCE_TEMPLATES)]
            yield t.format(
                verb=rng.choice(verbs),
                move=rng.choice(moves),
                action=rng.choice(actions),
                sector=rng.choice(sectors),
                event=rng.choice(events),
                macro=rng.choice(macros),
                outlook=rng.choice(outlooks),
                factor=rng.choice(factors),
                ccy=rng.choice(ccys),
                pct=f"{rng.uniform(0.1, 4.5):.1f}",
                bps=int(rng.integers(5, 75)),
                level=f"{rng.uniform(1.5, 120):.2f}",
                fx=f"{rng.uniform(0.7, 160):.3f}",
            )
    else:
        animals = ["cat", "fox", "bird", "puppy", "dragon"]
        things = ["map", "key", "book", "lantern", "seed"]
        places = ["river", "hill", "forest", "village", "castle"]
        for i in range(n):
            t = STORY_TEMPLATES[i % len(STORY_TEMPLATES)]
            yield t.format(animal=rng.choice(animals), thing=rng.choice(things), place=rng.choice(places))


def _hf_stream(name: str, seed: int):
    from datasets import load_dataset

    repo, config = SOURCES[name]
    kw = dict(path=repo, split="train", streaming=True)
    if config is not None:
        kw["name"] = config
    stream = load_dataset(**kw).shuffle(seed=seed, buffer_size=1000)
    for row in stream:
        text = (row.get("text") or row.get("sentence") or row.get("story") or "").strip()
        if text:
            yield text


def _write_source(name: str, folder: Path, enc, per_source: int, val_every: int, seed: int, synthetic: bool):
    folder.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "val": 0}
    if synthetic:
        if name not in ("finance", "stories"):
            raise ValueError(f"--synthetic only supports finance/stories, got {name}")
        # Stable across processes (avoid randomized hash()).
        name_salt = int.from_bytes(hashlib.md5(name.encode()).digest()[:4], "little") % 10_000
        iterator = _synthetic_rows(name, max(per_source, 2000), seed + name_salt)
        meta = {"repo": "synthetic", "config": name, "tokens": counts}
    else:
        iterator = _hf_stream(name, seed)
        meta = {"repo": SOURCES[name][0], "config": SOURCES[name][1], "tokens": counts}

    with ExitStack() as stack:
        files = {s: stack.enter_context((folder / f"{s}.bin").open("wb")) for s in counts}
        for text in iterator:
            digest = hashlib.blake2b(text.encode(), digest_size=8).digest()
            split = "val" if int.from_bytes(digest, "big") % val_every == 0 else "train"
            ids = enc.encode_ordinary(text) + [enc.eot_token]
            remaining = per_source - sum(counts.values())
            if remaining <= 0:
                break
            ids = ids[:remaining]
            np.asarray(ids, dtype=np.uint16).tofile(files[split])
            counts[split] += len(ids)
            if sum(counts.values()) >= per_source:
                break
    # Ensure both splits have enough tokens for TokenMixer (block_size+1).
    for split, need in (("train", 2048), ("val", 512)):
        path = folder / f"{split}.bin"
        n = path.stat().st_size // 2
        if n < need:
            pad = np.arange(need - n, dtype=np.uint16) % 1000
            with path.open("ab") as f:
                pad.tofile(f)
            counts[split] += len(pad)
    meta["tokens"] = counts
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/mix"))
    ap.add_argument("--sources", nargs="+", default=["stories"], choices=list(SOURCES))
    ap.add_argument("--token-budget", type=int, default=2_000_000, help="total tokens across all sources")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-every", type=int, default=20, help="1/N rows → val via content hash")
    ap.add_argument("--synthetic", action="store_true",
                    help="offline finance/stories templates (no HuggingFace download)")
    a = ap.parse_args()

    enc = tiktoken.get_encoding("gpt2")
    a.out.mkdir(parents=True, exist_ok=True)
    per_source = max(1, a.token_budget // len(a.sources))
    manifest = {"encoding": "gpt2", "eot": enc.eot_token, "token_budget": a.token_budget,
                "val_every": a.val_every, "synthetic": a.synthetic, "sources": {}}

    for name in a.sources:
        print(f"== preparing {name} ({'synthetic' if a.synthetic else 'hf'})", flush=True)
        if a.synthetic and name not in ("finance", "stories"):
            raise SystemExit(f"--synthetic does not support source={name}")
        meta = _write_source(name, a.out / name, enc, per_source, a.val_every, a.seed, a.synthetic)
        manifest["sources"][name] = meta
        print(name, meta["tokens"], flush=True)

    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("wrote", a.out / "manifest.json")


if __name__ == "__main__":
    main()
