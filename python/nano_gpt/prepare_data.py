"""Stream FineWeb / Wikipedia / TinyStories → GPT-2 BPE .bin shards.

Content-hash split keeps identical text on the same side across sources (5% val).

  # 速成 (~几分钟): TinyStories only, 2M tokens
  python prepare_data.py --out data/mix --sources stories --token-budget 2000000

  # 完整三源 (慢, 网络依赖)
  python prepare_data.py --out data/mix --sources web wiki stories --token-budget 50000000
"""
from __future__ import annotations
import argparse, hashlib, json
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from datasets import load_dataset
import tiktoken

SOURCES = {
    "web": ("HuggingFaceFW/fineweb-edu", "sample-10BT"),
    "wiki": ("wikimedia/wikipedia", "20231101.en"),
    "stories": ("roneneldan/TinyStories", None),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/mix"))
    ap.add_argument("--sources", nargs="+", default=["stories"], choices=list(SOURCES))
    ap.add_argument("--token-budget", type=int, default=2_000_000, help="total tokens across all sources")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-every", type=int, default=20, help="1/N rows → val via content hash")
    a = ap.parse_args()

    enc = tiktoken.get_encoding("gpt2")
    a.out.mkdir(parents=True, exist_ok=True)
    per_source = max(1, a.token_budget // len(a.sources))
    manifest = {"encoding": "gpt2", "eot": enc.eot_token, "token_budget": a.token_budget,
                "val_every": a.val_every, "sources": {}}

    for name in a.sources:
        repo, config = SOURCES[name]
        print(f"== streaming {name}: {repo} {config}", flush=True)
        kw = dict(path=repo, split="train", streaming=True)
        if config is not None:
            kw["name"] = config
        stream = load_dataset(**kw).shuffle(seed=a.seed, buffer_size=1000)
        folder = a.out / name
        folder.mkdir(exist_ok=True)
        counts = {"train": 0, "val": 0}
        with ExitStack() as stack:
            files = {s: stack.enter_context((folder / f"{s}.bin").open("wb")) for s in counts}
            for row in stream:
                text = (row.get("text") or "").strip()
                if not text:
                    continue
                digest = hashlib.blake2b(text.encode(), digest_size=8).digest()
                split = "val" if int.from_bytes(digest, "big") % a.val_every == 0 else "train"
                ids = enc.encode_ordinary(text) + [enc.eot_token]
                remaining = per_source - sum(counts.values())
                if remaining <= 0:
                    break
                ids = ids[:remaining]
                np.asarray(ids, dtype=np.uint16).tofile(files[split])
                counts[split] += len(ids)
                if sum(counts.values()) >= per_source:
                    break
        manifest["sources"][name] = {"repo": repo, "config": config, "tokens": counts}
        print(name, counts, flush=True)

    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("wrote", a.out / "manifest.json")


if __name__ == "__main__":
    main()
