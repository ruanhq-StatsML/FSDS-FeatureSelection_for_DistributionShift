"""Download the datasets used in the audit into data/*.parquet (columns: text, y, [group], [time]).

    python fetch_data.py rotten_tomatoes emotion cola modasense chronoberg
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("data"); OUT.mkdir(exist_ok=True)
CHRONO = "https://huggingface.co/datasets/spaul25/Chronoberg/resolve/main/dataset/Chronoberg_annotated.jsonl"


def hf(name, *a, split):
    from datasets import load_dataset
    return load_dataset(name, *a, split=split).to_pandas()


def public(df, y, n=8000):
    df = df.sample(min(n, len(df)), random_state=0).reset_index(drop=True)
    return pd.DataFrame(dict(text=df.text.astype(str), y=y(df)))


def modasense():
    from huggingface_hub import snapshot_download
    p = snapshot_download("ModaSense/emotion", repo_type="dataset", allow_patterns=["data/*.parquet"], local_dir=OUT / "modasense")
    d = pd.read_parquet(next(Path(p).glob("data/*.parquet")), columns=["text_propositional", "text_label"])
    return pd.DataFrame(dict(text=d.text_propositional, y=d.text_label.str.lower().isin({"fear", "sad", "angry", "disgust"}).astype(int), group=d.text_propositional))


def chronoberg(points=12, chunks=3, per_chunk=250, block=50):
    """ChronoBerg annotated jsonl is sorted by year: range-read `chunks` regions at each of `points` offsets. y = lexicon valence; group = 50-sentence block; time = point index."""
    import requests
    size, rows = 13505464444, []
    for pi, k in enumerate(np.linspace(0.02, 0.97, points)):
        for c in range(chunks):
            off = int(size * (k + 0.004 * c)); keep = []
            for line in requests.get(CHRONO, headers={"Range": f"bytes={off}-{off + 250000}"}, timeout=120).content.split(b"\n")[1:-1]:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if 4 <= len(d["sentence"].split()) <= 80:
                    keep.append(d)
                if len(keep) == per_chunk:
                    break
            rows += [dict(text=d["sentence"].strip(), y=d["score"], group=(pi * chunks + c) * 100 + j // block, time=pi) for j, d in enumerate(keep)]
    return pd.DataFrame(rows).drop_duplicates("text").reset_index(drop=True)


LOADERS = {
    "rotten_tomatoes": lambda: public(hf("cornell-movie-review-data/rotten_tomatoes", split="train"), lambda d: d.label.to_numpy()),
    "emotion": lambda: public(hf("dair-ai/emotion", split="train"), lambda d: d.label.isin([0, 3, 4]).astype(int).to_numpy()),
    "cola": lambda: public(hf("nyu-mll/glue", "cola", split="train").rename(columns={"sentence": "text"}), lambda d: d.label.to_numpy()),
    "modasense": modasense, "chronoberg": chronoberg}

if __name__ == "__main__":
    for name in sys.argv[1:] or list(LOADERS):
        df = LOADERS[name](); df.to_parquet(OUT / f"{name}.parquet"); print(name, df.shape)
