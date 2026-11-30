"""Rebuild a text-bearing ChronoBerg sample (the local real_data npy files hold embeddings only: no text, no ids).

Range-reads the sorted annotated jsonl at several offsets (one block ~= one book region), keeps sentences with 4-80 words,
computes text_meta and Leaf / mpnet embeddings. Y = the dataset's lexicon valence `score`; year_k = 1750 + k.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from text_meta import text_meta

U = "https://huggingface.co/datasets/spaul25/Chronoberg/resolve/main/dataset/Chronoberg_annotated.jsonl"
SIZE = 13505464444
OUT = Path("data"); OUT.mkdir(exist_ok=True)
PER_CHUNK, N_YEARPTS, CHUNKS_PER_PT, BLOCK = 250, 12, 3, 50


def fetch():
    rows = []
    for pi, k in enumerate(np.linspace(0.02, 0.97, N_YEARPTS)):
        for c in range(CHUNKS_PER_PT):
            off = int(SIZE * (k + 0.004 * c))
            t = requests.get(U, headers={"Range": f"bytes={off}-{off + 250000}"}, timeout=120).content.split(b"\n")[1:-1]
            keep = []
            for l in t:
                try:
                    d = json.loads(l)
                except Exception:
                    continue
                w = len(d["sentence"].split())
                if 4 <= w <= 80:
                    keep.append(d)
                if len(keep) == PER_CHUNK:
                    break
            for j, d in enumerate(keep):
                rows.append(dict(year=1750 + int(d["year"].split("_")[1]), text=d["sentence"].strip(), y=d["score"], pt=pi, chunk=pi * CHUNKS_PER_PT + c,
                                 block=(pi * CHUNKS_PER_PT + c) * 100 + j // BLOCK))
    return pd.DataFrame(rows).drop_duplicates("text").reset_index(drop=True)


if __name__ == "__main__":
    f = OUT / "chrono.parquet"
    df = pd.read_parquet(f) if f.exists() else fetch()
    df.to_parquet(f); print(len(df), df.year.min(), df.year.max(), df.y.describe().round(3).to_dict(), (df.y == 0).mean())
    if not (OUT / "chrono_meta.parquet").exists():
        text_meta(df.text.tolist(), n_process=3).to_parquet(OUT / "chrono_meta.parquet")
    from sentence_transformers import SentenceTransformer
    for m, name in {"leaf": "MongoDB/mdbr-leaf-ir", "mpnet": "sentence-transformers/all-mpnet-base-v2"}.items():
        p = OUT / f"chrono_{m}.npy"
        if not p.exists():
            np.save(p, SentenceTransformer(name, device="cpu").encode(df.text.tolist(), batch_size=64, show_progress_bar=False, normalize_embeddings=True))
        print(m, "done")
