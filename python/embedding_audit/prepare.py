"""Download text tasks, compute spaCy meta-features and frozen sentence embeddings; cache to data/.

    python prepare.py --n 4000
Tasks: rotten_tomatoes (sentiment), emotion (negative emotion: sadness/anger/fear vs rest, the ModaSense target), cola (acceptability).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset

from text_meta import text_meta

TASKS = {
    "rotten_tomatoes": lambda: (load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train").to_pandas().rename(columns={"text": "text"}), lambda d: d.label.to_numpy()),
    "emotion": lambda: (load_dataset("dair-ai/emotion", split="train").to_pandas(), lambda d: d.label.isin([0, 3, 4]).astype(int).to_numpy()),
    "cola": lambda: (load_dataset("nyu-mll/glue", "cola", split="train").to_pandas().rename(columns={"sentence": "text"}), lambda d: d.label.to_numpy()),
}
MODELS = {"minilm": "sentence-transformers/all-MiniLM-L6-v2", "bge_small": "BAAI/bge-small-en-v1.5", "mpnet": "sentence-transformers/all-mpnet-base-v2"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--out", default="data")
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    from sentence_transformers import SentenceTransformer
    st = {m: SentenceTransformer(MODELS[m], device="cpu") for m in a.models}
    for t in a.tasks:
        df, yf = TASKS[t]()
        df = df.sample(min(a.n, len(df)), random_state=0).reset_index(drop=True)
        y = yf(df)
        texts = df.text.astype(str).tolist()
        pd.DataFrame(dict(text=texts, y=y)).to_parquet(out / f"{t}.parquet")
        if not (out / f"{t}_meta.parquet").exists():
            text_meta(texts, n_process=3).to_parquet(out / f"{t}_meta.parquet")
        for m, model in st.items():
            f = out / f"{t}_{m}.npy"
            if not f.exists():
                np.save(f, model.encode(texts, batch_size=64, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True))
        print(t, "done", y.mean())


if __name__ == "__main__":
    main()
