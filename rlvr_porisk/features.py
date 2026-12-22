"""Prompt covariates X for FSDS: TF-IDF -> truncated SVD plus interpretable meta-features."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

META_NAMES = ["log_chars", "n_options", "log_mean_option_chars", "digit_frac", "code_frac"]


def _meta(item):
    text = item["text"]
    opts = [ln[3:] for ln in text.splitlines() if len(ln) > 2 and ln[1:3] == ". " and ln[0] in "ABCDE"]
    n = max(len(text), 1)
    return [
        np.log1p(len(text)),
        item["n_options"],
        np.log1p(np.mean([len(o) for o in opts]) if opts else 0.0),
        sum(c.isdigit() for c in text) / n,
        sum(c in "_/.()[]{}=<>`" for c in text) / n,
    ]


def meta_features(items):
    return np.asarray([_meta(it) for it in items], float)


class EmbeddingFeaturizer:
    """PCA of the frozen base model's last-token hidden state plus the meta-features."""

    def __init__(self, embed_fn, n_pca=16, seed=0):
        from sklearn.decomposition import PCA

        self.embed_fn = embed_fn
        self.n_pca = n_pca
        self.pca = PCA(n_components=n_pca, random_state=seed)

    def fit_transform_many(self, groups):
        H = [self.embed_fn(g) for g in groups]
        self.pca.fit(np.vstack(H))
        return [np.hstack([self.pca.transform(h), meta_features(g)]) for h, g in zip(H, groups)]

    @property
    def names(self):
        return [f"emb{i}" for i in range(self.n_pca)] + META_NAMES


class PromptFeaturizer:
    def __init__(self, n_svd=16, seed=0):
        self.n_svd = n_svd
        self.tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        self.svd = TruncatedSVD(n_components=n_svd, random_state=seed)

    def fit(self, items):
        self.svd.fit(self.tfidf.fit_transform([it["text"] for it in items]))
        return self

    def transform(self, items):
        Z = self.svd.transform(self.tfidf.transform([it["text"] for it in items]))
        M = np.asarray([_meta(it) for it in items], float)
        return np.hstack([Z, M])

    @property
    def names(self):
        return [f"svd{i}" for i in range(self.n_svd)] + META_NAMES
