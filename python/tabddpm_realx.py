"""Real high-dimensional covariates X (PBMC3k single-cell RNA-seq) and a TabDDPM generator fitted to them.

TabDDPM (Kotelnikov et al., ICML 2023) for purely numerical tables is: quantile-transform every column to a
Gaussian, then a Gaussian DDPM whose denoiser is an MLP with a timestep embedding, trained with the epsilon-MSE loss.
This module implements exactly that numerical branch (no categorical / multinomial part is needed here) so that it
scales to p ~ 10^4 columns on CPU. Deviations from the reference implementation: T = 200 cosine-schedule steps
instead of 1000 linear steps, and EMA weights are used for sampling.

Stages (python tabddpm_realx.py <stage>):
  prep      download PBMC3k, log-normalise, keep the p most variable genes, hold out 500 cells -> data/pbmc_p*.npz
  train     fit TabDDPM on the training cells
  sample    draw synthetic cells
  validate  real-vs-synthetic fidelity: marginals, correlations, two-sample classifier, memorisation (distance to closest record)
"""

import argparse
import json
import math
import os
import sys
import tarfile
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn
from scipy import io as sio
from sklearn.preprocessing import QuantileTransformer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "pbmc3k")
URL = "https://cf.10xgenomics.com/samples/cell/pbmc3k/pbmc3k_filtered_gene_bc_matrices.tar.gz"


def stage_prep(a):
    os.makedirs(DATA, exist_ok=True)
    tgz = os.path.join(DATA, "pbmc3k.tar.gz")
    if not os.path.exists(tgz):
        req = urllib.request.Request(URL, headers={"User-Agent": "curl/8.5.0"})
        open(tgz, "wb").write(urllib.request.urlopen(req).read())
    with tarfile.open(tgz) as t:
        t.extractall(DATA)
    d = os.path.join(DATA, "filtered_gene_bc_matrices", "hg19")
    counts = sio.mmread(os.path.join(d, "matrix.mtx")).T.tocsr().astype(np.float64)
    genes = np.array([l.split("\t")[1] for l in open(os.path.join(d, "genes.tsv")).read().strip().split("\n")])
    lib = np.asarray(counts.sum(1)).ravel()
    X = np.log1p(counts.multiply(1e4 / lib[:, None]).toarray())
    det = (X > 0).mean(0)
    X, genes, det = X[:, det >= 0.01], genes[det >= 0.01], det[det >= 0.01]
    order = np.argsort(-X.var(0))[: a.p]
    X, genes, det = X[:, order].astype(np.float32), genes[order], det[order]
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(X))
    hold, train = perm[: a.holdout], perm[a.holdout :]
    np.savez_compressed(os.path.join(DATA, f"pbmc_p{a.p}.npz"), X=X, genes=genes, det=det, train=train, hold=hold)
    print(
        f"cells={len(X)} genes={X.shape[1]} train={len(train)} hold={len(hold)} median detection={np.median(det):.2f}"
    )


def load(a):
    z = np.load(os.path.join(DATA, f"pbmc_p{a.p}.npz"), allow_pickle=True)
    return z["X"], z["train"], z["hold"], z["det"]


class Denoiser(nn.Module):
    def __init__(self, p, hidden=512, depth=3, tdim=128, dropout=0.1):
        super().__init__()
        self.tdim = tdim
        self.temb = nn.Sequential(nn.Linear(tdim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.inp = nn.Linear(p, hidden)
        blocks = []
        for _ in range(depth):
            blocks += [nn.SiLU(), nn.Linear(hidden, hidden), nn.Dropout(dropout)]
        self.body = nn.Sequential(*blocks)
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(hidden, p))

    def forward(self, x, t):
        half = self.tdim // 2
        f = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device) / half)
        e = t[:, None].float() * f[None]
        e = torch.cat([e.cos(), e.sin()], 1)
        h = self.inp(x) + self.temb(e)
        return self.out(self.body(h))


class GaussianDiffusion:
    def __init__(self, T=200, s=0.008):
        self.T = T
        u = torch.linspace(0, T, T + 1) / T
        f = torch.cos((u + s) / (1 + s) * math.pi / 2) ** 2
        ab = f / f[0]
        self.betas = torch.clip(1 - ab[1:] / ab[:-1], 1e-5, 0.999)
        self.alphas = 1 - self.betas
        self.ab = torch.cumprod(self.alphas, 0)

    def q_sample(self, x0, t, eps):
        ab = self.ab[t][:, None]
        return ab.sqrt() * x0 + (1 - ab).sqrt() * eps

    @torch.no_grad()
    def sample(self, model, n, p, bs=500, seed=0):
        g = torch.Generator().manual_seed(seed)
        out = []
        for i in range(0, n, bs):
            m = min(bs, n - i)
            x = torch.randn(m, p, generator=g)
            for t in reversed(range(self.T)):
                tt = torch.full((m,), t, dtype=torch.long)
                eps = model(x, tt)
                a, ab, b = self.alphas[t], self.ab[t], self.betas[t]
                mean = (x - b / (1 - ab).sqrt() * eps) / a.sqrt()
                if t > 0:
                    var = b * (1 - self.ab[t - 1]) / (1 - ab)
                    x = mean + var.sqrt() * torch.randn(m, p, generator=g)
                else:
                    x = mean
            out.append(x)
        return torch.cat(out).numpy()


def quantile_fit(Xtr, seed=0):
    rng = np.random.default_rng(seed)
    qt = QuantileTransformer(n_quantiles=min(1000, len(Xtr)), output_distribution="normal", subsample=10**9)
    Z = qt.fit_transform(Xtr + 1e-3 * Xtr.std(0, keepdims=True) * rng.standard_normal(Xtr.shape))
    return qt, Z.astype(np.float32)


def stage_train(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    X, train, hold, _ = load(a)
    qt, Z = quantile_fit(X[train])
    p = Z.shape[1]
    model = Denoiser(p, a.hidden, a.depth)
    ema = Denoiser(p, a.hidden, a.depth)
    ema.load_state_dict(model.state_dict())
    for q in ema.parameters():
        q.requires_grad_(False)
    diff = GaussianDiffusion(a.T)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    Zt = torch.from_numpy(Z)
    t0 = time.perf_counter()
    run = 0.0
    for step in range(1, a.steps + 1):
        idx = torch.randint(0, len(Zt), (a.batch,))
        x0 = Zt[idx]
        t = torch.randint(0, a.T, (a.batch,))
        eps = torch.randn_like(x0)
        loss = ((model(diff.q_sample(x0, t, eps), t) - eps) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            d = min(0.999, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(pm.detach(), alpha=1 - d)
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 100 == 0:
            print(f"step {step}/{a.steps} loss {run:.4f} {time.perf_counter() - t0:.0f}s", flush=True)
    torch.save({"ema": ema.state_dict(), "args": vars(a)}, os.path.join(DATA, f"tabddpm_p{a.p}.pt"))


def stage_sample(a):
    torch.set_num_threads(a.threads)
    X, train, hold, _ = load(a)
    qt, Z = quantile_fit(X[train])
    ck = torch.load(os.path.join(DATA, f"tabddpm_p{a.p}.pt"))
    model = Denoiser(Z.shape[1], a.hidden, a.depth)
    model.load_state_dict(ck["ema"])
    model.eval()
    t0 = time.perf_counter()
    S = GaussianDiffusion(a.T).sample(model, a.n_sample, Z.shape[1], seed=a.seed)
    S = qt.inverse_transform(np.clip(S, -5.2, 5.2)).astype(np.float32)
    np.save(os.path.join(DATA, f"tabddpm_samples_p{a.p}.npy"), S)
    print(f"sampled {S.shape} in {time.perf_counter() - t0:.0f}s")


def stage_validate(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    X, train, hold, _ = load(a)
    S = np.load(os.path.join(DATA, f"tabddpm_samples_p{a.p}.npy"))
    R, H = X[train], X[hold]
    rng = np.random.default_rng(0)
    res = {}
    res["mean_corr_real_vs_syn"] = float(np.corrcoef(R.mean(0), S.mean(0))[0, 1])
    res["sd_ratio_median"] = float(np.median(S.std(0) / (R.std(0) + 1e-9)))
    res["frac_zero_real"], res["frac_zero_syn"] = float((R == 0).mean()), float((S == 0).mean())
    j = rng.choice(X.shape[1], 600, replace=False)
    cr, cs, ch = (np.corrcoef(M[:, j].T) for M in (R, S, H))
    iu = np.triu_indices(len(j), 1)
    res["pairwise_corr_r(real_train,syn)"] = float(np.corrcoef(cr[iu], cs[iu])[0, 1])
    res["pairwise_corr_r(real_train,real_hold)"] = float(np.corrcoef(cr[iu], ch[iu])[0, 1])
    res["mean_abs_corr real/syn/hold"] = [float(np.abs(c[iu]).mean()) for c in (cr, cs, ch)]
    ev = lambda M: np.linalg.svd(M - M.mean(0), compute_uv=False) ** 2 / ((M - M.mean(0)) ** 2).sum()  # noqa: E731
    res["top5_spectrum_share real/syn"] = [float(ev(R)[:5].sum()), float(ev(S[: len(R)])[:5].sum())]
    n = min(len(H), len(S))
    D = np.vstack([H[:n], S[:n]])
    lab = np.r_[np.zeros(n), np.ones(n)]
    res["two_sample_auc(hold vs syn; 0.5 = indistinguishable)"] = float(
        cross_val_score(LogisticRegression(C=0.01, max_iter=300), D, lab, cv=5, scoring="roc_auc").mean()
    )
    D2 = np.vstack([H[: n // 2], R[: n // 2]])
    res["two_sample_auc(hold vs real_train; reference)"] = float(
        cross_val_score(
            LogisticRegression(C=0.01, max_iter=300),
            D2,
            np.r_[np.zeros(n // 2), np.ones(n // 2)],
            cv=5,
            scoring="roc_auc",
        ).mean()
    )
    dist = lambda A, B: np.sqrt(np.maximum((A**2).sum(1)[:, None] + (B**2).sum(1)[None] - 2 * A @ B.T, 0))  # noqa: E731
    res["median_dist_to_closest_train_record: syn / hold"] = [
        float(np.median(dist(S[:500], R).min(1))),
        float(np.median(dist(H[:500], R).min(1))),
    ]
    print(json.dumps(res, indent=2))
    json.dump(res, open(os.path.join(DATA, f"validation_p{a.p}.json"), "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "train", "sample", "validate"])
    ap.add_argument("--p", type=int, default=10000)
    ap.add_argument("--holdout", type=int, default=500)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--T", type=int, default=200)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--n_sample", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"prep": stage_prep, "train": stage_train, "sample": stage_sample, "validate": stage_validate}[a.stage](a)
