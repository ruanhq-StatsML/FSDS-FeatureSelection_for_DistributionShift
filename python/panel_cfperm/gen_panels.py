"""Train a time-series generator on source windows and draw synthetic panels X: [n_draws, n_seq, T, p].

--gen timevae | timegan | fflows   synthcity  (run in an env with synthcity)
--gen resample                     no model: draw source windows as the panel (real-structure reference)
--gen var1                         VAR(1) reference (numpy only)
--gen sdv_par                      sdv PARSynthesizer (run in an env with sdv)
--gen tsgm_vae | tsgm_timegan      tsgm       (run in an env with tsgm + tensorflow)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd


def _std(P):
    mu, sd = P.reshape(-1, P.shape[-1]).mean(0), P.reshape(-1, P.shape[-1]).std(0)
    return (P - mu) / np.where(sd > 1e-8, sd, 1.0)


def _fit_len(a, T):
    """Generated sequences can be shorter than T: edge-pad / truncate."""
    return a[:T] if len(a) >= T else np.vstack([a, np.repeat(a[-1:], T - len(a), axis=0)])


def synthcity_gen(name, W, n_seq, n_draws, n_iter, seed):
    from synthcity.plugins import Plugins
    from synthcity.plugins.core.dataloader import TimeSeriesDataLoader

    M, T, p = W.shape
    cols = [f"f{j}" for j in range(p)]
    loader = TimeSeriesDataLoader(
        temporal_data=[pd.DataFrame(W[m], columns=cols) for m in range(M)],
        observation_times=[np.arange(T).astype(float) for _ in range(M)],
        static_data=pd.DataFrame({"s": np.zeros(M)}),
        outcome=pd.DataFrame({"o": np.zeros(M)}),
    )
    kw = dict(n_iter=n_iter, random_state=seed, n_iter_print=max(n_iter // 5, 1))
    model = Plugins().get(name, **kw)
    model.fit(loader)
    out = []
    for d in range(n_draws):
        s = model.generate(count=n_seq, random_state=seed + d)
        _, temporal, obs, _ = s.unpack(as_numpy=False, pad=True)
        arr = np.stack([_fit_len(np.asarray(df[cols])[np.argsort(np.asarray(o, float))], T)
                        for df, o in zip(temporal, obs)])
        out.append(arr)
    return np.stack(out)


def sdv_par_gen(W, n_seq, n_draws, epochs, seed):
    from sdv.metadata import Metadata
    from sdv.sequential import PARSynthesizer

    M, T, p = W.shape
    cols = [f"f{j}" for j in range(p)]
    df = pd.DataFrame(W.reshape(M * T, p), columns=cols)
    df["sid"] = np.repeat(np.arange(M).astype(str), T)
    df["t"] = np.tile(np.arange(T), M)
    md = Metadata()
    md.add_table("panel")
    md.add_column("sid", "panel", sdtype="id")
    md.add_column("t", "panel", sdtype="numerical")
    for c in cols:
        md.add_column(c, "panel", sdtype="numerical")
    md.set_sequence_key("sid", "panel")
    md.set_sequence_index("t", "panel")
    np.random.seed(seed)
    syn = PARSynthesizer(md, epochs=epochs, context_columns=[], cuda=False, verbose=False)
    syn.fit({"panel": df})
    out = []
    for _ in range(n_draws):
        s = syn.sample_sequences(num_sequences=n_seq, sequence_length=T)
        s = s["panel"] if isinstance(s, dict) else s
        out.append(np.stack([g.sort_values("t")[cols].to_numpy(float) for _, g in s.groupby("sid", sort=False)]))
    return np.stack(out)


def tsgm_gen(kind, W, n_seq, n_draws, epochs, seed, beta=1.0):
    import tensorflow as tf
    import tsgm

    tf.random.set_seed(seed)
    M, T, p = W.shape
    if kind == "tsgm_vae":
        arch = tsgm.models.architectures.zoo["vae_conv5"](T, p, 16)
        enc, dec = arch.encoder, arch.decoder
        vae = tsgm.models.cvae.BetaVAE(enc, dec, beta=beta)
        vae.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
        vae.fit(W.astype("float32"), epochs=epochs, batch_size=32, verbose=0)
        return np.stack([np.asarray(vae.generate(n_seq)) for _ in range(n_draws)])
    gan = tsgm.models.timeGAN.TimeGAN(seq_len=T, module="gru", hidden_dim=24, n_features=p, n_layers=2, batch_size=32, gamma=1.0)
    gan.compile()
    gan.fit(W.astype("float32"), epochs=epochs, verbose=0)
    return np.stack([np.asarray(gan.generate(n_seq)) for _ in range(n_draws)])


def var1_gen(W, n_seq, n_draws, seed):
    """Classical reference: Gaussian VAR(1) fitted by least squares on the source windows."""
    rng = np.random.default_rng(seed)
    M, T, p = W.shape
    mu = W.reshape(-1, p).mean(0)
    A_, B_ = (W[:, :-1] - mu).reshape(-1, p), (W[:, 1:] - mu).reshape(-1, p)
    Phi = np.linalg.lstsq(A_, B_, rcond=None)[0]
    L = np.linalg.cholesky(np.cov((B_ - A_ @ Phi).T) + 1e-9 * np.eye(p))
    out = np.zeros((n_draws, n_seq, T, p))
    out[:, :, 0] = mu + rng.standard_normal((n_draws, n_seq, p)) @ np.linalg.cholesky(np.cov(W.reshape(-1, p).T)).T
    for t in range(1, T):
        out[:, :, t] = mu + (out[:, :, t - 1] - mu) @ Phi + rng.standard_normal((n_draws, n_seq, p)) @ L.T
    return out


def fidelity(src, P):
    """Lag-1 autocorrelation, mean |off-diagonal corr| and per-sequence-mean spread vs. the source windows."""
    def ac1(A):
        a, b = A[:, :-1] - A.mean((0, 1)), A[:, 1:] - A.mean((0, 1))
        return float(((a * b).mean((0, 1)) / np.maximum(A.var((0, 1)), 1e-12)).mean())

    def cor(A):
        C = np.atleast_2d(np.corrcoef(A.reshape(-1, A.shape[-1]).T))
        return float(np.nanmean(np.abs(C[~np.eye(len(C), dtype=bool)]))) if len(C) > 1 else float('nan')

    return dict(ac1_src=ac1(src), ac1_syn=ac1(P[0]), corr_src=cor(src), corr_syn=cor(P[0]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_seq", type=int, default=12)
    ap.add_argument("--n_draws", type=int, default=6)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_windows", type=int, default=0)
    ap.add_argument("--beta", type=float, default=1.0)
    a = ap.parse_args()
    src = np.load(a.source)
    W = src["windows"].astype(float)
    if a.max_windows:
        W = W[np.linspace(0, len(W) - 1, a.max_windows).astype(int)]
    t0 = time.time()
    if a.gen in ("timevae", "timegan", "fflows"):
        P = synthcity_gen(a.gen, W, a.n_seq, a.n_draws, a.iters, a.seed)
    elif a.gen == "resample":
        rng = np.random.default_rng(a.seed)
        P = np.stack([W[rng.choice(len(W), a.n_seq, replace=False)] for _ in range(a.n_draws)])
    elif a.gen == "var1":
        P = var1_gen(W, a.n_seq, a.n_draws, a.seed)
    elif a.gen == "sdv_par":
        P = sdv_par_gen(W, a.n_seq, a.n_draws, a.iters, a.seed)
    elif a.gen.startswith("tsgm_"):
        P = tsgm_gen(a.gen, W, a.n_seq, a.n_draws, a.iters, a.seed, a.beta)
    else:
        raise SystemExit(f"unknown generator {a.gen}")
    P = np.stack([_std(x) for x in P])
    print("fidelity", {k: round(v, 3) for k, v in fidelity(W, P).items()})
    print(a.gen, "panels", P.shape, f"{time.time() - t0:.0f}s", "finite", np.isfinite(P).all())
    np.savez(a.out, X=P.astype(np.float32), cols=src["cols"], gen=a.gen)
