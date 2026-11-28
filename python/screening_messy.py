"""Messy-DGP ablation of screening before FSDS: concept drift + covariate shift, one-factor-at-a-time around a centre cell.

DGP (make_messy): ten global factors plus block factors (block size 50, blocks are the prior information); heavy-tailed
(30%) and binary (20%) features; covariate shift in batch 1 (mean shift and variance inflation on a decoy set that has no
concept drift, and on 10% of the stable signals); stable dense signals (some nonlinear); nd concept-drift coordinates of
eight types (linear decay/emerge/reverse, |z|, z^2, sin 3z, band, products), a share `conc` of them in 3 active blocks;
t5 heteroskedastic errors with 2% outliers. Truth = concept-drift coordinates; decoys = covariate-shift-only features.
Methods: ours (SIS/CSIS/NIS/square/drift-aware/pooled unions), off-the-shelf (screening_methods.py: SIS, CSIS with PC or
observed-factor controls, DC-SIS, interaction pursuit, elastic net, ABESS, TPPIS, HSIC lasso), block-prior screens.
Usage: python3 screening_messy.py --axes pd cs --reps 5 --groups ours user dc enet --out ../results/screening_messy/run1
"""

import argparse, os, time, warnings
import numpy as np, pandas as pd
import screening_fsds as sf
import screening_methods as sm

warnings.filterwarnings("ignore")
CENTRE = dict(p=10000, n=1000, rho=0.5, pd=0.0025, ps=0.02, nl=0.5, cs=1.0, sd=1.0, conc=0.7, messy=1)
AXES = dict(
    p=[2000, 10000],
    n=[500, 1000, 2000, 4000],
    rho=[0.2, 0.5, 0.8, 0.95],
    pd=[0.001, 0.0025, 0.01, 0.04],
    ps=[0.0, 0.02, 0.1],
    nl=[0.0, 0.5, 1.0],
    cs=[0.0, 0.5, 1.0, 2.0],
    sd=[0.5, 1.0, 2.0],
    conc=[0.0, 0.7, 1.0],
    messy=[0, 1],
)
LIN = (0, 1, 2)


def make_messy(
    seed, n, p, rho=0.5, ps=0.02, sd=1.0, pd=0.0025, nl=0.5, conc=0.7, cs=1.0, messy=1, bs=50, nf=10, snr=0.15
):
    rng = np.random.default_rng(seed)
    nb, blk = p // bs, np.arange(p) // bs
    nd, sg = max(2, int(round(pd * p))), int(round(ps * p))
    wb = min(0.3, 0.6 * (1 - rho)) if messy else 0.0
    L = rng.normal(size=(p, nf))
    L /= np.linalg.norm(L, axis=1, keepdims=True)
    perm = rng.permutation(p)
    act_blocks = rng.choice(nb, size=3, replace=False)
    in_act = np.flatnonzero(np.isin(blk, act_blocks))
    ndc = min(int(round(conc * nd)), len(in_act))
    A = np.concatenate([rng.choice(in_act, ndc, replace=False)])
    rest = np.setdiff1d(np.arange(p), A)
    A = np.concatenate([A, rng.choice(rest, nd - ndc, replace=False)])
    rest = np.setdiff1d(np.arange(p), A)
    st = rng.choice(rest, sg, replace=False)
    other = np.setdiff1d(rest, st)
    CS = rng.choice(other, p // 10, replace=False) if messy and cs > 0 else np.empty(0, dtype=int)
    cs_st = st[: max(1, sg // 10)] if messy and cs > 0 and sg else np.empty(0, dtype=int)
    heavy = rng.choice(np.setdiff1d(np.arange(p), A), int(0.3 * p), replace=False) if messy else np.empty(0, dtype=int)
    disc = rng.choice(np.setdiff1d(np.arange(p), np.r_[A, heavy]), int(0.2 * p), replace=False) if messy else heavy
    Fs, X = [], []
    for t in (0, 1):
        F = rng.normal(size=(n, nf))
        if t == 1 and messy and cs > 0:
            F = F * (1 + 0.5 * cs)
            F[:, :3] += 0.7 * cs
        Z = np.sqrt(rho) * F @ L.T + np.sqrt(wb) * rng.normal(size=(n, nb))[:, blk]
        Z += np.sqrt(max(1 - rho - wb, 0.02)) * rng.normal(size=(n, p))
        if messy:
            Z[:, heavy] *= (1 / np.sqrt(rng.gamma(2.5, 1 / 2.5, size=(n, len(heavy)))) / np.sqrt(5 / 3)).astype(Z.dtype)
            Z[:, disc] = np.sign(Z[:, disc])
            if t == 1 and cs > 0:
                for ix in (CS, cs_st):
                    Z[:, ix] = Z[:, ix] * (1 + 0.5 * cs) + cs
        Fs.append(F)
        X.append(Z.astype(np.float32))
    typ = np.where(rng.random(nd) < nl, rng.integers(3, 8, size=nd), rng.integers(0, 3, size=nd))
    ii = np.flatnonzero(typ == 7)
    if len(ii) % 2:
        typ[ii[-1]] = 4
        ii = ii[:-1]
    terms = [([A[k]], int(typ[k])) for k in range(nd) if typ[k] != 7]
    terms += [([A[ii[k]], A[ii[k + 1]]], 7) for k in range(0, len(ii), 2)]

    def term(Z, ix, ty, t):
        z = Z[:, ix[0]].astype(float)
        return {
            0: z * (t == 0),
            1: z * (t == 1),
            2: z * (1 - 2 * t),
            3: np.abs(z) * (t == 0),
            4: (z**2 - 1) * (t == 1),
            5: np.sin(3 * z) * (1 - 2 * t),
            6: (np.abs(z) < 0.5) * (t == 1) * 1.0,
            7: z * Z[:, ix[1]].astype(float) * (t == 1) if len(ix) > 1 else z,
        }[ty]

    Xp = np.vstack(X)
    c = [np.sqrt(sd * len(ix) / nd / np.var(term(Xp, ix, ty, 1) - term(Xp, ix, ty, 0))) for ix, ty in terms]
    b = rng.normal(size=sg)
    nlst = rng.random(sg) < 0.2
    stab = lambda Z: np.where(nlst, np.tanh(2 * Z[:, st]), Z[:, st]) @ b if sg else np.zeros(len(Z))
    b *= np.sqrt(snr / np.var(stab(Xp))) if sg else 1.0
    y = []
    for t in (0, 1):
        f = stab(X[t].astype(float)) + sum(ck * term(X[t], ix, ty, t) for ck, (ix, ty) in zip(c, terms))
        if messy:
            eps = rng.standard_t(5, size=n) / np.sqrt(5 / 3) * np.exp(0.3 * Fs[t][:, 0])
            eps[rng.random(n) < 0.02] *= 5
        else:
            eps = rng.normal(size=n)
        y.append(f + eps)
    ltype = {int(A[k]): int(typ[k]) for k in range(nd)}
    Alin = np.array([a for a in A if ltype[int(a)] in LIN], dtype=int)
    info = dict(A=A, Alin=Alin, Anl=np.setdiff1d(A, Alin), CS=CS, ST=st, blk=blk, F=Fs, bs=bs)
    return X[0], y[0], X[1], y[1], info


def timed(f):
    t0 = time.perf_counter()
    r = f()
    return r, time.perf_counter() - t0


def combos(name, s0, s1, K, sec, out):
    U, D = np.maximum(s0, s1), np.abs(s0 - s1)
    out[name + "_union"] = (sf.union(s0, s1, K), sec)
    out[name + "_diff"] = (sf.fill(np.union1d(sf.top(U, K // 2), sf.top(D, K // 2)), U, U, K), sec)


def select_messy(X0, y0, X1, y1, info, K, groups, rng, hsic_cap=2000):
    p, bs, blk = X0.shape[1], info["bs"], info["blk"]
    Xs, ys = (X0, X1), (y0, y1)
    Q, tq = timed(lambda: [sf.core(X0), sf.core(X1)])
    out = {}
    sc = lambda kind, q: [sf.scan(X, y, qq, kind) for X, y, qq in zip(Xs, ys, q)]
    z = [np.zeros((len(y0), 0)), np.zeros((len(y1), 0))]
    sis, t1 = timed(lambda: sc("lin", z))
    cs, t2 = timed(lambda: sc("lin", Q))
    npx, t3 = timed(lambda: sc("np", Q))
    sq, t4 = timed(lambda: sc("sq", Q))

    def pooled():
        Xw = np.vstack([X0 - X0.mean(0), X1 - X1.mean(0)])
        Qp = np.zeros((len(Xw), Q[0].shape[1] * 2))
        Qp[: len(y0), : Q[0].shape[1]], Qp[len(y0) :, Q[0].shape[1] :] = Q[0], Q[1]
        return sf.scan(Xw, np.r_[y0 - y0.mean(), y1 - y1.mean()], Qp, "lin")[0]

    pool, t5 = timed(pooled)
    Gc = [cs[0][0], cs[1][0]]
    U, D, C = np.maximum(*Gc), np.abs(Gc[0] - Gc[1]), np.abs(cs[0][1] - cs[1][1])
    k3 = K // 3
    nlu = sf.fill(
        np.union1d(
            np.union1d(sf.union(*Gc, K // 3), sf.union(npx[0][0], npx[1][0], K // 3)),
            sf.union(sq[0][0], sq[1][0], K // 3),
        ),
        npx[0][0],
        npx[1][0],
        K,
    )
    out.update(
        {
            "sis_union": (sf.union(sis[0][0], sis[1][0], K), t1),
            "csis_pooled": (sf.top(pool, K), t5),
            "csis_union": (sf.union(*Gc, K), tq + t2),
            "drift_aware": (
                sf.fill(np.union1d(np.union1d(sf.top(U, k3), sf.top(D, k3)), sf.top(C, k3)), U, U, K),
                tq + t2,
            ),
            "csis_np_union": (np.union1d(sf.union(*Gc, K // 2), sf.union(npx[0][0], npx[1][0], K // 2)), tq + t2 + t3),
            "nl_union": (nlu, tq + t2 + t3 + t4),
        }
    )
    bsc = np.zeros(p // bs)
    for name, S in (("g_block", None), ("g_block_noisy", "noisy")):
        b_id = blk.copy()
        if S:
            w = rng.random(p) < 0.3
            b_id[w] = rng.integers(0, p // bs, size=w.sum())
        sc_b = np.array([np.sort(U[b_id == g])[-3:].sum() for g in range(p // bs)])
        top_b = np.argsort(-sc_b)[: max(1, K // (2 * bs))]
        keep = np.flatnonzero(np.isin(b_id, top_b))[: K // 2]
        out[name] = (sf.fill(keep, *Gc, K), tq + t2)
    if "user" in groups:
        Xf, yf = [X.astype(float) for X in Xs], [y.astype(float) for y in ys]
        for name, fn in (
            ("u_sis", lambda X, y, q, F: sm.sis(X, y)),
            ("u_csis_pc", lambda X, y, q, F: sm.csis(X, y, q)),
            ("u_csis_fac", lambda X, y, q, F: sm.csis(X, y, F)),
            ("u_ip", lambda X, y, q, F: sm.interaction_pursuit(X, y)),
        ):
            s, tt = timed(lambda: [fn(Xf[i], yf[i], Q[i], info["F"][i]) for i in (0, 1)])
            combos(name, s[0], s[1], K, tt + (tq if name == "u_csis_pc" else 0), out)
        for name, fn in (("u_tppis", sm.tppis_select), ("u_abess", sm.abess_select)):
            try:
                s, tt = timed(lambda: [np.asarray(fn(Xf[i], yf[i], K // 2)) for i in (0, 1)])
                out[name] = (np.union1d(s[0], s[1]), tt)
            except Exception as e:
                print("skip", name, repr(e)[:100], flush=True)
    if "dc" in groups:
        s, tt = timed(lambda: [sm.dc_sis(Xs[i].astype(float), ys[i].astype(float)) for i in (0, 1)])
        combos("u_dcsis", s[0], s[1], K, tt, out)
    if "enet" in groups:
        s, tt = timed(lambda: [sm.elastic_net(Xs[i].astype(float), ys[i].astype(float), K // 2) for i in (0, 1)])
        out["u_enet"] = (np.union1d(s[0], s[1]), tt)
    if "hsic" in groups and p <= hsic_cap or "hsic_all" in groups:
        s, tt = timed(lambda: [sm.hsic_select(Xs[i].astype(float), ys[i].astype(float), K // 2) for i in (0, 1)])
        out["u_hsic"] = (np.union1d(s[0], s[1]), tt)
    A = info["A"]
    out["oracle"] = (
        np.concatenate([A[:K], rng.choice(np.setdiff1d(np.arange(p), A), max(0, K - len(A)), replace=False)]),
        0.0,
    )
    out["random"] = (rng.choice(p, K, replace=False), 0.0)
    return out


def metrics(S, info, K, p):
    A, S = info["A"], np.asarray(S, dtype=int)
    hit = lambda T: np.isin(S, T).sum()
    nan = float("nan")
    return dict(
        size=len(S),
        recall=hit(A) / min(len(A), K),
        prec=hit(A) / max(len(S), 1),
        decoy=hit(info["CS"]) / max(len(S), 1) if len(info["CS"]) else nan,
        stable=hit(info["ST"]) / max(len(S), 1),
        rec_lin=hit(info["Alin"]) / len(info["Alin"]) if len(info["Alin"]) else nan,
        rec_nl=hit(info["Anl"]) / len(info["Anl"]) if len(info["Anl"]) else nan,
    )


FSDS_METHODS = (
    "sis_union",
    "csis_union",
    "drift_aware",
    "nl_union",
    "g_block",
    "u_dcsis_union",
    "u_tppis",
    "u_abess",
    "oracle",
)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--axes", nargs="+", default=["centre"], help="OFAT axes to run (centre = centre cell only)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--K", type=int, default=500)
    ap.add_argument("--groups", nargs="+", default=["user"], help="user dc enet hsic hsic_all (ours always on)")
    ap.add_argument("--fsds", type=int, default=0, help="reps with the FSDS stage per cell")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cells = {tuple(CENTRE.items())}
    for ax in a.axes:
        if ax != "centre":
            cells |= {tuple({**CENTRE, ax: v}.items()) for v in AXES[ax]}
    rows, frows = [], []
    for cell in sorted(cells, key=str):
        cfg = dict(cell)
        for rep in range(a.reps):
            X0, y0, X1, y1, info = make_messy(
                rep,
                cfg["n"],
                cfg["p"],
                cfg["rho"],
                cfg["ps"],
                cfg["sd"],
                cfg["pd"],
                cfg["nl"],
                cfg["conc"],
                cfg["cs"],
                cfg["messy"],
            )
            sel = select_messy(X0, y0, X1, y1, info, a.K, a.groups, np.random.default_rng(rep))
            for mth, (S, sec) in sel.items():
                rows.append(dict(**cfg, rep=rep, K=a.K, method=mth, sec=sec, **metrics(S, info, a.K, cfg["p"])))
            if rep < a.fsds:
                allj = info["A"]
                for mth in FSDS_METHODS + (("no_screen",) if cfg["p"] <= 10000 else ()):
                    if mth in sel or mth == "no_screen":
                        S = np.arange(cfg["p"]) if mth == "no_screen" else sel[mth][0]
                        frows.append(
                            dict(**cfg, rep=rep, method=mth, size=len(S), **sf.fsds(X0, y0, X1, y1, S, allj, rep))
                        )
        print(f"done {cfg} ({time.strftime('%H:%M:%S')})", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "screen.csv"), index=False)
        if frows:
            pd.DataFrame(frows).to_csv(os.path.join(a.out, "fsds.csv"), index=False)
