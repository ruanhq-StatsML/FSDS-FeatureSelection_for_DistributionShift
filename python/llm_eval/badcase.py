"""Bad-case analysis for an LLM-as-a-judge: where does the judge disagree with humans, how, and what to fix.

Input (any source): a DataFrame with columns
    prompt, resp_a, resp_b, judge ('A'|'B'|'tie'), human ('A'|'B')   [+ optional: group, human_split, hist (bool)]
A bad case is a human-decisive row where judge != human.  The report has five parts:
  1. bias tests    exact McNemar-type tests among bad cases: position (A/B), verbosity (longer), format (markdown)
  2. slices        shallow tree on input features discovered on one half, confirmed (Wilson CI, Fisher, BH) on the other half
  3. topics        TF-IDF + KMeans prompt clusters with error rate, CI, BH, top terms, examples
  4. triage        cross-fitted P(bad) (AUC, precision@20%) for ranking a human review queue
  5. audit         OOD-tilted IPW-PPI estimate of the judge error rate on a shifted pool (ood_eval.ood_audit)
Outputs: results/badcase/<task>/{report.md, bias.csv, slices.csv, topics.csv, badcases.jsonl[, sft_pairs.jsonl]}.

    python badcase.py --task arena --judge gpt-5.2
    python badcase.py --task mtbench --audit 80 --export
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CODE_RE = re.compile(r"```|\bdef \w+\(|\bfunction\b|#include|\bSELECT\b|\bimport \w+|\bclass \w+|=>|\w+\(\)", re.I)
REFUSE_RE = re.compile(r"\bI (can't|cannot|can not|won't)|\bI'm sorry\b|\bas an AI\b|\bI am unable\b", re.I)
LIST_RE = re.compile(r"(?m)^\s*([-*\u2022]|\d+[.)])\s")


# ---------------------------------------------------------------- loading
def _text(c) -> str:
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, dict):
        return _text(c.get("text") if c.get("text") is not None else c.get("content"))
    try:
        return " ".join(_text(x) for x in c)
    except TypeError:
        return str(c)


def _split_conv(conv):
    msgs = [(m["role"], _text(m["content"])) for m in conv]
    users = [t for r, t in msgs if r == "user"]
    asst = [t for r, t in msgs if r == "assistant"]
    return "\n".join(users)[:4000], (asst[-1] if asst else ""), len(users)


def load_arena(judge, root="data/arena"):
    from run_arena import CLAUDE, PAIRS, fetch

    rows = []
    for pair, other in PAIRS.items():
        name = f"{CLAUDE}_vs_{other}"
        d = pd.read_parquet(fetch(Path(root) / f"{name}.parquet", f"arena_subsets/{name}.parquet"))
        j = pd.read_json(fetch(Path(root) / f"{name}_{judge}.json", f"judge_results/{name}_{judge}.json"))[["id", "judge_pick"]]
        d = d.merge(j, on="id", validate="one_to_one")
        d = d[d.winner.isin(["model_a", "model_b"]) & d.judge_pick.isin(["A", "B"])].sort_values(["timestamp", "id"])
        for r in d.itertuples():
            p, ra, n = _split_conv(r.conversation_a)
            _, rb, _ = _split_conv(r.conversation_b)
            rows.append(dict(prompt=p, resp_a=ra, resp_b=rb, n_turns=n, judge=r.judge_pick, human="A" if r.winner == "model_a" else "B",
                             group=pair, is_code_flag=bool(r.is_code), lang=r.language, time=r.timestamp))
    df = pd.DataFrame(rows)
    df["is_hist"] = df.groupby("group").prompt.transform(lambda s: s.str.len().rank(pct=True)) < .5
    return df.reset_index(drop=True)


def load_mtbench(root="data/mtbench/data"):
    from ood_diag import load_mtbench as _ensure  # noqa: F401  (downloads the parquet files if missing)

    _ensure(root)
    h = pd.read_parquet(next(Path(root).glob("human-*.parquet")))
    g = pd.read_parquet(next(Path(root).glob("gpt4_pair-*.parquet")))
    key = ["question_id", "model_a", "model_b", "turn"]
    h = h[h.winner.isin(["model_a", "model_b"])].copy()
    h["votes_a"] = h.groupby(key).winner.transform(lambda s: (s == "model_a").mean())
    h["human_split"] = (h.votes_a > 0) & (h.votes_a < 1)
    m = h.merge(g[key + ["winner"]], on=key, suffixes=("_h", "_g"))
    jmap = {"model_a": "A", "model_b": "B"}
    m["judge"] = m.winner_g.map(jmap).fillna("tie")
    m["inconsistent"] = m.winner_g.eq("tie (inconsistent)")
    rows = []
    for r in m.itertuples():
        p, ra, n = _split_conv(r.conversation_a)
        _, rb, _ = _split_conv(r.conversation_b)
        qid = int(r.question_id)
        rows.append(dict(prompt=p, resp_a=ra, resp_b=rb, n_turns=int(r.turn), judge=r.judge, human="A" if r.winner_h == "model_a" else "B",
                         group=["writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"][(qid - 81) // 10],
                         human_split=bool(r.human_split), inconsistent=bool(r.inconsistent), qid=qid))
    df = pd.DataFrame(rows)
    df["is_hist"] = df.group.isin(["writing", "roleplay", "stem", "humanities"])
    return df


# ---------------------------------------------------------------- features
def featurize(df):
    la, lb = df.resp_a.str.len().to_numpy(float) + 1, df.resp_b.str.len().to_numpy(float) + 1
    md = lambda s: (s.str.count(LIST_RE) + s.str.count(r"\*\*|(?m)^#+ ")) / (s.str.len() + 1) * 1000
    mda, mdb = md(df.resp_a).to_numpy(), md(df.resp_b).to_numpy()
    pl = df.prompt.str.len().to_numpy(float)
    X = pd.DataFrame(dict(
        prompt_chars=pl,
        n_turns=df.get("n_turns", pd.Series(1, index=df.index)).to_numpy(float),
        len_ratio=np.maximum(la, lb) / np.minimum(la, lb),
        short_resp_chars=np.minimum(la, lb),
        long_resp_chars=np.maximum(la, lb),
        is_code=df.prompt.map(lambda s: bool(CODE_RE.search(s))).to_numpy(float),
        digit_frac=df.prompt.str.count(r"\d").to_numpy() / (pl + 1),
        nonascii_frac=df.prompt.map(lambda s: sum(ord(c) > 127 for c in s) / (len(s) + 1)).to_numpy(),
        md_gap=np.abs(mda - mdb),
        refusal=(df.resp_a.map(lambda s: bool(REFUSE_RE.search(s))) | df.resp_b.map(lambda s: bool(REFUSE_RE.search(s)))).to_numpy(float),
    ))
    if "group" in df and df.group.nunique() > 1:
        X = pd.concat([X, pd.get_dummies(df.group, prefix="grp").astype(float).reset_index(drop=True)], axis=1)
    beh = pd.DataFrame(dict(j_A=(df.judge == "A").astype(float), j_tie=(df.judge == "tie").astype(float),
                            j_longer=np.where(df.judge == "A", la > lb, np.where(df.judge == "B", lb > la, np.nan)),
                            j_more_md=np.where(df.judge == "A", mda > mdb, np.where(df.judge == "B", mdb > mda, np.nan))))
    return X, beh, dict(la=la, lb=lb, mda=mda, mdb=mdb)


# ---------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.empty_like(p)
    q[o] = np.minimum.accumulate((p[o] * len(p) / (np.arange(len(p)) + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def one_sided_fisher(k_in, n_in, k_out, n_out):
    return fisher_exact([[k_in, n_in - k_in], [k_out, n_out - k_out]], alternative="greater")[1]


# ---------------------------------------------------------------- 1. bias tests
def bias_tests(df, beh, aux, bad, position=True):
    """Among bad cases the judge picked X and the human the other side. Under no bias X is chosen 50/50 (exact McNemar)."""
    rows = []
    def add(name, informative, judge_picked_x, x_desc):
        n, k = int(informative.sum()), int(judge_picked_x[informative].sum())
        if n == 0:
            return
        lo, hi = wilson(k, n)
        rows.append(dict(bias=name, direction=x_desc, n_bad_informative=n, share_judge_picked_x=k / n, ci_lo=lo, ci_hi=hi,
                         p_exact=binomtest(k, n, .5).pvalue, net_flips_per_100_rows=100 * (2 * k - n) / len(df)))
    jp = df.judge.to_numpy()
    ratio = np.maximum(aux["la"], aux["lb"]) / np.minimum(aux["la"], aux["lb"])
    m = bad & np.isin(jp, ["A", "B"])
    if position:
        add("position", m, jp == "A", "judge picks A")
    add("verbosity (len ratio > 1.3)", m & (ratio > 1.3), beh.j_longer.fillna(0).to_numpy() == 1, "judge picks the longer")
    add("format (markdown gap > 2/1000 chars)", m & (np.abs(aux["mda"] - aux["mdb"]) > 2), beh.j_more_md.fillna(0).to_numpy() == 1, "judge picks the more formatted")
    out = pd.DataFrame(rows)
    if len(out):
        out["q_bh"] = bh(out.p_exact)
    return out


# ---------------------------------------------------------------- 2. slices
def _paths(tree, names):
    t = tree.tree_
    out = []
    def rec(node, conds):
        if node != 0:
            out.append(list(conds))
        if t.children_left[node] == -1:
            return
        f, th = t.feature[node], t.threshold[node]
        rec(t.children_left[node], conds + [(f, "<=", th)])
        rec(t.children_right[node], conds + [(f, ">", th)])
    rec(0, [])
    return out


def _mask(X, conds):
    m = np.ones(len(X), bool)
    for f, op, th in conds:
        m &= (X[:, f] <= th) if op == "<=" else (X[:, f] > th)
    return m


def _fmt(conds, names):
    return " & ".join(f"{names[f]} {op} {th:.3g}" for f, op, th in conds)


def slices(X, bad, seed=0, top_k=8, depth=3):
    """Discover on half D, confirm on half C. Reported rates are on C only; D rates show the winner's-curse shrinkage."""
    names = list(X.columns)
    A = X.to_numpy(float)
    D, C = train_test_split(np.arange(len(bad)), test_size=.5, stratify=bad, random_state=seed)
    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=max(10, int(.05 * len(D))), random_state=seed).fit(A[D], bad[D])
    base_D = bad[D].mean()
    cands = []
    for conds in _paths(tree, names):
        md = _mask(A[D], conds)
        n, k = md.sum(), bad[D][md].sum()
        if n >= max(15, .05 * len(D)) and k / n > base_D:
            cands.append(((k / n - base_D) / np.sqrt(base_D * (1 - base_D) / n), conds))
    cands.sort(key=lambda t: -t[0])
    rows, seen = [], set()
    for z, conds in cands:
        sig = tuple(_mask(A[D], conds).nonzero()[0][:50])
        if sig in seen:
            continue
        seen.add(sig)
        mc, md = _mask(A[C], conds), _mask(A[D], conds)
        n, k = int(mc.sum()), int(bad[C][mc].sum())
        if n == 0:
            continue
        lo, hi = wilson(k, n)
        n_out, k_out = len(C) - n, int(bad[C].sum() - k)
        rows.append(dict(rule=_fmt(conds, names), n_confirm=n, bad_rate_confirm=k / n, ci_lo=lo, ci_hi=hi, base_rate_confirm=bad[C].mean(),
                         lift=(k / n) / max(bad[C].mean(), 1e-9), bad_rate_discovery=bad[D][md].mean(),
                         p_fisher=one_sided_fisher(k, n, k_out, n_out)))
        if len(rows) == top_k:
            break
    out = pd.DataFrame(rows)
    if len(out):
        out["q_bh"] = bh(out.p_fisher)
    return out


# ---------------------------------------------------------------- 3. topics
def topics(df, bad, k=8, seed=0):
    vec = TfidfVectorizer(max_features=4000, min_df=3, sublinear_tf=True, token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
    T = vec.fit_transform(df.prompt)
    km = KMeans(k, n_init=5, random_state=seed).fit(T)
    terms = np.array(vec.get_feature_names_out())
    rows = []
    for c in range(k):
        m = km.labels_ == c
        n, kb = int(m.sum()), int(bad[m].sum())
        if n < 10:
            continue
        lo, hi = wilson(kb, n)
        ex = df.prompt[m & bad].str.replace(r"\s+", " ", regex=True).str.slice(0, 110).head(2).tolist()
        rows.append(dict(cluster=c, n=n, bad_rate=kb / n, ci_lo=lo, ci_hi=hi, base_rate=bad.mean(), lift=(kb / n) / max(bad.mean(), 1e-9),
                         p_fisher=one_sided_fisher(kb, n, int(bad.sum() - kb), len(bad) - n),
                         top_terms=", ".join(terms[np.argsort(-km.cluster_centers_[c])[:6]]), examples=" || ".join(ex)))
    out = pd.DataFrame(rows)
    if len(out):
        out["q_bh"] = bh(out.p_fisher)
        out = out.sort_values("lift", ascending=False)
    return out


# ---------------------------------------------------------------- 4. triage
def triage(X, beh, bad, seed=0):
    F = np.c_[X.to_numpy(float), beh.to_numpy(float)]
    clf = HistGradientBoostingClassifier(max_iter=120, learning_rate=.05, max_depth=3, random_state=seed)
    p = cross_val_predict(clf, F, bad, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    top = p >= np.quantile(p, .8)
    return p, dict(auc=roc_auc_score(bad, p), base_rate=bad.mean(), precision_top20=bad[top].mean(), recall_top20=bad[top].sum() / max(bad.sum(), 1))


# ---------------------------------------------------------------- 5. audit
def audit_demo(df, X, beh, bad, budget, reps=200, seed=0):
    """History = df.is_hist, pool = rest (a real shift). Estimate the pool's judge error rate from `budget` human audits."""
    from ood_eval.ood_audit import draw, estimate, plan

    h, P = df.is_hist.to_numpy(), ~df.is_hist.to_numpy()
    F = np.c_[X.to_numpy(float), beh.fillna(0).to_numpy(float)]
    y = bad.astype(float)
    pl = plan(F[h], np.zeros(h.sum()), y[h], F[P], np.zeros(P.sum()), budget, seed=seed)
    uni = pl.copy(); uni["pi"] = budget / len(pl)
    truth_all = y[P].mean(); top = pl.ood_rank.to_numpy() >= .8; truth_top = y[P][top].mean()
    acc = {k: dict(cover=[], width=[]) for k in ["tilt/all", "tilt/top20", "uniform/all", "uniform/top20"]}
    for r in range(reps):
        for nm, d in [("tilt", pl), ("uniform", uni)]:
            a = draw(d, seed=r)
            e = estimate(d, a, y[P])
            for g, tr in [("all", truth_all), ("top20", truth_top)]:
                v = e["all" if g == "all" else "top20_ood"]
                acc[f"{nm}/{g}"]["cover"].append(v["lo"] <= tr <= v["hi"]); acc[f"{nm}/{g}"]["width"].append(v["hi"] - v["lo"])
    rows = [dict(design=k, coverage=np.mean(v["cover"]), mean_ci_width=np.mean(v["width"])) for k, v in acc.items()]
    return pd.DataFrame(rows), dict(n_hist=int(h.sum()), n_pool=int(P.sum()), budget=budget, true_pool_rate=truth_all, true_top20_rate=truth_top,
                                    audit_share_top20_tilt=float(pl.pi[top].mean() / pl.pi.mean()))


# ---------------------------------------------------------------- driver
HINTS = {
    ("len_ratio", ">"): "长度差异大: judge prompt 加 length-controlled rubric, 训练/评测加 length-matched 对",
    ("len_ratio", "<="): "两回复长度差小, 无长度捷径(难分对): 补 close-pair 的 judge 样本, 用细粒度 rubric / 多次采样投票",
    ("long_resp_chars", ">"): "长回复: 分段/摘要后再判, 或加 chunked rubric",
    ("short_resp_chars", "<="): "有一方回复很短: 增加简短正确 vs 冗长回答的 judge 对比样本",
    ("is_code", ">"): "代码题: 用执行/单测或 reference-guided 判分, 不靠文字比较",
    ("digit_frac", ">"): "数学/数值题: 给 judge 参考答案或程序化校验",
    ("nonascii_frac", ">"): "非英语: 补多语言 judge 样本/rubric",
    ("md_gap", ">"): "格式差异大: rubric 里显式忽略 markdown 排版",
    ("md_gap", "<="): "格式接近: 差异在内容细节, 需要事实/推理核验",
    ("refusal", ">"): "拒答: 明确区分过度拒答与合理拒答的 rubric",
    ("n_turns", ">"): "多轮: 检查上下文截断, 加多轮 judge 样本",
}


def hints_for(rule):
    out = []
    for c in rule.split(" & "):
        f, op = c.split(" ")[:2]
        if (f, op) in HINTS:
            out.append(HINTS[(f, op)])
    return list(dict.fromkeys(out))[:2] or ["按 topic / 分组补 judge 的 few-shot 与 SFT 数据"]


def fmt_table(df, cols=None, floatfmt=3):
    if df is None or len(df) == 0:
        return "(none)\n"
    d = df[cols] if cols else df
    head = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    f = lambda v: f"{v:.{floatfmt}g}" if isinstance(v, (float, np.floating)) else str(v).replace("|", "/")
    return head + "\n".join("| " + " | ".join(f(v) for v in r) + " |" for r in d.itertuples(index=False)) + "\n"


def analyze(df, name, out, audit=0, export=False, seed=0, k_topics=8, position=True):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    n_all = len(df)
    df = df[df.human.isin(["A", "B"])].reset_index(drop=True)
    bad = (df.judge != df.human).to_numpy()
    X, beh, aux = featurize(df)
    L = [f"# Bad-case report: {name}\n", f"rows {len(df)} (human-decisive of {n_all}), judge error rate {bad.mean():.3f} "
         f"(95% CI {wilson(bad.sum(), len(bad))[0]:.3f}-{wilson(bad.sum(), len(bad))[1]:.3f}), bad cases {int(bad.sum())}\n"]
    if "judge" in df and (df.judge == "tie").any():
        L.append(f"judge abstains (tie / inconsistent) on {(df.judge == 'tie').mean():.3f} of rows; counted as bad\n")

    b = bias_tests(df, beh, aux, bad, position); b.to_csv(out / "bias.csv", index=False)
    flips = bad & (df.judge != "tie").to_numpy()
    L.append(f"flips (judge picked the other side) {flips.mean():.3f}, abstentions {(bad & ~flips).mean():.3f}\n")
    L += ["\n## 1. How the judge fails (bias tests among bad cases)\n", fmt_table(b)]
    if not position:
        L.append("\nPosition test omitted: A/B here is the dataset's model order, not the order shown to the judge (the pair judge is queried in both orders).\n")
    if "human_split" in df:
        hs = df.human_split.to_numpy(bool)
        k1, k0 = int(hs[bad].sum()), int(hs[~bad].sum())
        L.append(f"\nLabel noise: human voters disagree among themselves on {k1 / max(bad.sum(), 1):.3f} of bad cases vs {k0 / max((~bad).sum(), 1):.3f} of good cases "
                 f"(Fisher p={one_sided_fisher(k1, int(bad.sum()), k0, int((~bad).sum())):.3g}); these are noisy labels more than judge failures.\n")

    s = slices(X, bad, seed); s["fix_hint"] = s.rule.map(lambda r: "; ".join(hints_for(r))) if len(s) else []
    s.to_csv(out / "slices.csv", index=False)
    L += ["\n## 2. Where it fails (slices; rates on the held-out confirmation half)\n",
          fmt_table(s, ["rule", "n_confirm", "bad_rate_confirm", "ci_lo", "ci_hi", "lift", "bad_rate_discovery", "q_bh", "fix_hint"])]

    t = topics(df, bad, k_topics, seed); t.to_csv(out / "topics.csv", index=False)
    L += ["\n## 3. Which topics fail (prompt clusters)\n", fmt_table(t, ["cluster", "n", "bad_rate", "ci_lo", "ci_hi", "lift", "q_bh", "top_terms"]),
          "\nExamples of bad cases per cluster in `topics.csv` (column `examples`).\n"]

    p, tri = triage(X, beh, bad, seed)
    L += ["\n## 4. Triage: can we rank which judgements need human review?\n",
          f"cross-fitted AUC {tri['auc']:.3f}; top-20% by P(bad): precision {tri['precision_top20']:.3f} vs base {tri['base_rate']:.3f}, captures {tri['recall_top20']:.3f} of bad cases\n"]

    if audit and "is_hist" in df and df.is_hist.nunique() == 2:
        a, meta = audit_demo(df, X, beh, bad, audit, seed=seed)
        a.to_csv(out / "audit.csv", index=False)
        L += ["\n## 5. Estimating the judge error rate on the shifted pool from human audits (OOD-tilted IPW-PPI)\n",
              f"history {meta['n_hist']}, pool {meta['n_pool']}, budget {meta['budget']}; true pool error rate {meta['true_pool_rate']:.3f}, "
              f"true top-20% OOD error rate {meta['true_top20_rate']:.3f}; audit rate in top-20% OOD = {meta['audit_share_top20_tilt']:.2f}x average\n",
              fmt_table(a)]

    pr = np.round(p, 3)
    recs = df[bad].assign(p_bad=pr[bad])
    with open(out / "badcases.jsonl", "w") as f:
        for r in recs.sort_values("p_bad", ascending=False).itertuples():
            f.write(json.dumps(dict(group=r.group, judge=r.judge, human=r.human, p_bad=float(r.p_bad), prompt=r.prompt[:300],
                                    resp_a=r.resp_a[:200], resp_b=r.resp_b[:200]), ensure_ascii=False) + "\n")
    if export:
        with open(out / "sft_pairs.jsonl", "w") as f:
            for r in recs.itertuples():
                good, badr = (r.resp_a, r.resp_b) if r.human == "A" else (r.resp_b, r.resp_a)
                f.write(json.dumps(dict(prompt=r.prompt, chosen=good, rejected=badr, source=name), ensure_ascii=False) + "\n")
    (out / "report.md").write_text("".join(L))
    return dict(b=b, s=s, t=t, tri=tri)


def selftest(n=1500, seed=0):
    """Planted truth: the judge favours the longer answer (bias) and is worse on code prompts (slice); no position bias."""
    rng = np.random.default_rng(seed)
    code = rng.random(n) < .25
    la, lb = rng.integers(200, 2000, n), rng.integers(200, 2000, n)
    q = rng.normal(0, 1, n)
    human = np.where(q > 0, "A", "B")
    p_flip = np.where(code, .45, .15)
    judge = np.where(rng.random(n) < p_flip, np.where(human == "A", "B", "A"), human)
    longer_a = la > lb
    mis = judge != human
    judge = np.where(mis & (rng.random(n) < .5), np.where(longer_a, "A", "B"), judge)
    df = pd.DataFrame(dict(prompt=[("write def f(x): " if c else "tell me about: ") + "z" * int(k) for c, k in zip(code, rng.integers(5, 80, n))],
                           resp_a=[("a " * (l // 2)) for l in la], resp_b=[("b " * (l // 2)) for l in lb], judge=judge, human=human, n_turns=1))
    bad = (df.judge != df.human).to_numpy()
    X, beh, aux = featurize(df)
    b = bias_tests(df, beh, aux, bad); s = slices(X, bad)
    print(b[["bias", "share_judge_picked_x", "p_exact"]].to_string(index=False))
    print(s[["rule", "n_confirm", "bad_rate_confirm", "q_bh"]].head(3).to_string(index=False))
    ok = b.set_index("bias").loc["verbosity (len ratio > 1.3)", "p_exact"] < 1e-3 and b.set_index("bias").loc["position", "p_exact"] > .01 and "is_code" in s.rule.iloc[0]
    print("selftest", "PASS" if ok else "FAIL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["arena", "mtbench", "selftest"], default="arena")
    ap.add_argument("--judge", default="gpt-5.2")
    ap.add_argument("--out", default="results/badcase")
    ap.add_argument("--audit", type=int, default=0, help="human-audit budget for the section-5 demo")
    ap.add_argument("--export", action="store_true", help="write sft_pairs.jsonl (chosen/rejected from human labels)")
    ap.add_argument("--topics", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.task == "selftest":
        return selftest()
    if a.task == "arena":
        df, name = load_arena(a.judge), f"arena/{a.judge}"
    else:
        df, name = load_mtbench(), "mtbench/gpt4_pair"
    analyze(df, name, Path(a.out) / name.replace("/", "_"), a.audit, a.export, a.seed, a.topics, position=a.task == "arena")
    print((Path(a.out) / name.replace("/", "_") / "report.md").read_text())


if __name__ == "__main__":
    main()
