"""Build the LaTeX tables of the report from results/*.csv:  python tables.py > ../embedding_audit/report/heads_table.tex"""
import pandas as pd

R = "results/"
HEAD = {"linear": "linear", "nonlinear": "HistGB, PCA-30", "rf": "RF, PCA-30", "xgb": "XGB, PCA-30", "mlp": "MLP, PCA-30",
        "rf_full": "RF, full $Z$", "xgb_full": "XGB, full $Z$", "mlp_full": "MLP, full $Z$"}
MODEL = {"leaf": "Leaf", "mpnet": "mpnet", "minilm": "MiniLM"}


def load(files):
    return pd.concat([pd.read_csv(R + f) for f in files], ignore_index=True)


def cell(r, null=False):
    sig = r.lo > 0 or r.hi < 0
    mark = ("*" if sig else "") if null else ("" if r.lo > 0 else "$^\\dagger$")
    return f"{100 * r.rel:.1f}{mark}"


def table(d, digits, caption, label):
    out = ["\\begin{table}[H]\\centering\\small", "\\begin{tabular}{llccccccc}", "\\toprule",
           "embedding & head & $R(Z)$ & +spaCy & +VADER & +both & $R(Z\\!\\cup\\! M)$ & shuffled \\\\", "\\midrule"]
    for (m, h), g in d.groupby(["model", "head"], sort=False):
        v = g.set_index("view")
        out.append(f"{MODEL[m]} & {HEAD[h]} & {v.loc['Z', 'loss']:.{digits}f} & " + " & ".join(cell(v.loc[k]) for k in ["Z+spacy", "Z+vader", "Z+vader+spacy"]) + f" & {v.loc['Z+vader+spacy', 'loss']:.{digits}f} & " + cell(v.loc["Z+spacy_shuffled"], True) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}\\label{{{label}}}\\end{{table}}"]
    return "\n".join(out)


def e1_table(path="../embedding_audit/results_chrono/e1.csv"):
    """Meta-features as the response (ChronoBerg): held-out MSE of M_j ~ Z; baseline = variance of M_j on the test folds."""
    e = pd.read_csv(path)
    e = e.assign(lin=(1 - e.U_linear) * e.test_var, nl=(1 - e.U_nonlinear) * e.test_var)
    feats = ["char_len", "token_count", "avg_sent_len", "avg_dep_depth", "avg_dep_distance", "punct_ratio", "neg_ratio", "vader_neg", "polar_gap", "vader_compound", "hedge_ratio"]
    w = e[e.feature.isin(feats)].pivot(index="feature", columns="model", values=["test_var", "lin", "nl"]).reindex(feats)
    out = ["\\begin{table}[H]\\centering\\small", "\\begin{tabular}{lcccccc}", "\\toprule",
           " & \\multicolumn{3}{c}{Leaf} & \\multicolumn{3}{c}{mpnet} \\\\", "feature & base & linear & kernel & base & linear & kernel \\\\", "\\midrule"]
    for f in feats:
        r = w.loc[f]
        out.append(f"\\texttt{{{f.replace('_', chr(92) + '_')}}} & " + " & ".join(f"{r[(k, m)]:.2f}" for m in ["leaf", "mpnet"] for k in ["test_var", "lin", "nl"]) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\caption{Meta-features as the response, ChronoBerg: held-out MSE of $M_j$ regressed on the 768-d embedding (block-grouped 5-fold; $M_j$ rank-normalized). ``base'' is the MSE of the training-mean predictor (the test variance of $M_j$); ``linear'' is ridge and ``kernel'' an RBF kernel ridge, each with a per-target penalty.}\\label{tab:e1}\\end{table}"]
    return "\n".join(out)


if __name__ == "__main__":
    c = load(["chrono_leaf_linear.csv", "chrono_leaf_histgb.csv", "chrono_pca_registry.csv", "chrono_minilm_full.csv"])
    c = c.assign(o=c.model.map({"leaf": 0, "mpnet": 1, "minilm": 2}), h=c["head"].map(lambda x: list(HEAD).index(x))).sort_values(["o", "h"], kind="stable")
    print(table(c, 4, "ChronoBerg valence, block-grouped CV. Held-out MSE of $Z$ alone and relative MSE reduction (\\%) when adding each block. $^\\dagger$: 95\\% CI of the reduction includes 0. $R(Z\\!\\cup\\! M)$: MSE with VADER and spaCy together. ``shuffled'': row-permuted spaCy control, * if its CI excludes 0 (negative = the extra columns hurt). Linear and HistGB: 6 and 2 repeats; RF/XGB/MLP: 2 repeats.", "tab:heads_chrono"))
    print()
    e = load(["emotion_pca_registry.csv", "emotion_minilm_full.csv"])
    e = e[e.model == "minilm"]; e = e.assign(h=e["head"].map(lambda x: list(HEAD).index(x))).sort_values("h", kind="stable")
    print(table(e, 3, "emotion (negative affect vs.\\ rest), MiniLM, stratified 5-fold. Held-out logloss of $Z$ alone and relative logloss reduction (\\%). $^\\dagger$: 95\\% CI includes 0. Same layout as Table~\\ref{tab:heads_chrono}; the shuffled control is only meaningful relative to the spaCy column.", "tab:heads_emotion"))
    print()
    print(e1_table())
