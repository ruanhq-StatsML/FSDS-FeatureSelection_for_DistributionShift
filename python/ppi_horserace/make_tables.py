"""results/*.csv -> tables_*.tex (included by writeup.tex)."""
import pandas as pd
R = "results/"; T = ["chrono_time", "emotion_length", "arena_time", "arena_prompt_len"]
d = pd.concat([pd.read_csv(f"{R}{t}.csv") for t in T]); d["cell"] = d.task + d.budget.astype(int).astype(str)
cells = d[["task", "budget"]].drop_duplicates().itertuples(index=False); cells = [(a, int(b)) for a, b in cells]
order = list(dict.fromkeys(d.strategy)); order.insert(order.index("PPI++") + 1, order.pop(order.index("MultiPPI")))
tex = lambda s: s.replace("_", r"\_")
head = " & ".join([r"\multicolumn{2}{c}{chrono}", r"\multicolumn{2}{c}{emotion}", r"\multicolumn{2}{c}{arena-time}", r"\multicolumn{2}{c}{arena-len}"])

def full(col, caption, label, fmt="%.2f"):
    p = d.pivot_table(index="strategy", columns=["task", "budget"], values=col, sort=False).reindex(order)[[(a, b) for a, b in cells]]
    out = [r"\begin{table}[ht]\centering\small", rf"\caption{{{caption}}}\label{{{label}}}", r"\begin{tabular}{l" + "rr" * 4 + "}", r"\toprule",
           "strategy & " + head + r" \\", r"budget $B$ & " + " & ".join(str(b) for _, b in cells) + r" \\", r"\midrule"]
    for s, r in p.iterrows():
        out.append(tex(s) + " & " + " & ".join("--" if pd.isna(v) else fmt % v for v in r) + r" \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

def summary():
    g = d.assign(grp=d.task.map(lambda t: "text" if t in T[:2] else "arena")).groupby(["strategy", "grp"])[["rel_width", "rel_top20_width"]].mean().unstack().reindex(order)
    out = [r"\begin{table}[ht]\centering\small", r"\caption{Mean relative CI width over the budget cells of each group (text: 4 cells, arena: 4 cells), overall and for the top-20\% OOD subgroup, and the audit-count saving $1-w^2$ on the text tasks implied by $\text{width}\propto n^{-1/2}$.}\label{tab:summary}",
           r"\begin{tabular}{lrrrrr}", r"\toprule", r"& \multicolumn{2}{c}{overall} & \multicolumn{2}{c}{top-20\% OOD} & \\", r"strategy & text & arena & text & arena & text saving \\", r"\midrule"]
    for s, r in g.iterrows():
        w = r[("rel_width", "text")]; sv = "--" if pd.isna(w) else r"%.0f\%%" % (100 * (1 - w ** 2))
        v = [r[("rel_width", "text")], r[("rel_width", "arena")], r[("rel_top20_width", "text")], r[("rel_top20_width", "arena")]]
        out.append(tex(s) + " & " + " & ".join("--" if pd.isna(x) else "%.2f" % x for x in v) + f" & {sv} " + r"\\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

def coverage():
    c = d.groupby("strategy")[["coverage", "top20_coverage"]].mean().reindex(order)
    out = [r"\begin{table}[ht]\centering\small", r"\caption{Coverage of nominal 95\% intervals, mean over the 8 cells (Monte Carlo s.e.\ of one cell $\approx 0.015$).}\label{tab:cov}",
           r"\begin{tabular}{lrr}", r"\toprule", r"strategy & overall & top-20\% OOD \\", r"\midrule"]
    for s, r in c.iterrows():
        out.append(tex(s) + " & %.3f & %.3f" % (r.coverage, r.top20_coverage) + r" \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

def oracle():
    o = pd.read_csv(R + "theory_check.csv"); o["gap"] = (o.simulated - o.predicted).abs(); o["grp"] = o.task.map(lambda t: "text" if t in T[:2] else "arena")
    g = o.groupby(["strategy", "grp"], sort=False).agg(pred=("predicted", "mean"), sim=("simulated", "mean")).unstack().reindex(order).dropna(how="all")
    mx = o.groupby("strategy").gap.max()
    out = [r"\begin{table}[ht]\centering\small", rf"\caption{{Oracle (closed-form design variance on the full pool) versus simulated relative width, mean over the cells of each group; last column is the largest absolute gap in any cell (overall mean $|$gap$|$ = {o.gap.mean():.3f}, max {o.gap.max():.3f}).}}\label{{tab:oracle}}",
           r"\begin{tabular}{lrrrrr}", r"\toprule", r"& \multicolumn{2}{c}{text} & \multicolumn{2}{c}{arena} & \\", r"strategy & oracle & simulated & oracle & simulated & max $|$gap$|$ \\", r"\midrule"]
    for s, r in g.iterrows():
        v = [r[("pred", "text")], r[("sim", "text")], r[("pred", "arena")], r[("sim", "arena")]]
        out.append(tex(s) + " & " + " & ".join("--" if pd.isna(x) else "%.3f" % x for x in v) + " & %.3f" % mx[s] + r" \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

for name, t in {"summary": summary(), "width": full("rel_width", "CI width relative to Human-only (200 audit draws per cell).", "tab:width"),
                "top": full("rel_top20_width", "Width of the interval for the top-20\\% OOD subgroup relative to Human-only.", "tab:top"), "cov": coverage(), "oracle": oracle()}.items():
    open(f"tables_{name}.tex", "w").write(t)
