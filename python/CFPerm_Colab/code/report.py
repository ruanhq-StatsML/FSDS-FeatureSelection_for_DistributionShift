"""Generate the editable English note and its PDF from the audited tables."""
from pathlib import Path
import argparse
import json
import subprocess
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent.parent
pa=argparse.ArgumentParser()
pa.add_argument("--stage",choices=["pilot","main"],required=True)
pa.add_argument("--out",type=Path)
args=pa.parse_args()
stage=args.stage
pilot=stage=="pilot"
folder=args.out or root/stage/"results"
read=lambda name:pd.read_csv(folder/name)
a=read("summary.csv").set_index("grid_id")
d=read("replicates.csv.gz")
w=read("wilson.csv").set_index(["grid_id","test"])
diag=read("diagnostics.csv")
z=read("design_check.csv")
info=json.loads((folder/"runtime.json").read_text())
R=int(a.R.iloc[0])
B=int(a.n_perm.iloc[0])
if args.out is None:
    assert info["complete"] and len(d)==info["valid_rows"]
ids=[0,3,11,15,23,35]
tex=(root/"code/report_template.tex").read_text()
def put(key,val):
    global tex
    tex=tex.replace("[["+key+"]]",str(val))
def pct(x):
    return f"{100*x:.1f}"+r"\%"
def lines(rows):
    return "\n".join(" & ".join(str(t) for t in row)+r" \\" for row in rows)
def interval(i):
    t=w.loc[(i,"SUMMAX")]
    return f"[{100*t.lo:.1f}, {100*t.hi:.1f}]"
def num(x):
    return f"{x:.3f}"

put("history",r"The original pilot used logistic propensity with an intercept, an $L_2$ penalty ($C=1$) and L-BFGS. The RF pilot uses the supplied classifier. Both use forest regressions." if pilot else r"The RF classifier uses the supplied registry. The native path accelerates regression forests and loss evaluation.")
put("R",R)
put("B",B)
put("L",B+1)
put("n",f"{len(d):,}")
put("assign",f"{len(d)*(B+1):,}")
put("stage",stage)
put("status","Implementation pilot" if pilot else "Full grid")
put("figure","pilot_figure.pdf" if pilot else "CFPerm_Strength.pdf")
put("context",rf"""The RF pilot tested equality of the joint distributions of $(X,Y)$. Under N0, \sm{{}} rejected in {int(w.loc[(0,"SUMMAX")].k)} of {R} datasets (95\% Wilson interval {interval(0)}\%). The pilot is too small to establish precise size control.""" if pilot else r"Each setting uses 500 independent datasets. N0 measures type I error and the other settings measure power. The table below uses $d=1$ or $v=2$.")
put("moment_note",rf"""For A1 the squared level accounts for {pct(a.loc[3].level_sq/a.loc[3].Q)} of mean $Q_0$. In A3, heterogeneity accounts for {pct(a.loc[11].H/a.loc[11].Q)}. For dense A4, SUM rejected in {pct(a.loc[15].SUM)} of datasets and MAX in {pct(a.loc[15].MAX)}. Aggregating across features helped in this setting.""")
put("moments",lines([[a.loc[i].setting]+[num(a.loc[i,t]) for t in ["level_sq","H","Q","Q_perm","level_error","centered_error","MSE"]] for i in ids]))
tbl=[]
for i in ids:
    h=d[d.grid_id==i]
    def med(k):return num(h[k].median())
    tbl.append([a.loc[i].setting]+[med(t) for t in ["e0_p50","e1_p50","psi0_sd","psi1_sd","S","M"]]+[pct(a.loc[i].rej_alter),pct(a.loc[i].rej_whole)])
put("diag",lines(tbl))
put("assoc",rf"""For B1 and B4 the true contrast is zero, so $Q_0=\mathrm{{MSE}}$ exactly. The two batches differ more in median propensity under B1. Its larger mean $Q_0$ mainly reflects the squared level ({a.loc[23].level_sq:.3f} versus {a.loc[35].level_sq:.3f}), while $H$ is similar ({a.loc[23].H:.3f} versus {a.loc[35].H:.3f}). The \sm{{}} rates are {pct(a.loc[23].SUMMAX)} and {pct(a.loc[35].SUMMAX)}. These associations alone cannot explain why the rejection rates differ.""" if pilot else rf"""For B1 and B4, $\tau=0$ implies $Q_0=\mathrm{{MSE}}$. At $d=1$ and $v=2$, the corresponding rejection rates are {pct(a.loc[23].SUMMAX)} and {pct(a.loc[35].SUMMAX)}. Nuisance summaries are descriptive.""")
if pilot:
    put("contrast","The main run adds four matched comparisons. A1/A2 contrasts level and scale. A3/A5 compares an existing with a new signal. B1/B2 and B4/B5 move the same mean or variance change from a predictive feature to a noise feature.")
else:
    put("contrast","At matched strengths the calibrated rates are " + ", ".join(f"{a.loc[i].setting}/{a.loc[j].setting} {pct(a.loc[i].SUMMAX)}/{pct(a.loc[j].SUMMAX)}" for i,j in [(3,7),(11,19),(23,27),(35,39)])+". These comparisons respectively change alignment with the baseline, the affected slope, the location of a mean shift and the location of a variance shift.")
put("seconds",f"{info['elapsed_seconds']:.1f}")
put("cpu",f"{info['cpu_seconds']/3600:.2f}")
put("workers",info["workers"])
put("processor",info["processor"])
put("runtime",r"The estimate on page 1 assumes the same cost per labeling. Preparation costs are spread over more permutations in the full run, and the additional 39 settings may have different costs." if pilot else "The elapsed time includes any pauses between restarts.")
put("refitcheck",r"Three direct registry refits agreed with the accelerated path to within $1.6\times10^{-15}$ in signed importance. The fitted moments matched exactly. See \fn{pilot/checks/registry_check.log}." if pilot else r"Validation covered every labeling, including the observed row.")
put("checks",rf"""Across {len(z):,} batch-specific checks of feature and noise moments, the largest absolute standardized deviations were {z.z_mean.abs().max():.2f} for means and {z.z_var.abs().max():.2f} for variances. No datasets were excluded.""")
put("minp",f"{d[['p_SUM','p_MAX','p_SUMMAX','p_Q']].min().min():g}")
put("size",f"{len(a)}")
put("foot","6" if pilot else "7")
if pilot:
    from compare import compare
    table,t=compare(folder)
    pairs=[[table[table.grid_id==i].set_index("version").loc[label] for label in ["Logistic","RF"]] for i in ids]
    put("brief",(root/"code/brief.tex").read_text())
    names=["No shift","Intercept",r"Slope on $X_1$","Dense slopes",r"Mean of $X_1$",r"Variance of $X_1$"]
    put("compare",lines([[u.setting,names[j],f"{u.MSE:.3f} / {v.MSE:.3f}"]+
                        [f"{int(u[k+'_k'])} / {int(v[k+'_k'])}" for k in ["SUM","MAX","SUMMAX","Q"]]
                        for j,(u,v) in enumerate(pairs)]))
    put("a1",int(pairs[1][1].SUMMAX_k))
    put("q1",int(pairs[1][1].Q_k))
    put("b1",f"{int(pairs[4][0].SUMMAX_k)}/20 and {int(pairs[4][1].SUMMAX_k)}/20")
    ci=read("pilot_intervals.csv")
    sub=ci[(ci.grid_id==23)&(ci.test=="SUMMAX")]
    put("b1ci"," and ".join(f"[{100*x.lo:.1f}, {100*x.hi:.1f}]"+r"\%" for x in sub.itertuples()))
    projected = t.projected_main_days.iloc[1]
    put("days",f"{projected:.1f}")
    put("rfmins",f"{t.wall_min.iloc[1]:.2f}")
    # The planning range is specific to this archived nine-worker run.
    local_pilot = info["workers"] == 9 and round(t.wall_min.iloc[1], 2) == 8.28
    put("budget", r"We recommend reserving \textbf{11--14 days} for the 45-setting RF experiment on nine CPU workers."
        if local_pilot else f"The RF pilot used {info['workers']} CPU workers.")
    log = root/"launch/runtime.json"
    startup = ""
    if log.exists() and local_pilot:
        snap = json.loads(log.read_text())
        if snap["stage"]=="main" and snap["valid_rows"]==9 and snap["failed_rows"]==0:
            startup = f"The first nine main datasets took {snap['elapsed_seconds']/60:.2f} minutes, consistent with this projection."
    put("startup",startup)
    put("launchref",", launch/runtime.json" if startup else "")
    change = t.wall_sec.iloc[1]/t.wall_sec.iloc[0]-1
    direction = "less" if change < 0 else "more"
    put("elapsed_comparison", f"The RF implementation used {pct(abs(change))} {direction} wall time.")
    put("times",lines([[x.version,x.datasets,x.failures,f"{x.wall_min:.2f} min",f"{x.cpu_hours:.2f}",f"{x.projected_main_days:.1f}"] for x in t.itertuples()]))
else:
    put("brief","")
appendix=""
if not pilot:
    for name,group in [("Conditional mean changes",range(21)),("Covariate changes",range(21,45))]:
        values=[]
        for i in group:
            row=a.loc[i]
            values.append([row.setting,"--" if i==0 else f"{row.strength:g}",f"{row.SNR1:.2f}",num(row.MSE)]+
                [pct(row[t]) for t in ["SUM","MAX","SUMMAX"]]+[interval(i),pct(row.Q_rate)])
        appendix+=r"""\newpage\heading{"""+name+r"""}
Each row uses 500 independent datasets with 999 shuffled assignments. The reference SNR is 1 throughout. N0 is the common null. The interval applies to calibrated SUM--MAX. $Q$ is a comparison only.
\smallskip
{\small\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}
\toprule
ID & $d$ or $v$ & SNR$_1$ & MSE & SUM & MAX & SM & CI (\%) & $Q$ \\
\midrule
"""+lines(values)+r"""
\bottomrule
\end{tabular*}}
\src{main/results/summary.csv, main/results/wilson.csv}
"""
put("appendix",appendix)
assert "[[" not in tex
name="CFPerm_Pilot" if pilot else "CFPerm_Main"
(folder/(name+".tex")).write_text(tex)
proc=subprocess.run(["pdflatex","-interaction=nonstopmode","-halt-on-error",name+".tex"],cwd=folder,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
if proc.returncode:
    print(proc.stdout.decode(errors="replace")[-1300:])
    raise SystemExit(proc.returncode)
print(folder/(name+".pdf"))
