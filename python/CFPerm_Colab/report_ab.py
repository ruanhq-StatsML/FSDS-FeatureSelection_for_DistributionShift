"""Write the consolidated A/B PDF, power plots, and protocol tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

PROTOCOL = ("SUM", "MAX", "SUMMAX", "Q")
ALL_TESTS = ("SIGNED_SUM",) + PROTOCOL
COLORS = {
    "SIGNED_SUM": "#1f4e79",
    "SUM": "#c45911",
    "MAX": "#548235",
    "SUMMAX": "#7030a0",
    "Q": "#833c0c",
}


def strength_label(row):
    if row.setting == "N0" or pd.isna(row.strength):
        return "None"
    key = "v" if row.setting in ("B4", "B5", "B6") else "delta"
    return f"{key} = {row.strength:g}"


def rate_column(test):
    return "Q_rate" if test == "Q" else test


def rate_cell(summary, i, test):
    row = summary.loc[i]
    return f"{row[rate_column(test)]:.3f} [{row[f'{test}_lo']:.3f}, {row[f'{test}_hi']:.3f}]"


def wrap_lines(lines, width):
    wrapped = []
    for line in lines:
        words = str(line).split()
        if not words:
            wrapped.append("")
            continue
        current = words[0]
        for word in words[1:]:
            if len(current) + 1 + len(word) <= width:
                current += " " + word
            else:
                wrapped.append(current)
                current = word
        wrapped.append(current)
    return wrapped


def add_text_page(pdf, title, lines, fontsize=9):
    width = 108 if fontsize >= 9 else 118
    lines = wrap_lines(lines, width)
    step = 0.030 if fontsize >= 9 else 0.026
    fig = plt.figure(figsize=(11.0, 8.5))
    fig.text(0.06, 0.95, title, fontsize=14, weight="bold", va="top")
    y = 0.90
    for line in lines:
        if y < 0.06:
            pdf.savefig(fig)
            plt.close(fig)
            fig = plt.figure(figsize=(11.0, 8.5))
            fig.text(0.06, 0.95, title + " (continued)", fontsize=14, weight="bold", va="top")
            y = 0.90
        fig.text(0.06, y, line, fontsize=fontsize, va="top", family="DejaVu Sans")
        y -= step
    pdf.savefig(fig)
    plt.close(fig)


def add_table_page(pdf, title, frame, columns, rows_per_page=16):
    frame = frame.reset_index(drop=True)
    for start in range(0, len(frame), rows_per_page):
        chunk = frame.iloc[start:start + rows_per_page]
        fig, ax = plt.subplots(figsize=(11.0, 8.5))
        ax.axis("off")
        suffix = "" if start == 0 else " (continued)"
        ax.set_title(title + suffix, loc="left", fontsize=13, pad=12)
        show = chunk[columns].copy()
        table = ax.table(cellText=show.values, colLabels=show.columns, loc="upper center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1, 1.25)
        pdf.savefig(fig)
        plt.close(fig)


def plot_block(summary, names, xlabel, path):
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 7.2), sharey=True)
    axes = axes.ravel()
    for ax, name in zip(axes, names):
        g = summary[summary.setting == name].sort_values("strength")
        x = g.strength.to_numpy(float)
        for test in ALL_TESTS:
            ax.plot(x, g[rate_column(test)], marker="o", label=test, color=COLORS[test])
        ax.axhline(0.05, color="0.4", ls="--", lw=1)
        ax.set_title(name)
        ax.set_xlabel(xlabel)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.3)
    for ax in axes[len(names):]:
        ax.axis("off")
    axes[0].set_ylabel("rejection rate")
    axes[0].legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path)
    return fig


def diagnostic_table(summary, diag):
    rows = []
    for i, row in summary.iterrows():
        item = dict(Setting=row.setting, Strength=strength_label(row))
        for col, label in (
            ("e0_p50", "e0_p50"), ("e1_p50", "e1_p50"),
            ("e0_clip", "e0_clip"), ("e1_clip", "e1_clip"),
            ("psi0_sd", "psi0_sd"), ("psi1_sd", "psi1_sd"),
            ("MSE", "MSE"), ("Q", "Q"), ("S", "S"), ("M", "M"),
        ):
            item[label] = f"{median_lookup(diag, int(i), col):.3f}"
        rows.append(item)
    return pd.DataFrame(rows)


def runtime_stats(tables, runtime):
    path = Path(tables) / "replicates.csv.gz"
    if not path.exists():
        return None
    cpu = pd.read_csv(path, usecols=["cpu_seconds"])["cpu_seconds"]
    return dict(
        n=int(cpu.size),
        mean=float(cpu.mean()),
        median=float(cpu.median()),
        p25=float(cpu.quantile(0.25)),
        p75=float(cpu.quantile(0.75)),
        hours=float(runtime["cpu_hours"]),
    )


def runtime_line(tables, runtime):
    stats = runtime_stats(tables, runtime)
    if stats is None:
        return "Per-dataset CPU time is stored in each checkpoint and in replicates.csv.gz."
    return (
        f"Per-dataset CPU time is stored in each checkpoint and in replicates.csv.gz. "
        f"Median {stats['median']:.0f} s, mean {stats['mean']:.0f} s, about {stats['mean']/1000:.2f} s per labeling."
    )


def runtime_notes(tables, runtime):
    stats = runtime_stats(tables, runtime)
    lines = [
        "Each checkpoint stores start, end, and cpu_seconds for that dataset. replicates.csv.gz keeps cpu_seconds.",
        "runtime.json sums those CPU seconds. statistics.csv.gz stores S, M, Q, the signed sum, and the rank quantities. It does not store runtime.",
    ]
    if stats is None:
        lines.append(f"Recorded CPU time: {runtime['cpu_hours']:.2f} hours across {runtime['valid']} datasets.")
        return lines
    lines.extend([
        f"Valid datasets: {stats['n']}. Total CPU time: {stats['hours']:.2f} hours.",
        f"CPU seconds per dataset: median {stats['median']:.1f}, mean {stats['mean']:.1f}, "
        f"interquartile range {stats['p25']:.1f} to {stats['p75']:.1f}.",
        f"That mean is about {stats['mean']/1000:.2f} seconds per labeling, counting the observed fit and the 999 shuffled fits.",
        "The native regression path was used for this p = 20 grid. These times are CPU seconds, not the wall time of the parallel machines.",
    ])
    return lines


def median_lookup(diag, i, col):
    hit = diag[(diag.grid_id == i) & (diag["quantile"] == 0.5)]
    return float(hit[col].iloc[0]) if len(hit) else np.nan


def feature_median(features, i, name, col="V"):
    if features is None or features.empty:
        return np.nan
    hit = features[(features.grid_id == i) & (features.feature == name) & (features["quantile"] == 0.5)]
    return float(hit[col].iloc[0]) if len(hit) else np.nan


def discussion(summary, diag, features=None):
    def rate(i, test):
        return float(summary.loc[i, rate_column(test)])

    def med(i, col):
        return median_lookup(diag, i, col)

    lines = [
        "This grid uses p = 20 and n0 = n1 = 500. It does not measure the same tests at p = 500.",
        f"N0 rejection rates are SUM {rate(0,'SUM'):.3f}, MAX {rate(0,'MAX'):.3f}, "
        f"SUM-MAX {rate(0,'SUMMAX'):.3f}, and Q {rate(0,'Q'):.3f}. "
        "Each 95% Wilson interval contains 0.05. With 500 null replicates, the Monte Carlo SE of a true 0.05 test is about 0.01.",
        "Experiment A changes only the conditional mean. A1 is a constant shift, so the true CATE has no feature-specific signal. "
        f"At delta = 1, the Q rejection rate is {rate(3,'Q'):.3f}, while SUM, MAX, and SUM-MAX are "
        f"{rate(3,'SUM'):.3f}, {rate(3,'MAX'):.3f}, and {rate(3,'SUMMAX'):.3f}. "
        f"At delta = 2 those three VIMP rates are {rate(4,'SUM'):.3f}, {rate(4,'MAX'):.3f}, and {rate(4,'SUMMAX'):.3f}, and Q is {rate(4,'Q'):.3f}. "
        f"The median observed S and M stay at {med(3,'S'):.3f} and {med(3,'M'):.3f}, the same scale as N0 "
        f"({med(0,'S'):.3f} and {med(0,'M'):.3f}), while median Q rises from {med(0,'Q'):.3f} to {med(3,'Q'):.3f}. "
        f"Median signed importance on X1 is {feature_median(features, 3, 'V_1'):.3f}, close to the N0 median "
        f"{feature_median(features, 0, 'V_1'):.3f}. Q sees the level shift. The importance tests do not, "
        "and at delta = 2 their rejection rates fall to 0.",
        f"A2, A3, and A5 are near rejection rate 1 for every protocol test at delta = 1. "
        f"A2 changes the slope along the original signal. At delta = 0.5 its SUM-MAX rate is {rate(6,'SUMMAX'):.3f} and its Q rate is {rate(6,'Q'):.3f}.",
        f"Sparse versus dense separates before saturation. At delta = 0.5, A3 MAX is {rate(10,'MAX'):.3f} and A3 SUM is {rate(10,'SUM'):.3f}; "
        f"A4 SUM is {rate(14,'SUM'):.3f} and A4 MAX is {rate(14,'MAX'):.3f}. "
        f"At delta = 0.25 the A4 rates are still close to the null, SUM {rate(13,'SUM'):.3f} and MAX {rate(13,'MAX'):.3f}. "
        f"At delta = 1, A3 MAX is {rate(11,'MAX'):.3f}, while A4 SUM is {rate(15,'SUM'):.3f}, A4 MAX is {rate(15,'MAX'):.3f}, "
        f"and A4 SUM-MAX is {rate(15,'SUMMAX'):.3f}. "
        f"Median M is {med(11,'M'):.3f} for A3 and {med(15,'M'):.3f} for A4. "
        f"At delta = 1 the median signed importance is {feature_median(features, 11, 'V_1'):.3f} on X1 for A3, "
        f"while the A4 median on X1 is {feature_median(features, 15, 'V_1'):.3f} and the other A4 medians stay at that scale. "
        "MAX is higher when the change sits on one coordinate. SUM is higher when the same magnitude is spread across coordinates. "
        "The calibrated SUM-MAX rate stays close to the stronger of SUM and MAX in both cases.",
        f"A3 and A5 both reach rejection rate 1 at delta = 1. At delta = 0.25, A3 MAX is {rate(9,'MAX'):.3f} and A5 MAX is {rate(17,'MAX'):.3f}. "
        f"At delta = 1 the median signed importance is {feature_median(features, 19, 'V_6'):.3f} on X6 for A5, "
        "matching the coordinate that was changed. "
        "The existing signal coordinate is a little easier to detect at the weakest strength. After that, both curves are saturated.",
        "Experiment B keeps tau = 0, so a rejection is a finite-sample response to the feature shift. "
        f"At delta = 2, B1 SUM-MAX is {rate(24,'SUMMAX'):.3f} and B2 SUM-MAX is {rate(28,'SUMMAX'):.3f}. "
        f"The batch-1 holdout propensity medians are almost the same, {med(24,'e1_p50'):.3f} and {med(28,'e1_p50'):.3f}, "
        f"but median Q is {med(24,'Q'):.3f} for B1 and {med(28,'Q'):.3f} for B2. "
        "A mean shift of a noise feature separates the batches and still leaves the fitted contrast and the rejection rates at the null level. "
        f"At delta = 2, B2 SUM is {rate(28,'SUM'):.3f} and SUM-MAX is {rate(28,'SUMMAX'):.3f}, and both Wilson intervals lie below 0.05. "
        f"The median B1 importance on X1 is {feature_median(features, 24, 'V_1'):.3f}; "
        f"the median B2 importance on X6 is {feature_median(features, 28, 'V_6'):.3f}.",
        f"B3 spreads the same mean-shift length across all coordinates. At delta = 2, Q is {rate(32,'Q'):.3f} and SUM-MAX is {rate(32,'SUMMAX'):.3f}. "
        f"Median Q is {med(32,'Q'):.3f}, while median S is {med(32,'S'):.3f}, close to the null median {med(0,'S'):.3f}. "
        "The dense mean shift moves the fitted CATE magnitude more than the importance vector.",
        f"At v = 3, B4 SUM-MAX is {rate(36,'SUMMAX'):.3f} and B5 SUM-MAX is {rate(40,'SUMMAX'):.3f}. "
        f"B4 Q is only {rate(36,'Q'):.3f}. Median Q for B4 at v = 3 is {med(36,'Q'):.3f}, close to N0, "
        f"while median S rises from {med(0,'S'):.3f} to {med(36,'S'):.3f} and median M rises from {med(0,'M'):.3f} to {med(36,'M'):.3f}. "
        f"The median B4 importance on X1 is {feature_median(features, 36, 'V_1'):.3f}. "
        "A variance shift on the predictive coordinate changes importance more than it changes the fitted CATE magnitude. "
        "The same variance change on a noise coordinate does neither.",
        f"B6 changes every variance. At v = 3, SUM-MAX is {rate(44,'SUMMAX'):.3f} and Q is {rate(44,'Q'):.3f}. "
        f"Median importances rise on the signal coordinates, including "
        f"{feature_median(features, 44, 'V_1'):.3f} on X1 and {feature_median(features, 44, 'V_2'):.3f} on X2, "
        f"and stay near zero on the noise coordinates, including {feature_median(features, 44, 'V_6'):.3f} on X6. "
        "The VIMP tests detect the global variance shift. Q remains weak.",
        "These comparisons are rejection-rate associations, read together with the observed-labeling diagnostics. "
        "They are not a fitted mechanism, and they do not replace a separate p = 500 study.",
    ]
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(a.tables / "summary.csv").set_index("grid_id", drop=False)
    diag = pd.read_csv(a.tables / "diagnostics.csv")
    runtime = json.loads((a.tables / "runtime.json").read_text())
    inventory = json.loads((a.tables / "inventory.json").read_text())
    feature_path = a.tables / "feature_summary.csv"
    features = pd.read_csv(feature_path) if feature_path.exists() else pd.DataFrame()

    protocol_rows = []
    signed_rows = []
    for i, row in summary.iterrows():
        base = dict(Setting=row.setting, Strength=strength_label(row), Valid=int(row.valid))
        protocol_rows.append({**base, **{t: rate_cell(summary, i, t) for t in PROTOCOL}})
        signed_rows.append({**base, "SIGNED_SUM": rate_cell(summary, i, "SIGNED_SUM"),
                            **{t: rate_cell(summary, i, t) for t in PROTOCOL}})
    protocol = pd.DataFrame(protocol_rows)
    signed = pd.DataFrame(signed_rows)
    protocol.to_csv(a.out / "table_protocol.csv", index=False)
    signed.to_csv(a.out / "table_signed_and_protocol.csv", index=False)

    figs = []
    figs.append(plot_block(summary, ["A1", "A2", "A3", "A4", "A5"], "delta", a.out / "power_A.pdf"))
    figs.append(plot_block(summary, ["B1", "B2", "B3"], "delta", a.out / "power_B_mean.pdf"))
    fig_bvar = plot_block(summary, ["B4", "B5", "B6"], "v", a.out / "power_B_variance.pdf")
    figs.append(fig_bvar)

    pdf_path = a.out / "CFPerm_Experiments_A_and_B_results.pdf"
    with PdfPages(pdf_path) as pdf:
        add_text_page(pdf, "CFPerm Experiments A and B — results", [
            "Main stage. n0 = n1 = 500, p = 20, R = 500, B = 999, alpha = 0.05, master seed 20261221.",
            f"Valid replicates aggregated: {runtime['valid']}. Missing checkpoints: {inventory['missing']}.",
            f"Complete grid: {runtime['complete']}. Recorded CPU time: {runtime['cpu_hours']:.2f} hours.",
            runtime_line(a.tables, runtime),
            "Protocol tests: absolute SUM = sum of absolute V_j, MAX = max of absolute V_j, calibrated SUM-MAX, and Q.",
            "SIGNED_SUM was added at the analyst request. It uses the signed sum of V_j with inclusive ties.",
            "The SIGNED_SUM p-value is (1 + the number of permuted signed sums at least as large as the observed signed sum) / (B+1).",
            "SIGNED_SUM rejects at p <= 0.05. It is not one of the four protocol tests. Absolute SUM remains the protocol statistic.",
            "Pilot results are not mixed into these tables.",
            "Each protocol cell is the rejection rate and the 95% Wilson interval. Counts and Monte Carlo SEs are in summary.csv.",
        ])
        add_table_page(pdf, "Protocol rejection rates: N0 and Experiment A", protocol[protocol.Setting.isin(["N0", "A1", "A2", "A3", "A4", "A5"])],
                       ["Setting", "Strength", "Valid", "SUM", "MAX", "SUMMAX", "Q"])
        add_table_page(pdf, "Protocol rejection rates: Experiment B", protocol[protocol.Setting.str.startswith("B")],
                       ["Setting", "Strength", "Valid", "SUM", "MAX", "SUMMAX", "Q"])
        add_table_page(pdf, "SIGNED_SUM reported beside the protocol tests", signed,
                       ["Setting", "Strength", "Valid", "SIGNED_SUM", "SUM", "MAX", "SUMMAX", "Q"])
        for fig in figs:
            pdf.savefig(fig)
            plt.close(fig)
        diag_table = diagnostic_table(summary, diag)
        diag_table.to_csv(a.out / "table_diagnostics_median.csv", index=False)
        add_table_page(
            pdf,
            "Observed-labeling diagnostics, median across replicates",
            diag_table,
            ["Setting", "Strength", "e0_p50", "e1_p50", "e0_clip", "e1_clip", "psi0_sd", "psi1_sd", "MSE", "Q", "S", "M"],
            rows_per_page=15,
        )
        add_text_page(pdf, "Diagnostic notes", [
            "Propensity percentiles and clip fractions use the unclipped holdout predictions, split by the observed batch label.",
            "Clip fraction is the share of those holdout predictions outside [0.01, 0.99]. The fitted score itself uses the clipped propensity.",
            "Pseudo-outcome mean and standard deviation are also holdout quantities, by observed batch. The CSV keeps means as well as standard deviations.",
            "MSE is the mean squared error of the observed tau fit against the known tau on the same reference features used for Q.",
            "S and M are the observed absolute-sum and maximum absolute importance. Signed feature-wise medians and IQRs are in feature_summary.csv.",
            "Quartiles for every diagnostic are in diagnostics.csv. These summaries describe associations with rejection rates; they are not a fitted mechanism.",
        ], fontsize=8)
        add_text_page(pdf, "Interpretation", discussion(summary, diag, features), fontsize=8)
        add_text_page(pdf, "Runtime", runtime_notes(a.tables, runtime), fontsize=8)
        add_text_page(pdf, "Implementation notes and protocol differences", [
            "DGP: X given T=t is Gaussian with the batch mean and diagonal covariance in the protocol. Batch 0 uses",
            "f0(x) = (x1 + x2 + x3 + x4 + x5) / sqrt(5). Errors are normal with mean 0 and variance 1.",
            "Experiment A changes only the conditional mean of Y given X. Experiment B changes only the feature distribution.",
            "Reported SNR in design.csv is theoretical: variance of f_t(X) divided by the error variance, under the batch distribution.",
            "Seeds: SeedSequence of master 20261221, stage tag 2, grid id, and replicate spawns data, star, split, labels, fit, and inner streams.",
            "Permutation: only the batch labels are shuffled, preserving 500 labels of each type. Row 0 is the observed labeling.",
            "Split: one label-independent half/half split of the 1,000 rows. The same split is reused for every labeling.",
            "Propensity: sklearn random forest classifier, 150 trees, max_features = int(sqrt(p)), minimum leaf size round(sqrt(n_train)/2), fit on the train half.",
            "Saved propensity diagnostics use the unclipped holdout predictions. The doubly robust score uses clipping to [0.01, 0.99].",
            "Outcome models: random forest regressors, 150 trees, max_features = round(p/3), minimum leaf size round(sqrt(n)/2) on that model's own training rows, fit separately on train batch 0 and train batch 1.",
            "Pseudo-outcome on the holdout: mu1 - mu0 + (Y - mu_W) * (W - e) / (e * (1 - e)).",
            "Tau: random forest regression of the train-half pseudo-outcome on train X. Nuisance models and tau are fit on the same half. This is not Kennedy cross-fitting.",
            "VIMP: on the holdout, the increase in pseudo-outcome mean squared error after 50 residual replacements of each feature. The raw signed importance is kept.",
            "The replacement bank is built once from the observed features and reused. It does not use the batch labels.",
            "Q: mean of squared tau on 1,000 fixed reference normal features drawn once per replicate.",
            "Rank calibration matches the protocol reference: inclusive ties, and SUM-MAX is calibrated from the minimum of the SUM and MAX ranks.",
            "Native CART was used for the regression forests and the importance sweep. The propensity classifier used the sklearn random forest. No hyperparameter was tuned on these results.",
            "The earlier CFPerm0 and CFPerm1 rules are stored only as diagnostics and are not the reported tests.",
            "Failed fits, if any, stop aggregation. Datasets are not replaced and permutations are not dropped.",
            "Protocol section 1 asked for no new test variants. SIGNED_SUM is reported only because it was requested after the protocol; the four protocol tests are unchanged.",
        ], fontsize=8)
        if (a.tables / "design_check.csv").exists():
            z = pd.read_csv(a.tables / "design_check.csv")
            add_text_page(pdf, "Design checks", [
                f"Batch-specific moment checks: {len(z)}.",
                f"Largest absolute standardized mean deviation: {z.z_mean.abs().max():.2f}.",
                f"Largest absolute standardized variance deviation: {z.z_var.abs().max():.2f}.",
                "No replicate was excluded for these checks.",
            ])
    print(pdf_path)


if __name__ == "__main__":
    main()
