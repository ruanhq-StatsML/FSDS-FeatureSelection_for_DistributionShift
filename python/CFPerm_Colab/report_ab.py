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


def median_lookup(diag, i, col):
    hit = diag[(diag.grid_id == i) & (diag["quantile"] == 0.5)]
    return float(hit[col].iloc[0]) if len(hit) else np.nan


def discussion(summary, diag):
    def rate(i, test):
        return float(summary.loc[i, rate_column(test)])

    lines = []
    pairs = [
        ("A1 vs A2 at delta=1", 3, 7),
        ("A3 vs A4 at delta=1", 11, 15),
        ("A3 vs A5 at delta=1", 11, 19),
        ("B1 vs B2 at delta=1", 23, 27),
        ("B4 vs B5 at v=2", 35, 39),
    ]
    # grid ids: N0=0, A1 0.25/0.5/1/2 = 1..4, so delta=1 is the third A1 strength -> id 3.
    # Confirm from design rather than hard-coding if the index is present.
    for label, i, j in pairs:
        lines.append(
            f"{label}: SIGNED_SUM {rate(i,'SIGNED_SUM'):.3f}/{rate(j,'SIGNED_SUM'):.3f}; "
            f"SUM {rate(i,'SUM'):.3f}/{rate(j,'SUM'):.3f}; "
            f"MAX {rate(i,'MAX'):.3f}/{rate(j,'MAX'):.3f}; "
            f"SUM-MAX {rate(i,'SUMMAX'):.3f}/{rate(j,'SUMMAX'):.3f}; "
            f"Q {rate(i,'Q'):.3f}/{rate(j,'Q'):.3f}."
        )
    lines.append(
        "These paired rates are descriptive. A difference in rejection rate is an empirical association, "
        "not by itself a demonstrated mechanism."
    )
    lines.append(
        f"N0 rejection rates: SIGNED_SUM {rate(0,'SIGNED_SUM'):.3f}, SUM {rate(0,'SUM'):.3f}, "
        f"MAX {rate(0,'MAX'):.3f}, SUM-MAX {rate(0,'SUMMAX'):.3f}, Q {rate(0,'Q'):.3f}. "
        "With 500 null replicates the Monte Carlo SE of a true 0.05 test is about 0.01."
    )
    if not diag.empty:
        lines.append(
            f"Median observed propensity on the holdout, batch 1, B1 delta=1: "
            f"{median_lookup(diag, 23, 'e1_p50'):.3f}; B4 v=2: {median_lookup(diag, 35, 'e1_p50'):.3f}. "
            "Propensity and pseudo-outcome summaries are reported as associations with power, not as a fitted explanation."
        )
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
        add_text_page(pdf, "Paired comparisons", discussion(summary, diag), fontsize=8)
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
