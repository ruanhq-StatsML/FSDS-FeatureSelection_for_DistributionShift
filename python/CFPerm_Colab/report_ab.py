"""Write the consolidated A/B PDF, power plots, and protocol tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from PIL import Image as PILImage

PROTOCOL = ("SUM", "MAX", "SUMMAX", "Q")
TEST_LABEL = {"SUM": "SUM", "MAX": "MAX", "SUMMAX": "SUM–MAX", "Q": "Q", "SIGNED_SUM": "Signed SUM"}
COLORS = {
    "SUM": "#1f4e79",
    "MAX": "#c45911",
    "SUMMAX": "#2e7d32",
    "Q": "#6a1b9a",
}
FONT_DIR = Path("/usr/share/fonts/truetype/liberation")
PAGE = landscape(letter)
MARGIN = 0.62 * inch


def register_fonts():
    pdfmetrics.registerFont(TTFont("LibSans", str(FONT_DIR / "LiberationSans-Regular.ttf")))
    pdfmetrics.registerFont(TTFont("LibSans-Bold", str(FONT_DIR / "LiberationSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("LibSans-Italic", str(FONT_DIR / "LiberationSans-Italic.ttf")))
    pdfmetrics.registerFont(TTFont("LibSerif", str(FONT_DIR / "LiberationSerif-Regular.ttf")))
    pdfmetrics.registerFont(TTFont("LibSerif-Bold", str(FONT_DIR / "LiberationSerif-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("LibSerif-Italic", str(FONT_DIR / "LiberationSerif-Italic.ttf")))
    pdfmetrics.registerFont(TTFont("LibSerif-BoldItalic", str(FONT_DIR / "LiberationSerif-BoldItalic.ttf")))
    pdfmetrics.registerFontFamily(
        "LibSerif",
        normal="LibSerif",
        bold="LibSerif-Bold",
        italic="LibSerif-Italic",
        boldItalic="LibSerif-BoldItalic",
    )
    pdfmetrics.registerFontFamily(
        "LibSans",
        normal="LibSans",
        bold="LibSans-Bold",
        italic="LibSans-Italic",
        boldItalic="LibSans-Bold",
    )


def styles():
    return {
        "kicker": ParagraphStyle(
            "kicker", fontName="LibSans", fontSize=9, leading=12, textColor=colors.HexColor("#5c6b73"),
            tracking=0.4, spaceAfter=2,
        ),
        "title": ParagraphStyle(
            "title", fontName="LibSerif-Bold", fontSize=18, leading=22, textColor=colors.HexColor("#1c2830"),
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "subtitle", fontName="LibSerif-Italic", fontSize=10.5, leading=14, textColor=colors.HexColor("#3d4c54"),
            spaceAfter=10,
        ),
        "h1": ParagraphStyle(
            "h1", fontName="LibSerif-Bold", fontSize=13, leading=16, textColor=colors.HexColor("#1c2830"),
            spaceBefore=11, spaceAfter=5,
        ),
        "h2": ParagraphStyle(
            "h2", fontName="LibSans-Bold", fontSize=10.5, leading=13, textColor=colors.HexColor("#1f4e79"),
            spaceBefore=8, spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "body", fontName="LibSerif", fontSize=10, leading=13.6, alignment=TA_JUSTIFY,
            textColor=colors.HexColor("#1c2830"), spaceAfter=7,
        ),
        "note": ParagraphStyle(
            "note", fontName="LibSerif", fontSize=9, leading=12.2, alignment=TA_LEFT,
            textColor=colors.HexColor("#3d4c54"), spaceAfter=4,
        ),
        "caption": ParagraphStyle(
            "caption", fontName="LibSans", fontSize=8, leading=10.5, textColor=colors.HexColor("#3d4c54"),
            spaceBefore=2, spaceAfter=8,
        ),
        "th": ParagraphStyle(
            "th", fontName="LibSans-Bold", fontSize=7.4, leading=9.2, alignment=1, textColor=colors.white,
        ),
        "td": ParagraphStyle(
            "td", fontName="LibSans", fontSize=7.3, leading=9.0, alignment=1, textColor=colors.HexColor("#1c2830"),
        ),
        "td_left": ParagraphStyle(
            "td_left", fontName="LibSans", fontSize=7.3, leading=9.0, alignment=0, textColor=colors.HexColor("#1c2830"),
        ),
        "footer": ParagraphStyle(
            "footer", fontName="LibSans", fontSize=8, leading=10, textColor=colors.HexColor("#5c6b73"),
        ),
    }


def strength_label(row):
    if row.setting == "N0" or pd.isna(row.strength):
        return "—"
    if row.setting in ("B4", "B5", "B6"):
        return f"v = {row.strength:g}"
    return f"δ = {row.strength:g}"


def rate_column(test):
    return "Q_rate" if test == "Q" else test


def rate_cell(summary, i, test):
    row = summary.loc[i]
    return f"{row[rate_column(test)]:.3f} [{row[f'{test}_lo']:.3f}, {row[f'{test}_hi']:.3f}]"


def median_lookup(diag, i, col):
    hit = diag[(diag.grid_id == i) & (diag["quantile"] == 0.5)]
    return float(hit[col].iloc[0]) if len(hit) else np.nan


def feature_median(features, i, name, col="V"):
    if features is None or features.empty:
        return np.nan
    hit = features[(features.grid_id == i) & (features.feature == name) & (features["quantile"] == 0.5)]
    return float(hit[col].iloc[0]) if len(hit) else np.nan


def rate(summary, i, test):
    return float(summary.loc[i, rate_column(test)])


def fmt(value, digits=3):
    return f"{value:.{digits}f}"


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


def protocol_frame(summary, tests):
    rows = []
    for i, row in summary.iterrows():
        item = {"Setting": row.setting, "Strength": strength_label(row), "Valid": str(int(row.valid))}
        for test in tests:
            item[TEST_LABEL[test]] = rate_cell(summary, i, test)
        rows.append(item)
    return pd.DataFrame(rows)


def diagnostic_frame(summary, diag):
    rows = []
    for i, row in summary.iterrows():
        rows.append({
            "Setting": row.setting,
            "Strength": strength_label(row),
            "e, batch 0": fmt(median_lookup(diag, int(i), "e0_p50")),
            "e, batch 1": fmt(median_lookup(diag, int(i), "e1_p50")),
            "ψ sd, batch 0": fmt(median_lookup(diag, int(i), "psi0_sd")),
            "ψ sd, batch 1": fmt(median_lookup(diag, int(i), "psi1_sd")),
            "MSE": fmt(median_lookup(diag, int(i), "MSE")),
            "Q": fmt(median_lookup(diag, int(i), "Q")),
            "S": fmt(median_lookup(diag, int(i), "S")),
            "M": fmt(median_lookup(diag, int(i), "M")),
        })
    return pd.DataFrame(rows)


def draw_header_footer(canvas, doc):
    canvas.saveState()
    width, height = PAGE
    canvas.setStrokeColor(colors.HexColor("#d5dde2"))
    canvas.setLineWidth(0.6)
    canvas.line(MARGIN, height - 0.38 * inch, width - MARGIN, height - 0.38 * inch)
    canvas.setFont("LibSans", 8)
    canvas.setFillColor(colors.HexColor("#5c6b73"))
    canvas.drawString(MARGIN, height - 0.30 * inch, "CFPerm  ·  Experiments A and B")
    canvas.drawRightString(width - MARGIN, height - 0.30 * inch, "Main stage, p = 20")
    canvas.line(MARGIN, 0.38 * inch, width - MARGIN, 0.38 * inch)
    canvas.drawString(MARGIN, 0.24 * inch, "n0 = n1 = 500,  R = 500,  B = 999,  α = 0.05")
    canvas.drawRightString(width - MARGIN, 0.24 * inch, f"{doc.page}")
    canvas.restoreState()


def styled_table(frame, sty, col_widths):
    header = [Paragraph(str(col), sty["th"]) for col in frame.columns]
    body = []
    for record in frame.itertuples(index=False):
        cells = []
        for j, value in enumerate(record):
            style = sty["td_left"] if j == 0 else sty["td"]
            cells.append(Paragraph(str(value), style))
        body.append(cells)
    table = Table([header] + body, colWidths=col_widths, repeatRows=1)
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "LibSans-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LINEBELOW", (0, 0), (-1, 0), 0.4, colors.HexColor("#1f4e79")),
        ("LINEBELOW", (0, 1), (-1, -2), 0.2, colors.HexColor("#e4eaee")),
        ("LINEBELOW", (0, -1), (-1, -1), 0.4, colors.HexColor("#c5d0d6")),
    ]
    for r in range(1, len(body) + 1):
        if r % 2 == 0:
            commands.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f4f7f8")))
        setting = str(frame.iloc[r - 1, 0])
        if r > 1 and setting != str(frame.iloc[r - 2, 0]):
            commands.append(("LINEABOVE", (0, r), (-1, r), 0.4, colors.HexColor("#c5d0d6")))
    table.setStyle(TableStyle(commands))
    return table


def plot_power(summary, names, xlabel, path, titles):
    n = len(names)
    if n == 5:
        fig = plt.figure(figsize=(10.6, 6.15))
        grid = fig.add_gridspec(2, 6, hspace=0.42, wspace=0.55)
        axes = [
            fig.add_subplot(grid[0, 0:2]),
            fig.add_subplot(grid[0, 2:4]),
            fig.add_subplot(grid[0, 4:6]),
            fig.add_subplot(grid[1, 1:3]),
            fig.add_subplot(grid[1, 3:5]),
        ]
        for ax in axes[1:]:
            ax.sharey(axes[0])
    else:
        fig, axes = plt.subplots(1, n, figsize=(10.6, 3.15), sharey=True, squeeze=False)
        axes = list(axes.ravel())
    for ax, name in zip(axes, names):
        g = summary[summary.setting == name].sort_values("strength")
        x = g.strength.to_numpy(float)
        for test in PROTOCOL:
            ax.plot(
                x, g[rate_column(test)], marker="o", ms=4.2, lw=1.6,
                label=TEST_LABEL[test], color=COLORS[test],
            )
        ax.axhline(0.05, color="#8a97a0", ls="--", lw=0.9)
        ax.set_title(titles[name], loc="left", fontsize=10, color="#1c2830", pad=6)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlim(x.min() - 0.05 * (x.max() - x.min() or 1), x.max() + 0.05 * (x.max() - x.min() or 1))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8, colors="#3d4c54")
        ax.yaxis.grid(True, color="#e4eaee", lw=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Rejection rate", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.98))
    if n == 5:
        fig.subplots_adjust(top=0.88, bottom=0.08, left=0.06, right=0.98, hspace=0.38, wspace=0.45)
    else:
        fig.tight_layout(rect=(0, 0.02, 1, 0.90))
    fig.savefig(path, dpi=160)
    png = path.with_suffix(".png")
    fig.savefig(png, dpi=160)
    plt.close(fig)
    return png


def findings(summary, diag, features, sty):
    def r(i, test):
        return fmt(rate(summary, i, test))

    def m(i, col):
        return fmt(median_lookup(diag, i, col))

    def v(i, name):
        return fmt(feature_median(features, i, name))

    blocks = [
        Paragraph("Findings", sty["h1"]),
        Paragraph(
            "Under the shared null, the four protocol tests reject at rates "
            f"{r(0, 'SUM')}, {r(0, 'MAX')}, {r(0, 'SUMMAX')}, and {r(0, 'Q')}. "
            "Each 95% Wilson interval contains 0.05. With 500 null datasets, the Monte Carlo standard error "
            "of a level-0.05 test is about 0.01.",
            sty["body"],
        ),
        Paragraph("Experiment A. Change in the conditional mean", sty["h2"]),
        Paragraph(
            "The five alternatives are matched on mean squared CATE at each δ. They differ in how that "
            "difference is spread across features.",
            sty["body"],
        ),
        Paragraph(
            f"A constant shift leaves the true CATE with no feature-specific part. Q detects it: the rejection "
            f"rate is {r(1, 'Q')} at δ = 0.25 and {r(3, 'Q')} at δ = 1. The importance tests stay at the null. "
            f"At δ = 1, SUM, MAX, and SUM–MAX reject at {r(3, 'SUM')}, {r(3, 'MAX')}, and {r(3, 'SUMMAX')}. "
            f"At δ = 2 those three rates are 0. Median S and M remain {m(3, 'S')} and {m(3, 'M')}, the same "
            f"values as under the null, while median Q rises from {m(0, 'Q')} to {m(3, 'Q')}. The median "
            f"importance on X1 is {v(3, 'V_1')}.",
            sty["body"],
        ),
        Paragraph(
            f"A scale change along the original signal, and a sparse change on either the existing coordinate "
            f"or a new coordinate, are detected by every protocol test once δ reaches 1. At δ = 0.5 the "
            f"SUM–MAX rates are {r(6, 'SUMMAX')} for A2, {r(10, 'SUMMAX')} for A3, and {r(18, 'SUMMAX')} for A5.",
            sty["body"],
        ),
        Paragraph(
            f"Concentration matters before the curves saturate. At δ = 0.5, the sparse shift on X1 has MAX "
            f"{r(10, 'MAX')} and SUM {r(10, 'SUM')}. The same mean-squared change spread across all 20 "
            f"coordinates has SUM {r(14, 'SUM')} and MAX {r(14, 'MAX')}. At δ = 1 the dense shift still has "
            f"SUM {r(15, 'SUM')} and MAX {r(15, 'MAX')}, and SUM–MAX is {r(15, 'SUMMAX')}. Median M is "
            f"{m(11, 'M')} for the sparse shift and {m(15, 'M')} for the dense shift. The sparse median "
            f"importance sits on X1, at {v(11, 'V_1')}; the dense medians stay near {v(15, 'V_1')} on each "
            f"coordinate. MAX is higher when the change is concentrated. SUM is higher when it is spread. "
            f"SUM–MAX follows the stronger of the two.",
            sty["body"],
        ),
        Paragraph(
            f"Changing the existing signal coordinate is a little easier at the weakest strength: at δ = 0.25, "
            f"MAX is {r(9, 'MAX')} for A3 and {r(17, 'MAX')} for A5. From δ = 0.5 onward the two curves are "
            f"close, and both reach rate 1 at δ = 1. At that strength the A5 median importance sits on X6, "
            f"at {v(19, 'V_6')}.",
            sty["body"],
        ),
        Paragraph("Experiment B. Change in the feature distribution", sty["h2"]),
        Paragraph(
            "The conditional means agree in the two batches, so the true CATE is zero. A rejection is a "
            "finite-sample response to the shift in X.",
            sty["body"],
        ),
        Paragraph(
            f"A mean shift of the predictive coordinate is eventually detected. At δ = 2, B1 has SUM–MAX "
            f"{r(24, 'SUMMAX')} and Q {r(24, 'Q')}, and the median importance on X1 is {v(24, 'V_1')}. "
            f"The same shift of the noise coordinate X6 separates the batches just as clearly: the batch-1 "
            f"propensity median is {m(24, 'e1_p50')} for B1 and {m(28, 'e1_p50')} for B2. The B2 rejection "
            f"rates stay at the null. SUM is {r(28, 'SUM')} and SUM–MAX is {r(28, 'SUMMAX')}, and both "
            f"intervals lie below 0.05. Median Q is {m(28, 'Q')}, against {m(24, 'Q')} for B1, and the "
            f"median importance on X6 is {v(28, 'V_6')}.",
            sty["body"],
        ),
        Paragraph(
            f"Spreading that mean shift across all coordinates changes the fitted CATE magnitude more than "
            f"the importance vector. At δ = 2, B3 has Q {r(32, 'Q')} and SUM–MAX {r(32, 'SUMMAX')}. "
            f"Median Q is {m(32, 'Q')}; median S is {m(32, 'S')}, close to the null median {m(0, 'S')}.",
            sty["body"],
        ),
        Paragraph(
            f"A variance increase behaves differently from a mean shift. At v = 3, raising the variance of X1 "
            f"gives SUM–MAX {r(36, 'SUMMAX')} and Q {r(36, 'Q')}. Median Q is {m(36, 'Q')}, close to the null, "
            f"while median S rises from {m(0, 'S')} to {m(36, 'S')} and median M rises from {m(0, 'M')} to "
            f"{m(36, 'M')}. The median importance on X1 is {v(36, 'V_1')}. Raising the variance of X6 to the "
            f"same value leaves every rate near 0.05; SUM–MAX is {r(40, 'SUMMAX')}.",
            sty["body"],
        ),
        Paragraph(
            f"Raising every variance to 3 is detected by the importance tests and only weakly by Q: SUM–MAX "
            f"is {r(44, 'SUMMAX')} and Q is {r(44, 'Q')}. Median importances rise on the five signal "
            f"coordinates, to {v(44, 'V_1')} on X1 and {v(44, 'V_2')} on X2, and stay near zero on the noise "
            f"coordinates.",
            sty["body"],
        ),
        Paragraph(
            "These comparisons follow the rejection rates and the observed-labeling diagnostics. They record "
            "what moved with power in this grid. They are not a fitted account of the procedure.",
            sty["body"],
        ),
    ]
    return blocks


def implementation(runtime, stats, inventory, design, sty):
    blocks = [
        Paragraph("Implementation", sty["h1"]),
        Paragraph(
            "Batch 0 draws each feature as standard normal and sets the conditional mean to "
            "(X1 + X2 + X3 + X4 + X5) / √5. The error is normal with variance 1. Experiment A changes only "
            "that conditional mean. Experiment B changes only the feature distribution in batch 1. The SNR "
            "in design.csv is theoretical: the variance of the batch mean function divided by the error variance.",
            sty["body"],
        ),
        Paragraph(
            "Each dataset uses one seed, SeedSequence of the master seed 20261221, stage tag 2, the grid id, "
            "and the replicate. That seed is split into streams for the data, the reference features, the "
            "sample split, the labels, the fits, and the inner randomness. Only the batch labels are shuffled. "
            "Each shuffled labeling keeps 500 labels of each type, and the first row of the score matrix is "
            "the observed labeling.",
            sty["body"],
        ),
        Paragraph(
            "The 1,000 rows are split once, independently of the labels, and the same split is used for every "
            "labeling. The propensity is a random-forest classifier with 150 trees, max features equal to the "
            "square root of p, and minimum leaf size round(√n_train / 2), fit on the training half. The saved "
            "propensity diagnostics are the unclipped holdout predictions. The score uses those predictions "
            "clipped to [0.01, 0.99].",
            sty["body"],
        ),
        Paragraph(
            "The outcome models are random-forest regressors with 150 trees, max features equal to p/3, and "
            "minimum leaf size round(√n / 2) on that model’s own training rows, fit separately on training "
            "batch 0 and training batch 1. On the holdout, the pseudo-outcome is "
            "μ1 − μ0 + (Y − μ_W)(W − e) / (e(1 − e)). The CATE model is a random-forest regression of the "
            "training-half pseudo-outcome on the training features. The nuisance models and the CATE model "
            "use the same half.",
            sty["body"],
        ),
        Paragraph(
            "Importance is the holdout increase in pseudo-outcome mean squared error after 50 residual "
            "replacements of each feature. The raw signed value is kept. The replacement bank is built once "
            "from the observed features and reused for every labeling. Q is the mean of squared fitted CATE "
            "on 1,000 reference normal features drawn once per dataset. Rank comparisons use inclusive ties. "
            "SUM–MAX is calibrated from the smaller of the SUM rank and the MAX rank, as in the protocol "
            "reference calculation.",
            sty["body"],
        ),
        Paragraph(
            "The regression forests and the importance sweep used the native CART path. The propensity model "
            "was the sklearn random forest. No hyperparameter was chosen from these results. All "
            f"{int(runtime['valid']):,} datasets were present, and none was dropped or replaced.",
            sty["body"],
        ),
    ]
    if stats is not None:
        blocks.append(Paragraph(
            f"Recorded CPU time is {stats['hours']:.2f} hours. Per dataset, the median is {stats['median']:.0f} "
            f"seconds, the mean is {stats['mean']:.0f} seconds, and the interquartile range is "
            f"{stats['p25']:.0f} to {stats['p75']:.0f} seconds. The mean is about {stats['mean'] / 1000:.2f} "
            "seconds for each labeling, counting the observed fit and the 999 shuffled fits. These are CPU "
            "seconds from the checkpoints, not the wall time of the parallel runs. The per-dataset times are "
            "in replicates.csv.gz.",
            sty["body"],
        ))
    if design is not None:
        blocks.append(Paragraph(
            f"The regenerated moment audit has {len(design):,} batch-specific checks. The largest absolute "
            f"standardized mean deviation is {design.z_mean.abs().max():.2f}, and the largest absolute "
            f"standardized variance deviation is {design.z_var.abs().max():.2f}. No dataset was excluded "
            "by these checks.",
            sty["body"],
        ))
    blocks.append(Paragraph(
        "Signed SUM was added after the protocol, at the analyst’s request. It uses the signed sum of the "
        "raw importances and inclusive ties, and it rejects at p ≤ 0.05. It is reported in the supplementary "
        "table. The four protocol tests are unchanged.",
        sty["body"],
    ))
    return blocks


def figure_flowable(png, width):
    with PILImage.open(png) as im:
        height = width * im.height / im.width
    image = Image(str(png), width=width, height=height)
    image.hAlign = "CENTER"
    return image


def comparison_frame(summary):
    rows = []
    chosen = [
        (0, "Null"),
        (3, "A1 constant"),
        (7, "A2 scale"),
        (10, "A3 sparse, X1"),
        (14, "A4 dense"),
        (18, "A5 sparse, X6"),
        (24, "B1 mean of X1"),
        (28, "B2 mean of X6"),
        (32, "B3 mean of all"),
        (36, "B4 variance of X1"),
        (40, "B5 variance of X6"),
        (44, "B6 all variances"),
    ]
    for i, label in chosen:
        row = summary.loc[i]
        item = {"Comparison": label, "Strength": strength_label(row)}
        for test in PROTOCOL:
            item[TEST_LABEL[test]] = f"{rate(summary, i, test):.3f}"
        rows.append(item)
    return pd.DataFrame(rows)


def signed_pair_table(summary, sty, width):
    signed = protocol_frame(summary, ("SIGNED_SUM",))
    signed = signed.rename(columns={"Signed SUM": "Signed SUM"})
    left = signed.iloc[:21].reset_index(drop=True)
    right = signed.iloc[21:].reset_index(drop=True)
    half = (width - 0.28 * inch) / 2
    cols = [0.62 * inch, 0.78 * inch, half - 1.40 * inch]

    def block(frame):
        return styled_table(frame[["Setting", "Strength", "Signed SUM"]], sty, cols)

    pair = Table([[block(left), block(right)]], colWidths=[half, half])
    pair.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (0, 0), 10),
        ("LEFTPADDING", (1, 0), (1, 0), 10),
        ("RIGHTPADDING", (1, 0), (1, 0), 0),
    ]))
    return pair, signed


def build_pdf(path, summary, diag, features, runtime, inventory, tables, plot_pngs):
    register_fonts()
    sty = styles()
    stats = runtime_stats(tables, runtime)
    design = pd.read_csv(Path(tables) / "design_check.csv") if (Path(tables) / "design_check.csv").exists() else None
    usable = PAGE[0] - 2 * MARGIN

    doc = SimpleDocTemplate(
        str(path),
        pagesize=PAGE,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=0.55 * inch,
        bottomMargin=0.58 * inch,
        title="CFPerm Experiments A and B — results",
        author="CFPerm main-stage grid",
    )
    story = [
        Paragraph("MAIN STAGE RESULTS", sty["kicker"]),
        Paragraph("CFPerm Experiments A and B", sty["title"]),
        Paragraph(
            "Concept drift and covariate shift, each in isolation. "
            "n0 = n1 = 500, p = 20, 500 datasets per setting, 999 permutations, α = 0.05.",
            sty["subtitle"],
        ),
        Paragraph(
            f"All {int(runtime['valid']):,} datasets are included. "
            + (
                f"Median CPU time is {stats['median']:.0f} seconds per dataset, "
                f"{stats['hours']:.0f} CPU hours in total."
                if stats is not None
                else f"Recorded CPU time is {runtime['cpu_hours']:.2f} hours."
            ),
            sty["body"],
        ),
        Paragraph(
            "The protocol tests are absolute SUM, the sum of absolute importances; MAX, the largest absolute "
            "importance; the calibrated SUM–MAX rule; and Q, the mean squared fitted CATE on a fixed reference "
            "sample. Each table cell is the rejection rate and its 95% Wilson interval. Rejection counts and "
            "Monte Carlo standard errors are in summary.csv.",
            sty["body"],
        ),
    ]
    story.extend(findings(summary, diag, features, sty))
    story.append(Paragraph("Rates at the comparisons discussed above", sty["h2"]))
    story.append(Paragraph(
        "A3, A4, and A5 are shown at δ = 0.5, before those curves saturate. The other alternatives are shown at the strongest setting in the grid.",
        sty["note"],
    ))
    compare = comparison_frame(summary)
    compare_widths = [1.7 * inch, 0.9 * inch] + [1.15 * inch] * 4
    story.append(styled_table(compare, sty, compare_widths))

    story.append(PageBreak())
    story.append(Paragraph("Rejection rates", sty["h1"]))
    story.append(Paragraph(
        "N0 is the shared null. Experiment A changes the conditional mean. Experiment B changes the feature distribution.",
        sty["note"],
    ))
    protocol = protocol_frame(summary, PROTOCOL)
    protocol.to_csv(path.parent / "table_protocol.csv", index=False)
    a_table = protocol[protocol.Setting.isin(["N0", "A1", "A2", "A3", "A4", "A5"])]
    b_table = protocol[protocol.Setting.str.startswith("B")]
    widths = [0.7 * inch, 0.85 * inch, 0.55 * inch] + [1.85 * inch] * 4
    story.append(Paragraph("N0 and Experiment A", sty["h2"]))
    story.append(styled_table(a_table, sty, widths))
    story.append(PageBreak())
    story.append(Paragraph("Rejection rates", sty["h1"]))
    story.append(Paragraph("Experiment B", sty["h2"]))
    story.append(styled_table(b_table, sty, widths))

    story.append(PageBreak())
    story.append(Paragraph("Power", sty["h1"]))
    story.append(Paragraph(
        "Rejection rate against δ or v. The dashed line is 0.05. Each panel is one alternative.",
        sty["note"],
    ))
    captions = [
        "Experiment A. A1 is the constant shift, A2 the scale change, A3 the sparse change on X1, A4 the dense change, and A5 the sparse change on X6.",
        "Experiment B, mean shifts. B1 moves X1, B2 moves X6, and B3 moves every coordinate.",
        "Experiment B, variance shifts. B4 changes the variance of X1, B5 the variance of X6, and B6 every variance. The horizontal axis is the variance multiplier v.",
    ]
    story.append(Spacer(1, 6))
    story.append(figure_flowable(plot_pngs[0], usable))
    story.append(Paragraph(captions[0], sty["caption"]))
    story.append(PageBreak())
    story.append(Paragraph("Power", sty["h1"]))
    story.append(figure_flowable(plot_pngs[1], usable))
    story.append(Paragraph(captions[1], sty["caption"]))
    story.append(Spacer(1, 12))
    story.append(figure_flowable(plot_pngs[2], usable))
    story.append(Paragraph(captions[2], sty["caption"]))

    story.append(PageBreak())
    story.append(Paragraph("Observed-labeling diagnostics", sty["h1"]))
    story.append(Paragraph(
        "Each entry is the median across the 500 datasets. Propensity and pseudo-outcome summaries use the "
        "holdout, split by the observed batch label. Propensity values here are unclipped. The median clip "
        "fraction is 0 in every setting. MSE compares the fitted CATE with the known CATE on the same "
        "reference features used for Q. Under the null and under Experiment B the known CATE is zero, so "
        "MSE and Q coincide. S and M are the sum and the maximum of the absolute importances.",
        sty["note"],
    ))
    diag_table = diagnostic_frame(summary, diag)
    diag_table.to_csv(path.parent / "table_diagnostics_median.csv", index=False)
    diag_widths = [0.62 * inch, 0.78 * inch] + [0.92 * inch] * 8
    story.append(styled_table(diag_table, sty, diag_widths))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Quartiles are in diagnostics.csv. Signed feature-wise medians and interquartile ranges are in feature_summary.csv.",
        sty["caption"],
    ))

    story.append(PageBreak())
    story.append(Paragraph("Supplementary: signed SUM", sty["h1"]))
    story.append(Paragraph(
        "Signed SUM is reported here because it was requested after the protocol. It is not one of the four protocol tests. The protocol rates themselves are in the tables above.",
        sty["note"],
    ))
    pair, _signed_only = signed_pair_table(summary, sty, usable)
    signed = protocol_frame(summary, ("SIGNED_SUM",) + PROTOCOL)
    signed.to_csv(path.parent / "table_signed_and_protocol.csv", index=False)
    story.append(pair)

    story.append(PageBreak())
    story.extend(implementation(runtime, stats, inventory, design, sty))
    doc.build(story, onFirstPage=draw_header_footer, onLaterPages=draw_header_footer)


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

    titles_a = {
        "A1": "A1  Constant shift",
        "A2": "A2  Scale change",
        "A3": "A3  Sparse, existing signal",
        "A4": "A4  Dense, all features",
        "A5": "A5  Sparse, new signal",
    }
    titles_b = {
        "B1": "B1  Mean shift of X1",
        "B2": "B2  Mean shift of X6",
        "B3": "B3  Mean shift of all features",
        "B4": "B4  Variance of X1",
        "B5": "B5  Variance of X6",
        "B6": "B6  All variances",
    }
    pngs = [
        plot_power(summary, ["A1", "A2", "A3", "A4", "A5"], "δ", a.out / "power_A.pdf", titles_a),
        plot_power(summary, ["B1", "B2", "B3"], "δ", a.out / "power_B_mean.pdf", titles_b),
        plot_power(summary, ["B4", "B5", "B6"], "v", a.out / "power_B_variance.pdf", titles_b),
    ]
    pdf_path = a.out / "CFPerm_Experiments_A_and_B_results.pdf"
    build_pdf(pdf_path, summary, diag, features, runtime, inventory, a.tables, pngs)
    for png in pngs:
        png.unlink(missing_ok=True)
    print(pdf_path)


if __name__ == "__main__":
    main()
