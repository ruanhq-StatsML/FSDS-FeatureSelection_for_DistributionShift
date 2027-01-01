"""Create compact, data-driven diagnostics. No external plotting services."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages

NAVY = "#122E42"
TEAL = "#00756D"
AMBER = "#C45420"
MUTED = "#486074"
PALE = "#DCE6EA"
VIEWS = ["early", "late"]


def canvas(i, title, subtitle):
    f = plt.figure(figsize=(13, 7.5), facecolor="white")
    f.add_artist(
        Rectangle((0, 0.982), 1, 0.018, transform=f.transFigure, color=TEAL, lw=0)
    )
    f.text(
        0.048,
        0.925,
        "OPTIVER    /    PART 6      +      WINDOW ATTRIBUTION",
        color=TEAL,
        weight="bold",
        fontsize=12,
    )
    f.text(0.955, 0.925, f"{i:02}    /    04", ha="right", color=MUTED, fontsize=12)
    f.text(0.046, 0.843, title, fontsize=22, color=NAVY, weight="bold")
    f.text(0.048, 0.79, subtitle, fontsize=12.6, color=MUTED)
    return f


def foot(f, line1, line2):
    f.add_artist(
        Rectangle(
            (0.045, 0.12), 0.91, 0.0018, transform=f.transFigure, color=PALE, lw=0
        )
    )
    f.text(0.048, 0.077, line1, fontsize=10.8, color=MUTED)
    f.text(0.048, 0.034, line2, fontsize=10.8, color=MUTED)


def style(ax):
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=10.5, pad=5, colors=MUTED)
    for sp in ax.spines.values():
        sp.set_visible(False)


def bars(f, rect, frame, cols, capt, fmt=".3f", colors=(TEAL, AMBER), labels=True):
    ax = f.add_axes(rect)
    style(ax)
    y = np.arange(len(frame))[::-1]
    a = frame[cols].to_numpy()
    span = max(a.max(), 1e-8) - min(0.0, a.min())
    left = min(0.0, a.min()) - 0.04 * span
    ax.set_xlim(left, max(a.max(), 0) + 0.31 * span)
    ax.set_ylim(-0.62, len(frame) - 0.36)
    ax.set_yticks(y, frame.index if labels else [""] * len(frame))
    ax.set_xticks([])
    ax.axvline(0, color=PALE, lw=1)
    ax.set_title(capt, loc="left", pad=10, fontsize=12, color=NAVY, weight="bold")
    for i, key in enumerate(cols):
        offset = (len(cols) - 1 - 2 * i) * 0.17
        ax.barh(
            y + offset,
            frame[key],
            height=0.28 if len(cols) > 1 else 0.52,
            color=colors[i],
        )
        for yp, v in zip(y, frame[key]):
            ax.text(
                max(0, v) + 0.015 * span,
                yp + offset,
                format(v, fmt),
                va="center",
                fontsize=9.4,
                color=colors[i],
            )
    return ax


def report(output="results"):
    root = Path(output)
    figs = root / "figures"
    figs.mkdir(exist_ok=True)
    perf = json.loads((root / "paired_metrics.json").read_text())
    paired = pd.read_csv(root / "paired_predictions.csv")
    importance = pd.concat(
        [
            pd.read_csv(root / k / "importance.csv").assign(view=k)
            for k in ["posted", "clean200", *VIEWS]
        ],
        ignore_index=True,
    )
    importance.to_csv(root / "importance_all.csv", index=False)
    ranks = importance[importance["view"].isin(VIEWS)].pivot(
        index="feature", columns="view", values=["vimp", "abs_shap_bp"]
    )
    imp, sh = ranks["vimp"], ranks["abs_shap_bp"]
    donors = pd.read_csv(root / "vimp_donors.csv")
    late = donors[donors["view"] == "late"].pivot(
        index="feature", columns="scheme", values="vimp"
    )
    cols = ["within_stock", "global", "within_time"]
    rel = perf["late_minus_early"]
    p = paired.target.to_numpy() * 1e4
    doc = PdfPages(figs / "window_attribution.pdf")

    def save(f, slug):
        doc.savefig(f)
        f.savefig(figs / (slug + ".png"), dpi=145, facecolor="white")
        plt.close(f)

    f = canvas(
        1,
        "Same target, two forecast lead times",
        f"{len(paired):,} held-out stock-bucket labels  /  {paired.time_id.nunique():,} disjoint time IDs  /  realized volatility in bp",
    )
    cap = float(np.ceil(np.quantile(p, 0.99) / 10) * 10)
    for i, view in enumerate(VIEWS):
        ax = f.add_axes([0.097 + 0.469 * i, 0.226, 0.349, 0.451])
        style(ax)
        pred = paired[view].to_numpy() * 1e4
        ax.hexbin(
            p,
            pred,
            gridsize=42,
            bins="log",
            extent=(0, cap, 0, cap),
            cmap="Blues",
            mincnt=1,
            linewidths=0.1,
        )
        ax.plot([0, cap], [0, cap], ls="--", color=AMBER, lw=1.5)
        ax.set_xlim(0, cap)
        ax.set_ylim(0, cap)
        ax.set_xlabel("Observed RV", color=MUTED)
        ax.set_ylabel("Predicted RV", color=MUTED)
        score = json.loads((root / view / "metrics.json").read_text())["test"]
        title = "Early  /  [−600, −300)" if not i else "Late  /  [−300, 0)"
        ax.set_title(
            title + f"    RMSPE {score['rmspe']:.4f}",
            fontweight="bold",
            fontsize=12.5,
            color=NAVY,
            pad=14,
        )
    foot(
        f,
        f"Late minus early RMSPE: {rel['delta']:+.4f}   |   Paired 95% time-cluster interval [{rel['lo']:+.4f}, {rel['hi']:+.4f}].",
        f"Panels zoom to {cap:.0f} bp. Scores include all rows. Darker cells contain more observations. A grouped holdout does not establish chronological performance.",
    )
    save(f, "01_forecast")

    f = canvas(
        2,
        "Which signals drive the forecasts?",
        "Held-out XGBoost predictions    /    Teal: first 300 seconds      •      Orange: last 300 seconds",
    )
    names = imp.mean(axis=1).nlargest(8).index
    bars(
        f,
        [0.154, 0.174, 0.354, 0.51],
        imp.loc[names],
        VIEWS,
        "Within-stock VIMP  /  increase in RMSPE",
        fmt=".4f",
    )
    bars(
        f,
        [0.558, 0.174, 0.389, 0.51],
        sh.loc[names],
        VIEWS,
        "TreeSHAP  /  mean absolute contribution (bp)",
        fmt=".3f",
        labels=False,
    )
    foot(
        f,
        "Both panels follow the eight highest mean within-stock VIMP scores. SHAP values explain the raw prediction in basis points.",
        "trade_rv uses one-second WAP returns on seconds with trades only. It omits quote-only changes during inactive seconds.",
    )
    save(f, "02_importance")

    f = canvas(
        3,
        "The donor pool changes the question",
        "Last 300 seconds    /    identical held-out rows and fixed model    /    12 permutations per column or block",
    )
    lab = ["Same stock", "Same time ID", "Global"]
    cset = ["within_stock", "within_time", "global"]
    for i, (features, title) in enumerate(
        [
            (["trade_rv", "spread"], "Volatility and liquidity"),
            (["pressure", "pressure_block"], "One column and the joint block"),
        ]
    ):
        ax = f.add_axes([0.082 + 0.469 * i, 0.237, 0.382, 0.422])
        style(ax)
        x = np.arange(3)
        for j, key in enumerate(features):
            values = late.loc[key, cset].to_numpy(dtype=float)
            ax.bar(
                x + (j - 0.5) * 0.36,
                values,
                width=0.33,
                color=[TEAL, AMBER][j],
                label=key,
            )
            for xp, v in zip(x + (j - 0.5) * 0.36, values):
                ax.text(
                    xp,
                    v + max(values) * 0.024,
                    f"{v:.3f}" if i == 0 else f"{v:.5f}",
                    color=NAVY,
                    ha="center",
                    fontsize=9.4,
                )
        ax.set_title(title, loc="left", pad=42, color=NAVY, weight="bold", fontsize=12)
        ax.legend(
            loc="lower left",
            ncol=2,
            bbox_to_anchor=(-0.03, 1.01),
            frameon=False,
            fontsize=10,
        )
        ax.set_xticks(x, lab)
        ax.tick_params(axis="y", labelsize=9)
        ax.grid(axis="y", color=PALE, lw=0.65)
        ax.axhline(0, color=MUTED, lw=0.7)
        ax.margins(y=0.2)
    drop = perf["late_drop_pressure"]
    foot(
        f,
        "The two vertical scales differ. The pressure block contains average, signed and peak pressure, plus the fraction above one.",
        f"Retraining without all four columns changed late RMSPE by {drop['delta']:+.5f}   |   Paired 95% interval [{drop['lo']:+.5f}, {drop['hi']:+.5f}].",
    )
    save(f, "03_permutation")

    if (root / "cfperm.csv").exists() and (root / "fsds.csv").exists():
        cf = pd.read_csv(root / "cfperm.csv").nlargest(7, "excess").set_index("feature")
        fs = (
            pd.read_csv(root / "fsds.csv")
            .nlargest(7, "po_loco_bp2")
            .set_index("feature")
        )
        f = canvas(
            4,
            "Two diagnostics for a changing prediction relationship",
            "Same stock-bucket target, paired early and late features. These rankings are exploratory and measure different quantities.",
        )
        bars(
            f,
            [0.167, 0.187, 0.31, 0.472],
            cf,
            ["observed", "reference_mean"],
            "CFPerm  /  normalized importance",
            fmt=".3f",
        )
        f.text(
            0.168,
            0.718,
            "Teal: observed     Orange: swap mean",
            fontsize=10.6,
            color=MUTED,
        )
        ax = f.add_axes([0.658, 0.187, 0.295, 0.472])
        style(ax)
        v = fs.po_loco_bp2.to_numpy()
        y = np.arange(len(v))[::-1]
        ax.errorbar(
            v,
            y,
            xerr=1.96 * fs.se_time_conditional.to_numpy(),
            fmt="o",
            color=TEAL,
            capsize=3,
            elinewidth=1.7,
            ms=6,
        )
        ax.axvline(0, color=AMBER, lw=1)
        ax.set_ylim(-0.62, len(fs) - 0.36)
        ax.set_yticks(y, fs.index)
        ax.grid(axis="x", color=PALE)
        ax.set_title(
            "FSDS  /  held-out PO loss increase (bp²)",
            loc="left",
            pad=10,
            fontsize=12,
            color=NAVY,
            weight="bold",
        )
        f.text(
            0.659,
            0.718,
            "Pointwise 95% intervals, conditional on the fits",
            fontsize=10.6,
            color=MUTED,
        )
        foot(
            f,
            "Left: early and late labels swap jointly within time IDs. A swap reference requires exchangeability for formal testing.",
            "Right: feature removal and refitting the pseudo-outcome learner. Wide intervals and correlated features limit individual rankings.",
        )
        save(f, "04_shift")
    doc.close()
    return figs
