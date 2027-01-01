"""Command line workflow. No network calls: raw data and labels stay local."""

import argparse
from pathlib import Path
from .model import train

VIEWS = ("posted", "clean200", "early", "late")


def main():
    p = argparse.ArgumentParser(
        prog="optiver-attr",
        description="Predict next-window realized volatility from paired views of Optiver Part 6.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    for cmd, help_text in [
        (
            "forest",
            "Build both time panels and return signed RF explanations by time and feature.",
        ),
        ("prepare", "Verify Part 6 hashes and create the local input tables."),
        ("fit", "Fit a baseline, compute VIMP and SHAP and save predictions."),
        (
            "audit",
            "Replay paired predictions, compare VIMP donors, and refit the pressure ablation.",
        ),
        ("cfperm", "Run block-paired CFPerm on the two windows."),
        ("fsds", "Run grouped FSDS CD-LOCO with a held-out pseudo-outcome loss."),
        ("report", "Build comparison tables and charts from saved results."),
        ("run", "Run the aggregate XGBoost and shift study from local files."),
    ]:
        q = sub.add_parser(cmd, help=help_text)
        if cmd in ("prepare", "run", "forest"):
            q.add_argument(
                "--input",
                type=Path,
                required=True,
                help="Folder containing the 14 original Part 6 Parquet files",
            )
            q.add_argument(
                "--labels", type=Path, required=True, help="Competition train.csv"
            )
        if cmd != "report":
            q.add_argument("--data", type=Path, default=Path("data"))
        if cmd != "prepare":
            q.add_argument("--output", type=Path, default=Path("results"))
        if cmd == "fit":
            q.add_argument("--view", choices=(*VIEWS, "all"), default="all")
        if cmd in ("fit", "audit", "run"):
            q.add_argument("--repeats", type=int, default=12)
        if cmd in ("run", "cfperm"):
            q.add_argument("--permutations", type=int, default=99)
    args = p.parse_args()
    cmd = args.command
    if cmd in ("prepare", "run", "forest"):
        from .dataset import prepare

        prepare(args.input, args.labels, args.data)
    if cmd == "forest":
        from .forest import run_forest
        from .forest_audit import verify_times
        from .forest_plot import plot_forest

        for view in ("early", "late"):
            run_forest(args.input, args.data, args.output, view)
        verify_times(args.output)
        plot_forest(args.output)
    if cmd in ("fit", "run"):
        for view in VIEWS if cmd == "run" or args.view == "all" else (args.view,):
            train(args.data, args.output, view, args.repeats)
    if cmd in ("audit", "run"):
        from .audit import audit

        audit(args.data, args.output, args.repeats)
    if cmd in ("fsds", "run"):
        from .drift import fsds

        fsds(args.data, args.output)
    if cmd in ("cfperm", "run"):
        from .drift import cfperm

        cfperm(args.data, args.output, args.permutations)
    if cmd in ("report", "run"):
        from .report import report

        report(args.output)


if __name__ == "__main__":
    main()
