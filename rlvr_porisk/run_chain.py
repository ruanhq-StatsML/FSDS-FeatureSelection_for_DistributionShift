"""Progressive RLVR: one policy fine-tuned stage by stage across benchmarks.

Stages (source pool -> the target whose probe steers the porisk arm):
    1. CommonsenseQA            -> ARC-Challenge
    2. ARC-Easy                 -> ARC-Challenge
    3. MMLU STEM                -> MMLU humanities
    4. SWE-bench train repos    -> SWE-bench test repos (file localization)
After every stage the policy is evaluated on every target plus CommonsenseQA
(retention of stage 1).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from features import PromptFeaturizer  # noqa: E402
from run_rlvr import Policy, refresh_weights  # noqa: E402
from tasks import build_pair  # noqa: E402

STAGES = ["csqa2arc", "arc_e2c", "mmlu_stem2hum", "swebench_loc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["uniform", "porisk"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--steps_per_stage", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--refresh_every", type=int, default=30)
    ap.add_argument("--n_score_A", type=int, default=300)
    ap.add_argument("--n_perm", type=int, default=10)
    ap.add_argument("--rf_trees", type=int, default=100)
    ap.add_argument("--top_k", type=int, default=8)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--uniform_mix", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_eval", type=int, default=300)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "rlvr_chain"))
    args = ap.parse_args()
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    data = {p: build_pair(p, seed=0) for p in STAGES}
    evals = {
        "ARC-Challenge": data["arc_e2c"]["eval_B"][: args.max_eval],
        "MMLU-humanities": data["mmlu_stem2hum"]["eval_B"][: args.max_eval],
        "SWE-bench-test-loc": data["swebench_loc"]["eval_B"][: args.max_eval],
        "CommonsenseQA": data["csqa2arc"]["eval_A"],
    }
    policy = Policy(args.model, 12, 16, args.lr, args.seed)
    results, fsds_log, train_wall, step = [], [], 0.0, 0

    def evaluate(stage):
        row = {"stage": stage, "step": step, "train_wall": train_wall}
        for name, items in evals.items():
            p, g = policy.score(items)
            row[f"p:{name}"], row[f"acc:{name}"] = float(p.mean()), float(g.mean())
        results.append(row)
        print("[eval] " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)

    evaluate("base")
    for stage in STAGES:
        d = data[stage]
        feats = None
        if args.arm == "porisk":
            t0 = time.perf_counter()
            fz = PromptFeaturizer(seed=0).fit(d["train_A"] + d["probe_B"])
            feats = {k: fz.transform(d[k]) for k in ("train_A", "probe_B")}
            feats["names"] = fz.names
            train_wall += time.perf_counter() - t0
        q = np.full(len(d["train_A"]), 1.0 / len(d["train_A"]))
        for s in range(args.steps_per_stage):
            t0 = time.perf_counter()
            if args.arm == "porisk" and s % args.refresh_every == 0:
                q = refresh_weights("porisk", policy, d, feats, rng, args, fsds_log)
                fsds_log[-1]["stage"] = stage
            idx = rng.choice(len(q), size=args.batch, replace=False, p=q)
            policy.grpo_step([d["train_A"][i] for i in idx], args.group, args.temperature)
            train_wall += time.perf_counter() - t0
            step += 1
        evaluate(stage)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.arm}_seed{args.seed}.json")
    with open(path, "w") as f:
        json.dump({"args": vars(args), "results": results, "fsds": fsds_log}, f, indent=1)
    print(f"[done] wrote {path}", flush=True)


if __name__ == "__main__":
    main()
