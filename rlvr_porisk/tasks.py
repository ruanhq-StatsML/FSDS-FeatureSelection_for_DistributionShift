"""Source -> target scenario pairs with verifiable (exact-match) rewards.

Every item is a multiple-choice prompt whose reward is 1 iff the policy's
answer letter equals the gold letter.

Pairs (A = RL training pool, B = target scenario):
    swebench_loc   SWE-bench file localization: train-split repos (35 repos)
                   -> test-split repos (django, sympy, sklearn, ...; disjoint)
    mmlu_stem2hum  MMLU STEM subjects -> humanities subjects
    arc_e2c        ARC-Easy -> ARC-Challenge
    csqa2arc       CommonsenseQA -> ARC-Challenge
"""
from __future__ import annotations

import random
import re
from collections import defaultdict

from datasets import load_dataset

LETTERS = "ABCDE"
INSTRUCTION = "Answer with only the letter of the correct option."

MMLU_STEM = [
    "abstract_algebra", "anatomy", "astronomy", "college_biology", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_physics", "computer_security",
    "conceptual_physics", "electrical_engineering", "elementary_mathematics", "high_school_biology",
    "high_school_chemistry", "high_school_computer_science", "high_school_mathematics",
    "high_school_physics", "high_school_statistics", "machine_learning",
]
# professional_law is left out: its prompts are several times longer than the rest.
MMLU_HUMANITIES = [
    "formal_logic", "high_school_european_history", "high_school_us_history",
    "high_school_world_history", "international_law", "jurisprudence", "logical_fallacies",
    "moral_disputes", "moral_scenarios", "philosophy", "prehistory", "world_religions",
]


def _mc_text(question, options, header=None):
    lines = [] if header is None else [header, ""]
    lines.append(question.strip())
    lines.append("")
    lines += [f"{LETTERS[i]}. {o.strip()}" for i, o in enumerate(options)]
    lines += ["", INSTRUCTION]
    return "\n".join(lines)


def _item(uid, text, n_opt, answer_idx, group):
    return {"id": uid, "text": text, "n_options": n_opt, "answer": LETTERS[answer_idx], "group": group}


def _clip(s, n):
    s = s.strip()
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " ..."


def mmlu_items(subjects, split="test"):
    ds = load_dataset("cais/mmlu", "all", split=split)
    keep = set(subjects)
    out = []
    for i, r in enumerate(ds):
        if r["subject"] in keep:
            out.append(_item(f"mmlu-{split}-{i}", _mc_text(_clip(r["question"], 900), [_clip(c, 200) for c in r["choices"]]),
                             len(r["choices"]), int(r["answer"]), r["subject"]))
    return out


def arc_items(config, split):
    ds = load_dataset("allenai/ai2_arc", config, split=split)
    out = []
    for r in ds:
        labels = list(r["choices"]["label"])
        if r["answerKey"] not in labels or len(labels) > 5:
            continue
        out.append(_item(f"{config}-{split}-{r['id']}", _mc_text(r["question"], r["choices"]["text"]),
                         len(labels), labels.index(r["answerKey"]), config))
    return out


def csqa_items(split):
    ds = load_dataset("tau/commonsense_qa", split=split)
    out = []
    for r in ds:
        labels = list(r["choices"]["label"])
        if r["answerKey"] not in labels:
            continue
        out.append(_item(f"csqa-{split}-{r['id']}", _mc_text(r["question"], r["choices"]["text"]),
                         len(labels), labels.index(r["answerKey"]), r["question_concept"]))
    return out


_DIFF_FILE = re.compile(r"^diff --git a/(\S+) b/", re.M)


def swebench_items(split, seed=0, n_options=4):
    """Issue -> which file does the gold patch edit (single-file patches only).

    Distractors are files edited by other instances of the same repository.
    """
    ds = load_dataset("princeton-nlp/SWE-bench", split=split)
    rng = random.Random(seed)
    repo_files = defaultdict(set)
    rows = []
    for r in ds:
        files = _DIFF_FILE.findall(r["patch"])
        repo_files[r["repo"]].update(files)
        if len(set(files)) == 1:
            rows.append((r, files[0]))
    out = []
    for r, gold in rows:
        pool = sorted(repo_files[r["repo"]] - {gold})
        if len(pool) < n_options - 1:
            continue
        options = rng.sample(pool, n_options - 1) + [gold]
        rng.shuffle(options)
        header = (f"Below is a GitHub issue from the repository {r['repo']}. "
                  f"Which file must be edited to resolve it?\n\nIssue:\n{_clip(r['problem_statement'], 800)}")
        out.append(_item(f"swe-{r['instance_id']}", _mc_text("Candidate files:", options, header=header),
                         n_options, options.index(gold), r["repo"]))
    return out


def _split_pool(items, sizes, seed):
    rng = random.Random(seed)
    items = list(items)
    rng.shuffle(items)
    out, start = [], 0
    for s in sizes:
        out.append(items[start:start + s])
        start += s
    return out


def build_pair(name, seed=0, n_pool=2000, n_a_eval=150, n_probe=200, n_b_eval=400):
    """Return dict(train_A, eval_A, probe_B, eval_B); probe_B and eval_B are disjoint."""
    if name == "swebench_loc":
        A, B = swebench_items("train", seed), swebench_items("test", seed)
    elif name == "mmlu_stem2hum":
        A, B = mmlu_items(MMLU_STEM), mmlu_items(MMLU_HUMANITIES)
    elif name == "arc_e2c":
        A = arc_items("ARC-Easy", "train") + arc_items("ARC-Easy", "test")
        B = arc_items("ARC-Challenge", "train") + arc_items("ARC-Challenge", "test")
    elif name == "csqa2arc":
        A = csqa_items("train")
        B = arc_items("ARC-Challenge", "train") + arc_items("ARC-Challenge", "test")
    else:
        raise ValueError(name)
    train_A, eval_A = _split_pool(A, [n_pool, n_a_eval], seed)
    probe_B, eval_B = _split_pool(B, [n_probe, n_b_eval], seed + 1)
    return {"train_A": train_A, "eval_A": eval_A, "probe_B": probe_B, "eval_B": eval_B}


PAIRS = ["swebench_loc", "mmlu_stem2hum", "arc_e2c", "csqa2arc"]
