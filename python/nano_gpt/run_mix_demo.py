"""Finance + generative data-mix prototype with drift-aware reweighting.

No GPU required. Shows:
  1) detector behaviour on null / benign / concept finance panels
  2) mix-ratio trajectories: fixed vs drift-aware
  3) efficiency (detector wall time vs a fake LLM-reward forward budget)
  4) polished DeepSeek reward: finance mass delta under concept

Usage:
  python prepare_data.py --out data/mix --sources finance stories --token-budget 200000 --synthetic
  python run_mix_demo.py config/finance_gen_mix.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from deepseek_reward import DeepSeekDriftRewardSynthesizer, DeepSeekRewardConfig
from drift_aware import DriftAwareRewardSynthesizer, DriftConfig
from finance_panel import QuantWorld, make_quant_panel
from mixer import DriftAwareTokenMixer, TokenMixer
from finetune_deepseek import build_corpus

HERE = Path(__file__).resolve().parent


def load_config(path: Path) -> dict:
    g = {"__file__": str(path)}
    exec(compile(path.read_text(), str(path), "exec"), g)
    return {k: v for k, v in g.items() if not k.startswith("_") and k != "__builtins__"}


def part_detector(n_rep: int = 8, n_perm: int = 200):
    print("\n== Part A: finance-panel detector (null / benign / concept)")
    rows = []
    for shift in ("none", "benign", "concept"):
        flags = []
        t0 = time.perf_counter()
        for seed in range(n_rep):
            X0, y0, X1, y1 = make_quant_panel(n=500, p=24, seed=seed, shift=shift, shift_ratio=1.0)
            cfg = DriftConfig(enable=True, n_perm=n_perm, seed=seed, target_source="finance")
            syn = DriftAwareRewardSynthesizer(cfg).fit_reference(X0, y0)
            rep = syn.score_batch(X1, y1)
            flags.append((rep.benign, rep.concept, rep.p_tree, rep.p_rrisk, rep.strength))
        dt = time.perf_counter() - t0
        benign_rate = np.mean([f[0] for f in flags])
        concept_rate = np.mean([f[1] for f in flags])
        p_tree = np.mean([f[2] for f in flags])
        p_rrisk = np.mean([f[3] for f in flags])
        strength = np.mean([f[4] for f in flags])
        print(
            f"  shift={shift:7s}  P(benign)={benign_rate:.2f}  P(concept)={concept_rate:.2f}  "
            f"mean p_tree={p_tree:.3f}  mean p_rrisk={p_rrisk:.3f}  strength={strength:.3f}  "
            f"({dt/n_rep*1000:.0f} ms/rep)"
        )
        rows.append(dict(shift=shift, benign_rate=benign_rate, concept_rate=concept_rate,
                         p_tree=p_tree, p_rrisk=p_rrisk, strength=strength, ms_per_rep=dt / n_rep * 1000))
    return rows


def part_mix(cfg: dict, steps: int = 12):
    print("\n== Part B: mix-ratio trajectories (fixed vs drift-aware)")
    sources = {k: str((HERE / v) if not Path(v).is_absolute() else v) for k, v in cfg["sources"].items()}
    for name, path in sources.items():
        if not (Path(path) / "train.bin").exists():
            raise SystemExit(
                f"Missing {path}/train.bin — run:\n"
                f"  python prepare_data.py --out data/mix --sources finance stories "
                f"--token-budget 200000 --synthetic"
            )

    base = cfg["weights"]
    fixed = TokenMixer(sources, base, block_size=cfg["block_size"], batch_size=cfg["batch_size"],
                       device="cpu", seed=cfg.get("seed", 0))
    aware = DriftAwareTokenMixer(sources, base, drift_cfg=cfg.get("drift_aware"),
                                 block_size=cfg["block_size"], batch_size=cfg["batch_size"],
                                 device="cpu", seed=cfg.get("seed", 0))

    world = QuantWorld(p=24, seed=0)
    X0, y0, _, _ = world.draw_pair(n=600, shift="none")
    aware.attach_finance_panel(X0, y0)

    hist = []
    for t in range(steps):
        # first half null/benign, second half concept — mimics a regime break
        shift = "benign" if t < steps // 2 else "concept"
        X1, y1 = world.draw_new(n=500, shift=shift)
        rep = aware.maybe_reweight(t * aware.drift_cfg.update_every, X1, y1)
        # burn a train batch under each mixer to accumulate observed counts
        fixed.numpy_batch("train")
        aware.numpy_batch("train")
        row = {
            "t": t,
            "shift": shift,
            "fixed": fixed.current_weights(),
            "aware": aware.current_weights(),
            "concept": None if rep is None else rep.concept,
            "benign": None if rep is None else rep.benign,
            "strength": None if rep is None else rep.strength,
            "refresh": None if rep is None else rep.refresh,
        }
        hist.append(row)
        print(
            f"  t={t:02d} shift={shift:7s}  fixed_finance={row['fixed'].get('finance', 0):.3f}  "
            f"aware_finance={row['aware'].get('finance', 0):.3f}  "
            f"concept={row['concept']} benign={row['benign']} refresh={row['refresh']}"
        )

    print("\n  observed batch shares after stream:")
    print("   fixed ", fixed.observed_weights())
    print("   aware ", aware.observed_weights())
    return hist


def part_efficiency(n_perm: int = 200):
    print("\n== Part C: efficiency sketch (detector vs LLM-reward budget)")
    X0, y0, X1, y1 = make_quant_panel(n=800, p=32, seed=1, shift="concept")
    cfg = DriftConfig(enable=True, n_perm=n_perm, seed=1)
    syn = DriftAwareRewardSynthesizer(cfg).fit_reference(X0, y0)
    t0 = time.perf_counter()
    for _ in range(5):
        syn.score_batch(X1, y1)
    det_ms = (time.perf_counter() - t0) / 5 * 1000
    # Fake LLM-reward forward budget: ~N samples * 40ms (illustrative, not measured)
    n = len(X1)
    llm_ms = n * 40.0
    print(f"  detector p95-ish (mean of 5): {det_ms:.1f} ms for n={n}, p=32, B={n_perm}")
    print(f"  illustrative LLM-reward forward: {llm_ms:.0f} ms  ({n} samples x 40ms)")
    print(f"  detector / LLM-reward ≈ {det_ms / llm_ms * 100:.2f}%")
    return dict(detector_ms=det_ms, llm_ms_illustrative=llm_ms, n=n, n_perm=n_perm)


def part_reward(cfg: dict, n: int = 64):
    print("\n== Part D: polished DeepSeek reward (finance mass under concept)")
    ds = DeepSeekRewardConfig.from_mapping(cfg.get("deepseek"))
    drift = DriftConfig.from_mapping(cfg.get("drift_aware"))
    rows = []
    for shift in ("none", "benign", "concept"):
        world = QuantWorld(p=24, seed=0)
        X0, y0, X1, y1 = world.draw_pair(n=400, shift=shift)
        det = DriftAwareRewardSynthesizer(drift).fit_reference(X0, y0)
        rep = det.score_batch(X1, y1)
        local = det.local_attribution(X1)
        samples = build_corpus(n, float(cfg.get("weights", {}).get("finance", 0.55)), seed=7)
        local = np.interp(np.linspace(0, 1, len(samples)), np.linspace(0, 1, len(local)), local)
        syn = DeepSeekDriftRewardSynthesizer(ds, drift)
        out = syn.synthesize(samples, report=rep, local_drift=local)
        old = syn.cfg.lambda_concept
        syn.cfg.lambda_concept = 0.0
        out0 = syn.synthesize(samples, report=rep, local_drift=local)
        syn.cfg.lambda_concept = old
        delta = out.finance_weight_mass_raw - out0.finance_weight_mass_raw
        pairs = syn.preference_pairs(samples, out.r_syn)
        fin_win = float(np.mean([p["source_win"] == "finance" for p in pairs])) if pairs else None
        print(
            f"  shift={shift:7s} concept={rep.concept} raw_fin={out.finance_weight_mass_raw:.3f} "
            f"delta={delta:+.3f} fin_win={fin_win}"
        )
        rows.append(dict(
            shift=shift, concept=rep.concept, raw_fin=out.finance_weight_mass_raw,
            floored=out.finance_weight_mass, delta=delta, fin_win=fin_win,
            penalty=out.concept_penalty,
        ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="config/finance_gen_mix.py")
    ap.add_argument("--reps", type=int, default=6)
    a = ap.parse_args()
    cfg_path = Path(a.config)
    if not cfg_path.is_absolute():
        cfg_path = HERE / cfg_path
    cfg = load_config(cfg_path)

    det = part_detector(n_rep=a.reps, n_perm=int((cfg.get("drift_aware") or {}).get("n_perm", 200)))
    hist = part_mix(cfg, steps=10)
    eff = part_efficiency(n_perm=int((cfg.get("drift_aware") or {}).get("n_perm", 200)))
    reward = part_reward(cfg)

    out = HERE / "out" / "finance_gen_mix_demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"detector": det, "mix_history": hist, "efficiency": eff, "reward": reward},
        indent=2, default=str,
    ))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
