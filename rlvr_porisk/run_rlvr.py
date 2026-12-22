"""RLVR (GRPO) on a source scenario A, evaluated on a target scenario B,
with the FSDS PO-risk steering which source prompts are trained on.

Arms
    uniform  vanilla GRPO, prompts drawn uniformly from the A pool.
    cov_iw   covariate-shift ablation: draw A prompts with
             q(x) ∝ r(x)^0.5 * (eps + 1 - mu0(x)), r = pi/(1-pi) density ratio
             (RF domain classifier on all features), mu0 = RF outcome model of
             the current policy's reward on A.  No PO-risk terms.
    porisk   FSDS PO-risk: at each refresh, score the policy on an A subset and
             the B probe (Y = probability of the verifiable reward), run
             PermuCATE on the PO-risk with RF nuisances, keep the top-k shift
             features S, refit the RF nuisances on X_S and draw A prompts with
             q(x) ∝ r_S(x)^0.5 * (eps + 1 - clip(mu0(x) + rho * tau(x))),
             rho = clip(1 - PO-risk / Var(phi), 0, 1) measured on held-out data.

Every arm takes the same number of GRPO steps with the same batch and group size.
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
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from features import EmbeddingFeaturizer, PromptFeaturizer  # noqa: E402
from fsds_porisk_rf import (  # noqa: E402
    RFConfig,
    dr_pseudo_outcome,
    fit_porisk_nuisance,
    porisk_permucate_vimp,
    rf_classifier,
    rf_regressor,
)
from porisk_shap import explain_po_regression, summary_row  # noqa: E402
from tasks import LETTERS, build_pair  # noqa: E402


class Policy:
    def __init__(self, name, lora_from_layer, rank, lr, seed, dtype=torch.bfloat16):
        torch.manual_seed(seed)
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        # The LoRA adapters stay in fp32 on top of the bf16 base (peft autocast_adapter_dtype).
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
        n_layers = model.config.num_hidden_layers
        cfg = LoraConfig(
            r=rank, lora_alpha=2 * rank, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            layers_to_transform=list(range(lora_from_layer, n_layers)),
        )
        self.model = get_peft_model(model, cfg)
        self.opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
        self.letter_ids = {}
        for L in LETTERS:
            ids = set()
            for s in (L, " " + L):
                enc = self.tok.encode(s, add_special_tokens=False)
                if len(enc) == 1:
                    ids.add(enc[0])
            self.letter_ids[L] = sorted(ids)
        self._cache = {}

    def ids(self, item):
        if item["id"] not in self._cache:
            prompt = self.tok.apply_chat_template(
                [{"role": "user", "content": item["text"]}], tokenize=False, add_generation_prompt=True
            )
            self._cache[item["id"]] = self.tok.encode(prompt, add_special_tokens=False)
        return self._cache[item["id"]]

    def last_logits(self, items):
        seqs = [self.ids(it) for it in items]
        L = max(map(len, seqs))
        pad = self.tok.pad_token_id
        input_ids = torch.tensor([[pad] * (L - len(s)) + s for s in seqs])
        attn = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs])
        return self.model(input_ids=input_ids, attention_mask=attn, logits_to_keep=1).logits[:, -1, :].float()

    @torch.no_grad()
    def embed(self, items, bs=16):
        """Last-layer hidden state at the answer position, with the adapter disabled."""
        self.model.eval()
        order = np.argsort([len(self.ids(it)) for it in items])
        out = np.zeros((len(items), self.model.config.hidden_size), np.float32)
        pad = self.tok.pad_token_id
        with self.model.disable_adapter():
            for s in range(0, len(items), bs):
                idx = order[s:s + bs]
                seqs = [self.ids(items[i]) for i in idx]
                L = max(map(len, seqs))
                input_ids = torch.tensor([[pad] * (L - len(q)) + q for q in seqs])
                attn = torch.tensor([[0] * (L - len(q)) + [1] * len(q) for q in seqs])
                h = self.model(input_ids=input_ids, attention_mask=attn, logits_to_keep=1,
                               output_hidden_states=True).hidden_states[-1][:, -1, :]
                out[idx] = h.float().numpy()
        return out

    def gold_mask(self, items, vocab):
        m = torch.zeros(len(items), vocab, dtype=torch.bool)
        for i, it in enumerate(items):
            m[i, self.letter_ids[it["answer"]]] = True
        return m

    @torch.no_grad()
    def score(self, items, bs=16):
        """Return (P(verifiable reward = 1), greedy reward) per item."""
        self.model.eval()
        order = np.argsort([len(self.ids(it)) for it in items])
        p_gold = np.zeros(len(items))
        greedy = np.zeros(len(items))
        for s in range(0, len(items), bs):
            idx = order[s:s + bs]
            batch = [items[i] for i in idx]
            logits = self.last_logits(batch)
            prob = torch.softmax(logits, -1)
            mask = self.gold_mask(batch, logits.shape[-1])
            p_gold[idx] = (prob * mask).sum(-1).numpy()
            greedy[idx] = mask.gather(1, logits.argmax(-1, keepdim=True)).squeeze(1).float().numpy()
        return p_gold, greedy

    def grpo_step(self, items, group_size, temperature, max_grad_norm=1.0):
        self.model.train()
        logits = self.last_logits(items) / temperature
        logp = torch.log_softmax(logits, -1)
        with torch.no_grad():
            actions = torch.multinomial(logp.exp(), group_size, replacement=True)
            rewards = self.gold_mask(items, logits.shape[-1]).gather(1, actions).float()
            adv = (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True) + 1e-6)
        loss = -(adv * logp.gather(1, actions)).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], max_grad_norm)
        self.opt.step()
        return {"loss": float(loss.detach()), "reward": float(rewards.mean()),
                "frac_zero_adv": float((rewards.std(1) == 0).float().mean())}


def _mix(w, uniform_mix):
    w = np.asarray(w, float)
    w = w / w.sum()
    return (1 - uniform_mix) * w + uniform_mix / len(w)


def _density_ratio(pi, n_a, n_b, lo=0.05, hi=20.0):
    return np.clip(pi / (1 - pi) * (n_a / n_b), lo, hi)


def refresh_weights(arm, policy, data, feats, rng, args, log):
    """Return the sampling distribution over train_A for the next block of steps."""
    A, probe = data["train_A"], data["probe_B"]
    sub = rng.choice(len(A), size=min(args.n_score_A, len(A)), replace=False)
    t0 = time.perf_counter()
    yA, _ = policy.score([A[i] for i in sub])
    yB, _ = policy.score(probe)
    score_s = time.perf_counter() - t0
    X = np.vstack([feats["train_A"][sub], feats["probe_B"]])
    Y = np.concatenate([yA, yB])
    W = np.concatenate([np.zeros(len(sub), int), np.ones(len(probe), int)])
    XA = feats["train_A"]
    cfg = RFConfig(n_estimators=args.rf_trees, n_jobs=4)
    n_a, n_b = len(sub), len(probe)
    info = {"score_seconds": score_s, "mean_y_A": float(yA.mean()), "mean_y_B": float(yB.mean())}
    t0 = time.perf_counter()
    if arm == "cov_iw":
        pi = rf_classifier(len(W), X.shape[1], args.seed, cfg).fit(X, W).predict_proba(XA)[:, 1]
        pi = np.clip(pi, 1e-2, 1 - 1e-2)
        mu0 = rf_regressor(n_a, X.shape[1], args.seed + 1, cfg).fit(X[W == 0], Y[W == 0]).predict(XA)
        w = _density_ratio(pi, n_a, n_b) ** 0.5 * (args.eps + 1 - np.clip(mu0, 0, 1))
    else:
        fs = porisk_permucate_vimp(X, Y, W, n_perm=args.n_perm, test_size=0.5, seed=args.seed, cfg=cfg)
        order = np.argsort(-fs["vimp"])
        S = [int(j) for j in order[: args.top_k] if fs["vimp"][j] > 0] or [int(j) for j in order[:3]]
        rho = float(np.clip(fs["po_r2"], 0.0, 1.0))
        nuis = fit_porisk_nuisance(X[:, S], Y, W, seed=args.seed, cfg=cfg)
        mu0, mu1, pi = nuis.predict(XA[:, S])
        tau = nuis.tau.predict(XA[:, S])
        m_B = np.clip(mu0 + rho * tau, 0, 1)
        w = _density_ratio(pi, n_a, n_b) ** 0.5 * (args.eps + 1 - m_B)
        m0_all, m1_all, pi_all = nuis.predict(X[:, S])
        info.update({
            "po_risk": fs["po_risk"], "var_phi": fs["var_phi"], "po_r2": fs["po_r2"], "rho": rho,
            "dr_gap_B_minus_A": float(np.mean(dr_pseudo_outcome(Y, W, m0_all, m1_all, pi_all))),
            "selected": [feats["names"][j] for j in S],
            "vimp": {feats["names"][j]: float(fs["vimp"][j]) for j in order[:8]},
            "mean_tau_A": float(tau.mean()),
        })
        if getattr(args, "shap_monitor", False):
            t1 = time.perf_counter()
            res = explain_po_regression(
                X, Y, W, names=feats["names"], seed=args.seed, cfg=cfg, n_null=args.shap_null,
                vimp=fs["vimp"], prev=getattr(refresh_weights, "_shap_prev", None),
            )
            refresh_weights._shap_prev = res
            info["shap"] = summary_row(res)
            info["shap"]["top_features_shap_tau"] = {
                feats["names"][j]: float(res["share"][j]) for j in res["rank"][:8]}
            info["shap_seconds"] = time.perf_counter() - t1
    q = _mix(w, args.uniform_mix)
    info.update({"fsds_seconds": time.perf_counter() - t0, "ess_frac": float(1.0 / np.sum(q ** 2) / len(q))})
    log.append(info)
    return q


def evaluate(policy, data, step, curve, t_start, train_wall):
    pB, gB = policy.score(data["eval_B"])
    pA, gA = policy.score(data["eval_A"])
    row = {"step": step, "acc_B": float(gB.mean()), "p_B": float(pB.mean()),
           "acc_A": float(gA.mean()), "p_A": float(pA.mean()), "wall": time.perf_counter() - t_start,
           "train_wall": train_wall}
    curve.append(row)
    print(f"[eval] step {step:3d} acc_B={row['acc_B']:.3f} p_B={row['p_B']:.3f} "
          f"acc_A={row['acc_A']:.3f} p_A={row['p_A']:.3f} wall={row['wall']:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("--arm", choices=["uniform", "cov_iw", "porisk"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lora_rank", type=int, default=16)
    ap.add_argument("--lora_from_layer", type=int, default=12)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--refresh_every", type=int, default=30)
    ap.add_argument("--n_score_A", type=int, default=300)
    ap.add_argument("--n_perm", type=int, default=10)
    ap.add_argument("--rf_trees", type=int, default=100)
    ap.add_argument("--top_k", type=int, default=8)
    ap.add_argument("--shap_monitor", action="store_true",
                    help="log SHAP of the PO pseudo-outcome regression at each refresh (porisk arm)")
    ap.add_argument("--shap_null", type=int, default=9)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--uniform_mix", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max_eval", type=int, default=0, help="truncate eval sets (smoke tests)")
    ap.add_argument("--features", choices=["embed", "tfidf"], default="tfidf")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "rlvr"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    data = build_pair(args.pair, seed=0)
    if args.max_eval:
        data["eval_A"], data["eval_B"] = data["eval_A"][: args.max_eval], data["eval_B"][: args.max_eval]
    print(f"[data] {args.pair}: " + ", ".join(f"{k}={len(v)}" for k, v in data.items()), flush=True)

    policy = Policy(args.model, args.lora_from_layer, args.lora_rank, args.lr, args.seed, getattr(torch, args.dtype))
    feats = {}
    # train_wall: GRPO steps + all FSDS work (features, scoring, RF fits); evaluation excluded.
    train_wall = 0.0
    if args.arm != "uniform":
        t0 = time.perf_counter()
        if args.features == "embed":
            fz = EmbeddingFeaturizer(policy.embed, seed=0)
            feats["train_A"], feats["probe_B"] = fz.fit_transform_many([data["train_A"], data["probe_B"]])
        else:
            fz = PromptFeaturizer(seed=0).fit(data["train_A"] + data["probe_B"])
            feats = {k: fz.transform(data[k]) for k in ("train_A", "probe_B")}
        feats["names"] = fz.names
        train_wall += time.perf_counter() - t0
        print(f"[feat] {args.features} features {feats['train_A'].shape} in {train_wall:.0f}s", flush=True)
    curve, train_log, fsds_log = [], [], []
    t_start = time.perf_counter()
    q = np.full(len(data["train_A"]), 1.0 / len(data["train_A"]))
    evaluate(policy, data, 0, curve, t_start, train_wall)
    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()
        skip = 0.0
        if args.arm != "uniform" and (step - 1) % args.refresh_every == 0:
            q = refresh_weights(args.arm, policy, data, feats, rng, args, fsds_log)
            last = fsds_log[-1]
            skip = last.get("shap_seconds", 0.0)
            print(f"[fsds] step {step - 1} " + " ".join(
                f"{k}={v:.3f}" for k, v in last.items() if isinstance(v, float)), flush=True)
            if "shap" in last:
                sh = last["shap"]
                print(f"[shap] status={sh['status']} po_r2={sh['po_r2']:.3f} stab={sh['rank_stability']:.2f} "
                      f"n_sig={sh['n_significant']} top={sh['top']}", flush=True)
            if "selected" in last:
                print(f"[fsds] selected={last['selected']}", flush=True)
        idx = rng.choice(len(q), size=args.batch, replace=False, p=q)
        stats = policy.grpo_step([data["train_A"][i] for i in idx], args.group, args.temperature)
        train_wall += time.perf_counter() - t0 - skip
        stats.update(step=step, wall=time.perf_counter() - t_start, train_wall=train_wall)
        train_log.append(stats)
        if step % 5 == 0:
            print(f"[train] step {step} reward={stats['reward']:.3f} zero_adv={stats['frac_zero_adv']:.2f} "
                  f"wall={stats['wall']:.0f}s", flush=True)
        if step % args.eval_every == 0:
            evaluate(policy, data, step, curve, t_start, train_wall)

    os.makedirs(os.path.join(args.out, args.pair), exist_ok=True)
    path = os.path.join(args.out, args.pair, f"{args.arm}_seed{args.seed}.json")
    with open(path, "w") as f:
        json.dump({"args": vars(args), "curve": curve, "train": train_log, "fsds": fsds_log}, f, indent=1)
    print(f"[done] wrote {path}", flush=True)


if __name__ == "__main__":
    main()
