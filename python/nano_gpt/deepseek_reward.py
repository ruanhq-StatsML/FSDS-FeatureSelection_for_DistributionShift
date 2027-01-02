"""DeepSeek-backed reward synthesis for drift-aware post-training.

Polished form:

  r_cal  = calibrate(r_deepseek)                         # rank / z-score within batch
  r_syn  = λ_b * r_cal
         - λ_c * 1[concept] * strength * 1[source=target] * (0.5 + 0.5 φ)
         + λ_i * invariance(syntax-aug)

Concept penalty is **source-conditional** (only the drifted mix key, usually
finance). Benign batches pass through with λ_c = 0. Sample weights are
softmax(r_syn / T) with a per-source mass floor so generative data is not
starved.

Backends: heuristic | api (DEEPSEEK_API_KEY) | hf_local.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from drift_aware import DriftConfig, DriftReport


FINANCE_LEXICON = {
    "fed", "yield", "bond", "equity", "fx", "volatility", "credit", "spread",
    "earnings", "cpi", "fomc", "rate", "bps", "var", "momentum", "factor",
    "liquidity", "default", "oil", "usd", "bank", "risk", "macro", "guidance",
    "payrolls", "inventory", "hawkish", "dovish", "basis", "swap", "alpha",
}
STORY_MARKERS = {
    "once", "upon", "friend", "friends", "laughed", "played", "teacher",
    "brave", "magic", "happy", "story", "tiny", "kind", "sun", "home",
}


@dataclass
class DeepSeekRewardConfig:
    enable: bool = True
    backend: str = "heuristic"  # heuristic | api | hf_local
    model: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    api_base: str = "https://api.deepseek.com"
    api_model: str = "deepseek-chat"
    api_key_env: str = "DEEPSEEK_API_KEY"
    timeout_s: float = 30.0
    lambda_base: float = 1.0
    lambda_concept: float = 0.90
    lambda_invariance: float = 0.12
    domain_bias: float = 0.05          # mild finance lexicon bonus (not a hard prior)
    calibrate: str = "rank"            # none | zscore | rank
    weight_temperature: float = 0.55
    source_floor: float = 0.20         # soft starvation guard (applied after concept penalty)
    target_source: str = "finance"
    temperature: float = 0.0
    max_tokens: int = 8
    seed: int = 0

    @classmethod
    def from_mapping(cls, raw: Optional[Mapping]) -> "DeepSeekRewardConfig":
        if not raw:
            return cls(enable=False)
        flat = dict(raw)
        if isinstance(flat.get("reward"), Mapping):
            reward = dict(flat.pop("reward"))
            for k, v in reward.items():
                flat.setdefault(k, v)
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in flat.items() if k in known})


@dataclass
class RewardSample:
    prompt: str
    completion: str
    source: str = "finance"
    meta: Dict = field(default_factory=dict)


@dataclass
class SynthesizedReward:
    r_base: np.ndarray
    r_cal: np.ndarray
    r_syn: np.ndarray
    invariance: np.ndarray
    sample_weights: np.ndarray
    concept_penalty: float
    backend: str
    finance_weight_mass: float
    finance_weight_mass_raw: float
    report: Optional[dict] = None

    def to_dict(self) -> dict:
        return {
            "r_base_mean": float(np.mean(self.r_base)),
            "r_cal_mean": float(np.mean(self.r_cal)),
            "r_syn_mean": float(np.mean(self.r_syn)),
            "r_syn_std": float(np.std(self.r_syn)),
            "invariance_mean": float(np.mean(self.invariance)),
            "concept_penalty": self.concept_penalty,
            "finance_weight_mass": self.finance_weight_mass,
            "finance_weight_mass_raw": self.finance_weight_mass_raw,
            "sample_weight_mean": float(np.mean(self.sample_weights)),
            "sample_weight_std": float(np.std(self.sample_weights)),
            "backend": self.backend,
            "report": self.report,
        }


def calibrate_scores(r: np.ndarray, how: str = "rank") -> np.ndarray:
    r = np.asarray(r, dtype=np.float64)
    if len(r) == 0 or how == "none":
        return r
    if how == "zscore":
        return (r - r.mean()) / (r.std() + 1e-8)
    if how == "rank":
        # average ranks → [0, 1]
        order = r.argsort().argsort().astype(np.float64)
        return order / max(1, len(r) - 1)
    raise ValueError(f"Unknown calibrate={how!r}")


def enforce_source_floor(weights: np.ndarray, sources: Sequence[str],
                         target: str, floor: float) -> np.ndarray:
    """Keep non-target sources from being starved after softmax weighting.

    Returns mean-1 weights (convenient for weighted SFT).
    """
    w = np.asarray(weights, dtype=np.float64).copy()
    if len(w) == 0:
        return w
    w = w / (w.sum() + 1e-12)
    if floor <= 0:
        return w * len(w)
    sources = list(sources)
    non = np.array([s != target for s in sources], dtype=bool)
    if not non.any() or not (~non).any():
        return w * len(w)
    mass_non = float(w[non].sum())
    if mass_non < floor:
        w[non] *= floor / (mass_non + 1e-12)
        w[~non] *= (1.0 - floor) / (w[~non].sum() + 1e-12)
        w = w / (w.sum() + 1e-12)
    return w * len(w)


class DeepSeekRewardBackend:
    """Score (prompt, completion) pairs; higher is better."""

    def __init__(self, cfg: DeepSeekRewardConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self._tok = None
        self._model = None

    def score_batch(self, samples: Sequence[RewardSample]) -> np.ndarray:
        if not samples:
            return np.zeros(0, dtype=np.float64)
        backend = self.cfg.backend
        if backend == "heuristic":
            return self._score_heuristic(samples)
        if backend == "api":
            return self._score_api(samples)
        if backend == "hf_local":
            return self._score_hf_local(samples)
        raise ValueError(f"Unknown DeepSeek backend={backend!r}")

    def _score_heuristic(self, samples: Sequence[RewardSample]) -> np.ndarray:
        """Domain-aware quality score without starving non-finance sources."""
        out = np.zeros(len(samples), dtype=np.float64)
        for i, s in enumerate(samples):
            text = s.completion.strip()
            low = text.lower()
            toks = re.findall(r"[a-z0-9%$\.\-]+", low)
            n = max(1, len(toks))
            length = float(np.clip(len(toks) / 28.0, 0.0, 1.0))
            # prefer complete sentences / punctuation
            structure = 0.5 * (1.0 if text[:1].isupper() else 0.0) + 0.5 * (1.0 if re.search(r"[.!?]$", text) else 0.0)
            specificity = 1.0 if re.search(r"\d", text) else 0.0
            junk = 1.0 if (len(set(toks)) / n < 0.35 or len(toks) < 4) else 0.0
            # Shared quality — numbers help but do not dominate (stories stay competitive).
            quality = 0.45 * length + 0.30 * structure + 0.10 * specificity + 0.15 * (1.0 - junk)

            if s.source == "finance":
                lex = sum(1 for t in toks if t in FINANCE_LEXICON) / n
                quality = quality + self.cfg.domain_bias * (0.5 + 0.5 * lex)
            else:
                narr = sum(1 for t in toks if t in STORY_MARKERS) / n
                quality = quality + 0.10 * (0.5 + 0.5 * narr)
            out[i] = quality
        # tiny jitter only to break exact ties
        out = out + 1e-4 * self.rng.random(len(out))
        return out

    def _score_api(self, samples: Sequence[RewardSample]) -> np.ndarray:
        key = os.environ.get(self.cfg.api_key_env, "")
        if not key:
            return self._score_heuristic(samples)
        scores = []
        for s in samples:
            rubric = (
                "Score the assistant completion 0-10 for usefulness and faithfulness "
                "in the given domain. Reply with ONLY a number.\n"
                f"Domain: {s.source}\nUser: {s.prompt}\nAssistant: {s.completion}\nScore:"
            )
            body = {
                "model": self.cfg.api_model,
                "temperature": self.cfg.temperature,
                "max_tokens": self.cfg.max_tokens,
                "messages": [{"role": "user", "content": rubric}],
            }
            req = urllib.request.Request(
                f"{self.cfg.api_base.rstrip('/')}/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
                    payload = json.loads(resp.read().decode())
                text = payload["choices"][0]["message"]["content"]
                m = re.search(r"-?\d+(\.\d+)?", text)
                scores.append(float(m.group()) / 10.0 if m else 0.0)
            except (urllib.error.URLError, KeyError, ValueError, TimeoutError):
                scores.append(float(self._score_heuristic([s])[0]))
        return np.asarray(scores, dtype=np.float64)

    def _score_hf_local(self, samples: Sequence[RewardSample]) -> np.ndarray:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            return self._score_heuristic(samples)

        if self._model is None:
            self._tok = AutoTokenizer.from_pretrained(self.cfg.model, trust_remote_code=True)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.cfg.model, trust_remote_code=True, torch_dtype=torch.float32
            )
            self._model.eval()
            if self._tok.pad_token is None:
                self._tok.pad_token = self._tok.eos_token

        scores = []
        with torch.no_grad():
            for s in samples:
                text = f"{s.prompt}\n{s.completion}"
                enc = self._tok(text, return_tensors="pt")
                out = self._model(**enc, labels=enc["input_ids"])
                scores.append(float(-out.loss.detach().cpu()))
        arr = np.asarray(scores, dtype=np.float64)
        return (arr - arr.min()) / (np.ptp(arr) + 1e-12)


def _aug_text(text: str, rng: np.random.Generator) -> str:
    """Mild syntax noise (benign-style); should barely move a robust reward."""
    toks = text.split()
    if len(toks) < 4:
        return text
    for _ in range(2):
        i = int(rng.integers(0, len(toks) - 1))
        toks[i], toks[i + 1] = toks[i + 1], toks[i]
    return " ".join(toks)


class DeepSeekDriftRewardSynthesizer:
    """Combine DeepSeek base reward with drift-aware concept / invariance terms."""

    def __init__(self, deepseek_cfg: DeepSeekRewardConfig, drift_cfg: Optional[DriftConfig] = None):
        self.cfg = deepseek_cfg
        self.drift_cfg = drift_cfg or DriftConfig(enable=True)
        self.backend = DeepSeekRewardBackend(deepseek_cfg)
        self.rng = np.random.default_rng(deepseek_cfg.seed)

    def synthesize(
        self,
        samples: Sequence[RewardSample],
        report: Optional[DriftReport] = None,
        local_drift: Optional[np.ndarray] = None,
    ) -> SynthesizedReward:
        n = len(samples)
        if not self.cfg.enable or n == 0:
            z = np.zeros(n, dtype=np.float64)
            return SynthesizedReward(z, z, z, z, np.ones(max(n, 1)), 0.0, self.cfg.backend, 0.0, 0.0)

        r_base = self.backend.score_batch(samples)
        r_cal = calibrate_scores(r_base, self.cfg.calibrate)

        aug_samples = [
            RewardSample(s.prompt, _aug_text(s.completion, self.rng), s.source, s.meta)
            for s in samples
        ]
        r_aug = calibrate_scores(self.backend.score_batch(aug_samples), self.cfg.calibrate)
        invariance = 1.0 - np.clip(np.abs(r_cal - r_aug), 0.0, 1.0)

        concept = bool(report.concept) if report is not None else False
        strength = float(report.strength) if report is not None else 0.0
        if report is not None and self.drift_cfg.benign_passthrough and report.benign:
            concept, strength = False, 0.0

        if local_drift is None:
            phi = np.zeros(n, dtype=np.float64)
        else:
            phi = np.asarray(local_drift, dtype=np.float64)
            if len(phi) != n:
                # resample to corpus length
                phi = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(phi)), phi)
            phi = (phi - phi.min()) / (np.ptp(phi) + 1e-12)

        is_target = np.array([s.source == self.cfg.target_source for s in samples], dtype=np.float64)
        concept_penalty = self.cfg.lambda_concept * float(concept) * strength
        # Source-conditional: only penalize the drifted mix key (finance).
        r_syn = (
            self.cfg.lambda_base * r_cal
            - concept_penalty * is_target * (0.5 + 0.5 * phi)
            + self.cfg.lambda_invariance * invariance
        )

        # Softmax weights with temperature + soft source floor
        z = (r_syn - r_syn.mean()) / (r_syn.std() + 1e-8)
        w_raw = np.exp(np.clip(z / max(self.cfg.weight_temperature, 1e-3), -8, 8))
        w_raw = w_raw / (w_raw.sum() + 1e-12)
        fin_raw = float(w_raw[is_target.astype(bool)].sum()) if is_target.any() else 0.0
        w = enforce_source_floor(
            w_raw,
            [s.source for s in samples],
            self.cfg.target_source,
            self.cfg.source_floor,
        )
        fin_mass = float(w[is_target.astype(bool)].sum() / (w.sum() + 1e-12)) if is_target.any() else 0.0

        return SynthesizedReward(
            r_base=r_base,
            r_cal=r_cal,
            r_syn=r_syn,
            invariance=invariance,
            sample_weights=w,
            concept_penalty=concept_penalty,
            backend=self.cfg.backend,
            finance_weight_mass=fin_mass,
            finance_weight_mass_raw=fin_raw,
            report=None if report is None else report.to_dict(),
        )

    def preference_pairs(
        self,
        samples: Sequence[RewardSample],
        rewards: np.ndarray,
        max_pairs: int = 32,
        min_margin: float = 0.05,
    ) -> List[Dict]:
        """Build DPO pairs **within the same prompt** (chosen vs rejected completions)."""
        by_prompt: Dict[str, List[int]] = {}
        for i, s in enumerate(samples):
            by_prompt.setdefault(s.prompt, []).append(i)
        pairs = []
        for prompt, idxs in by_prompt.items():
            if len(idxs) < 2:
                continue
            order = sorted(idxs, key=lambda i: rewards[i], reverse=True)
            a, b = order[0], order[-1]
            margin = float(rewards[a] - rewards[b])
            if margin < min_margin:
                continue
            pairs.append({
                "prompt": prompt,
                "chosen": samples[a].completion,
                "rejected": samples[b].completion,
                "margin": margin,
                "source_win": samples[a].source,
                "source_lose": samples[b].source,
            })
            if len(pairs) >= max_pairs:
                break
        return pairs
