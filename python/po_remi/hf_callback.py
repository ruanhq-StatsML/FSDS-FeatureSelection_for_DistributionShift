"""Optional HuggingFace Trainer hook: freeze model, pool hidden states, reweight.

Drop-in sketch for a real Pythia/TinyLlama loop. The statistical core is unchanged:
``POReMiEngine`` still consumes (X=mean-pooled last hidden, y=next-token loss).
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from po_remi_engine import DomainSnapshot, DoReMiEngine, POReMiEngine


@torch.no_grad()
def extract_xy_arrays(model, batch) -> Tuple[np.ndarray, np.ndarray]:
    """Mean-pool last hidden states as X; token NLL as y. Does not wrap DomainSnapshot."""
    out = model(**batch, output_hidden_states=True)
    hidden = out.hidden_states[-1]  # (B, T, H)
    mask = batch["attention_mask"].unsqueeze(-1).float()
    X = ((hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)).detach().cpu().numpy()
    logits = out.logits[:, :-1].contiguous()
    labels = batch["labels"][:, 1:].contiguous()
    vocab = logits.size(-1)
    nll = torch.nn.functional.cross_entropy(
        logits.reshape(-1, vocab), labels.reshape(-1), reduction="none", ignore_index=-100
    ).view(labels.shape)
    valid = (labels != -100).float()
    y = ((nll * valid).sum(1) / valid.sum(1).clamp_min(1.0)).detach().cpu().numpy()
    return X, y


class DomainMixCallback:
    """Call ``maybe_reweight`` every ``every`` optimizer steps from the training loop."""

    def __init__(
        self,
        method: str,
        domains: Sequence[str],
        val_loaders: Mapping[str, object],
        every: int = 200,
        device: str = "cpu",
        **engine_kw,
    ):
        self.method = method
        self.domains = tuple(domains)
        self.val_loaders = val_loaders
        self.every = every
        self.device = device
        if method == "doremi":
            self.engine = DoReMiEngine(domains=self.domains, **engine_kw)
        elif method == "po_remi":
            self.engine = POReMiEngine(domains=self.domains, **engine_kw)
        else:
            raise ValueError(method)
        self.probs = dict(self.engine.probs)
        self._ref_set = False

    def _snapshots(self, model) -> Dict[str, DomainSnapshot]:
        was_training = bool(getattr(model, "training", False))
        model.eval()
        try:
            snaps = {}
            for d, loader in self.val_loaders.items():
                Xs, ys = [], []
                for batch in loader:
                    batch = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in batch.items()}
                    X, y = extract_xy_arrays(model, batch)
                    Xs.append(X)
                    ys.append(y)
                snaps[d] = DomainSnapshot(d, np.vstack(Xs), np.concatenate(ys))
                if len(snaps[d].X) < 8:
                    raise ValueError(f"{d}: need >=8 pooled validation rows, got {len(snaps[d].X)}")
            return snaps
        finally:
            if was_training:
                model.train()

    def maybe_reweight(self, model, step: int) -> Optional[Dict[str, float]]:
        if step % self.every != 0:
            return None
        snaps = self._snapshots(model)
        if not self._ref_set:
            self.engine.set_reference(snaps)
            self._ref_set = True
        upd = self.engine.update(step, snaps)
        self.probs = dict(upd.domain_probs)
        return self.probs
