"""Hierarchical / Owen-style tokenShap for modality blocks + atoms."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


ValueFn = Callable[[np.ndarray, Sequence[str]], float]
# value_fn(X_masked_row_or_batch, kept_atom_ids) -> scalar (higher = better for the model task;
# for loss-based v(S) we return negative loss so Shapley "importance" is positive for harmful atoms)


@dataclass(frozen=True)
class BaselineSpec:
    """Pre-registered baseline. Changing this changes Shapley — treat as a config version."""

    name: str = "mean_impute"
    # mean_impute | zero | shuffle_atom | modality_dropout


@dataclass
class Atomizer:
    """Maps modalities -> atom feature index groups.

    Example atoms: text_tok_0..k, image_patch_0..m. Features may be multi-dim per atom.
    """

    modality_atoms: Dict[str, List[str]]
    atom_columns: Dict[str, np.ndarray]
    pairwise_pairs: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def modalities(self) -> List[str]:
        return list(self.modality_atoms.keys())

    @property
    def all_atoms(self) -> List[str]:
        out: List[str] = []
        for m in self.modalities:
            out.extend(self.modality_atoms[m])
        return out

    def columns_for(self, atom_ids: Sequence[str]) -> np.ndarray:
        cols = [self.atom_columns[a] for a in atom_ids]
        if not cols:
            return np.array([], dtype=int)
        return np.unique(np.concatenate(cols))


def _apply_baseline(
    X: np.ndarray,
    drop_cols: np.ndarray,
    baseline: BaselineSpec,
    X_ref: Optional[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """Mask dropped columns.

    mean_impute honors any explicit X_ref, including a 1-row precomputed mean.
    Callers must not alias a single-row X as its own X_ref (explain_global sets
    ref=None in that case). shuffle_atom still needs a multi-row replacement pool.
    """
    Xm = X.copy()
    if drop_cols.size == 0:
        return Xm
    ref = None if X_ref is None else np.asarray(X_ref, dtype=float)
    if baseline.name == "zero":
        Xm[:, drop_cols] = 0.0
    elif baseline.name == "mean_impute":
        # Explicit X_ref (even 1-row mean vector) wins; else batch mean; else zeros.
        if ref is not None and ref.shape[0] >= 1:
            Xm[:, drop_cols] = ref[:, drop_cols].mean(axis=0, keepdims=True)
        elif X.shape[0] > 1:
            Xm[:, drop_cols] = X[:, drop_cols].mean(axis=0, keepdims=True)
        else:
            Xm[:, drop_cols] = 0.0
    elif baseline.name == "shuffle_atom":
        # Draw replacements from the reference pool (or multi-row X), never permute a 1-row slice.
        pool = ref if (ref is not None and ref.shape[0] > 1) else (X if X.shape[0] > 1 else None)
        for c in drop_cols:
            if pool is None:
                Xm[:, c] = 0.0
            else:
                Xm[:, c] = pool[rng.integers(0, len(pool), size=Xm.shape[0]), c]
    elif baseline.name == "modality_dropout":
        Xm[:, drop_cols] = 0.0
    else:
        raise ValueError(f"unknown baseline {baseline.name}")
    return Xm


def monte_carlo_shapley(
    players: Sequence[str],
    value_fn: Callable[[Sequence[str]], float],
    n_perm: int = 64,
    seed: int = 0,
) -> Dict[str, float]:
    """Classic Monte Carlo Shapley on a small player set (modalities / top-k atoms)."""
    players = list(players)
    p = len(players)
    if p == 0:
        return {}
    rng = np.random.default_rng(seed)
    phi = {a: 0.0 for a in players}
    v_empty = value_fn([])
    for _ in range(n_perm):
        order = rng.permutation(p)
        coalition: List[str] = []
        v_prev = v_empty
        for idx in order:
            coalition.append(players[int(idx)])
            v_now = value_fn(coalition)
            phi[players[int(idx)]] += v_now - v_prev
            v_prev = v_now
    for a in players:
        phi[a] /= float(n_perm)
    return phi


@dataclass
class HierarchicalTokenShap:
    atomizer: Atomizer
    baseline: BaselineSpec = BaselineSpec("mean_impute")
    n_perm_modality: int = 32
    n_perm_atom: int = 48
    top_k_atoms: int = 4
    seed: int = 2026

    def _mask_batch(
        self,
        X: np.ndarray,
        kept_atoms: Sequence[str],
        X_ref: Optional[np.ndarray],
        rng: np.random.Generator,
    ) -> np.ndarray:
        keep_cols = self.atomizer.columns_for(kept_atoms)
        all_cols = np.arange(X.shape[1])
        drop = np.setdiff1d(all_cols, keep_cols)
        return _apply_baseline(X, drop, self.baseline, X_ref, rng)

    def _mask_value(
        self,
        X: np.ndarray,
        kept_atoms: Sequence[str],
        batch_value_fn: Callable[[np.ndarray], float],
        X_ref: Optional[np.ndarray],
        rng: np.random.Generator,
    ) -> float:
        return float(batch_value_fn(self._mask_batch(X, kept_atoms, X_ref, rng)))

    def explain_global(
        self,
        X: np.ndarray,
        value_fn: Callable[[np.ndarray], np.ndarray],
        *,
        X_ref: Optional[np.ndarray] = None,
        use_v_po: bool = False,
        gamma: Optional[np.ndarray] = None,
    ) -> Dict:
        """Batch-mean hierarchical Shapley (fast path for Method B).

        Computes one set of modality/atom/pairwise attributions on the batch, then
        projects to row scores via local activation against the pre-registered baseline.
        """
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.seed)
        # Never alias a single-row X as its own ref (would make mean_impute a no-op).
        if X_ref is not None:
            ref = np.asarray(X_ref, dtype=float)
        elif X.shape[0] > 1:
            ref = X
        else:
            ref = None
        modalities = self.atomizer.modalities

        # Method A: v_PO(S) ≈ mean τ̂(X_masked); fit τ̂ on (X, Γ) so masking changes utility.
        po_predictor = None
        if use_v_po:
            if gamma is None:
                raise ValueError("gamma required for v_PO")
            from sklearn.ensemble import RandomForestRegressor

            g = _as_arr(gamma)
            if len(g) != len(X):
                raise ValueError("gamma length must match X rows for v_PO")
            po_predictor = RandomForestRegressor(
                n_estimators=40,
                max_depth=5,
                min_samples_leaf=max(1, len(X) // 50),
                random_state=self.seed + 9,
                n_jobs=1,
            ).fit(X, g)

        def batch_u(Xm: np.ndarray) -> float:
            # Use mean |utility| so opposite-signed row effects (e.g. ± interactions)
            # do not cancel under a batch-mean set function.
            if po_predictor is not None:
                return float(np.mean(np.abs(po_predictor.predict(Xm))))
            return float(np.mean(np.abs(value_fn(Xm))))

        def v_mod(coal: Sequence[str]) -> float:
            atoms: List[str] = []
            for m in coal:
                atoms.extend(self.atomizer.modality_atoms[m])
            return self._mask_value(X, atoms, batch_u, ref, rng)

        modality_phi = monte_carlo_shapley(
            modalities, v_mod, n_perm=self.n_perm_modality, seed=self.seed
        )

        atom_phi: Dict[str, float] = {a: 0.0 for a in self.atomizer.all_atoms}
        # Always keep pre-registered pairwise atoms in the within-modality player set
        # so planted cross-modal interactions are not dropped by top-k screening.
        paired_atoms = {a for pair in self.atomizer.pairwise_pairs for a in pair}
        for m in modalities:
            atoms = self.atomizer.modality_atoms[m]
            if not atoms:
                continue
            full = self._mask_value(X, atoms, batch_u, ref, rng)
            scores = []
            for a in atoms:
                kept = [x for x in atoms if x != a]
                scores.append((a, full - self._mask_value(X, kept, batch_u, ref, rng)))
            scores.sort(key=lambda t: abs(t[1]), reverse=True)
            top = [a for a, _ in scores[: self.top_k_atoms]]
            for a in atoms:
                if a in paired_atoms and a not in top:
                    top.append(a)

            def v_atom(coal: Sequence[str]) -> float:
                return self._mask_value(X, list(coal), batch_u, ref, rng)

            a_phi = monte_carlo_shapley(
                top, v_atom, n_perm=self.n_perm_atom, seed=self.seed + 17
            )
            atom_phi.update(a_phi)

        pair_phi: Dict[str, float] = {}
        for a, b in self.atomizer.pairwise_pairs:
            v_ab = self._mask_value(X, [a, b], batch_u, ref, rng)
            v_a = self._mask_value(X, [a], batch_u, ref, rng)
            v_b = self._mask_value(X, [b], batch_u, ref, rng)
            v_0 = self._mask_value(X, [], batch_u, ref, rng)
            pair_phi[f"{a}|{b}"] = v_ab - v_a - v_b + v_0

        sample_s = self.row_scores_from_global(X, atom_phi, modality_phi, pair_phi, X_ref=ref)
        return {
            "sample_s": sample_s,
            "modality_phi": modality_phi,
            "atom_phi": atom_phi,
            "pair_phi": pair_phi,
            "base_utility": value_fn(X),
            "mode": "global",
        }

    def row_scores_from_global(
        self,
        X: np.ndarray,
        atom_phi: Dict[str, float],
        modality_phi: Dict[str, float],
        pair_phi: Dict[str, float],
        *,
        X_ref: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """s_i = Σ_j |ϕ_j| · activation_{ij} (+ modality / pairwise terms)."""
        X = np.asarray(X, dtype=float)
        ref = X if X_ref is None else np.asarray(X_ref, dtype=float)
        n = X.shape[0]
        s = np.zeros(n)
        for a, phi in atom_phi.items():
            cols = self.atomizer.atom_columns[a]
            act = np.mean(np.abs(X[:, cols] - ref[:, cols].mean(axis=0)), axis=1)
            s += abs(float(phi)) * act
        for m, phi in modality_phi.items():
            cols = self.atomizer.columns_for(self.atomizer.modality_atoms[m])
            if cols.size == 0:
                continue
            act = np.mean(np.abs(X[:, cols] - ref[:, cols].mean(axis=0)), axis=1)
            s += 0.25 * abs(float(phi)) * act
        for key, phi in pair_phi.items():
            a, b = key.split("|", 1)
            cols_a = self.atomizer.atom_columns[a]
            cols_b = self.atomizer.atom_columns[b]
            # Product of per-atom activations: matches planted cross-modal interactions.
            act_a = np.mean(np.abs(X[:, cols_a] - ref[:, cols_a].mean(axis=0)), axis=1)
            act_b = np.mean(np.abs(X[:, cols_b] - ref[:, cols_b].mean(axis=0)), axis=1)
            s += abs(float(phi)) * act_a * act_b
        return s

    def explain_batch(
        self,
        X: np.ndarray,
        value_fn: Callable[[np.ndarray], np.ndarray],
        *,
        X_ref: Optional[np.ndarray] = None,
        use_v_po: bool = False,
        gamma: Optional[np.ndarray] = None,
    ) -> Dict:
        """Alias to the polished global path (Method B default)."""
        return self.explain_global(
            X, value_fn, X_ref=X_ref, use_v_po=use_v_po, gamma=gamma
        )

    def attribution_hit_rate(
        self,
        atom_phi: Dict[str, float],
        planted: Sequence[str],
        top_k: int = 3,
    ) -> float:
        ranked = sorted(atom_phi.items(), key=lambda t: abs(t[1]), reverse=True)
        top = {a for a, _ in ranked[:top_k]}
        if not planted:
            return 0.0
        return float(len(top.intersection(planted)) / len(set(planted)))


def _as_arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float).ravel()


def build_block_atomizer(
    modality_dims: Dict[str, int],
    atoms_per_modality: Optional[Dict[str, int]] = None,
    pairwise: Optional[List[Tuple[str, str]]] = None,
) -> Atomizer:
    """Split contiguous feature blocks into equal-sized atoms per modality."""
    atoms_per_modality = atoms_per_modality or {m: min(4, d) for m, d in modality_dims.items()}
    modality_atoms: Dict[str, List[str]] = {}
    atom_columns: Dict[str, np.ndarray] = {}
    offset = 0
    for m, d in modality_dims.items():
        k = max(1, int(atoms_per_modality[m]))
        sizes = [d // k] * k
        for i in range(d % k):
            sizes[i] += 1
        names = []
        col = offset
        for j, sz in enumerate(sizes):
            if sz == 0:
                continue
            name = f"{m}_atom{j}"
            names.append(name)
            atom_columns[name] = np.arange(col, col + sz)
            col += sz
        modality_atoms[m] = names
        offset += d
    return Atomizer(
        modality_atoms=modality_atoms,
        atom_columns=atom_columns,
        pairwise_pairs=list(pairwise or []),
    )
