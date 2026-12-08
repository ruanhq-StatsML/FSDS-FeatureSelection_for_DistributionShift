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
    Xm = X.copy()
    if drop_cols.size == 0:
        return Xm
    if baseline.name == "zero":
        Xm[:, drop_cols] = 0.0
    elif baseline.name == "mean_impute":
        ref = X if X_ref is None else X_ref
        Xm[:, drop_cols] = ref[:, drop_cols].mean(axis=0, keepdims=True)
    elif baseline.name == "shuffle_atom":
        for c in drop_cols:
            Xm[:, c] = rng.permutation(Xm[:, c])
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

    def _mask_value(
        self,
        X: np.ndarray,
        kept_atoms: Sequence[str],
        row_value_fn: Callable[[np.ndarray], float],
        X_ref: Optional[np.ndarray],
        rng: np.random.Generator,
    ) -> float:
        keep_cols = self.atomizer.columns_for(kept_atoms)
        all_cols = np.arange(X.shape[1])
        drop = np.setdiff1d(all_cols, keep_cols)
        Xm = _apply_baseline(X, drop, self.baseline, X_ref, rng)
        return float(row_value_fn(Xm))

    def explain_batch(
        self,
        X: np.ndarray,
        value_fn: Callable[[np.ndarray], np.ndarray],
        *,
        X_ref: Optional[np.ndarray] = None,
        use_v_po: bool = False,
        gamma: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Per-row hierarchical Shapley.

        value_fn(X) -> (n,) utilities (e.g. -loss or predicted margin).
        If use_v_po and gamma is provided, utility is -|gamma| under masking (ablation only).
        """
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        rng = np.random.default_rng(self.seed)
        modalities = self.atomizer.modalities
        modality_phi = {m: np.zeros(n) for m in modalities}
        atom_phi = {a: np.zeros(n) for a in self.atomizer.all_atoms}
        pair_phi = {f"{a}|{b}": np.zeros(n) for a, b in self.atomizer.pairwise_pairs}

        base_u = value_fn(X)
        if use_v_po:
            if gamma is None:
                raise ValueError("gamma required for v_PO")
            # Prefer coalitions that preserve high |Γ| mass when unmasked — diagnostic only.
            base_u = -np.abs(_as_arr(gamma))

        for i in range(n):
            Xi = X[i : i + 1]
            ref_i = None if X_ref is None else X_ref

            def row_u(Xm: np.ndarray) -> float:
                if use_v_po:
                    # Proxy: masked features → drop utility toward 0 (less identifiable risk)
                    # Use model value_fn on masked row as surrogate for E[Γ | S].
                    return float(value_fn(Xm)[0])
                return float(value_fn(Xm)[0])

            # 1) modality-level Shapley
            def v_mod(coal: Sequence[str]) -> float:
                atoms = []
                for m in coal:
                    atoms.extend(self.atomizer.modality_atoms[m])
                return self._mask_value(Xi, atoms, row_u, ref_i, rng)

            m_phi = monte_carlo_shapley(
                modalities, v_mod, n_perm=self.n_perm_modality, seed=self.seed + i
            )
            for m, v in m_phi.items():
                modality_phi[m][i] = v

            # 2) within-modality top-k atoms (conditioned on keeping that modality)
            for m in modalities:
                atoms = self.atomizer.modality_atoms[m]
                if not atoms:
                    continue
                # cheap pre-rank: leave-one-atom-out drop
                scores = []
                full = self._mask_value(Xi, atoms, row_u, ref_i, rng)
                for a in atoms:
                    kept = [x for x in atoms if x != a]
                    scores.append((a, full - self._mask_value(Xi, kept, row_u, ref_i, rng)))
                scores.sort(key=lambda t: abs(t[1]), reverse=True)
                top = [a for a, _ in scores[: self.top_k_atoms]]

                def v_atom(coal: Sequence[str]) -> float:
                    return self._mask_value(Xi, list(coal), row_u, ref_i, rng)

                a_phi = monte_carlo_shapley(
                    top, v_atom, n_perm=self.n_perm_atom, seed=self.seed + 1000 + i
                )
                for a, v in a_phi.items():
                    atom_phi[a][i] = v

            # 3) pre-registered pairwise interactions (Owen-style pairwise only)
            for a, b in self.atomizer.pairwise_pairs:
                v_ab = self._mask_value(Xi, [a, b], row_u, ref_i, rng)
                v_a = self._mask_value(Xi, [a], row_u, ref_i, rng)
                v_b = self._mask_value(Xi, [b], row_u, ref_i, rng)
                v_0 = self._mask_value(Xi, [], row_u, ref_i, rng)
                # interaction = v({a,b}) - v({a}) - v({b}) + v({})
                pair_phi[f"{a}|{b}"][i] = v_ab - v_a - v_b + v_0

        sample_s = np.zeros(n)
        for a, arr in atom_phi.items():
            sample_s += np.abs(arr)
        for m, arr in modality_phi.items():
            sample_s += 0.25 * np.abs(arr)

        return {
            "sample_s": sample_s,
            "modality_phi": modality_phi,
            "atom_phi": atom_phi,
            "pair_phi": pair_phi,
            "base_utility": base_u,
        }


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
