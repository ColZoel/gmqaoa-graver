"""Post-processing of zero-cost samples, as GAMA can do it without ground truth:
drop the zero vector, canonicalize sign, keep the ⊑-minimal vectors collected so far."""
from __future__ import annotations

import numpy as np

from .graver import canonicalize, conf_geq, conf_leq


class CollectedSet:
    """Antichain (up to sign) of the ⊑-minimal vectors among everything added so far."""

    def __init__(self, n_vars: int):
        self.M = np.zeros((0, n_vars), dtype=np.int64)
        self.seen: set[tuple] = set()

    def __len__(self) -> int:
        return len(self.M)

    def add(self, v: np.ndarray) -> tuple[bool, np.ndarray]:
        """Offer one integer vector. Returns (set changed, row indices removed from the old set)."""
        none = np.zeros(0, dtype=np.int64)
        v = np.asarray(v, dtype=np.int64)
        if not v.any():
            return False, none
        v = canonicalize(v)[0]
        key = tuple(v.tolist())
        if key in self.seen:
            return False, none           # already kept, or already known to be non-minimal
        self.seen.add(key)
        M = self.M
        if len(M) and (conf_geq(v, M).any() or conf_geq(v, -M).any()):
            return False, none           # something collected is ⊑ v (up to sign)
        dominated = conf_leq(v, M) | conf_leq(-v, M) if len(M) else np.zeros(0, dtype=bool)
        removed = np.flatnonzero(dominated)
        self.M = np.vstack([M[~dominated], v[None, :]])
        return True, removed


def collect(vectors: np.ndarray) -> np.ndarray:
    """Collected set after a whole stream of zero-cost integer vectors."""
    vectors = np.atleast_2d(vectors)
    cs = CollectedSet(vectors.shape[1])
    for v in vectors:
        cs.add(v)
    return cs.M


def score(collected: np.ndarray, graver: np.ndarray) -> dict:
    """Score a collected set against the true Graver basis (both canonical, up to sign)."""
    G = {tuple(g) for g in np.asarray(graver).tolist()}
    C = {tuple(c) for c in np.asarray(collected).tolist()}
    hit = len(G & C)
    return {"recovered": hit, "fraction": hit / len(G) if G else float("nan"), "spurious": len(C - G)}
