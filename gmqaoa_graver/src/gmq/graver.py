"""Graver bases (4ti2 with on-disk cache), conformal order, kernel-box ground truth."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import BOX_HI, BOX_LO, CACHE_DIR


# ---------------------------------------------------------------- conformal order
def canonicalize(V: np.ndarray) -> np.ndarray:
    """Flip signs so the first nonzero entry of every row is positive."""
    V = np.atleast_2d(np.asarray(V, dtype=np.int64)).copy()
    nz = V != 0
    first = np.argmax(nz, axis=1)
    lead = V[np.arange(len(V)), first]
    V[lead < 0] *= -1
    return V


def conf_leq(u: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Row mask: u ⊑ V[i] (same sign where u is nonzero, |u| <= |V[i]|)."""
    return (np.abs(u) <= np.abs(V)).all(axis=1) & (u * V >= 0).all(axis=1)


def conf_geq(v: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Row mask: U[i] ⊑ v."""
    return (np.abs(U) <= np.abs(v)).all(axis=1) & (U * v >= 0).all(axis=1)


def minimal_up_to_sign(V: np.ndarray) -> np.ndarray:
    """Brute-force ⊑-minimal nonzero rows of V, canonicalized and deduplicated."""
    V = np.asarray(V, dtype=np.int64)
    V = V[(V != 0).any(axis=1)]
    V = np.unique(canonicalize(V), axis=0)
    keep = []
    for i, v in enumerate(V):
        dom = conf_geq(v, V) | conf_geq(v, -V)
        dom[i] = False
        if not dom.any():
            keep.append(i)
    return V[keep]


def lexsorted(V: np.ndarray) -> np.ndarray:
    V = np.asarray(V, dtype=np.int64)
    if len(V) == 0:
        return V
    return V[np.lexsort(V.T[::-1])]


# ---------------------------------------------------------------- 4ti2
def _key(A: np.ndarray) -> str:
    A = np.asarray(A, dtype=np.int64)
    s = f"{A.shape[0]}x{A.shape[1]}:" + ",".join(map(str, A.ravel().tolist()))
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def _run_4ti2(A: np.ndarray) -> np.ndarray:
    exe = shutil.which("graver") or shutil.which("4ti2-graver")
    if exe is None:
        raise RuntimeError(
            "No cached Graver basis for this matrix and the 4ti2 `graver` executable "
            "is not on PATH (conda install -c conda-forge 4ti2)."
        )
    with tempfile.TemporaryDirectory() as d:
        mat = Path(d) / "prob.mat"
        rows = "\n".join(" ".join(map(str, r)) for r in A.tolist())
        mat.write_text(f"{A.shape[0]} {A.shape[1]}\n{rows}\n")
        subprocess.run([exe, "prob"], cwd=d, check=True, capture_output=True)
        txt = (Path(d) / "prob.gra").read_text().split()
    r, c = int(txt[0]), int(txt[1])
    return np.array(txt[2:], dtype=np.int64).reshape(r, c)


def graver_basis(A: np.ndarray, cache_dir: Path | None = None, use_cache: bool = True) -> np.ndarray:
    """Graver basis of A, one canonical representative per ± pair, lexicographically sorted."""
    A = np.asarray(A, dtype=np.int64)
    cache_dir = Path(cache_dir or CACHE_DIR / "graver")
    f = cache_dir / f"{_key(A)}.json"
    if use_cache and f.exists():
        G = np.array(json.loads(f.read_text())["graver"], dtype=np.int64).reshape(-1, A.shape[1])
        return G
    G = lexsorted(np.unique(canonicalize(_run_4ti2(A)), axis=0))
    cache_dir.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"tool": "4ti2 graver", "A": A.tolist(), "graver": G.tolist()}))
    return G


# ---------------------------------------------------------------- kernel box
def box_points(n_vars: int) -> np.ndarray:
    """All 4^n box points. Row i has x_v = ((i >> 2v) & 3) - 2, i.e. the binary-encoding state index."""
    idx = np.arange(4**n_vars, dtype=np.int64)
    X = np.empty((len(idx), n_vars), dtype=np.int8)
    for v in range(n_vars):
        X[:, v] = ((idx >> (2 * v)) & 3) + BOX_LO
    return X


def cost_histogram(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distinct values of ||A x||^2 over the box and their multiplicities.

    Dynamic programming over variables on the image vector A x; never enumerates 4^n states.
    """
    A = np.asarray(A, dtype=np.int64)
    level: dict[tuple, int] = {tuple([0] * A.shape[0]): 1}
    vals = range(BOX_LO, BOX_HI + 1)
    for v in range(A.shape[1]):
        col = A[:, v]
        nxt: dict[tuple, int] = {}
        for img, cnt in level.items():
            base = np.array(img, dtype=np.int64)
            for x in vals:
                k = tuple((base + x * col).tolist())
                nxt[k] = nxt.get(k, 0) + cnt
        level = nxt
    hist: dict[int, int] = {}
    for img, cnt in level.items():
        c = int(sum(t * t for t in img))
        hist[c] = hist.get(c, 0) + cnt
    costs = np.array(sorted(hist), dtype=np.int64)
    counts = np.array([hist[c] for c in costs], dtype=np.int64)
    return costs, counts


@dataclass
class KernelTruth:
    """Ground truth about the kernel box of one matrix."""

    A: np.ndarray
    n_vars: int
    zero_idx: np.ndarray        # box-state indices (binary-encoding order) with A x = 0
    zero_states: np.ndarray     # (m, n_vars) the zero-cost box points, zero vector included
    has_zero_vector: bool
    m: int                      # number of zero-cost box points, counting the zero vector
    rho: float                  # m / 4^n_vars
    canon_vecs: np.ndarray      # distinct sign classes among nonzero zero-cost points
    state_canon: np.ndarray     # (m,) class id of each zero-cost point, -1 for the zero vector
    canon_mult: np.ndarray      # box representatives per class (1 or 2)
    graver: np.ndarray          # full Graver basis from 4ti2 (canonical)
    graver_mult: np.ndarray     # box representatives of each Graver class: 0, 1 or 2
    graver_canon: np.ndarray    # class id of each Graver element, -1 if unreachable in the box
    canon_is_graver: np.ndarray
    costs: np.ndarray           # cost histogram over the box
    counts: np.ndarray

    @property
    def reachable(self) -> np.ndarray:
        return self.graver_mult > 0

    @property
    def ceiling(self) -> float:
        """Box ceiling: fraction of G(A) with at least one representative in the box."""
        return float(self.reachable.mean())

    def ceiling_truncated(self, width: int) -> tuple[int, float]:
        """Among Graver elements with max |entry| <= width (the only ones usable inside
        problem bounds of that width): how many there are and the fraction reachable."""
        usable = np.abs(self.graver).max(axis=1) <= width
        n = int(usable.sum())
        return n, float(self.reachable[usable].mean()) if n else float("nan")

    @property
    def class_probs(self) -> np.ndarray:
        """Probability of each *reachable* Graver class per zero-cost shot under fair sampling."""
        return self.graver_mult[self.reachable] / self.m


def kernel_truth(A: np.ndarray, graver: np.ndarray | None = None) -> KernelTruth:
    A = np.asarray(A, dtype=np.int64)
    n = A.shape[1]
    G = graver_basis(A) if graver is None else lexsorted(canonicalize(graver))
    X = box_points(n)
    zero_idx = np.flatnonzero(~(X.astype(np.int64) @ A.T).any(axis=1))
    Z = X[zero_idx].astype(np.int64)
    m = len(Z)
    nonzero = Z.any(axis=1)
    C = canonicalize(Z[nonzero])
    canon_vecs, inv, mult = np.unique(C, axis=0, return_inverse=True, return_counts=True)
    state_canon = np.full(m, -1, dtype=np.int64)
    state_canon[nonzero] = np.asarray(inv).ravel()
    lookup = {tuple(v): i for i, v in enumerate(canon_vecs.tolist())}
    graver_canon = np.array([lookup.get(tuple(g), -1) for g in G.tolist()], dtype=np.int64)
    inbox = lambda V: ((V >= BOX_LO) & (V <= BOX_HI)).all(axis=1)
    graver_mult = inbox(G).astype(np.int64) + inbox(-G).astype(np.int64)
    assert ((graver_mult > 0) == (graver_canon >= 0)).all()
    assert (mult[graver_canon[graver_canon >= 0]] == graver_mult[graver_mult > 0]).all()
    canon_is_graver = np.zeros(len(canon_vecs), dtype=bool)
    canon_is_graver[graver_canon[graver_canon >= 0]] = True
    costs, counts = cost_histogram(A)
    assert costs[0] == 0 and counts[0] == m and counts.sum() == 4**n
    return KernelTruth(
        A=A, n_vars=n, zero_idx=zero_idx, zero_states=Z, has_zero_vector=bool((~nonzero).any()),
        m=m, rho=m / 4**n, canon_vecs=canon_vecs, state_canon=state_canon, canon_mult=mult,
        graver=G, graver_mult=graver_mult, graver_canon=graver_canon,
        canon_is_graver=canon_is_graver, costs=costs, counts=counts,
    )
