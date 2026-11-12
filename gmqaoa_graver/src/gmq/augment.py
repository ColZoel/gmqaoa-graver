"""GAMA augmentation, first-improvement, unit steps (Alghassi, Dridi & Tayur 2019, Algorithm 1)."""
from __future__ import annotations

import numpy as np

TOL = 1e-9


def ordered_moves(G: np.ndarray, priority: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signed moves in scan order: elements by ascending priority, each followed by its negation."""
    G = np.asarray(G, dtype=np.int64)
    order = np.argsort(priority, kind="stable")
    moves = np.empty((2 * len(G), G.shape[1]), dtype=np.int64)
    moves[0::2] = G[order]
    moves[1::2] = -G[order]
    return moves, np.repeat(np.asarray(priority, dtype=float)[order], 2)


def augment(x0: np.ndarray, moves: np.ndarray, keys: np.ndarray, quad: np.ndarray, lin: np.ndarray,
            upper: int) -> tuple[np.ndarray, np.ndarray]:
    """Scan `moves` in order; on the first g with 0 <= x+g <= upper and f(x+g) < f(x), move; repeat
    until no move improves. Returns (visited points incl. start and end, key of the move taken at
    each point; inf at the terminal point)."""
    f = lambda X: (quad * X * X + lin * X).sum(axis=-1)
    x = np.asarray(x0, dtype=np.int64)
    pts, taken = [x], []
    while len(moves):
        cand = x + moves
        ok = ((cand >= 0) & (cand <= upper)).all(axis=1)
        ok &= f(cand.astype(float)) < f(x.astype(float)) - TOL
        if not ok.any():
            break
        i = int(ok.argmax())
        x = cand[i]
        pts.append(x)
        taken.append(keys[i])
    taken.append(np.inf)
    return np.array(pts, dtype=np.int64), np.array(taken, dtype=float)


def augment_simple(x0, G, obj, upper, priority=None):
    """Convenience wrapper: terminal point from x0 with element set G (each element and its negation)."""
    G = np.atleast_2d(G)
    pr = np.arange(len(G), dtype=float) if priority is None else priority
    moves, keys = ordered_moves(G, pr)
    pts, _ = augment(x0, moves, keys, obj.quad, obj.lin, upper)
    return pts[-1]
