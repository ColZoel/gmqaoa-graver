"""Sufficiency of a growing collected set, evaluated along one zero-cost shot stream.

The collected set only changes when a not-yet-seen sign class arrives, so augmentation is
re-tested only there. An augmentation path is recomputed only if the change can alter it: a
removed element was used on the path, or the new element is a feasible improving move with
higher priority than the move taken at some visited point. Both conditions are exact, so the
result equals re-running every augmentation at every change (tested against that brute force).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .augment import TOL, augment, ordered_moves
from .graver import KernelTruth, conf_geq, conf_leq

NEVER = np.iinfo(np.int64).max


@dataclass
class ProblemData:
    """What augmentation needs for one replicate: per objective, coefficients, optimum, ordered starts."""

    quad: np.ndarray            # (n_obj, n_vars)
    lin: np.ndarray             # (n_obj, n_vars)
    fopt: np.ndarray            # (n_obj,)
    starts: list[np.ndarray]    # per objective: (n_starts_o, n_vars), already in replicate order
    upper: int


class Tracker:
    def __init__(self, truth: KernelTruth, prob: ProblemData, priority: np.ndarray, incremental: bool = True):
        self.t, self.p, self.prio, self.incremental = truth, prob, priority, incremental
        n = truth.n_vars
        self.ids = np.zeros(0, dtype=np.int64)          # class ids currently in the collected set
        self.M = np.zeros((0, n), dtype=np.int64)
        self.n_obj = len(prob.fopt)
        self.paths: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self.success = [np.zeros(len(s), dtype=bool) for s in prob.starts]
        for o in range(self.n_obj):
            for j in range(len(prob.starts[o])):
                self._recompute(o, j)
        self._flatten()
        self.set_changes = 0
        self.timeline_t = [0]                           # zero-cost shot count of each recorded state
        self.timeline_j = [self.jstar()]                # first successful start index per objective

    # ---- augmentation paths
    def _recompute(self, o: int, j: int) -> None:
        moves, keys = ordered_moves(self.M, self.prio[self.ids])
        pts, taken = augment(self.p.starts[o][j], moves, keys, self.p.quad[o], self.p.lin[o], self.p.upper)
        self.paths[(o, j)] = (pts, taken)
        f = (self.p.quad[o] * pts[-1] ** 2 + self.p.lin[o] * pts[-1]).sum()
        self.success[o][j] = f <= self.p.fopt[o] + 10 * TOL

    def _flatten(self) -> None:
        keys = list(self.paths)
        self._pkeys = keys
        if not keys:
            n = self.t.n_vars
            self._P, self._K = np.zeros((0, n), dtype=np.int64), np.zeros(0)
            self._O = self._path = np.zeros(0, dtype=np.int64)
            self._F = np.zeros(0)
            return
        self._P = np.vstack([self.paths[k][0] for k in keys])
        self._K = np.concatenate([self.paths[k][1] for k in keys])
        self._O = np.concatenate([np.full(len(self.paths[k][0]), k[0]) for k in keys])
        self._path = np.concatenate([np.full(len(self.paths[k][0]), i) for i, k in enumerate(keys)])
        P = self._P.astype(float)
        self._F = (self.p.quad[self._O] * P * P + self.p.lin[self._O] * P).sum(axis=1)

    def jstar(self) -> np.ndarray:
        return np.array([int(s.argmax()) if s.any() else NEVER for s in self.success], dtype=np.int64)

    # ---- stream events
    def add(self, cid: int, shot: int) -> bool:
        """Offer sign class `cid`, first seen at zero-cost shot number `shot`. True if the set changed."""
        v = self.t.canon_vecs[cid]
        M = self.M
        if len(M) and (conf_geq(v, M).any() or conf_geq(v, -M).any()):
            return False
        dom = conf_leq(v, M) | conf_leq(-v, M) if len(M) else np.zeros(0, dtype=bool)
        removed_prio = self.prio[self.ids[dom]]
        self.M = np.vstack([M[~dom], v[None, :]])
        self.ids = np.append(self.ids[~dom], cid)
        self.set_changes += 1
        if not self.incremental:
            hit = np.arange(len(self._pkeys))
        else:
            mask = np.isin(self._K, removed_prio) if len(removed_prio) else np.zeros(len(self._K), dtype=bool)
            if np.abs(v).max() <= self.p.upper:
                q, l = self.p.quad[self._O], self.p.lin[self._O]
                for sgn in (1, -1):
                    cand = self._P + sgn * v
                    ok = ((cand >= 0) & (cand <= self.p.upper)).all(axis=1) & (self.prio[cid] < self._K)
                    if ok.any():
                        c = cand.astype(float)
                        ok &= (q * c * c + l * c).sum(axis=1) < self._F - TOL
                        mask |= ok
            hit = np.unique(self._path[mask])
        if len(hit):
            for i in hit:
                self._recompute(*self._pkeys[i])
            self._flatten()
            j = self.jstar()
            if not np.array_equal(j, self.timeline_j[-1]):
                self.timeline_t.append(int(shot))
                self.timeline_j.append(j)
        return True


@dataclass
class StreamResult:
    cap: int                    # zero-cost shots in the stream (the censoring point)
    s_star: np.ndarray          # (n_obj, k_max) smallest zero-cost shots with a sufficient set; NEVER if censored
    flips_back: np.ndarray      # (n_obj, k_max) times sufficiency was lost again later in the stream
    sufficient_at_cap: np.ndarray
    timeline_t: np.ndarray
    timeline_j: np.ndarray      # (events, n_obj)
    first_seen: np.ndarray      # per Graver class: zero-cost shot of first appearance, NEVER if not seen/unreachable
    set_changes: int
    final_set_size: int
    final_spurious: int

    def sufficient_at(self, budgets: np.ndarray, k_max: int) -> np.ndarray:
        """(len(budgets), n_obj, k_max) sufficiency of the set collected within each budget."""
        e = np.searchsorted(self.timeline_t, budgets, side="right") - 1
        return self.timeline_j[e][:, :, None] < np.arange(1, k_max + 1)[None, None, :]

    def recovered_at(self, budgets: np.ndarray) -> np.ndarray:
        return (self.first_seen[None, :] <= np.asarray(budgets)[:, None]).sum(axis=1)


def process_stream(truth: KernelTruth, prob: ProblemData, priority: np.ndarray, zero_ids: np.ndarray,
                   k_max: int, incremental: bool = True) -> StreamResult:
    """Run the whole post-processing + sufficiency evaluation over one zero-cost shot stream."""
    cap = len(zero_ids)
    cls = truth.state_canon[zero_ids]
    ids, first = np.unique(cls, return_index=True)
    keep = ids >= 0                                    # drop the zero vector
    ids, first = ids[keep], first[keep]
    order = np.argsort(first, kind="stable")
    tr = Tracker(truth, prob, priority, incremental)
    for cid, pos in zip(ids[order].tolist(), first[order].tolist()):
        tr.add(cid, pos + 1)
    T = np.array(tr.timeline_t, dtype=np.int64)
    J = np.array(tr.timeline_j, dtype=np.int64).reshape(len(T), -1)
    suff = J[:, :, None] < np.arange(1, k_max + 1)[None, None, :]        # (events, n_obj, k)
    any_s = suff.any(axis=0)
    s_star = np.where(any_s, T[suff.argmax(axis=0)], NEVER)
    flips = (suff[:-1] & ~suff[1:]).sum(axis=0) if len(T) > 1 else np.zeros(suff.shape[1:], dtype=np.int64)
    seen_at = np.full(len(truth.canon_vecs), NEVER, dtype=np.int64)
    seen_at[ids] = first + 1
    first_seen = np.where(truth.graver_canon >= 0, seen_at[np.maximum(truth.graver_canon, 0)], NEVER)
    final = int(truth.canon_is_graver[tr.ids].sum())
    return StreamResult(cap, s_star, flips, suff[-1], T, J, first_seen, tr.set_changes, len(tr.ids), len(tr.ids) - final)
