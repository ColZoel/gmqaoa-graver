"""Instance families, right-hand sides, objectives."""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np


def name_seed(base: int, *tags) -> np.random.SeedSequence:
    """Deterministic child seed from the base rng_seed and string/int tags."""
    ent = [int(base)] + [zlib.crc32(str(t).encode()) for t in tags]
    return np.random.SeedSequence(ent)


def seed_int(ss: np.random.SeedSequence) -> int:
    return int(ss.generate_state(1, dtype=np.uint32)[0])


@dataclass
class Objective:
    """Separable convex f(x) = sum_i quad_i x_i^2 + lin_i x_i (constant dropped)."""

    kind: str                  # "linear" or "quadratic"
    quad: np.ndarray
    lin: np.ndarray
    params: dict = field(default_factory=dict)

    def value(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return (self.quad * X * X + self.lin * X).sum(axis=-1)


@dataclass
class Instance:
    name: str
    family: str
    A: np.ndarray
    upper: int                 # problem bounds 0 <= x <= upper
    b: np.ndarray | None = None
    x_feas: np.ndarray | None = None
    feasible: np.ndarray | None = None      # all feasible points (enumerated; instances are small)
    feasible_target_met: bool = True
    objectives: list[Objective] = field(default_factory=list)

    @property
    def n_vars(self) -> int:
        return self.A.shape[1]


def matrix_row(n: int) -> np.ndarray:
    return np.arange(1, n + 1, dtype=np.int64)[None, :]


def matrix_transport(r: int, c: int) -> np.ndarray:
    A = np.zeros((r + c, r * c), dtype=np.int64)
    for i in range(r):
        for j in range(c):
            A[i, i * c + j] = 1
            A[r + j, i * c + j] = 1
    return A


def matrix_groups(K: int, R: int) -> np.ndarray:
    A = np.zeros((R, K), dtype=np.int64)
    for r, items in enumerate(np.array_split(np.arange(K), R)):
        A[r, items] = 1
    return A


def groups_graver_analytic(K: int, R: int) -> np.ndarray:
    """G(A) for the groups family: e_i - e_j for i < j in the same group."""
    out = []
    for items in np.array_split(np.arange(K), R):
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                g = np.zeros(K, dtype=np.int64)
                g[items[a]], g[items[b]] = 1, -1
                out.append(g)
    return np.array(out, dtype=np.int64).reshape(-1, K)


def instance_ladder(cfg: dict) -> list[Instance]:
    """All configured matrices (no right-hand side yet), in config order."""
    fam = cfg["instances"]
    out = []
    for n in fam.get("row", {}).get("n", []):
        out.append(Instance(f"row{n}", "row", matrix_row(n), fam["row"]["upper"]))
    for r, c in fam.get("transport", {}).get("shapes", []):
        out.append(Instance(f"transport{r}x{c}", "transport", matrix_transport(r, c), fam["transport"]["upper"]))
    for K in fam.get("groups", {}).get("K", []):
        out.append(Instance(f"groups{K}", "groups", matrix_groups(K, fam["groups"]["R"]), fam["groups"]["upper"]))
    return out


def bounded_points(n_vars: int, upper: int) -> np.ndarray:
    base = upper + 1
    idx = np.arange(base**n_vars, dtype=np.int64)
    X = np.empty((len(idx), n_vars), dtype=np.int64)
    for v in range(n_vars):
        X[:, v] = (idx // base**v) % base
    return X


def make_problem(inst: Instance, cfg: dict) -> Instance:
    """Attach b, the feasible set and the objectives. Deterministic in (rng_seed, instance name)."""
    pc = cfg["problem"]
    rng = np.random.default_rng(name_seed(cfg["rng_seed"], inst.name, "problem"))
    A, n, ub = inst.A, inst.n_vars, inst.upper
    X = bounded_points(n, ub)
    img = X @ A.T
    _, inv, cnt = np.unique(img, axis=0, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).ravel()
    # The brief asks for >= min_feasible points. Small instances have no such fibre, so the
    # target is capped at the largest fibre that exists; the resampling rule is otherwise as specified.
    target = min(int(pc["min_feasible"]), int(cnt.max()))
    while True:
        x_feas = rng.integers(0, ub + 1, size=n)
        row = int((X == x_feas).all(axis=1).argmax())
        if cnt[inv[row]] >= target:
            break
    inst.x_feas, inst.b = x_feas, A @ x_feas
    inst.feasible = X[inv == inv[row]]
    inst.feasible_target_met = len(inst.feasible) >= int(pc["min_feasible"])
    lo, hi = pc["linear_coef"]
    a_lo, a_hi = pc["quad_a"]
    objs = []
    for _ in range(pc["n_linear"]):
        c = rng.integers(lo, hi + 1, size=n)
        objs.append(Objective("linear", np.zeros(n), c.astype(float), {"c": c.tolist()}))
    for _ in range(pc["n_quadratic"]):
        a = rng.integers(a_lo, a_hi + 1, size=n).astype(float)
        t = rng.uniform(0, ub, size=n)
        objs.append(Objective("quadratic", a, -2 * a * t, {"a": a.tolist(), "t": t.tolist()}))
    inst.objectives = objs
    return inst
