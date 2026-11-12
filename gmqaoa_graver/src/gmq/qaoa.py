"""Grover-mixer QAOA on valid states: cost-level simulator, training, Qiskit circuits, Aer.

One round is exp(-i γ C) followed by the Grover mixer U_S (I - (1 - e^{-iβ})|0><0|) U_S†
= I - (1 - e^{-iβ})|s><s|, where |s> = U_S|0> is uniform over valid encodings.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .encoding import n_qubits, qubo, valid_state_indices

TWO_PI = 2 * np.pi


# ------------------------------------------------------------------ cost-level simulator
def level_amplitudes(costs: np.ndarray, counts: np.ndarray, gammas, betas) -> np.ndarray:
    """Amplitude of *each single state* at every cost level (all states of a level share it)."""
    N = counts.sum()
    a = np.full(len(costs), 1 / np.sqrt(N), dtype=complex)
    for g, b in zip(gammas, betas):
        a = a * np.exp(-1j * g * costs)
        a = a - (1 - np.exp(-1j * b)) * (counts @ a) / N
    return a


def level_probs(costs, counts, gammas, betas) -> np.ndarray:
    return counts * np.abs(level_amplitudes(costs, counts, gammas, betas)) ** 2


def p0_of(costs, counts, gammas, betas) -> float:
    return float(level_probs(costs, counts, gammas, betas)[0])        # costs are sorted, costs[0] == 0


def expected_cost(costs, probs) -> float:
    return float(probs @ costs)


def cvar(costs, probs, alpha: float) -> float:
    """Mean cost of the best (lowest-cost) alpha-fraction of the distribution."""
    cum = np.cumsum(probs)
    w = np.clip(alpha - (cum - probs), 0, probs)
    return float(w @ costs / alpha)


def loss_value(costs, counts, angles, loss: str, alpha: float) -> float:
    p = len(angles) // 2
    probs = level_probs(costs, counts, angles[:p], angles[p:])
    return expected_cost(costs, probs) if loss == "expected" else cvar(costs, probs, alpha)


@dataclass
class Trained:
    p: int
    gammas: np.ndarray
    betas: np.ndarray
    loss: float
    p0: float
    n_loss_evals: int           # loss evaluations spent at this depth
    n_loss_evals_cum: int       # including all shallower depths it was warm-started from


def _interp(angles: np.ndarray) -> np.ndarray:
    """INTERP: a p-round schedule stretched to p+1 rounds by linear interpolation."""
    a = np.mod(np.asarray(angles) + np.pi, TWO_PI) - np.pi        # representative in (-π, π]
    p = len(a)
    pad = np.concatenate([[0.0], a, [0.0]])
    i = np.arange(1, p + 2)
    return (i - 1) / p * pad[i - 1] + (p - i + 1) / p * pad[i]


def train(costs, counts, p_max: int, loss: str, alpha: float, rng: np.random.Generator,
          restarts_p1: int = 20, restarts_warm: int = 5, maxiter: int = 500) -> dict[int, Trained]:
    """Train every depth 1..p_max. Depth 1: random restarts on [0, 2π)^2. Depth p: start from the
    trained p-1 angles (zero-padded, and interpolated) plus random restarts.

    The loss is exact (no shot noise). Angles are 2π-periodic because costs are integers, so
    L-BFGS-B runs on the torus: unconstrained, with the result wrapped into [0, 2π).
    """
    costs = np.asarray(costs, dtype=float)
    counts = np.asarray(counts, dtype=float)
    out: dict[int, Trained] = {}
    cum = 0
    for p in range(1, p_max + 1):
        evals = 0

        def fun(a):
            nonlocal evals
            evals += 1
            return loss_value(costs, counts, a, loss, alpha)

        inits = []
        if p > 1:
            prev = out[p - 1]
            # Two extensions of the trained p-1 angles. Zero-padding reproduces the p-1 state, so the
            # loss can never get worse with depth; but it is a stationary point (the extra round
            # merges into its neighbour), so the optimizer cannot leave it. INTERP (Zhou et al. 2020)
            # interpolates the schedule and gives a start the optimizer can improve.
            inits.append(np.concatenate([prev.gammas, [0.0], prev.betas, [0.0]]))
            inits.append(np.concatenate([_interp(prev.gammas), _interp(prev.betas)]))
        n_rand = restarts_p1 if p == 1 else restarts_warm
        inits += [rng.uniform(0, TWO_PI, size=2 * p) for _ in range(n_rand)]
        best_x, best_f = None, np.inf
        for x0 in inits:
            res = minimize(fun, x0, method="L-BFGS-B", options={"maxiter": int(maxiter)})
            if res.fun < best_f:
                best_x, best_f = np.mod(res.x, TWO_PI), float(res.fun)
        cum += evals
        g, b = best_x[:p], best_x[p:]
        out[p] = Trained(p, g, b, best_f, p0_of(costs, counts, g, b), evals, cum)
    return out


# ------------------------------------------------------------------ circuits
_DW_ANGLES = tuple(2 * np.arcsin(np.sqrt(q)) for q in (3 / 4, 2 / 3, 1 / 2))


def state_prep(encoding: str, n_vars: int):
    """U_S: uniform superposition over valid encodings."""
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(n_qubits(encoding, n_vars), name="U_S")
    if encoding == "binary":
        qc.h(range(qc.num_qubits))
    else:
        for v in range(n_vars):
            a, b, c = 3 * v, 3 * v + 1, 3 * v + 2
            qc.ry(_DW_ANGLES[0], a)          # P(q0 = 1) = 3/4
            qc.cry(_DW_ANGLES[1], a, b)      # P(q1 = 1 | q0 = 1) = 2/3
            qc.cry(_DW_ANGLES[2], b, c)      # P(q2 = 1 | q1 = 1) = 1/2
    return qc


def build_circuit(A: np.ndarray, encoding: str, gammas, betas, ancillas: bool = False, measure: bool = False):
    """GM-QAOA circuit. `ancillas=False`: multi-controlled phase without ancillas (default).
    `ancillas=True`: the same phase through a clean-ancilla Toffoli ladder (flag qubit + work ancillas)."""
    from qiskit import QuantumCircuit, QuantumRegister
    from qiskit.circuit.library import MCPhaseGate
    from qiskit.synthesis import synth_mcx_n_clean_m15

    A = np.asarray(A)
    n_vars = A.shape[1]
    nq = n_qubits(encoding, n_vars)
    const, lin, quad = qubo(A, encoding)
    q = QuantumRegister(nq, "q")
    regs = [q]
    if ancillas:
        ladder = synth_mcx_n_clean_m15(nq - 1)   # qubits: nq-1 controls, target, clean work ancillas
        anc = QuantumRegister(ladder.num_qubits - (nq - 1), "anc")   # flag qubit + work ancillas
        regs.append(anc)
    qc = QuantumCircuit(*regs)
    US = state_prep(encoding, n_vars)
    USd = US.inverse()
    qc.compose(US, q, inplace=True)
    for g, b in zip(gammas, betas):
        qc.global_phase += -g * const
        for i in range(nq):
            if lin[i]:
                qc.p(-g * lin[i], q[i])
        for i in range(nq):
            for j in range(i + 1, nq):
                if quad[i, j]:
                    qc.cp(-g * quad[i, j], q[i], q[j])
        qc.compose(USd, q, inplace=True)
        qc.x(q)
        if ancillas:
            wires = list(q[:-1]) + [anc[0]] + list(anc[1:])
            qc.compose(ladder, wires, inplace=True)
            qc.cp(-b, anc[0], q[-1])
            qc.compose(ladder.inverse(), wires, inplace=True)
        else:
            qc.append(MCPhaseGate(-b, nq - 1), list(q))
        qc.x(q)
        qc.compose(US, q, inplace=True)
    if measure:
        qc.measure_all()
    return qc


def circuit_resources(A, encoding: str, p: int, ancillas: bool = False, optimization_level: int = 1) -> dict:
    """Width, depth and CX count after transpiling to {rz, sx, x, cx}, all-to-all connectivity."""
    from qiskit import transpile

    rng = np.random.default_rng(0)                       # generic angles; counts do not depend on them
    qc = build_circuit(A, encoding, rng.uniform(0.1, 3, p), rng.uniform(0.1, 3, p), ancillas=ancillas)
    t = transpile(qc, basis_gates=["rz", "sx", "x", "cx"], optimization_level=optimization_level, seed_transpiler=0)
    return {"width": t.num_qubits, "depth": t.depth(), "cx": int(t.count_ops().get("cx", 0)),
            "depth_2q": t.depth(lambda inst: inst.operation.num_qubits == 2)}


def simulate_statevector(qc) -> np.ndarray:
    """Exact statevector from Qiskit Aer."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    sim = AerSimulator(method="statevector")
    c = qc.copy()
    c.save_statevector()
    return np.asarray(sim.run(transpile(c, sim, optimization_level=0)).result().get_statevector())


def level_statevector(A, encoding: str, costs, counts, gammas, betas) -> np.ndarray:
    """Full statevector implied by the cost-level simulator (zero on invalid states)."""
    from .graver import box_points

    A = np.asarray(A, dtype=np.int64)
    n_vars = A.shape[1]
    a = level_amplitudes(np.asarray(costs, float), np.asarray(counts, float), gammas, betas)
    c = ((box_points(n_vars).astype(np.int64) @ A.T) ** 2).sum(axis=1)
    psi = np.zeros(2 ** n_qubits(encoding, n_vars), dtype=complex)
    psi[valid_state_indices(encoding, n_vars)] = a[np.searchsorted(costs, c)]
    return psi
