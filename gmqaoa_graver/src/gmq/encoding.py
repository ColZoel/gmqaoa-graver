"""Qubit encodings of one box variable and the kernel QUBO written over the qubits.

binary:      2 qubits, x = -2 + q0 + 2*q1, every bitstring valid.
domain_wall: 3 qubits, valid states 000, 100, 110, 111 (written q0 q1 q2), x = -2 + q0 + q1 + q2.

State indices are Qiskit little-endian: qubit j is bit j of the index.
"""
from __future__ import annotations

import numpy as np

from . import BOX_LO

ENCODINGS = ("binary", "domain_wall")
QUBITS_PER_VAR = {"binary": 2, "domain_wall": 3}
_WEIGHTS = {"binary": (1, 2), "domain_wall": (1, 1, 1)}
# register value (little-endian over the variable's qubits) for box value index 0..3 (x = -2..1)
_REGISTER = {"binary": (0, 1, 2, 3), "domain_wall": (0b000, 0b001, 0b011, 0b111)}


def n_qubits(encoding: str, n_vars: int) -> int:
    return QUBITS_PER_VAR[encoding] * n_vars


def weight_matrix(encoding: str, n_vars: int) -> np.ndarray:
    """W with x = BOX_LO + W q."""
    w = _WEIGHTS[encoding]
    W = np.zeros((n_vars, len(w) * n_vars), dtype=np.int64)
    for v in range(n_vars):
        W[v, v * len(w):(v + 1) * len(w)] = w
    return W


def bits_of(indices: np.ndarray, nq: int) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    return (indices[:, None] >> np.arange(nq)) & 1


def decode_bits(bits: np.ndarray, encoding: str) -> np.ndarray:
    """Integer vectors for an array of bit rows (valid or not)."""
    bits = np.atleast_2d(bits).astype(np.int64)
    n_vars = bits.shape[1] // QUBITS_PER_VAR[encoding]
    return BOX_LO + bits @ weight_matrix(encoding, n_vars).T


def valid_bits_mask(bits: np.ndarray, encoding: str) -> np.ndarray:
    bits = np.atleast_2d(bits)
    if encoding == "binary":
        return np.ones(len(bits), dtype=bool)
    r = bits.reshape(len(bits), -1, 3)
    return ((r[:, :, 0] >= r[:, :, 1]) & (r[:, :, 1] >= r[:, :, 2])).all(axis=1)


def box_to_state_index(box_idx: np.ndarray, encoding: str, n_vars: int) -> np.ndarray:
    """Map box-point indices (base-4 digits = x_v + 2) to encoded computational-basis indices."""
    box_idx = np.asarray(box_idx, dtype=np.int64)
    if encoding == "binary":
        return box_idx.copy()
    reg = np.array(_REGISTER[encoding], dtype=np.int64)
    out = np.zeros_like(box_idx)
    for v in range(n_vars):
        out |= reg[(box_idx >> (2 * v)) & 3] << (3 * v)
    return out


def bits_to_box_index(bits: np.ndarray, encoding: str) -> np.ndarray:
    """Box-point index of each (valid) bit row."""
    x = decode_bits(bits, encoding) - BOX_LO
    return (x << (2 * np.arange(x.shape[1]))).sum(axis=1)


def valid_state_indices(encoding: str, n_vars: int) -> np.ndarray:
    """Encoded indices of all 4^n valid states, ordered by box-point index."""
    return box_to_state_index(np.arange(4**n_vars, dtype=np.int64), encoding, n_vars)


def qubo(A: np.ndarray, encoding: str) -> tuple[int, np.ndarray, np.ndarray]:
    """C(q) = const + sum_i lin_i q_i + sum_{i<j} quad_ij q_i q_j equal to ||A x(q)||^2.

    Returned `quad` is strictly upper triangular. All coefficients are integers.
    """
    A = np.asarray(A, dtype=np.int64)
    n_vars = A.shape[1]
    M = A @ weight_matrix(encoding, n_vars)            # A x = d + M q
    d = A @ np.full(n_vars, BOX_LO, dtype=np.int64)
    MtM = M.T @ M
    lin = 2 * (d @ M) + np.diag(MtM)                   # q_i^2 = q_i
    quad = np.triu(2 * MtM, k=1)
    return int(d @ d), lin, quad


def qubo_cost(bits: np.ndarray, const: int, lin: np.ndarray, quad: np.ndarray) -> np.ndarray:
    bits = np.atleast_2d(bits).astype(np.int64)
    return const + bits @ lin + np.einsum("si,ij,sj->s", bits, quad, bits)
