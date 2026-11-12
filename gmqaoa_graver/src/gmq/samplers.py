"""Classical samplers. Every sampler returns a *zero-cost shot stream*: for each zero-cost
shot, the id of the zero-cost box point drawn, plus the 1-based total-shot index at which it came."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .encoding import bits_to_box_index, qubo, valid_bits_mask
from .graver import KernelTruth


@dataclass
class Stream:
    zero_ids: np.ndarray     # index into truth.zero_states for each zero-cost shot, in order
    total_pos: np.ndarray | None   # total shots used up to and including each zero-cost shot (None = not drawn)
    total_shots: int | None


def zero_lookup(truth: KernelTruth) -> np.ndarray:
    lut = np.full(4**truth.n_vars, -1, dtype=np.int64)
    lut[truth.zero_idx] = np.arange(truth.m)
    return lut


def stream_from_bits(bits: np.ndarray, encoding: str, truth: KernelTruth, cap: int | None = None) -> Stream:
    """Filter raw shots (bit rows) to zero-cost shots."""
    bits = np.atleast_2d(bits)
    valid = valid_bits_mask(bits, encoding)
    ids = np.full(len(bits), -1, dtype=np.int64)
    ids[valid] = zero_lookup(truth)[bits_to_box_index(bits[valid], encoding)]
    pos = np.flatnonzero(ids >= 0)
    if cap is not None:
        pos = pos[:cap]
    return Stream(ids[pos], pos + 1, len(bits))


def uniform_zero_stream(truth: KernelTruth, n_zero: int, rng: np.random.Generator) -> Stream:
    """Fair zero-cost stream: uniform over the enumerated zero-cost box points."""
    return Stream(rng.integers(0, truth.m, size=n_zero), None, None)


def uniform_box_stream(truth: KernelTruth, n_shots: int, rng: np.random.Generator) -> Stream:
    """Uniform random sampling of the whole box (the p = 0 baseline), then filtering."""
    ids = zero_lookup(truth)[rng.integers(0, 4**truth.n_vars, size=n_shots)]
    pos = np.flatnonzero(ids >= 0)
    return Stream(ids[pos], pos + 1, n_shots)


def sa_stream(truth: KernelTruth, num_reads: int, num_sweeps: int, seed: int, cap: int | None = None) -> Stream:
    """Simulated annealing on the binary-encoded kernel QUBO. One read = one shot."""
    from dwave.samplers import SimulatedAnnealingSampler

    _, lin, quad = qubo(truth.A, "binary")
    nq = len(lin)
    Q = {(i, i): int(lin[i]) for i in range(nq)}
    Q.update({(i, j): int(quad[i, j]) for i in range(nq) for j in range(i + 1, nq) if quad[i, j]})
    res = SimulatedAnnealingSampler().sample_qubo(
        Q, num_reads=int(num_reads), num_sweeps=int(num_sweeps), seed=int(seed) % (2**31), answer_mode="raw")
    order = [res.variables.index(i) for i in range(nq)]
    bits = np.asarray(res.record.sample)[:, order]
    return stream_from_bits(bits, "binary", truth, cap)
