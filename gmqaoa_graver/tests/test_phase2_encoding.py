import numpy as np
import pytest

from gmq.encoding import (ENCODINGS, bits_of, bits_to_box_index, decode_bits, n_qubits, qubo,
                          qubo_cost, valid_bits_mask, valid_state_indices)
from gmq.graver import box_points

from conftest import SMALL


@pytest.mark.parametrize("enc", ENCODINGS)
@pytest.mark.parametrize("name", SMALL)
def test_zero_cost_iff_kernel_on_every_valid_state(ladder, name, enc):
    A = ladder[name].A
    n = A.shape[1]
    nq = n_qubits(enc, n)
    valid = valid_state_indices(enc, n)
    assert len(np.unique(valid)) == 4**n
    bits = bits_of(valid, nq)
    assert valid_bits_mask(bits, enc).all()
    x = decode_bits(bits, enc)
    assert np.array_equal(x, box_points(n))            # both encodings cover exactly the same box
    assert np.array_equal(bits_to_box_index(bits, enc), np.arange(4**n))
    cost = qubo_cost(bits, *qubo(A, enc))
    assert np.array_equal(cost, ((x @ A.T) ** 2).sum(axis=1))
    assert np.array_equal(cost == 0, ~(x @ A.T).any(axis=1))


def test_domain_wall_valid_count():
    nq = n_qubits("domain_wall", 3)
    mask = valid_bits_mask(bits_of(np.arange(2**nq), nq), "domain_wall")
    assert mask.sum() == 4**3
    assert set(np.flatnonzero(mask)) == set(valid_state_indices("domain_wall", 3).tolist())
