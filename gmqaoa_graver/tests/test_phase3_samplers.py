import numpy as np
import pytest

from gmq.graver import kernel_truth
from gmq.postprocess import collect, score
from gmq.samplers import sa_stream, uniform_box_stream, uniform_zero_stream


@pytest.mark.parametrize("name", ["row3", "row4", "row5", "row6", "transport2x3", "transport3x3", "groups4", "groups6"])
def test_long_uniform_stream_recovers_exactly_the_reachable_basis(ladder, name):
    t = kernel_truth(ladder[name].A)
    s = uniform_zero_stream(t, 60 * t.m + 200, np.random.default_rng(1))
    assert len(np.unique(s.zero_ids)) == t.m          # the stream is long enough to see everything
    got = collect(t.zero_states[s.zero_ids])
    want = t.graver[t.reachable]
    assert {tuple(g) for g in got.tolist()} == {tuple(g) for g in want.tolist()}
    sc = score(got, t.graver)
    assert sc["fraction"] == pytest.approx(t.ceiling) and sc["spurious"] == 0


def test_short_stream_can_hold_non_graver_vectors(ladder):
    t = kernel_truth(ladder["groups6"].A)
    got = collect(t.zero_states[uniform_zero_stream(t, 3, np.random.default_rng(0)).zero_ids])
    assert not (got @ t.A.T).any()


def test_uniform_box_stream_hits_rho(ladder):
    t = kernel_truth(ladder["groups4"].A)
    s = uniform_box_stream(t, 200_000, np.random.default_rng(3))
    assert len(s.zero_ids) / s.total_shots == pytest.approx(t.rho, rel=0.05)
    assert (np.diff(s.total_pos) > 0).all()


def test_sa_returns_kernel_vectors_and_is_seeded(ladder):
    t = kernel_truth(ladder["row4"].A)
    a = sa_stream(t, 300, 200, seed=7)
    b = sa_stream(t, 300, 200, seed=7)
    assert np.array_equal(a.zero_ids, b.zero_ids) and a.total_shots == 300
    assert len(a.zero_ids) > 0 and not (t.zero_states[a.zero_ids] @ t.A.T).any()
