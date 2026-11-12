import numpy as np
import pytest

from gmq.graver import (box_points, canonicalize, cost_histogram, graver_basis, kernel_truth,
                        lexsorted, minimal_up_to_sign)
from gmq.instances import groups_graver_analytic, make_problem


@pytest.mark.parametrize("K", [4, 6, 8, 10])
def test_groups_matches_analytic_graver(ladder, K):
    G = graver_basis(ladder[f"groups{K}"].A)
    assert np.array_equal(G, lexsorted(canonicalize(groups_graver_analytic(K, 2))))


def test_graver_elements_are_kernel_and_minimal(ladder):
    for name in ["row3", "row4", "row5", "transport2x3", "transport3x3", "groups6"]:
        A = ladder[name].A
        G = graver_basis(A)
        assert not (G @ A.T).any()
        assert len(minimal_up_to_sign(G)) == len(G)


def test_transport_graver_sizes(ladder):
    assert len(graver_basis(ladder["transport2x3"].A)) == 3
    assert len(graver_basis(ladder["transport3x3"].A)) == 15


@pytest.mark.parametrize("name", ["row3", "row5", "transport2x3", "groups6"])
def test_histogram_dp_matches_enumeration(ladder, name):
    A = ladder[name].A
    c = ((box_points(A.shape[1]).astype(np.int64) @ A.T) ** 2).sum(axis=1)
    vals, cnt = np.unique(c, return_counts=True)
    costs, counts = cost_histogram(A)
    assert np.array_equal(vals, costs) and np.array_equal(cnt, counts)


def test_truth_multiplicities_and_ceiling(ladder):
    t = kernel_truth(ladder["row3"].A)
    assert t.has_zero_vector and t.m == len(t.zero_states)
    assert not (t.zero_states @ t.A.T).any()
    # (3,0,-1) has an entry of 3: unreachable. (2,-1,0) is reachable only as (-2,1,0).
    G = {tuple(g): mlt for g, mlt in zip(t.graver.tolist(), t.graver_mult.tolist())}
    assert G[(3, 0, -1)] == 0 and G[(2, -1, 0)] == 1 and G[(1, 1, -1)] == 2
    assert t.ceiling == pytest.approx(np.mean([v > 0 for v in G.values()]))
    g = kernel_truth(ladder["groups6"].A)
    assert g.ceiling == 1.0 and (g.graver_mult == 2).all()


def test_problem_generation_is_deterministic_and_feasible(cfg, ladder):
    import copy
    a = make_problem(copy.deepcopy(ladder["groups8"]), cfg)
    b = make_problem(copy.deepcopy(ladder["groups8"]), cfg)
    assert np.array_equal(a.b, b.b) and np.array_equal(a.feasible, b.feasible)
    assert (a.feasible @ a.A.T == a.b).all() and len(a.feasible) >= 20 and a.feasible_target_met
    assert len(a.objectives) == 10
    small = make_problem(copy.deepcopy(ladder["row3"]), cfg)
    assert not small.feasible_target_met and len(small.feasible) >= 2
