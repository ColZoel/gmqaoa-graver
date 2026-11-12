import copy

import numpy as np
import pytest

from gmq.augment import TOL, augment_simple
from gmq.graver import graver_basis
from gmq.instances import instance_ladder, make_problem
from gmq.oracle import find_starts, solve_optimum

ALL = [i.name for i in instance_ladder(__import__("gmq.config", fromlist=["x"]).load_config())]


@pytest.fixture(scope="module")
def problems(cfg, ladder):
    return {n: make_problem(copy.deepcopy(i), cfg) for n, i in ladder.items()}


@pytest.mark.parametrize("name", ALL)
def test_gurobi_optimum_matches_brute_force(problems, name):
    inst = problems[name]
    for obj in inst.objectives:
        _, fopt = solve_optimum(inst, obj)
        assert fopt == pytest.approx(obj.value(inst.feasible).min(), abs=1e-7)


@pytest.mark.parametrize("name", ALL)
def test_starts_are_distinct_feasible_points(cfg, problems, name):
    inst = problems[name]
    S = find_starts(inst, cfg["start_pool"])
    feas = {tuple(x) for x in inst.feasible.tolist()}
    assert len(S) == min(cfg["start_pool"], len(feas))
    assert len({tuple(s) for s in S.tolist()}) == len(S) and all(tuple(s) in feas for s in S.tolist())


@pytest.mark.parametrize("name", ALL)
def test_full_graver_basis_reaches_optimum_from_every_start(cfg, problems, name):
    """The test that matters most: with all of G(A), augmentation must reach the Gurobi optimum
    from every start, for every objective, in any scan order."""
    inst = problems[name]
    G = graver_basis(inst.A)
    starts = find_starts(inst, cfg["start_pool"])
    rng = np.random.default_rng(0)
    for obj in inst.objectives:
        _, fopt = solve_optimum(inst, obj)
        pr = rng.random(len(G))
        for x0 in np.vstack([starts, inst.feasible[:40]]):
            xT = augment_simple(x0, G, obj, inst.upper, pr)
            assert (inst.A @ xT == inst.b).all() and xT.min() >= 0 and xT.max() <= inst.upper
            assert obj.value(xT) <= fopt + 10 * TOL, (name, obj.kind, x0, xT)


def test_empty_set_goes_nowhere(problems):
    inst = problems["groups8"]
    x0 = inst.feasible[0]
    assert np.array_equal(augment_simple(x0, np.zeros((0, inst.n_vars), dtype=int), inst.objectives[0], inst.upper), x0)
