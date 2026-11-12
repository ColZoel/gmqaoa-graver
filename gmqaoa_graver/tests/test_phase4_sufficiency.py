import copy

import numpy as np
import pytest

from gmq.graver import kernel_truth
from gmq.instances import make_problem
from gmq.oracle import find_starts, solve_optimum
from gmq.postprocess import collect
from gmq.samplers import uniform_zero_stream
from gmq.sufficiency import NEVER, ProblemData, process_stream


def problem_data(inst, cfg, rng, k_max):
    pool = find_starts(inst, cfg["start_pool"])
    quad = np.array([o.quad for o in inst.objectives])
    lin = np.array([o.lin for o in inst.objectives])
    fopt = np.array([solve_optimum(inst, o)[1] for o in inst.objectives])
    starts = []
    for o in inst.objectives:
        s = pool[o.value(pool) > solve_optimum(inst, o)[1] + 1e-7]
        starts.append(s[rng.permutation(len(s))][:k_max])
    return ProblemData(quad, lin, fopt, starts, inst.upper)


@pytest.mark.parametrize("name", ["row5", "row6", "transport3x3", "groups6", "groups8"])
def test_incremental_tracker_equals_brute_force(cfg, ladder, name):
    inst = make_problem(copy.deepcopy(ladder[name]), cfg)
    t = kernel_truth(inst.A)
    for rep in range(3):
        rng = np.random.default_rng(rep)
        pd = problem_data(inst, cfg, rng, 6)
        prio = rng.random(len(t.canon_vecs))
        ids = uniform_zero_stream(t, 4 * t.m, rng).zero_ids
        a = process_stream(t, pd, prio, ids, 6, incremental=True)
        b = process_stream(t, pd, prio, ids, 6, incremental=False)
        assert np.array_equal(a.s_star, b.s_star) and np.array_equal(a.flips_back, b.flips_back)
        assert np.array_equal(a.timeline_t, b.timeline_t) and np.array_equal(a.timeline_j, b.timeline_j)
        assert a.final_set_size == len(collect(t.zero_states[ids]))


def test_stream_result_bookkeeping(cfg, ladder):
    inst = make_problem(copy.deepcopy(ladder["groups8"]), cfg)
    t = kernel_truth(inst.A)
    rng = np.random.default_rng(5)
    pd = problem_data(inst, cfg, rng, 8)
    ids = uniform_zero_stream(t, 40 * t.m, rng).zero_ids
    r = process_stream(t, pd, rng.random(len(t.canon_vecs)), ids, 8)
    # everything was seen: the collected set is the whole (reachable) basis, which is sufficient
    assert r.final_spurious == 0 and r.final_set_size == t.reachable.sum()
    assert r.sufficient_at_cap.all() and (r.s_star < NEVER).all()
    assert (np.diff(r.s_star, axis=1) <= 0).all()          # more starts never need more shots (nested starts)
    assert (r.first_seen[t.reachable] <= r.cap).all()
    budgets = np.array([0, 1, r.cap])
    s = r.sufficient_at(budgets, 8)
    assert not s[0].any() and s[-1].all()
    assert r.recovered_at(budgets).tolist()[0] == 0 and r.recovered_at(budgets)[-1] == t.reachable.sum()
