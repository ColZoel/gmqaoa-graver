import numpy as np
import pytest

from gmq.encoding import n_qubits, valid_state_indices
from gmq.graver import cost_histogram, kernel_truth
from gmq.qaoa import (build_circuit, circuit_resources, cvar, level_statevector, loss_value, p0_of,
                      simulate_statevector, state_prep, train)
from gmq.theory import coupon_collector, phi_collision, phi_exact, tvd

CASES = [("row3", "binary"), ("row3", "domain_wall"), ("row4", "binary"), ("row4", "domain_wall"),
         ("groups4", "binary"), ("groups4", "domain_wall"), ("transport2x3", "binary"), ("transport2x3", "domain_wall")]
G, B = np.array([0.37, 1.91, 4.4]), np.array([2.2, 0.83, 5.1])


@pytest.mark.parametrize("enc", ["binary", "domain_wall"])
def test_state_prep_is_uniform_over_valid_states(enc):
    psi = simulate_statevector(state_prep(enc, 3))
    valid = valid_state_indices(enc, 3)
    want = np.zeros(2 ** n_qubits(enc, 3), dtype=complex)
    want[valid] = 1 / np.sqrt(len(valid))
    assert np.abs(psi - want).max() < 1e-12


@pytest.mark.parametrize("name,enc", CASES)
def test_simulators_agree_and_sampling_is_fair(ladder, name, enc):
    A = ladder[name].A
    t = kernel_truth(A)
    psi = simulate_statevector(build_circuit(A, enc, G, B))
    ref = level_statevector(A, enc, t.costs, t.counts, G, B)
    assert np.abs(psi - ref).max() < 1e-9                      # amplitudes, global phase included
    zero_states = valid_state_indices(enc, t.n_vars)[t.zero_idx]
    pz = np.abs(psi[zero_states]) ** 2
    assert abs(pz.sum() - p0_of(t.costs, t.counts, G, B)) < 1e-9
    assert abs(phi_exact(pz)[1] - 1) < 1e-9                    # every zero-cost state equally likely
    assert tvd(pz, np.ones(t.m)) < 1e-9
    valid = np.zeros(len(psi), dtype=bool)
    valid[valid_state_indices(enc, t.n_vars)] = True
    assert (np.abs(psi[~valid]) ** 2).sum() < 1e-12            # no leakage out of the valid subspace


@pytest.mark.parametrize("name", ["row3", "row4", "groups4", "transport2x3"])
def test_both_encodings_give_the_same_p0(ladder, name):
    A = ladder[name].A
    t = kernel_truth(A)
    p0 = []
    for enc in ("binary", "domain_wall"):
        psi = simulate_statevector(build_circuit(A, enc, G, B))
        p0.append((np.abs(psi[valid_state_indices(enc, t.n_vars)[t.zero_idx]]) ** 2).sum())
    assert abs(p0[0] - p0[1]) < 1e-9


def test_ancilla_circuit_is_the_same_unitary_on_the_data_qubits(ladder):
    A = ladder["row3"].A
    a = simulate_statevector(build_circuit(A, "binary", G[:2], B[:2]))
    b = simulate_statevector(build_circuit(A, "binary", G[:2], B[:2], ancillas=True))
    assert np.abs(b[: len(a)] - a).max() < 1e-9 and np.abs(b[len(a):]).max() < 1e-9


def test_depth_zero_and_cvar():
    costs, counts = cost_histogram(np.array([[1, 2, 3]]))
    assert p0_of(costs, counts, [], []) == pytest.approx(counts[0] / counts.sum())
    probs = counts / counts.sum()
    assert cvar(costs, probs, 1.0) == pytest.approx(probs @ costs)
    assert cvar(costs, probs, probs[0] / 2) == 0.0


def test_training_improves_and_is_reproducible(ladder):
    t = kernel_truth(ladder["row4"].A)
    kw = dict(restarts_p1=4, restarts_warm=2, maxiter=60)
    a = train(t.costs, t.counts, 2, "expected", 0.1, np.random.default_rng(0), **kw)
    b = train(t.costs, t.counts, 2, "expected", 0.1, np.random.default_rng(0), **kw)
    base = loss_value(t.costs.astype(float), t.counts.astype(float), np.zeros(2), "expected", 0.1)
    assert a[1].loss < base and a[2].loss <= a[1].loss + 1e-12
    assert np.array_equal(a[2].gammas, b[2].gammas) and a[2].n_loss_evals == b[2].n_loss_evals
    assert a[2].n_loss_evals_cum == a[1].n_loss_evals + a[2].n_loss_evals
    assert (a[2].gammas >= 0).all() and (a[2].betas < 2 * np.pi).all()


def test_circuit_resources(ladder):
    A = ladder["row3"].A
    r1, r2 = circuit_resources(A, "binary", 1), circuit_resources(A, "binary", 2)
    assert r1["width"] == 6 and r2["cx"] > r1["cx"] > 0
    ra = circuit_resources(A, "binary", 1, ancillas=True)
    assert ra["width"] > 6 and ra["cx"] > 0
    assert circuit_resources(A, "domain_wall", 1)["width"] == 9


def test_theory_helpers():
    n = 7
    assert coupon_collector(np.full(n, 1 / n)) == pytest.approx(n * sum(1 / k for k in range(1, n + 1)), rel=1e-6)
    # two classes with p and 2p: E = 1/p + 1/(2p) - 1/(3p)
    assert coupon_collector(np.array([0.01, 0.02])) == pytest.approx(100 + 50 - 100 / 3, rel=1e-6)
    assert phi_exact(np.ones(5))[1] == pytest.approx(1)
    rng = np.random.default_rng(0)
    c = np.bincount(rng.integers(0, 50, 20000), minlength=50)
    assert phi_collision(c)[1] == pytest.approx(1, abs=0.05)
