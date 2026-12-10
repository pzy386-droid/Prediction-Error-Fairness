"""Regression and correctness tests for the GIFF pipeline; the first two cover the aliasing fix (App. B.1)."""
import itertools

import numpy as np
import pytest
from ortools.sat.python import cp_model

from sfi.data import TREATMENTS
from sfi.fairness import gini
from sfi.pipeline import fairness_gain_row, proportional_counts, solve_window, update_state


@pytest.mark.parametrize("zs", [np.zeros(3), np.array([0.0, 0.2, 0.0]), np.array([0.1, 0.2, 0.3])])
def test_fairness_gain_does_not_mutate_caller_state(zs):
    """The upstream helper replaced zero entries of the caller's state in place (np.asarray view); ours copies."""
    before = zs.copy()
    fairness_gain_row(np.array([0.3, 0.2, 0.4, 0.1]), 0, zs, np.array([0.0, 5.0, 0.0]), 2)
    np.testing.assert_array_equal(zs, before)


def test_fairness_gain_is_permutation_equivariant():
    r = np.array([0.31, 0.22, 0.45, 0.12])
    zs, ng = np.array([0.2, 0.25, 0.3]), np.array([10.0, 4.0, 7.0])
    perm = [2, 0, 3, 1]
    np.testing.assert_allclose(fairness_gain_row(r[perm], 1, zs, ng, 3), fairness_gain_row(r, 1, zs, ng, 3)[perm])


def brute_force(cost, caps):
    n, T = cost.shape
    best, arg = np.inf, None
    for a in itertools.product(range(T), repeat=n):
        cnt = np.bincount(a, minlength=T)
        if all(cnt[k] <= caps[t] for k, t in enumerate(TREATMENTS)):
            v = cost[np.arange(n), a].sum()
            if v < best - 1e-12:
                best, arg = v, np.array(a)
    return best, arg


@pytest.mark.parametrize("seed", range(5))
def test_min_cost_flow_is_optimal(seed):
    rng = np.random.default_rng(seed)
    cost = rng.uniform(size=(6, 4))
    caps = dict(zip(TREATMENTS, [2, 1, 2, 1]))
    x = solve_window(cost, caps)
    assert np.bincount(x, minlength=4).tolist() == [2, 1, 2, 1]
    assert cost[np.arange(6), x].sum() == pytest.approx(brute_force(cost, caps)[0], abs=1e-6)


def test_min_cost_flow_matches_cp_sat_objective():
    """The window ILP solved by GIFF with CP-SAT has the same optimum as our min-cost flow."""
    rng = np.random.default_rng(7)
    cost = rng.uniform(size=(40, 4))
    caps = proportional_counts({"ES": 30, "TH": 20, "RRH": 10, "Prev": 40}, 40)
    m = cp_model.CpModel()
    x = [[m.NewBoolVar("") for _ in range(4)] for _ in range(40)]
    for h in range(40):
        m.AddExactlyOne(x[h])
    for k, t in enumerate(TREATMENTS):
        m.Add(sum(x[h][k] for h in range(40)) <= caps[t])
    c = np.rint(cost * 1e6).astype(int)
    m.Minimize(sum(int(c[h, k]) * x[h][k] for h in range(40) for k in range(4)))
    s = cp_model.CpSolver()
    assert s.Solve(m) == cp_model.OPTIMAL
    a = solve_window(cost, caps)
    assert int(c[np.arange(40), a].sum()) == int(s.ObjectiveValue())


def test_proportional_counts_sum_to_window_size():
    caps = proportional_counts({"ES": 4441, "TH": 2451, "RRH": 846, "Prev": 6202}, 193)
    assert sum(caps.values()) == 193


def test_update_state_is_a_running_mean():
    zs, ng = np.array([0.2, 0.0]), np.array([3.0, 0.0])
    z2, n2 = update_state(zs, ng, np.array([0, 0, 1]), np.array([0.5, 0.8, 0.4]))
    np.testing.assert_allclose(z2, [(0.6 + 1.3) / 5, 0.4])
    np.testing.assert_array_equal(n2, [5, 1])
    np.testing.assert_array_equal(zs, [0.2, 0.0])


def test_gini_matches_definition():
    assert gini([0.2, 0.2, 0.2]) == 0.0
    assert gini([0.1, 0.3]) == pytest.approx(0.2 / (4 * 0.2))
