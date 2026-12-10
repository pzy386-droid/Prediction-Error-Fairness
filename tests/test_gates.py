"""Tests of the SFI margins against the statements they implement (Theorems 1-2, Lipschitz radius, two-group margin)."""
import itertools
import math

import numpy as np
import pytest

from sfi.fairness import gini, lipschitz_l1, neg_max, neg_variance
from sfi.gates import conformal_threshold, envelope_radius, sfic_radius
from sfi.pipeline import window_fairness
from sfi.synthetic import baseline, certified_margin, fair_candidate, fairness, population


def test_conformal_threshold_order_statistic():
    errs = np.arange(1, 20, dtype=float)  # n = 19, k = ceil(.9 * 20) = 18
    assert conformal_threshold(errs, 0.1) == 18.0
    assert conformal_threshold(errs[:5], 0.1) == np.inf  # k = 6 > n
    assert conformal_threshold([], 0.1) == np.inf


def test_conformal_marginal_miscoverage_at_most_delta():
    """Theorem 2: with exchangeable errors, P(E_{n+1} > r_X) <= delta."""
    rng = np.random.default_rng(0)
    miss = [rng.standard_t(3) > conformal_threshold(rng.standard_t(3, size=40), 0.1) for _ in range(20000)]
    assert np.mean(miss) <= 0.1 + 3 * math.sqrt(0.09 / 20000)


@pytest.mark.parametrize("seed", range(20))
def test_gini_lipschitz_bound(seed):
    rng = np.random.default_rng(seed)
    K, mu = 4, 0.1
    z, z2 = rng.uniform(mu, 0.9, K), rng.uniform(mu, 0.9, K)
    assert abs(gini(z) - gini(z2)) <= lipschitz_l1("gini", K, mu) * np.abs(z - z2).sum() + 1e-12
    assert abs(neg_variance(z) - neg_variance(z2)) <= lipschitz_l1("variance", K, mu) * np.abs(z - z2).sum() + 1e-12
    assert abs(neg_max(z) - neg_max(z2)) <= lipschitz_l1("maximin", K, mu) * np.abs(z - z2).sum() + 1e-12


@pytest.mark.parametrize("seed", range(5))
def test_sfic_radius_is_uniform_over_allocations(seed):
    """Eq. (16): on the envelope event, |S_t(x) - S_t^ref(x)| <= rho_t for EVERY assignment of the window."""
    rng = np.random.default_rng(seed)
    n, G, sigma = 5, 2, 0.01
    R_ref = rng.uniform(0.2, 0.8, size=(n, 4))
    R_hat = np.clip(R_ref + rng.normal(0, sigma, size=(n, 4)), 0, 1)
    gidx = np.array([0, 1, 0, 1, 1])
    zs, ng = np.array([0.3, 0.4]), np.array([20.0, 15.0])
    b = envelope_radius(sigma, R_hat.size, 0.1)
    assert np.abs(R_hat - R_ref).max() <= b  # this draw lies on the envelope
    rho = sfic_radius(zs, ng, gidx, R_hat, sigma, G, 0.1)
    worst = max(abs(window_fairness(zs, ng, gidx, R_hat, np.array(x)) - window_fairness(zs, ng, gidx, R_ref,
                                                                                         np.array(x)))
                for x in itertools.product(range(4), repeat=n))
    assert worst <= rho


def test_synthetic_candidates_are_optimal_on_a_small_instance():
    R, grp = population(3, n=10)
    k = 5
    best_b = best_f = np.inf
    for T in itertools.combinations(range(10), k):
        x = np.zeros(10, dtype=int)
        x[list(T)] = 1
        risk = R[np.arange(10), x].mean()
        best_b = min(best_b, risk)
        best_f = min(best_f, risk - 4 * fairness(x, R, grp))
    xb, xf = baseline(R, k), fair_candidate(R, grp, k)
    assert R[np.arange(10), xb].mean() == pytest.approx(best_b)
    assert R[np.arange(10), xf].mean() - 4 * fairness(xf, R, grp) == pytest.approx(best_f, abs=1e-7)


def test_static_two_group_margin():
    assert certified_margin(0.0, 160, 0.1) == 0.0
    assert certified_margin(0.01, 160, 0.1) == pytest.approx(4 * 0.01 * math.sqrt(2 * math.log(640 / 0.1)))
