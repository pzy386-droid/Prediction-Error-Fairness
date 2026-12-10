"""Mechanism helpers on toy inputs, and end-to-end checks on the homelessness data (marked `data`)."""
import itertools

import numpy as np
import pytest

from sfi.data import TREATMENTS, data_dir, verify
from sfi.mechanism import allocation_gap, order_separation
from sfi.pipeline import solve_window

needs_data = pytest.mark.skipif(not verify(data_dir()), reason="run scripts/download_data.py first")


def test_allocation_gap_matches_brute_force():
    rng = np.random.default_rng(1)
    cost = rng.uniform(size=(6, 4))
    caps = dict(zip(TREATMENTS, [2, 1, 2, 1]))
    x = solve_window(cost, caps)
    vals = sorted(cost[np.arange(6), a].sum() for a in itertools.product(range(4), repeat=6)
                  if np.bincount(a, minlength=4).tolist() == [2, 1, 2, 1])
    assert allocation_gap(cost, x) == pytest.approx(vals[1] - vals[0], abs=1e-9)


def test_order_separation_orders():
    sig = [0.001 * 2 ** k for k in range(7)]
    bias, sd, theo, ob, osd = order_separation(sig, draws=20000)
    np.testing.assert_allclose(theo, -(11 / 12) * np.array(sig) ** 2)
    assert 1.8 < ob < 2.2 and 0.9 < osd < 1.1


@pytest.mark.data
@needs_data
def test_table2_gender_and_noise_matched_seed():
    """Table 2 (Gender) and the submitted per-seed advantage at sigma = .1 (seed 0), reproduced exactly."""
    from sfi.data import load_data
    from sfi.noise import additive_table
    from sfi.pipeline import BETA, Pipeline, eval_assignment, run_trajectory

    probs, df, nw = load_data()
    assert len(probs) == 13940 and nw == 72
    pipe = Pipeline("Gender", probs, df, nw)
    gB = eval_assignment(pipe, run_trajectory(pipe, pipe.ref, 0.0).assign)[0]
    gI = eval_assignment(pipe, run_trajectory(pipe, pipe.ref, BETA).assign)[0]
    assert (round(gB, 4), round(gI, 4)) == (0.0065, 0.0001)
    assert 100 * (gB - gI) / gB == pytest.approx(97.79, abs=0.01)
    tab = additive_table(pipe.ref, 0.1, 0)
    adv = eval_assignment(pipe, run_trajectory(pipe, tab, 0.0).assign)[0] - eval_assignment(
        pipe, run_trajectory(pipe, tab, BETA).assign)[0]
    assert adv == pytest.approx(0.0107801110, abs=1e-9)
