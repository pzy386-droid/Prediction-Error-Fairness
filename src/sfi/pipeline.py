"""GIFF homelessness allocation pipeline (Problem Formulation and Eq. 2 of the paper).

Re-implements the per-window cost construction of the GIFF code (fairness_new.py) with the state-aliasing fix of
extended-version App. B.1 (the group-state vector is copied, never mutated in place). Each window's integer program
assigns one intervention per household under exact treatment capacities; it is a transportation problem, so we solve it
exactly with integer min-cost flow (same optimum as the CP-SAT model; only measure-zero ties may be broken differently).
Final allocations are scored with the fixed reference table R^ref, as in utils.get_assignment_probs / utils.gini.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from ortools.graph.python import min_cost_flow

from .data import TREATMENTS
from .fairness import FairnessFn, gini, neg_gini

BETA = 0.3
FAIRNESS_SCALE = 1e4  # GIFF multiplies the fairness gain by 1e4 before mixing it with the utility term
COST_SCALE = 10 ** 7  # integerization of costs for the min-cost-flow solver

State = Tuple[np.ndarray, np.ndarray, Dict[str, int]]


def proportional_counts(counts_running: Dict[str, int], needed: int) -> Dict[str, int]:
    """Window capacities proportional to the remaining original capacities (fairness_new._proportional_counts...)."""
    total_left = sum(counts_running.values())
    if total_left <= 0:
        return {k: 0 for k in counts_running}
    out = {k: int(np.floor(needed * (v / total_left))) for k, v in counts_running.items()}
    deficit = needed - sum(out.values())
    if deficit > 0:
        pool = sorted(counts_running.items(), key=lambda kv: -kv[1])
        i = 0
        while deficit > 0 and any(v > 0 for _, v in pool):
            k, _ = pool[i % len(pool)]
            if counts_running[k] - out[k] > 0:
                out[k] += 1
                deficit -= 1
            i += 1
    return out


class Pipeline:
    """Static data of one attribute partition: groups, windows (in the original household order), reference table."""

    def __init__(self, partition: str, probs: pd.DataFrame, df: pd.DataFrame, nw: int):
        self.partition = partition
        self.nw = nw
        gi = df.set_index("HouseholdID")[partition].fillna("Unknown")
        self.groups = gi.unique().tolist()
        self.g2i = {g: i for i, g in enumerate(self.groups)}
        self.G = len(self.groups)
        self.hid_group = gi.map(self.g2i).to_dict()
        self.counts_total = probs.Original.value_counts().to_dict()
        self.ref = probs.set_index("HouseholdID")[TREATMENTS].astype(float)
        self.windows: List[np.ndarray] = []
        for tw in range(nw):
            hids = df.loc[df["TimeWindow"] == tw, "HouseholdID"].to_numpy()
            mask = probs["HouseholdID"].isin(hids).to_numpy()
            self.windows.append(probs.loc[mask, "HouseholdID"].to_numpy())

    def window_matrix(self, tw: int, table: pd.DataFrame) -> np.ndarray:
        return table.loc[self.windows[tw], TREATMENTS].to_numpy(dtype=float)

    def window_groups(self, tw: int) -> np.ndarray:
        return np.array([self.hid_group[h] for h in self.windows[tw]], dtype=int)


def fairness_gain_row(r: np.ndarray, g: int, zs: np.ndarray, ng: np.ndarray, wg: int,
                      fair: FairnessFn = neg_gini) -> np.ndarray:
    """GIFF fairness gain phi_hj of Eq. (5) for one household (fairness_new.giff_qf_row with the copy fix)."""
    z = np.array(zs, dtype=float)  # copy: never mutate the caller's state
    if np.all(z == 0):
        z = np.full_like(z, np.mean(r))
    if z[g] == 0:
        z[g] = np.nanmean(z) + 0.01
    z[z == 0] = np.nanmean(z)
    f_pre = fair(z)
    n_g = float(ng[g])
    zg_new = (n_g * z[g] + r) / (n_g + 1.0)
    out = np.empty(len(r))
    zb = z.copy()
    for k in range(len(r)):
        zb[g] = zg_new[k]
        out[k] = fair(zb) - f_pre
    return out * ((n_g + 1.0) / (n_g + max(1.0, float(wg))))


def fairness_gains(R: np.ndarray, gidx: np.ndarray, zs: np.ndarray, ng: np.ndarray,
                   fair: FairnessFn = neg_gini) -> np.ndarray:
    """Matrix of fairness gains phi for every household and treatment of a window."""
    wc = np.bincount(gidx, minlength=len(zs))
    return np.array([fairness_gain_row(R[h], gidx[h], zs, ng, wc[gidx[h]], fair) for h in range(len(gidx))])


def giff_costs(R: np.ndarray, gidx: np.ndarray, zs: np.ndarray, ng: np.ndarray, beta: float,
               fair: FairnessFn = neg_gini, phi: Optional[np.ndarray] = None) -> np.ndarray:
    """GIFF edge cost (1 - beta) R - beta * 1e4 * phi (Eq. 2, written as a cost to minimize)."""
    if beta == 0.0:
        return R.copy()
    if phi is None:
        phi = fairness_gains(R, gidx, zs, ng, fair)
    return (1.0 - beta) * R - beta * (phi * FAIRNESS_SCALE)


def solve_window(cost: np.ndarray, caps: Dict[str, int]) -> np.ndarray:
    """Exact min-cost assignment with treatment capacities; returns the treatment index of every household."""
    n, T = cost.shape
    smcf = min_cost_flow.SimpleMinCostFlow()
    src, sink = n + T, n + T + 1
    c_int = np.rint((cost - cost.min()) * COST_SCALE).astype(np.int64)
    tails, heads, capsv, costs = [], [], [], []
    for h in range(n):
        tails.append(src)
        heads.append(h)
        capsv.append(1)
        costs.append(0)
        for k in range(T):
            tails.append(h)
            heads.append(n + k)
            capsv.append(1)
            costs.append(int(c_int[h, k]))
    for k, t in enumerate(TREATMENTS):
        tails.append(n + k)
        heads.append(sink)
        capsv.append(int(caps[t]))
        costs.append(0)
    smcf.add_arcs_with_capacity_and_unit_cost(np.array(tails), np.array(heads), np.array(capsv), np.array(costs))
    supplies = np.zeros(n + T + 2, dtype=np.int64)
    supplies[src], supplies[sink] = n, -n
    smcf.set_nodes_supplies(np.arange(n + T + 2), supplies)
    status = smcf.solve()
    if status != smcf.OPTIMAL:
        raise RuntimeError(f"min cost flow status {status}")
    assign = np.full(n, -1, dtype=int)
    for a in range(smcf.num_arcs()):
        t, hd = smcf.tail(a), smcf.head(a)
        if t < n and n <= hd < n + T and smcf.flow(a) > 0:
            assign[t] = hd - n
    if (assign < 0).any():
        raise RuntimeError("incomplete assignment")
    return assign


def update_state(zs: np.ndarray, ng: np.ndarray, gidx: np.ndarray, vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Running group means after adding one window's outcomes; returns new arrays (inputs are not mutated)."""
    zs, ng = zs.copy(), ng.copy()
    sums = np.bincount(gidx, weights=vals, minlength=len(zs))
    cnts = np.bincount(gidx, minlength=len(zs)).astype(float)
    nz = cnts > 0
    zs[nz] = (ng[nz] * zs[nz] + sums[nz]) / (ng[nz] + cnts[nz])
    return zs, ng + cnts


def window_fairness(zs: np.ndarray, ng: np.ndarray, gidx: np.ndarray, R_eval: np.ndarray, assign: np.ndarray,
                    fair: FairnessFn = neg_gini) -> float:
    """S_t(x): fairness of the post-window group means when the window is scored with R_eval (Eq. 12)."""
    vals = R_eval[np.arange(len(assign)), assign]
    z2, _ = update_state(zs, ng, gidx, vals)
    return fair(z2)


@dataclass
class Trajectory:
    """Assignments of a 72-window run; `states` holds each window's pre-decision (z, N, capacities)."""

    assign: Dict[int, str]
    states: List[Optional[State]]
    raw_best: Dict[int, int] = field(default_factory=dict)
    fair_best: Dict[int, int] = field(default_factory=dict)


def run_trajectory(pipe: Pipeline, table: pd.DataFrame, beta: float, fair: FairnessFn = neg_gini,
                   trace: bool = False) -> Trajectory:
    """Run the temporal allocation deciding on `table`; the policy evolves its own state from the values it sees.

    With trace=True, also records each household's preferred action under the raw prediction (argmin, C_Q) and under
    the fairness gain (argmax, C_F), as in the stage-wise agreement diagnostics (Eqs. 9-10).
    """
    counts_running = dict(pipe.counts_total)
    zs, ng = np.zeros(pipe.G), np.zeros(pipe.G)
    out = Trajectory(assign={}, states=[])
    for tw in range(pipe.nw):
        hids = pipe.windows[tw]
        if len(hids) == 0:
            out.states.append(None)
            continue
        R = pipe.window_matrix(tw, table)
        gidx = pipe.window_groups(tw)
        caps = proportional_counts(counts_running, len(hids))
        out.states.append((zs.copy(), ng.copy(), dict(caps)))
        phi = fairness_gains(R, gidx, zs, ng, fair) if (trace or beta != 0.0) else None
        a = solve_window(giff_costs(R, gidx, zs, ng, beta, fair, phi), caps)
        for k in caps:
            counts_running[k] = max(0, counts_running[k] - caps[k])
        zs, ng = update_state(zs, ng, gidx, R[np.arange(len(a)), a])
        for i, (h, k) in enumerate(zip(hids, a)):
            out.assign[h] = TREATMENTS[k]
            if trace:
                out.raw_best[h] = int(R[i].argmin())
                out.fair_best[h] = int(phi[i].argmax())
    return out


def group_means(pipe: Pipeline, assign: Dict[int, str]) -> Dict[int, float]:
    """Reference-evaluated mean adverse outcome of every group that received households."""
    vals: Dict[int, list] = {}
    for h, t in assign.items():
        vals.setdefault(pipe.hid_group[h], []).append(float(pipe.ref.at[h, t]))
    return {g: float(np.mean(v)) for g, v in vals.items()}


def eval_assignment(pipe: Pipeline, assign: Dict[int, str]) -> Tuple[float, float]:
    """Reference-evaluated final group Gini and mean predicted re-entry of a complete allocation."""
    means = group_means(pipe, assign)
    risk = float(np.mean([pipe.ref.at[h, t] for h, t in assign.items()]))
    return gini(list(means.values())), risk


def agreement(clean: Dict[int, object], noisy: Dict[int, object]) -> float:
    """Share of households whose stage-wise choice matches the clean run (Eqs. 9-11)."""
    keys = sorted(set(clean).intersection(noisy))
    return float(np.mean([clean[k] == noisy[k] for k in keys])) if keys else float("nan")
