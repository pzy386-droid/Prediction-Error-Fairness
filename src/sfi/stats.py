"""Paired inference used throughout the experiments: paired-t intervals and tests, Wilcoxon, Benjamini-Hochberg."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy import stats as st


def paired_summary(d: Sequence[float]) -> Dict[str, float]:
    """Mean, 95% paired-t interval, two-sided t and Wilcoxon p-values, win and backfire rates of paired differences."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    mean = float(d.mean())
    if n < 2 or np.allclose(d, d[0]):
        return dict(n=n, mean=mean, ci_low=mean, ci_high=mean, p_t=np.nan, p_wilcoxon=np.nan,
                    win_rate=float((d > 0).mean()), backfire_rate=float((d < 0).mean()))
    se = d.std(ddof=1) / np.sqrt(n)
    h = st.t.ppf(0.975, n - 1) * se
    p_t = float(st.ttest_1samp(d, 0.0).pvalue)
    try:
        p_w = float(st.wilcoxon(d).pvalue)
    except ValueError:
        p_w = np.nan
    return dict(n=n, mean=mean, ci_low=mean - h, ci_high=mean + h, p_t=p_t, p_wilcoxon=p_w,
                win_rate=float((d > 0).mean()), backfire_rate=float((d < 0).mean()))


def bh(p: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted q-values (NaNs are left out of the family and returned as NaN)."""
    p = np.asarray(p, dtype=float)
    q = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    q[ok] = out
    return q
