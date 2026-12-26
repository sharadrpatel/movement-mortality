"""Discrimination, calibration and decision value at a fixed horizon."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def c_index(time, event, risk):
    """Harrell's C: how often the person who died sooner was given the higher risk."""
    i = np.flatnonzero(event == 1)
    comparable = (time[i][:, None] < time[None, :]) | ((time[i][:, None] == time[None, :]) & (event[None, :] == 0))
    diff = risk[i][:, None] - risk[None, :]
    return float(((diff > 0) + 0.5 * (diff == 0))[comparable].mean())


def auc(y, p):
    order = np.argsort(p, kind="stable")
    _, inv, counts = np.unique(p[order], return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inv]
    n1 = y.sum()
    return float((ranks[y[order] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def outcome_at(years, died, horizon):
    """Binary outcome at the horizon; refuses to run if anyone was censored before it."""
    if ((died == 0) & (years < horizon)).any():
        raise ValueError("someone was censored before the horizon; use censoring weights instead")
    return ((died == 1) & (years <= horizon)).astype(int)


def calibration(y, p):
    """Observed/expected ratio (ideal 1) and calibration slope (ideal 1; below 1 means overfitted)."""
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    slope = LogisticRegression(C=1e6).fit(z[:, None], y).coef_[0, 0]
    return float(y.mean() / p.mean()), float(slope)


def net_benefit(y, p, threshold):
    """True positives minus false positives, the latter weighted by the odds of the threshold."""
    flag = p >= threshold
    return float((flag & (y == 1)).mean() - (flag & (y == 0)).mean() * threshold / (1 - threshold))
