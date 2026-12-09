"""Calibration of predictive quantiles and the reliability criterion.

1. Weighted conformalised quantile regression (CQR) widens each symmetric quantile pair so that its
   coverage holds on the calibration participants, weighted towards the full device population.
2. The reliability score R(delta) = F(m + delta) - F(m - delta) is the predicted probability that the
   point estimate m (the calibrated median) lies within delta of the complete-week value.
3. A threshold tau is chosen by fixed-sequence testing so that, among weeks with R >= tau, the
   proportion with error > delta has an upper 95% confidence bound (participant-level bootstrap) <= alpha.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

QS = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
PAIRS = [(0, 6), (1, 5), (2, 4)]


def wquantile(v, w, q):
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w) / w.sum()
    return v[min(np.searchsorted(c, q), len(v) - 1)]


def cqr_fit(Q, y, w):
    """Return additive widening for each pair (lo, hi) from calibration quantiles Q (n,7)."""
    adj = {}
    n = len(y)
    for lo, hi in PAIRS:
        level = QS[hi] - QS[lo]
        E = np.maximum(Q[:, lo] - y, y - Q[:, hi])
        adj[(lo, hi)] = wquantile(E, w, min(1.0, level * (1 + 1 / n)))
    return adj


def cqr_apply(Q, adj, floor):
    Q = Q.copy()
    for (lo, hi), c in adj.items():
        Q[:, lo] -= c
        Q[:, hi] += c
    Q = np.maximum.accumulate(Q, axis=1)  # keep quantiles monotone
    return np.maximum(Q, floor[:, None])


def cdf(Q, v):
    """Piecewise-linear predictive CDF through (Q_k, QS_k) with linear tails to 0 and 1."""
    n = len(Q)
    out = np.empty(n)
    for i in range(n):
        q = Q[i]
        lo_w = max(q[1] - q[0], 1e-6) * (QS[0] / (QS[1] - QS[0]))
        hi_w = max(q[6] - q[5], 1e-6) * ((1 - QS[6]) / (QS[6] - QS[5]))
        xs = np.concatenate([[q[0] - lo_w], q, [q[6] + hi_w]])
        ps = np.concatenate([[0.0], QS, [1.0]])
        xs = np.maximum.accumulate(xs + np.arange(len(xs)) * 1e-9)
        out[i] = np.interp(v[i], xs, ps)
    return out


def reliability(Q, delta):
    m = Q[:, 3]
    return cdf(Q, m + delta) - cdf(Q, m - delta), m


def isotonic_fit(score, ok, w):
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip", increasing=True)
    iso.fit(score, ok.astype(float), sample_weight=w)
    return iso


def _boot_ub(exceed, sel, w, groups, B, rng, conf):
    """Participant-level bootstrap upper bound of the weighted exceedance among selected weeks."""
    ug, inv = np.unique(groups, return_inverse=True)
    num = np.bincount(inv, weights=w * exceed * sel, minlength=len(ug))
    den = np.bincount(inv, weights=w * sel, minlength=len(ug))
    idx = rng.integers(0, len(ug), (B, len(ug)))
    cnt = np.zeros((B, len(ug)))
    np.add.at(cnt, (np.repeat(np.arange(B), len(ug)), idx.ravel()), 1)
    r = (cnt @ num) / np.maximum(cnt @ den, 1e-12)
    return np.quantile(r, conf), num.sum() / max(den.sum(), 1e-12)


def select_threshold(score, exceed, w, groups, alpha, conf=0.95, B=1000, seed=0, min_sel=100, grid=200):
    """Fixed-sequence search from the strictest threshold downwards; returns tau and the path."""
    rng = np.random.default_rng(seed)
    cand = np.unique(np.quantile(score, np.linspace(1.0, 0.0, grid + 1)))[::-1]
    tau, path = None, []
    for t in cand:
        sel = score >= t
        if sel.sum() < min_sel:
            continue
        ub, est = _boot_ub(exceed.astype(float), sel.astype(float), w, groups, B, rng, conf)
        path.append({"tau": float(t), "retention": float(np.average(sel, weights=w)), "exceed": float(est),
                     "ub": float(ub)})
        if ub <= alpha:
            tau = float(t)
        else:
            break
    return tau, path


def rule_family_select(retained, exceed, w, groups, alpha, conf=0.95, B=1000, seed=0):
    """Among candidate rules (dict name -> (retained bool, exceed bool)), choose the one with the highest
    retention whose upper confidence bound of exceedance is <= alpha."""
    rng = np.random.default_rng(seed)
    rows = []
    for name, (ret, exc) in retained.items():
        if ret.sum() < 30:
            continue
        ub, est = _boot_ub(exc.astype(float), ret.astype(float), w, groups, B, rng, conf)
        rows.append({"rule": name, "retention": float(np.average(ret, weights=w)), "exceed": float(est),
                     "ub": float(ub)})
    ok = [r for r in rows if r["ub"] <= alpha]
    best = max(ok, key=lambda r: r["retention"])["rule"] if ok else None
    return best, rows
