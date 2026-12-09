"""Evaluation helpers for the reliability criterion versus wear-time inclusion rules."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .conformal import _boot_ub, cqr_apply, cqr_fit, isotonic_fit, reliability, select_threshold
from .predictor import H_GRID, QN

OUT = {"steps": ("s", "true_steps"), "cadence": ("c", "true_cadence")}


def quantiles(df, model, outcome):
    k = OUT[outcome][0]
    return df[[f"{model}_{k}_{q}" for q in QN]].values


def floor(df, outcome):
    return df[f"E0_{OUT[outcome][0]}"].values


def threshold_rules(df, outcome, family="all"):
    """Candidate wear-time rules.
    valid-day family: >= d days with >= h observed minutes, mean over those days (conventional);
    imputation family: same-time-of-day imputation with a threshold on total wear time, or on
    >= d days with >= h minutes, plus the UK Biobank rule and 'any data'."""
    k = OUT[outcome][0]
    wear = df[[f"wear_day{d}" for d in range(1, 8)]].values
    tot = wear.sum(1)
    e2 = df[f"E2_{k}"].values
    rules = {}
    if family in ("all", "valid"):
        for h in H_GRID:
            nv = (wear >= h).sum(1)
            est = df[f"VDh{h}_{k}"].values
            for d in range(1, 8):
                rules[f"{h}min_x{d}d"] = (nv >= d, est)
    if family in ("all", "imputed"):
        for h in range(4320, 10081, 120):
            rules[f"imputed_total{h // 60}h"] = (tot >= h, e2)
        for h in H_GRID:
            nv = (wear >= h).sum(1)
            for d in range(1, 8):
                rules[f"imputed_{h}min_x{d}d"] = (nv >= d, e2)
        rules["UKB+E2"] = (df.ukb_pass.values.astype(bool), e2)
        rules["any+E2"] = (tot > 0, e2)
    return rules


def named_rules(rules):
    return {"R1 (10 h x 4 d)": rules["600min_x4d"], "R2 (UK Biobank, imputed)": rules["UKB+E2"],
            "R3 (22.8 h x 3 d)": rules["1368min_x3d"]}


def calibrate(cal, model, outcome, delta, alpha, w, seed, conf=0.95):
    y = cal[OUT[outcome][1]].values
    Q = quantiles(cal, model, outcome)
    fl = floor(cal, outcome)
    adj = cqr_fit(Q, y, w)
    Qc = cqr_apply(Q, adj, fl)
    score, med = reliability(Qc, delta)
    exceed = np.abs(med - y) > delta
    iso = isotonic_fit(score, ~exceed, w)
    tau, path = select_threshold(iso.predict(score), exceed, w, cal.row.values, alpha, conf=conf, seed=seed)
    return {"adj": adj, "iso": iso, "tau": tau, "path": path}


def apply(test, model, outcome, delta, calib):
    Q = quantiles(test, model, outcome)
    Qc = cqr_apply(Q, calib["adj"], floor(test, outcome))
    score, med = reliability(Qc, delta)
    p = calib["iso"].predict(score)
    sel = p >= calib["tau"] if calib["tau"] is not None else np.zeros(len(p), bool)
    return Qc, med, p, sel


def summarise(sel, est, y, delta, w, groups, rng, B=2000):
    exc = np.abs(est - y) > delta
    exc = np.where(np.isnan(est), True, exc)
    ub, ex = _boot_ub(exc.astype(float), sel.astype(float), w, groups, B, rng, 0.975)
    lb = _boot_ub(exc.astype(float), sel.astype(float), w, groups, B, rng, 0.025)[0]
    return {"retention": float(np.average(sel, weights=w)), "exceed": float(ex), "exceed_lo": float(lb),
            "exceed_hi": float(ub), "n_selected": int(sel.sum())}


def paired_retention_diff(sel_a, sel_b, w, groups, rng, B=2000):
    ug, inv = np.unique(groups, return_inverse=True)
    a = np.bincount(inv, weights=w * sel_a, minlength=len(ug))
    b = np.bincount(inv, weights=w * sel_b, minlength=len(ug))
    n = np.bincount(inv, weights=w, minlength=len(ug))
    est = (a.sum() - b.sum()) / n.sum()
    idx = rng.integers(0, len(ug), (B, len(ug)))
    d = (a[idx].sum(1) - b[idx].sum(1)) / n[idx].sum(1)
    return float(est), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def risk_coverage(score, est, y, delta, w, n_pts=101):
    """Exceedance among the top-ranked fraction c of weeks, for c on a grid; and its area (AURC)."""
    exc = (np.abs(est - y) > delta) | np.isnan(est)
    o = np.argsort(-score, kind="stable")
    cw = np.cumsum(w[o])
    ce = np.cumsum((w * exc)[o])
    cov = cw / cw[-1]
    grid = np.linspace(0.05, 1, n_pts)
    idx = np.minimum(np.searchsorted(cov, grid), len(cov) - 1)
    risk = ce[idx] / cw[idx]
    return pd.DataFrame({"coverage": grid, "risk": risk}), float(np.trapz(risk, grid) / (grid[-1] - grid[0]))


def crps_from_quantiles(Q, y):
    from .conformal import QS
    e = y[:, None] - Q
    return (2 * np.maximum(QS * e, (QS - 1) * e)).mean(1)
