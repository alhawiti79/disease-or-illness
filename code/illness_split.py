"""Splitting a healthy-control AUC into illness and disease parts, and projecting it to a clinic."""
import numpy as np
from scipy.stats import norm, rankdata

def auc(a, b, wa=None, wb=None):
    """P(a > b) + 0.5 P(a = b), optionally weighted."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if wa is None and wb is None:
        r = rankdata(np.r_[a, b]); n, m = len(a), len(b)
        return (r[:n].sum() - n * (n + 1) / 2) / (n * m)
    wa = np.ones(len(a)) if wa is None else np.asarray(wa, float)
    wb = np.ones(len(b)) if wb is None else np.asarray(wb, float)
    o = np.argsort(b); bs = b[o]; c = np.r_[0, np.cumsum(wb[o])]
    lo = c[np.searchsorted(bs, a, "left")]; hi = c[np.searchsorted(bs, a, "right")]
    return float((wa * (lo + hi) / 2).sum() / (wa.sum() * wb.sum()))

def z(p, n=None):
    e = 1e-4 if n is None else 1 / (2 * n)
    return norm.ppf(np.clip(p, e, 1 - e))

def split(t, h, o, wt=None, wh=None, wo=None):
    """Healthy-control AUC (AH), illness AUC (B), observed and predicted AUC against the other disease."""
    AH, B, A = auc(t, h, wt, wh), auc(o, h, wo, wh), auc(t, o, wt, wo)
    return dict(AH=AH, B=B, A=A, illness=B - .5, disease=AH - B, share=(B - .5) / (AH - .5), pred=norm.cdf(z(AH) - z(B)))

def boot(fun, groups, n=2000, seed=0):
    """Percentile intervals from resampling persons within each group."""
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        out.append(fun(*[g[rng.integers(0, len(g), len(g))] for g in groups]))
    if isinstance(out[0], dict):
        return {k: np.nanpercentile([d[k] for d in out], [2.5, 97.5]) for k in out[0]}
    return np.nanpercentile(out, [2.5, 97.5], axis=0)

def clinic_auc(t, m, pi):
    """Clinic AUC from development target scores t, unlabelled clinic scores m and prevalence pi.
    Returns estimate and standard error (placement values, DeLong type)."""
    t, m = np.asarray(t, float), np.asarray(m, float); ms, ts = np.sort(m), np.sort(t)
    v = (np.searchsorted(ms, t, "left") + np.searchsorted(ms, t, "right")) / (2 * len(m))
    u = 1 - (np.searchsorted(ts, m, "left") + np.searchsorted(ts, m, "right")) / (2 * len(t))
    U = v.mean(); se = np.sqrt(v.var(ddof=1) / len(t) + u.var(ddof=1) / len(m))
    return (U - pi / 2) / (1 - pi), se / (1 - pi)
