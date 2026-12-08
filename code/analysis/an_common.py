"""Common helpers for the P6 v5 analysis (8 Dec 2026)."""
import os
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np, pandas as pd

R = os.path.join(REPO, 'results', 'p6_v5') + os.sep
MODELS = ['DT', 'RF', 'KNN', 'SVM', 'GB', 'XGB', 'LGBM']


def counts_metrics(tp, fp, fn, tn, prev=None):
    """MCC, F1, precision, recall, FPR from confusion counts. With prev, the counts are reweighted so that the
    test prevalence equals prev (prevalence-standardized; recall and FPR do not change)."""
    tp, fp, fn, tn = [np.asarray(x, float) for x in (tp, fp, fn, tn)]
    if prev is not None:
        P, N = tp + fn, fp + tn
        wp, wn = prev / np.maximum(P, 1), (1 - prev) / np.maximum(N, 1)
        tp, fn, fp, tn = tp * wp, fn * wp, fp * wn, tn * wn
    rec = tp / np.maximum(tp + fn, 1e-12)
    pre = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1e-12), 0.0)
    f1 = np.where(pre + rec > 0, 2 * pre * rec / np.maximum(pre + rec, 1e-12), 0.0)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.where(den > 0, (tp * tn - fp * fn) / np.maximum(den, 1e-12), 0.0)
    fpr = fp / np.maximum(fp + tn, 1e-12)
    return dict(mcc=mcc, f1=f1, precision=pre, recall=rec, fpr=fpr)


def add_metrics(d, pfx='', std_prev=0.5):
    for tag in ['def', 'v1']:
        c = [d[f'{pfx}{k}_{tag}'] for k in ('tp', 'fp', 'fn', 'tn')]
        m = counts_metrics(*c)
        for k, v in m.items():
            d[f'{pfx}{k}_{tag}'] = v
        ms = counts_metrics(*c, prev=std_prev)
        for k in ('mcc', 'f1', 'precision'):
            d[f'{pfx}{k}_{tag}_std'] = ms[k]
        d[f'{pfx}nopos_{tag}'] = (d[f'{pfx}tp_{tag}'] + d[f'{pfx}fp_{tag}']) == 0
    return d


def ms(x, dec=3):
    x = pd.Series(x).dropna()
    return f'{x.mean():.{dec}f} ± {x.std(ddof=1):.{dec}f}' if len(x) > 1 else (f'{x.mean():.{dec}f}' if len(x) else '–')


def ranks(v):
    """average ranks, 1 = best (highest)"""
    return pd.Series(v).rank(ascending=False, method='average').values


def kendall_distance(r1, r2):
    """number of discordant pairs between two rankings (ties count 0.5)"""
    n = len(r1); d = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            s = np.sign(r1[i] - r1[j]) * np.sign(r2[i] - r2[j])
            d += 1 if s < 0 else (0.5 if s == 0 and (r1[i] != r1[j] or r2[i] != r2[j]) else 0)
    return d


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj
