"""P6 v5: uncertainty with identical test records counted once (Reviewer 2, comment 2). 8 Dec 2026.
For seed 42, budget 20k, every split policy and model: 95% bootstrap CIs of test MCC (default threshold) and ROC-AUC,
(a) resampling test records, (b) resampling clusters of identical feature vectors (cluster bootstrap).
Also reports the number of distinct test feature vectors. Output: out/T13_cluster_bootstrap.csv"""
import sys, importlib.util, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from an_common import R, MODELS, counts_metrics, REPO
spec = importlib.util.spec_from_file_location('p6', os.path.join(REPO, 'code', 'P6_run_v5.0.py'))
p6 = importlib.util.module_from_spec(spec); ARGS = sys.argv[1:]; sys.argv = ['x']; spec.loader.exec_module(p6)
D = os.environ.get('P6_DATA', os.path.join(REPO, 'data', 'raw')); S = os.path.join(R, 'core') + os.sep
core = pd.read_csv(R + 'core/runs.csv'); B = 400; rng = np.random.default_rng(42); rows = []
only = ARGS or ['NSL-KDD', 'UNSW-NB15', 'CICIDS2017']


def mcc(y, p):
    tp = np.sum(p & y); fp = np.sum(p & ~y); fn = np.sum(~p & y); tn = np.sum(~p & ~y)
    return float(counts_metrics(tp, fp, fn, tn)['mcc'])


for ds in only:
    df, _ = p6.load(ds, D)
    X = p6.feats(df)
    key = pd.util.hash_pandas_object(X, index=False).values           # identical feature vectors -> same key
    ybin = (df['cat'].values != 'Normal')
    for pol in p6.policies(ds) if hasattr(p6, 'policies') else (['official', 'pooled'] if ds != 'CICIDS2017' else ['record', 'day:Tuesday', 'day:Wednesday', 'day:Thursday', 'day:Friday']):
        tag = f"{ds}_{pol.replace(':', '-')}_b20000_s42"
        te = np.load(S + f'ids_{tag}.npz')['test']
        y = ybin[te]; g = pd.factorize(key[te])[0]; G = g.max() + 1
        members = pd.Series(np.arange(len(te))).groupby(g).apply(np.array).values
        for m in MODELS:
            s = np.load(S + f'scores_{tag}_{m}.npz')['s'].astype(float)
            r = core[(core.dataset == ds) & (core.policy == pol) & (core.budget == 20000) & (core.seed == 42) & (core.model == m)].iloc[0]
            thr = 0.5 if s.min() >= 0 and s.max() <= 1 else 0.0
            p = s >= thr
            ok = (p & y).sum() == r.tp_def and (p & ~y).sum() == r.fp_def
            est_m, est_a = mcc(y, p), (roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan)
            out = {}
            for kind in ('record', 'cluster'):
                bm, ba = [], []
                for _ in range(B):
                    if kind == 'record':
                        ix = rng.integers(0, len(te), len(te))
                    else:
                        ix = np.concatenate(members[rng.integers(0, G, G)])
                    yy, pp = y[ix], p[ix]; bm.append(mcc(yy, pp))
                    if 0 < yy.sum() < len(yy): ba.append(roc_auc_score(yy, s[ix]))
                out[kind] = (np.percentile(bm, [2.5, 97.5]), np.percentile(ba, [2.5, 97.5]) if ba else [np.nan, np.nan])
            rows.append(dict(dataset=ds, policy=pol, model=m, n_test=len(te), distinct_test=G, counts_match=bool(ok),
                             mcc=round(est_m, 4), mcc_ci_record=f'[{out["record"][0][0]:.3f}, {out["record"][0][1]:.3f}]',
                             mcc_ci_cluster=f'[{out["cluster"][0][0]:.3f}, {out["cluster"][0][1]:.3f}]',
                             mcc_halfwidth_ratio=round((out['cluster'][0][1] - out['cluster'][0][0]) / max(1e-9, out['record'][0][1] - out['record'][0][0]), 2),
                             auc=round(est_a, 4), auc_ci_record=f'[{out["record"][1][0]:.4f}, {out["record"][1][1]:.4f}]',
                             auc_ci_cluster=f'[{out["cluster"][1][0]:.4f}, {out["cluster"][1][1]:.4f}]'))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(REPO, 'tables', f'T13_cluster_bootstrap_{"_".join(only)}.csv'), index=False)
