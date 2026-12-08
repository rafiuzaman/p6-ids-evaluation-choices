"""Rare-class recall with Wilson 95% intervals over distinct test records (Table 7; tables/T14_rare_classes.csv)."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from an_common import R, REPO


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


pc = pd.read_csv(R + 'multi/per_class.csv'); p = pc.run_id.str.split('|', expand=True); pc['ds'] = p[0]; pc['model'] = p[2]
rare = [('CICIDS2017', 'Bots'), ('CICIDS2017', 'Web Attacks'), ('NSL-KDD', 'U2R'), ('UNSW-NB15', 'Worms'), ('UNSW-NB15', 'Shellcode'),
        ('UNSW-NB15', 'Backdoor'), ('UNSW-NB15', 'Analysis')]
rows = []
for ds, c in rare:
    for m in ['DT', 'RF', 'KNN', 'SVM', 'GB', 'XGB', 'LGBM']:
        x = pc[(pc.ds == ds) & (pc['class'] == c) & (pc.model == m)]
        n = int(x.support_distinct.iloc[0]); r = x.recall.mean(); lo, hi = wilson(round(r * n), n)
        rows.append(dict(dataset=ds, cls=c, support=int(x.support.iloc[0]), distinct=n, model=m, recall_mean=round(r, 2),
                         recall_seed_sd=round(x.recall.std(), 3), wilson_lo=round(lo, 2), wilson_hi=round(hi, 2),
                         zero_pred_runs=int((x.predicted == 0).sum())))
pd.DataFrame(rows).to_csv(os.path.join(REPO, 'tables', 'T14_rare_classes.csv'), index=False); print('written T14')
