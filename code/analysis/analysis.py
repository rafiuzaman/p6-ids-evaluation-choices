"""P6 v5 analysis (8 Dec 2026): builds every table and figure of the resubmission from the saved run files.
Input: results/p6_v5/{core,tune,multi,lgbm,harm}. Output: out/*.csv, out/P6_v5_RESULTS.md, out/fig*.png.
Run: python3 analysis.py  (about 1 min)."""
import itertools, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, kendalltau
from an_common import R, MODELS, add_metrics, ms, ranks, kendall_distance, holm

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tables') + os.sep; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261208)
md = ['# P6 v5 results (built by analysis.py, 8 Dec 2026)\n']
METRICS = {'mcc_def': 'MCC', 'f1_def': 'F1', 'auc': 'ROC-AUC', 'ap': 'PR-AUC', 'recall_v1': 'Recall at 1% FPR'}
PERMS = np.array(list(itertools.permutations(range(7))))


def exact_tau_p(r1, r2):
    """two-sided exact p-value of Kendall tau-b by enumerating all 7! orderings of the second ranking"""
    t0 = kendalltau(r1, r2).statistic
    ts = np.array([kendalltau(r1, np.asarray(r2)[p]).statistic for p in PERMS])
    return t0, float(np.mean(np.abs(ts) >= abs(t0) - 1e-12))


def boot_ci(x, y=None, paired=False, B=5000):
    x = np.asarray(x, float)
    if y is None:
        bs = rng.choice(x, (B, len(x))).mean(1); est = x.mean()
    elif paired:
        dd = x - np.asarray(y, float); bs = rng.choice(dd, (B, len(dd))).mean(1); est = dd.mean()
    else:
        y = np.asarray(y, float); est = x.mean() - y.mean()
        bs = rng.choice(x, (B, len(x))).mean(1) - rng.choice(y, (B, len(y))).mean(1)
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def table(df, title, note=None):
    md.append(f'\n## {title}\n'); md.append(df.to_markdown(index=False)); md.append('')
    if note: md.append(note + '\n')


# ---------------------------------------------------------------- core
core = add_metrics(pd.read_csv(R + 'core/runs.csv'))
core['cond'] = core.policy.str.replace('day:', 'day-')
proto = core.groupby(['dataset', 'policy', 'budget']).agg(seeds=('seed', 'nunique'), fits=('run_id', 'count'),
        n_train=('n_train', 'first'), n_val=('n_val', 'first'), n_test=('n_test', 'first'),
        test_prev=('test_prev', 'mean')).reset_index()
proto['test_prev'] = proto.test_prev.round(3)
proto.to_csv(OUT + 'T1_protocol_core.csv', index=False)
table(proto, 'T1. Core protocol (binary task, default settings)', f'Total fits: {len(core)}.')

# T2 main scores per condition (mean ± SD over seeds)
rows = []
for (ds, pol, b), g in core.groupby(['dataset', 'policy', 'budget']):
    for m in MODELS:
        x = g[g.model == m]
        rows.append(dict(dataset=ds, policy=pol, budget=b, model=m, MCC=ms(x.mcc_def), MCC_std50=ms(x.mcc_def_std),
                         F1=ms(x.f1_def), AUC=ms(x.auc), AP=ms(x.ap), Rec_1FPR=ms(x.recall_v1), FPR_1FPR=ms(x.fpr_v1),
                         no_pos_runs=int(x.nopos_def.sum())))
t2 = pd.DataFrame(rows); t2.to_csv(OUT + 'T2_core_scores.csv', index=False)

# collapse CICIDS2017 day holdouts into one "day" condition for the factor contrasts (3 seeds per day)
core['pol2'] = np.where(core.policy.str.startswith('day:'), 'day', core.policy)


def cond_means(g, metric):
    return g.groupby('model')[metric].mean().reindex(MODELS).values


# T3 factor effects on MCC: change per model with 95% bootstrap CI over seeds
fx = []
for ds, g in core.groupby('dataset'):
    base_pol = 'official' if ds != 'CICIDS2017' else 'record'; alt_pol = 'pooled' if ds != 'CICIDS2017' else 'day'
    for m in MODELS:
        for b in (20000, 100000):
            a = g[(g.pol2 == alt_pol) & (g.budget == b) & (g.model == m)].mcc_def
            o = g[(g.pol2 == base_pol) & (g.budget == b) & (g.model == m)].mcc_def
            e, lo, hi = boot_ci(a, o)
            fx.append(dict(dataset=ds, factor=f'split: {alt_pol} - {base_pol}', at=f'budget {b // 1000}k', model=m, delta=e, lo=lo, hi=hi))
        for pol in g.pol2.unique():
            x = g[(g.pol2 == pol) & (g.model == m)].pivot_table(index=['seed', 'policy'], columns='budget', values='mcc_def').dropna()
            e, lo, hi = boot_ci(x[100000], x[20000], paired=True)
            fx.append(dict(dataset=ds, factor='budget: 100k - 20k', at=f'split {pol}', model=m, delta=e, lo=lo, hi=hi))
fx = pd.DataFrame(fx); fx.to_csv(OUT + 'T3_factor_effects_mcc.csv', index=False)
fxs = fx.groupby(['dataset', 'factor', 'at']).agg(mean_delta=('delta', 'mean'), min_delta=('delta', 'min'),
        max_delta=('delta', 'max'), models_ci_excl_0=('lo', lambda s: int(((s > 0) | (fx.loc[s.index, 'hi'] < 0)).sum()))).reset_index().round(3)
table(fxs, 'T3. Effect of split policy and training budget on MCC (change per model, summarized over the 7 models)',
      '95% bootstrap CIs over seeds per model are in T3_factor_effects_mcc.csv; models_ci_excl_0 = number of the 7 models whose CI excludes 0.')

# T4 ranking changes between conditions (Kendall distance, exact tau-b test)
rk = []
def add_rank_pair(ds, what, g1, g2, metric='mcc_def'):
    r1, r2 = ranks(cond_means(g1, metric)), ranks(cond_means(g2, metric))
    t, p = exact_tau_p(r1, r2)
    rk.append(dict(dataset=ds, contrast=what, metric=METRICS[metric], kendall_distance=kendall_distance(r1, r2),
                   tau_b=round(t, 3), p_exact=round(p, 4), rank_1=' > '.join(np.array(MODELS)[np.argsort(r1)]),
                   rank_2=' > '.join(np.array(MODELS)[np.argsort(r2)])))
for ds, g in core.groupby('dataset'):
    base = 'official' if ds != 'CICIDS2017' else 'record'; alt = 'pooled' if ds != 'CICIDS2017' else 'day'
    for b in (20000, 100000):
        add_rank_pair(ds, f'split {base} vs {alt} (budget {b // 1000}k)', g[(g.pol2 == base) & (g.budget == b)], g[(g.pol2 == alt) & (g.budget == b)])
    for pol in (base, alt):
        add_rank_pair(ds, f'budget 20k vs 100k ({pol})', g[(g.pol2 == pol) & (g.budget == 20000)], g[(g.pol2 == pol) & (g.budget == 100000)])
    for mt in ('f1_def', 'auc', 'ap', 'recall_v1', 'mcc_def_std'):
        gg = g[(g.pol2 == base) & (g.budget == 20000)]
        r1, r2 = ranks(cond_means(gg, 'mcc_def')), ranks(cond_means(gg, mt))
        t, p = exact_tau_p(r1, r2)
        rk.append(dict(dataset=ds, contrast=f'metric MCC vs {METRICS.get(mt, "MCC at prevalence 0.5")} ({base}, 20k)', metric='-',
                       kendall_distance=kendall_distance(r1, r2), tau_b=round(t, 3), p_exact=round(p, 4),
                       rank_1=' > '.join(np.array(MODELS)[np.argsort(r1)]), rank_2=' > '.join(np.array(MODELS)[np.argsort(r2)])))
rk = pd.DataFrame(rk); rk.to_csv(OUT + 'T4_ranking_changes.csv', index=False)
table(rk[['dataset', 'contrast', 'kendall_distance', 'tau_b', 'p_exact']], 'T4. How much the ranking of the 7 classifiers changes',
      'Kendall distance = number of discordant model pairs out of 21 (0 = same order). p_exact: two-sided exact test of tau-b by enumeration of all 5,040 orderings. Full orders in T4_ranking_changes.csv.')

# T5 agreement across seeds within a condition: Friedman and Kendall W; pairwise Wilcoxon with Holm (family: 21 pairs)
fr, pw = [], []
for (ds, pol, b), g in core.groupby(['dataset', 'policy', 'budget']):
    X = g.pivot_table(index='seed', columns='model', values='mcc_def')[MODELS].dropna()
    n, k = X.shape
    if n >= 3:
        s = friedmanchisquare(*[X[c] for c in MODELS]); W = s.statistic / (n * (k - 1))
        fr.append(dict(dataset=ds, policy=pol, budget=b, seeds=n, friedman_chi2=round(s.statistic, 2), p=round(s.pvalue, 5), kendall_W=round(W, 3)))
    if n >= 10:
        ps, prs = [], []
        for a, c in itertools.combinations(MODELS, 2):
            d = X[a] - X[c]
            p = wilcoxon(X[a], X[c], method='exact', zero_method='wilcox').pvalue if (d != 0).any() else 1.0
            ps.append(p); prs.append((a, c, d.mean()))
        for (a, c, dm), p, pa in zip(prs, ps, holm(ps)):
            pw.append(dict(dataset=ds, policy=pol, budget=b, model_a=a, model_b=c, mean_diff_mcc=round(dm, 4), p_raw=round(p, 4), p_holm=round(pa, 4)))
fr = pd.DataFrame(fr); fr.to_csv(OUT + 'T5_friedman.csv', index=False)
pw = pd.DataFrame(pw); pw.to_csv(OUT + 'T5b_pairwise_wilcoxon.csv', index=False)
table(fr, 'T5. Agreement of the model ranking across seeds (MCC)', 'Pairwise exact Wilcoxon tests (zero_method = wilcox, Holm over 21 pairs) are in T5b_pairwise_wilcoxon.csv.')
nsig = pw.groupby(['dataset', 'policy', 'budget']).apply(lambda x: int((x.p_holm < 0.05).sum())).rename('pairs_holm_lt_0.05_of_21').reset_index()
table(nsig, 'T5c. Number of model pairs that differ after Holm adjustment (10-seed conditions)')

# T6 prevalence: MCC raw vs standardized to prevalence 0.5
pv = core.groupby(['dataset', 'policy', 'budget']).agg(test_prev=('test_prev', 'mean'), MCC=('mcc_def', 'mean'), MCC_std50=('mcc_def_std', 'mean'),
     F1=('f1_def', 'mean'), F1_std50=('f1_def_std', 'mean')).reset_index().round(3)
table(pv, 'T6. Effect of test prevalence: mean over models of MCC and F1, raw and standardized to prevalence 0.5')

# ---------------------------------------------------------------- tune
tu = add_metrics(pd.read_csv(R + 'tune/runs.csv'))
b = tu.copy()
for k in ('tp', 'fp', 'fn', 'tn'):
    b[f'{k}_def'] = b[f'{k}_def_base']
b = add_metrics(b); tu['mcc_base'] = b.mcc_def
rows = []
for (ds, m), g in tu.groupby(['dataset', 'model']):
    r = dict(dataset=ds, model=m, default=ms(g[g.k == 4].mcc_base))
    for k in (4, 12, 24):
        x = g[g.k == k]; e, lo, hi = boot_ci(x.mcc_def.values, x.mcc_base.values, paired=True)
        r[f'k={k}'] = ms(x.mcc_def); r[f'gain k={k} [95% CI]'] = f'{e:+.3f} [{lo:+.3f}, {hi:+.3f}]'
    rows.append(r)
t7 = pd.DataFrame(rows); t7.to_csv(OUT + 'T7_tuning.csv', index=False)
table(t7, 'T7. Tuning budget: MCC of default and tuned models (k = number of random-search candidates, 5 seeds, budget 20k)',
      'Gain = tuned minus default on the same training subset and test set, paired by seed.')
rk_t = []
for ds, g in tu.groupby('dataset'):
    r0 = ranks(g[g.k == 4].groupby('model').mcc_base.mean().reindex(MODELS).values)
    for k in (4, 12, 24):
        r1 = ranks(g[g.k == k].groupby('model').mcc_def.mean().reindex(MODELS).values); t, p = exact_tau_p(r0, r1)
        rk_t.append(dict(dataset=ds, contrast=f'default vs tuned k={k}', kendall_distance=kendall_distance(r0, r1), tau_b=round(t, 3), p_exact=round(p, 4)))
table(pd.DataFrame(rk_t), 'T7b. Ranking change caused by tuning')
cost_t = tu.groupby(['dataset', 'model']).search_wall_s_all24.mean().unstack().round(0)

# ---------------------------------------------------------------- multi and lgbm
mu = pd.read_csv(R + 'multi/runs.csv')
t8 = mu.groupby(['dataset', 'model']).macro_f1.apply(lambda x: ms(x)).unstack().reindex(columns=MODELS).reset_index()
table(t8, 'T8. Attack-category task: macro-F1 (mean ± SD over 10 seeds, budget 100k, default settings)')
pc = pd.read_csv(R + 'multi/per_class.csv'); pc.to_csv(OUT + 'T8b_multi_per_class_raw.csv', index=False)
lg = pd.read_csv(R + 'lgbm/runs.csv')
t9 = lg.groupby('config').agg(macro_F1=('macro_f1', lambda x: ms(x)), min=('macro_f1', 'min'), max=('macro_f1', 'max'),
                              iters_used=('n_iter_used', 'mean')).reset_index()
rep = lg[lg.config.isin(['default', 'default_repeat'])].pivot_table(index='seed', columns='config', values='macro_f1')
table(t9, 'T9. LightGBM on CICIDS2017 attack categories: learning rate x iterations (5 seeds)',
      f'Exact repeat of the default run: max absolute difference {np.abs(rep["default"] - rep["default_repeat"]).max():.2e} (deterministic).')

# ---------------------------------------------------------------- harm
hs = add_metrics(pd.read_csv(R + 'harm/runs.csv'))
t10 = hs.groupby(['source', 'budget']).agg(features=('n_features', 'first'), test_prev=('test_prev', 'mean')).reset_index()
for m in MODELS:
    t10[m] = [ms(hs[(hs.source == s) & (hs.budget == b) & (hs.model == m)].mcc_def) for s, b in zip(t10.source, t10.budget)]
t10['mean MCC_std50'] = [hs[(hs.source == s) & (hs.budget == b)].mcc_def_std.mean().round(3) for s, b in zip(t10.source, t10.budget)]
t10['mean AUC'] = [hs[(hs.source == s) & (hs.budget == b)].auc.mean().round(3) for s, b in zip(t10.source, t10.budget)]
t10.to_csv(OUT + 'T10_harm_same.csv', index=False)
table(t10, 'T10. Same UNSW-NB15 captures, three feature extractions: MCC (mean ± SD, 5 seeds)')
rk_h = []
for b_ in (20000, 100000):
    G = {s: hs[(hs.source == s) & (hs.budget == b_)] for s in hs.source.unique()}
    for a, c in itertools.combinations(sorted(G), 2):
        r1, r2 = ranks(cond_means(G[a], 'mcc_def')), ranks(cond_means(G[c], 'mcc_def')); t, p = exact_tau_p(r1, r2)
        rk_h.append(dict(budget=b_, contrast=f'{a} vs {c}', kendall_distance=kendall_distance(r1, r2), tau_b=round(t, 3), p_exact=round(p, 4)))
table(pd.DataFrame(rk_h), 'T10b. Ranking change between feature extractions of the same captures')

tr = add_metrics(add_metrics(pd.read_csv(R + 'harm/runs_transfer.csv')), pfx='src_')
rows = []
for (s, t_), g in tr.groupby(['source', 'target']):
    for m in MODELS:
        x, xp = g[(g.model == m) & (g.perm == 0)], g[(g.model == m) & (g.perm == 1)]
        e, lo, hi = boot_ci(x.auc.values, xp.auc.values)
        rows.append(dict(source=s, target=t_, model=m, in_domain_MCC=ms(x.src_mcc_def), target_MCC=ms(x.mcc_def), target_AUC=ms(x.auc),
                         permuted_AUC=ms(xp.auc), AUC_minus_perm=f'{e:+.3f} [{lo:+.3f}, {hi:+.3f}]',
                         target_recall_1FPR=ms(x.recall_v1), target_FPR_at_src_thr=ms(x.fpr_v1), no_pos_runs=int(x.nopos_def.sum())))
t11 = pd.DataFrame(rows); t11.to_csv(OUT + 'T11_transfer.csv', index=False)
table(t11, 'T11. Transfer on shared features (budget 20k, 5 seeds), with the permuted-label reference',
      'Threshold for the 1%-FPR columns chosen on source validation data; its false-alarm rate on the target shows how far it moves.')

# ---------------------------------------------------------------- cost
co = core[(core.policy.isin(['official', 'record']))].groupby(['dataset', 'budget', 'model']).agg(
    fit_s=('fit_s', 'median'), predict_s=('predict_s', 'median'), size_kb=('size_kb', 'median')).reset_index()
co.to_csv(OUT + 'T12_cost.csv', index=False)
t12 = co[co.budget == 100000].pivot_table(index='model', columns='dataset', values=['fit_s', 'predict_s', 'size_kb']).round(2)
md.append('\n## T12. Cost at budget 100k (median over seeds; single-thread CPU seconds, pickle size in kB)\n'); md.append(t12.to_markdown()); md.append('')
md.append('\nTuning search wall time for all 24 candidates (s, mean over seeds):\n'); md.append(cost_t.to_markdown()); md.append('')

open(OUT + 'P6_v5_RESULTS.md', 'w').write('\n'.join(md))
print('written', OUT + 'P6_v5_RESULTS.md', len(md))
