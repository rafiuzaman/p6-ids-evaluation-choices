"""P6 v5 figures (8 Dec 2026). All drawn from our own run files with our own code (plag-watch 4a).
Colors: Okabe-Ito colorblind-safe set, fixed per model. 300 dpi PNG, fonts >= 8 pt."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from an_common import R, MODELS, add_metrics
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'figures') + os.sep
TAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tables') + os.sep
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7.5,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.6, 'grid.linewidth': 0.4, 'grid.color': '#d9d9d9'})
COL = dict(zip(MODELS, ['#E69F00', '#56B4E9', '#009E73', '#CC79A7', '#0072B2', '#D55E00', '#000000']))
MK = dict(zip(MODELS, ['o', 's', '^', 'v', 'D', 'P', 'X']))
DS = ['NSL-KDD', 'UNSW-NB15', 'CICIDS2017']


def save(fig, name):
    fig.savefig(OUT + name, dpi=300, bbox_inches='tight'); plt.close(fig)


# ---------------- Fig. 1: protocol diagram (our own design)
def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 3.3)); ax.set_xlim(-1, 101); ax.set_ylim(-1, 44); ax.axis('off')
    def box(x, y, w, h, title, lines, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec='#404040', lw=0.7))
        ax.text(x + w / 2, y + h - 2.2, title, ha='center', va='top', fontsize=8, fontweight='bold')
        ax.text(x + w / 2, y + h - 6.0, '\n'.join(lines), ha='center', va='top', fontsize=7, linespacing=1.3)
    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=9, lw=0.8, color='#404040'))
    box(0, 22, 20, 21, 'Datasets', ['NSL-KDD', 'UNSW-NB15', 'CICIDS2017', '(per capture day)', 'audit: hashes,', 'duplicates, support'], '#eef3f8')
    box(25, 22, 23, 21, 'Evaluation choices', ['split policy', 'training budget', '(20k or 100k)', 'tuning budget', '(k = 0, 4, 12, 24)', 'test prevalence, metric'], '#fff4e0')
    box(53, 22, 20, 21, 'Seven classifiers', ['DT, RF, KNN, SVM,', 'GB, XGB, LightGBM;', 'same training subset', 'in each run;', '5 or 10 seeds'], '#eaf5ee')
    box(78, 22, 22, 21, 'Saved per run', ['split row ids,', 'test scores,', 'confusion counts at', 'default and 1%-FPR', 'thresholds, cost'], '#f3eef7')
    box(20, 0, 53, 17, 'Analysis (prespecified)', ['effect of each choice on scores, with bootstrap CIs',
        'over seeds and over distinct test records;', 'ranking change: Kendall distance, exact tau-b test;',
        'Friedman, Kendall W, exact Wilcoxon with Holm'], '#f2f2f2')
    box(78, 0, 22, 17, 'Same captures', ['three feature', 'extractions; transfer', 'on shared features,', 'permuted-label check'], '#fdecea')
    for x1, x2 in ((20, 25), (48, 53), (73, 78)): arrow(x1 + 0.8, 32.5, x2 - 0.8, 32.5)
    arrow(89, 22, 89, 17.8); arrow(84, 22, 60, 17.8)
    save(fig, 'fig1_protocol.png')


core = add_metrics(pd.read_csv(R + 'core/runs.csv'))
core['pol2'] = np.where(core.policy.str.startswith('day:'), 'day', core.policy)


# ---------------- Fig. 2: size of each factor's effect on MCC, per model
def fig2():
    fx = pd.read_csv(TAB + 'T3_factor_effects_mcc.csv')
    tu = add_metrics(pd.read_csv(R + 'tune/runs.csv')); b = tu.copy()
    for k in ('tp', 'fp', 'fn', 'tn'): b[f'{k}_def'] = b[f'{k}_def_base']
    tu['gain'] = tu.mcc_def - add_metrics(b).mcc_def
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)
    for ax, ds in zip(axes, DS):
        f = fx[fx.dataset == ds]
        groups = [('split\n(20k)', f[f.factor.str.startswith('split') & (f['at'] == 'budget 20k')].set_index('model').delta),
                  ('budget\n20k→100k', f[f.factor.str.startswith('budget')].groupby('model').delta.mean()),
                  ('tuning\nk = 24', tu[(tu.dataset == ds) & (tu.k == 24)].groupby('model').gain.mean())]
        for i, (lab, s) in enumerate(groups):
            for j, m in enumerate(MODELS):
                ax.plot(i + (j - 3) * 0.07, s.get(m, np.nan), MK[m], color=COL[m], ms=4.2, mec='white', mew=0.4, label=m if (ds == DS[0] and i == 0) else None)
        ax.axhline(0, color='#808080', lw=0.6); ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups])
        ax.set_title(ds + (' (day holdout − record)' if ds == 'CICIDS2017' else ' (pooled − official)'), fontsize=7.5)
        ax.grid(axis='y'); ax.set_xlim(-0.5, 2.5)
    axes[0].set_ylabel('Change in MCC')
    fig.legend(loc='lower center', ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.07), handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, 'fig2_factor_effects.png')


# ---------------- Fig. 3: MCC per model under the two split policies (budget 20k), with seed SD
def fig3():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    for ax, ds in zip(axes, DS):
        pols = ['official', 'pooled'] if ds != 'CICIDS2017' else ['record', 'day']
        for j, m in enumerate(MODELS):
            v = [core[(core.dataset == ds) & (core.pol2 == p) & (core.budget == 20000) & (core.model == m)].mcc_def for p in pols]
            mu = [x.mean() for x in v]; sd = [x.std() for x in v]
            xs = np.array([0, 1]) + (j - 3) * 0.04
            ax.plot(xs, mu, '-', color=COL[m], lw=0.9, alpha=0.9)
            ax.errorbar(xs, mu, yerr=sd, fmt=MK[m], color=COL[m], ms=3.8, mec='white', mew=0.4, elinewidth=0.6, capsize=0, label=m if ds == DS[0] else None)
        ax.set_xticks([0, 1]); ax.set_xticklabels(['official' if ds != 'CICIDS2017' else 'record-wise', 'pooled random' if ds != 'CICIDS2017' else 'capture-day'])
        ax.set_xlim(-0.35, 1.35); ax.set_ylim(-0.1 if ds == 'CICIDS2017' else 0.55, 1.02); ax.set_title(ds); ax.grid(axis='y')
    axes[0].set_ylabel('MCC (mean ± SD over seeds)')
    fig.legend(loc='lower center', ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.07), handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, 'fig3_split_policy.png')


# ---------------- Fig. 4: tuning-budget curve
def fig4():
    tu = add_metrics(pd.read_csv(R + 'tune/runs.csv')); b = tu.copy()
    for k in ('tp', 'fp', 'fn', 'tn'): b[f'{k}_def'] = b[f'{k}_def_base']
    tu['base'] = add_metrics(b).mcc_def
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
    for ax, ds in zip(axes, DS):
        for m in MODELS:
            g = tu[(tu.dataset == ds) & (tu.model == m)]
            y = [g[g.k == 4].base.mean()] + [g[g.k == k].mcc_def.mean() for k in (4, 12, 24)]
            ax.plot([-5, 4, 12, 24], y, '-', marker=MK[m], color=COL[m], ms=3.5, lw=0.9, mec='white', mew=0.4, label=m if ds == DS[0] else None)
        ax.set_xticks([-5, 4, 12, 24]); ax.set_xticklabels(['default', '4', '12', '24']); ax.set_xlabel('Search candidates k')
        ax.set_title(ds); ax.grid(axis='y')
    axes[0].set_ylabel('Test MCC (mean of 5 seeds)')
    fig.legend(loc='lower center', ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.09), handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, 'fig4_tuning_budget.png')


# ---------------- Fig. 5: LightGBM learning rate x iterations (CICIDS2017 categories)
def fig5():
    lg = pd.read_csv(R + 'lgbm/runs.csv'); lg = lg[~lg.config.str.startswith('default')]
    lg['lr'] = lg.config.str.extract(r'lr([\d.]+)')[0].astype(float); lg['ne'] = lg.config.str.extract(r'ne(\d+)')[0].astype(int)
    fig, ax = plt.subplots(figsize=(3.4, 2.4)); cols = {0.1: '#D55E00', 0.05: '#E69F00', 0.02: '#0072B2'}
    for lr, g in lg.groupby('lr'):
        s = g.groupby('ne').macro_f1
        ax.plot(s.mean().index, s.mean().values, '-o', color=cols[lr], ms=3.5, lw=1, label=f'rate {lr}')
        for ne, x in g.groupby('ne').macro_f1: ax.plot([ne] * len(x), x, '.', color=cols[lr], ms=2.5, alpha=0.6)
    ax.set_xscale('log'); ax.set_xticks([100, 300, 1000]); ax.set_xticklabels(['100', '300', '1000'])
    ax.set_xlabel('Boosting iterations (upper limit)'); ax.set_ylabel('Macro-F1 (5 seeds; line = mean)'); ax.set_ylim(0, 1); ax.grid(axis='y')
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.8, handletextpad=0.3, columnspacing=0.8); save(fig, 'fig5_lgbm_grid.png')


# ---------------- Fig. 6: transfer, ROC-AUC on the target vs the permuted-label reference
def fig6():
    tr = pd.read_csv(R + 'harm/runs_transfer.csv')
    pairs = [('CIC-UNSW-NB15', 'CICIDS2017'), ('CICIDS2017', 'CIC-UNSW-NB15'), ('NF-UNSW-NB15-v2', 'NF-CSE-CIC-IDS2018-v2'), ('NF-CSE-CIC-IDS2018-v2', 'NF-UNSW-NB15-v2')]
    short = {'CIC-UNSW-NB15': 'CIC-UNSW', 'CICIDS2017': 'CICIDS2017', 'NF-UNSW-NB15-v2': 'NF-UNSW', 'NF-CSE-CIC-IDS2018-v2': 'NF-CIC2018'}
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.5), sharey=True)
    for ax, (s, t) in zip(axes, pairs):
        g = tr[(tr.source == s) & (tr.target == t)]
        for j, m in enumerate(MODELS):
            a = g[(g.model == m) & (g.perm == 0)]; p = g[(g.model == m) & (g.perm == 1)]
            ax.plot([0 + (j - 3) * 0.06] * 1, [a.src_auc.mean()], MK[m], color=COL[m], ms=3.8, mec='white', mew=0.4)
            ax.errorbar(1 + (j - 3) * 0.06, a.auc.mean(), yerr=a.auc.std(), fmt=MK[m], color=COL[m], ms=3.8, mec='white', mew=0.4, elinewidth=0.6, label=m if s == pairs[0][0] else None)
            ax.errorbar(2 + (j - 3) * 0.06, p.auc.mean(), yerr=p.auc.std(), fmt=MK[m], color=COL[m], ms=3.8, mfc='none', mew=0.7, elinewidth=0.6)
        ax.axhline(0.5, color='#808080', lw=0.6, ls='--'); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['source', 'target', 'target,\npermuted'])
        ax.set_title(f'{short[s]} → {short[t]}', fontsize=7.5); ax.set_ylim(0.1, 1.02); ax.grid(axis='y')
    axes[0].set_ylabel('ROC-AUC (mean ± SD, 5 seeds)')
    fig.legend(loc='lower center', ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.09), handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, 'fig6_transfer.png')


for f in (fig1, fig2, fig3, fig4, fig5, fig6): f()
print('figures written')
