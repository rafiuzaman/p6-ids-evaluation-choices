# Effect of evaluation choices on scores and rankings of machine learning intrusion detectors

Reproducibility package for the paper of the same title (R. U Zaman et al., resubmitted to the International Journal of
Intelligent Engineering and Systems, paper 20267650). It contains the code, configurations, split identifiers, run-level
confusion counts and scores, and the scripts that rebuild every table, figure and test of the paper.

## Contents

| Folder | Content |
|---|---|
| `code/P6_run_v5.0.py` | All binary, tuning, attack-category and LightGBM runs (parts `audit`, `core`, `tune`, `multi`, `lgbm`) |
| `code/P6_harm_v5.0.py` | Same captures under three feature extractions, and transfer on shared features (part `harm`) |
| `code/analysis/` | `analysis.py` (Tables T1-T12 and all tests), `cluster_boot.py` (cluster bootstrap, T13), `rare_classes.py` (T14), `figs.py` (Figs. 1-6), `an_common.py` |
| `results/p6_v5/` | Run-level outputs: `*/runs.csv` (one row per evaluated model with confusion counts at the default and 1%-FPR thresholds, ROC-AUC, PR-AUC, time, size), `ids_*.npz` (training, validation and test row identifiers of every split), `scores_*.npz` (test scores of every run), `multi`/`lgbm` per-class counts and confusion matrices, `tune/space.json` (search spaces), `audit/` (input hashes, class maps, feature columns, duplicate audit), `harm/features_*.json` (shared and dropped features of each transfer pair), `hardware_*.json` |
| `tables/` | All tables of the paper and the supporting tables cited as "files T3, T5, T6" (CSV), and `P6_v5_RESULTS.md` |
| `figures/` | Figs. 1-6 at 300 dpi |
| `data/README_data.md` | Where to obtain each dataset, the exact release, and SHA-256 hashes |

## Reproducing

1. Python 3.11 with the packages in `requirements.txt` (versions used in the paper).
2. Obtain the datasets listed in `data/README_data.md` and place them as described there.
3. Runs (single-threaded; the full study took about 3 days on 2 to 8 cores):
   ```
   for part in audit core tune multi lgbm; do python code/P6_run_v5.0.py --part $part --data DATA_DIR --out results/p6_v5; done
   python code/P6_harm_v5.0.py --exp same --data DATA_DIR --out results/p6_v5
   python code/P6_harm_v5.0.py --exp transfer --data DATA_DIR --out results/p6_v5
   ```
   Every part is resumable; finished runs are skipped. Use `--help` for all options.
4. Tables, tests and figures from the saved runs (no data needed, about 1 minute):
   ```
   python code/analysis/analysis.py
   python code/analysis/rare_classes.py
   python code/analysis/figs.py
   ```
   `cluster_boot.py` needs the raw NSL-KDD and UNSW-NB15 files (set `P6_DATA` to their folder).

## Protocol in brief

Seven classifiers (DT, RF, KNN, SVM, GB, XGB, LightGBM). Split policy: NSL-KDD and UNSW-NB15 official vs pooled random
partitions of the same size; CICIDS2017 record-wise 80/20 vs holdout of one capture day. Training budgets 20,000 and 100,000
records. Seeds 42-51 (42-44 per held-out day; 42-46 for tuning, LightGBM and harm). A 10,000-record validation set is carved
from the training pool before the budget sample and never used for fitting. Tuning: 24 candidates drawn per seed, scored by
3-fold cross-validated MCC; the best of the first 4, 12 and 24 is refitted. 1,938 models were evaluated in total.

## Licence

Code: MIT (see `LICENSE`). The datasets are not redistributed here; they remain under the terms of their publishers.
