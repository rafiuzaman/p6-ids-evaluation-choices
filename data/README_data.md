# Datasets

The datasets are not included. Obtain them from their publishers and place them as follows under DATA_DIR
(the folder passed with `--data`):

| File (DATA_DIR/...) | Dataset and release | SHA-256 |
|---|---|---|
| `KDDTrain+.txt`, `KDDTest+.txt` | NSL-KDD, Canadian Institute for Cybersecurity (Tavallaee et al., 2009) | see below |
| `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv` | UNSW-NB15 official partitions (Moustafa and Slay, 2015) | see below |
| `../cicids2017_days/MachineLearningCSV.zip` | CICIDS2017, MachineLearningCVE release, one CSV per capture (Sharafaldin et al., 2018) | see below |
| `uq/fe6cb615d161452c_MOHANAD_A4706.zip` | NF-UNSW-NB15-v2, University of Queensland NetFlow v2 datasets (Sarhan et al., 2022) | see `hashes_harm.txt` |
| `uq/b3427ed8ad063a09_MOHANAD_A4706.zip` | NF-CSE-CIC-IDS2018-v2, University of Queensland NetFlow v2 datasets | see `hashes_harm.txt` |
| `uq/CICFlowMeter_out.csv` | CIC-UNSW-NB15 (UNSW-NB15 captures re-extracted with CICFlowMeter; Mohammadian, Lashkari and Ghorbani, 2024), the full file of flows as downloaded (about 3% attacks) | see `hashes_harm.txt` |

SHA-256 of the core inputs (also in `results/p6_v5/audit/manifest.json`):

```
KDDTrain+.txt                            1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95
KDDTest+.txt                             fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84
UNSW_NB15_training-set.csv               bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa
UNSW_NB15_testing-set.csv                734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559
cicids2017_days/MachineLearningCSV.zip   c3f26274b36c837ccf28ffd2dbf4582941c30b3ee70a635c6e5b2f87c4727928
```

Preprocessing applied by the code: CICIDS2017 records with infinite or missing values are removed, exact duplicates are
removed within each capture day, labels are grouped into DDoS, DoS, port scanning, brute force, web attacks and bots, and
infiltration and Heartbleed (fewer than 100 records) are dropped. For the transfer pairs, addresses, source ports, flow
identifiers and timestamps are dropped; the CICFlowMeter feature names of CIC-UNSW-NB15 are mapped to the CICIDS2017 names
(`CIC4_TO_2017` in `code/P6_harm_v5.0.py`; shared and dropped features in `results/p6_v5/harm/features_*.json`).
