# P6 v5 results (built by analysis.py, 8 Dec 2026)


## T1. Core protocol (binary task, default settings)

| dataset    | policy        |   budget |   seeds |   fits |   n_train |   n_val |   n_test |   test_prev |
|:-----------|:--------------|---------:|--------:|-------:|----------:|--------:|---------:|------------:|
| CICIDS2017 | day:Friday    |    20000 |       3 |     21 |     20000 |   10000 |    60000 |       0.355 |
| CICIDS2017 | day:Friday    |   100000 |       3 |     21 |    100000 |   10000 |    60000 |       0.355 |
| CICIDS2017 | day:Thursday  |    20000 |       3 |     21 |     20000 |   10000 |    60000 |       0.005 |
| CICIDS2017 | day:Thursday  |   100000 |       3 |     21 |    100000 |   10000 |    60000 |       0.005 |
| CICIDS2017 | day:Tuesday   |    20000 |       3 |     21 |     20000 |   10000 |    60000 |       0.022 |
| CICIDS2017 | day:Tuesday   |   100000 |       3 |     21 |    100000 |   10000 |    60000 |       0.022 |
| CICIDS2017 | day:Wednesday |    20000 |       3 |     21 |     20000 |   10000 |    60000 |       0.317 |
| CICIDS2017 | day:Wednesday |   100000 |       3 |     21 |    100000 |   10000 |    60000 |       0.317 |
| CICIDS2017 | record        |    20000 |      10 |     70 |     20000 |   10000 |    60000 |       0.165 |
| CICIDS2017 | record        |   100000 |      10 |     70 |    100000 |   10000 |    60000 |       0.165 |
| NSL-KDD    | official      |    20000 |      10 |     70 |     20000 |   10000 |    22544 |       0.569 |
| NSL-KDD    | official      |   100000 |      10 |     70 |    100000 |   10000 |    22544 |       0.569 |
| NSL-KDD    | pooled        |    20000 |      10 |     70 |     20000 |   10000 |    22544 |       0.481 |
| NSL-KDD    | pooled        |   100000 |      10 |     70 |    100000 |   10000 |    22544 |       0.481 |
| UNSW-NB15  | official      |    20000 |      10 |     70 |     20000 |   10000 |    82332 |       0.551 |
| UNSW-NB15  | official      |   100000 |      10 |     70 |    100000 |   10000 |    82332 |       0.551 |
| UNSW-NB15  | pooled        |    20000 |      10 |     70 |     20000 |   10000 |    82332 |       0.639 |
| UNSW-NB15  | pooled        |   100000 |      10 |     70 |    100000 |   10000 |    82332 |       0.639 |

Total fits: 868.


## T3. Effect of split policy and training budget on MCC (change per model, summarized over the 7 models)

| dataset    | factor                   | at             |   mean_delta |   min_delta |   max_delta |   models_ci_excl_0 |
|:-----------|:-------------------------|:---------------|-------------:|------------:|------------:|-------------------:|
| CICIDS2017 | budget: 100k - 20k       | split day      |        0.024 |      -0.001 |       0.112 |                  3 |
| CICIDS2017 | budget: 100k - 20k       | split record   |        0.006 |       0.001 |       0.016 |                  6 |
| CICIDS2017 | split: day - record      | budget 100k    |       -0.762 |      -0.851 |      -0.599 |                  7 |
| CICIDS2017 | split: day - record      | budget 20k     |       -0.781 |      -0.865 |      -0.585 |                  7 |
| NSL-KDD    | budget: 100k - 20k       | split official |        0.004 |      -0.01  |       0.021 |                  3 |
| NSL-KDD    | budget: 100k - 20k       | split pooled   |        0.006 |       0.002 |       0.013 |                  7 |
| NSL-KDD    | split: pooled - official | budget 100k    |        0.357 |       0.337 |       0.386 |                  7 |
| NSL-KDD    | split: pooled - official | budget 20k     |        0.354 |       0.324 |       0.377 |                  7 |
| UNSW-NB15  | budget: 100k - 20k       | split official |        0.006 |       0.001 |       0.009 |                  7 |
| UNSW-NB15  | budget: 100k - 20k       | split pooled   |        0.017 |       0.003 |       0.029 |                  7 |
| UNSW-NB15  | split: pooled - official | budget 100k    |        0.126 |       0.115 |       0.156 |                  7 |
| UNSW-NB15  | split: pooled - official | budget 20k     |        0.116 |       0.097 |       0.139 |                  7 |

95% bootstrap CIs over seeds per model are in T3_factor_effects_mcc.csv; models_ci_excl_0 = number of the 7 models whose CI excludes 0.


## T4. How much the ranking of the 7 classifiers changes

| dataset    | contrast                                            |   kendall_distance |   tau_b |   p_exact |
|:-----------|:----------------------------------------------------|-------------------:|--------:|----------:|
| CICIDS2017 | split record vs day (budget 20k)                    |               15   |  -0.429 |    0.2389 |
| CICIDS2017 | split record vs day (budget 100k)                   |               16   |  -0.524 |    0.1361 |
| CICIDS2017 | budget 20k vs 100k (record)                         |                2   |   0.81  |    0.0107 |
| CICIDS2017 | budget 20k vs 100k (day)                            |                3   |   0.714 |    0.0302 |
| CICIDS2017 | metric MCC vs F1 (record, 20k)                      |                0   |   1     |    0.0004 |
| CICIDS2017 | metric MCC vs ROC-AUC (record, 20k)                 |                1   |   0.905 |    0.0028 |
| CICIDS2017 | metric MCC vs PR-AUC (record, 20k)                  |                2   |   0.81  |    0.0107 |
| CICIDS2017 | metric MCC vs Recall at 1% FPR (record, 20k)        |                0.5 |   0.976 |    0.0008 |
| CICIDS2017 | metric MCC vs MCC at prevalence 0.5 (record, 20k)   |                1   |   0.905 |    0.0028 |
| NSL-KDD    | split official vs pooled (budget 20k)               |               11   |  -0.048 |    1      |
| NSL-KDD    | split official vs pooled (budget 100k)              |                8   |   0.238 |    0.5619 |
| NSL-KDD    | budget 20k vs 100k (official)                       |                9   |   0.143 |    0.7726 |
| NSL-KDD    | budget 20k vs 100k (pooled)                         |                2   |   0.81  |    0.0107 |
| NSL-KDD    | metric MCC vs F1 (official, 20k)                    |                2   |   0.81  |    0.0107 |
| NSL-KDD    | metric MCC vs ROC-AUC (official, 20k)               |               16   |  -0.524 |    0.1361 |
| NSL-KDD    | metric MCC vs PR-AUC (official, 20k)                |               15   |  -0.429 |    0.2389 |
| NSL-KDD    | metric MCC vs Recall at 1% FPR (official, 20k)      |               14   |  -0.333 |    0.3813 |
| NSL-KDD    | metric MCC vs MCC at prevalence 0.5 (official, 20k) |                1   |   0.905 |    0.0028 |
| UNSW-NB15  | split official vs pooled (budget 20k)               |                2   |   0.81  |    0.0107 |
| UNSW-NB15  | split official vs pooled (budget 100k)              |                4   |   0.619 |    0.069  |
| UNSW-NB15  | budget 20k vs 100k (official)                       |                0   |   1     |    0.0004 |
| UNSW-NB15  | budget 20k vs 100k (pooled)                         |                4   |   0.619 |    0.069  |
| UNSW-NB15  | metric MCC vs F1 (official, 20k)                    |                0   |   1     |    0.0004 |
| UNSW-NB15  | metric MCC vs ROC-AUC (official, 20k)               |                4   |   0.619 |    0.069  |
| UNSW-NB15  | metric MCC vs PR-AUC (official, 20k)                |                5   |   0.524 |    0.1361 |
| UNSW-NB15  | metric MCC vs Recall at 1% FPR (official, 20k)      |                3.5 |   0.683 |    0.0437 |
| UNSW-NB15  | metric MCC vs MCC at prevalence 0.5 (official, 20k) |                0   |   1     |    0.0004 |

Kendall distance = number of discordant model pairs out of 21 (0 = same order). p_exact: two-sided exact test of tau-b by enumeration of all 5,040 orderings. Full orders in T4_ranking_changes.csv.


## T5. Agreement of the model ranking across seeds (MCC)

| dataset    | policy        |   budget |   seeds |   friedman_chi2 |       p |   kendall_W |
|:-----------|:--------------|---------:|--------:|----------------:|--------:|------------:|
| CICIDS2017 | day:Friday    |    20000 |       3 |            7.57 | 0.27121 |       0.421 |
| CICIDS2017 | day:Friday    |   100000 |       3 |           13.14 | 0.04082 |       0.73  |
| CICIDS2017 | day:Thursday  |    20000 |       3 |           13.57 | 0.03481 |       0.754 |
| CICIDS2017 | day:Thursday  |   100000 |       3 |           16.86 | 0.00982 |       0.937 |
| CICIDS2017 | day:Tuesday   |    20000 |       3 |           13.71 | 0.033   |       0.762 |
| CICIDS2017 | day:Tuesday   |   100000 |       3 |           14.43 | 0.0252  |       0.802 |
| CICIDS2017 | day:Wednesday |    20000 |       3 |           15.71 | 0.01537 |       0.873 |
| CICIDS2017 | day:Wednesday |   100000 |       3 |           16    | 0.01375 |       0.889 |
| CICIDS2017 | record        |    20000 |      10 |           58.16 | 0       |       0.969 |
| CICIDS2017 | record        |   100000 |      10 |           58.54 | 0       |       0.976 |
| NSL-KDD    | official      |    20000 |      10 |           14.96 | 0.02059 |       0.249 |
| NSL-KDD    | official      |   100000 |      10 |           45.43 | 0       |       0.757 |
| NSL-KDD    | pooled        |    20000 |      10 |           57.94 | 0       |       0.966 |
| NSL-KDD    | pooled        |   100000 |      10 |           58.41 | 0       |       0.974 |
| UNSW-NB15  | official      |    20000 |      10 |           58.16 | 0       |       0.969 |
| UNSW-NB15  | official      |   100000 |      10 |           60    | 0       |       1     |
| UNSW-NB15  | pooled        |    20000 |      10 |           58.97 | 0       |       0.983 |
| UNSW-NB15  | pooled        |   100000 |      10 |           59.31 | 0       |       0.989 |

Pairwise exact Wilcoxon tests (zero_method = wilcox, Holm over 21 pairs) are in T5b_pairwise_wilcoxon.csv.


## T5c. Number of model pairs that differ after Holm adjustment (10-seed conditions)

| dataset    | policy   |   budget |   pairs_holm_lt_0.05_of_21 |
|:-----------|:---------|---------:|---------------------------:|
| CICIDS2017 | record   |    20000 |                         19 |
| CICIDS2017 | record   |   100000 |                         20 |
| NSL-KDD    | official |    20000 |                          0 |
| NSL-KDD    | official |   100000 |                         11 |
| NSL-KDD    | pooled   |    20000 |                         20 |
| NSL-KDD    | pooled   |   100000 |                         20 |
| UNSW-NB15  | official |    20000 |                         19 |
| UNSW-NB15  | official |   100000 |                         21 |
| UNSW-NB15  | pooled   |    20000 |                         20 |
| UNSW-NB15  | pooled   |   100000 |                         21 |


## T6. Effect of test prevalence: mean over models of MCC and F1, raw and standardized to prevalence 0.5

| dataset    | policy        |   budget |   test_prev |   MCC |   MCC_std50 |    F1 |   F1_std50 |
|:-----------|:--------------|---------:|------------:|------:|------------:|------:|-----------:|
| CICIDS2017 | day:Friday    |    20000 |       0.355 | 0.489 |       0.444 | 0.502 |      0.502 |
| CICIDS2017 | day:Friday    |   100000 |       0.355 | 0.443 |       0.402 | 0.444 |      0.445 |
| CICIDS2017 | day:Thursday  |    20000 |       0.005 | 0.014 |      -0.048 | 0.019 |      0.099 |
| CICIDS2017 | day:Thursday  |   100000 |       0.005 | 0.083 |       0.192 | 0.064 |      0.323 |
| CICIDS2017 | day:Tuesday   |    20000 |       0.022 | 0.007 |       0.001 | 0.007 |      0.008 |
| CICIDS2017 | day:Tuesday   |   100000 |       0.022 | 0.016 |       0.022 | 0.012 |      0.013 |
| CICIDS2017 | day:Wednesday |    20000 |       0.317 | 0.235 |       0.214 | 0.225 |      0.225 |
| CICIDS2017 | day:Wednesday |   100000 |       0.317 | 0.3   |       0.271 | 0.276 |      0.276 |
| CICIDS2017 | record        |    20000 |       0.165 | 0.967 |       0.965 | 0.972 |      0.981 |
| CICIDS2017 | record        |   100000 |       0.165 | 0.973 |       0.973 | 0.977 |      0.986 |
| NSL-KDD    | official      |    20000 |       0.569 | 0.624 |       0.647 | 0.77  |      0.766 |
| NSL-KDD    | official      |   100000 |       0.569 | 0.627 |       0.651 | 0.771 |      0.768 |
| NSL-KDD    | pooled        |    20000 |       0.481 | 0.978 |       0.978 | 0.989 |      0.989 |
| NSL-KDD    | pooled        |   100000 |       0.481 | 0.984 |       0.984 | 0.992 |      0.992 |
| UNSW-NB15  | official      |    20000 |       0.551 | 0.723 |       0.709 | 0.881 |      0.86  |
| UNSW-NB15  | official      |   100000 |       0.551 | 0.729 |       0.716 | 0.884 |      0.863 |
| UNSW-NB15  | pooled        |    20000 |       0.639 | 0.838 |       0.836 | 0.942 |      0.919 |
| UNSW-NB15  | pooled        |   100000 |       0.639 | 0.855 |       0.855 | 0.948 |      0.929 |


## T7. Tuning budget: MCC of default and tuned models (k = number of random-search candidates, 5 seeds, budget 20k)

| dataset    | model   | default       | k=4           | gain k=4 [95% CI]       | k=12          | gain k=12 [95% CI]      | k=24          | gain k=24 [95% CI]      |
|:-----------|:--------|:--------------|:--------------|:------------------------|:--------------|:------------------------|:--------------|:------------------------|
| CICIDS2017 | DT      | 0.985 ± 0.001 | 0.986 ± 0.003 | +0.001 [-0.001, +0.003] | 0.986 ± 0.002 | +0.001 [-0.000, +0.003] | 0.986 ± 0.002 | +0.002 [+0.001, +0.003] |
| CICIDS2017 | GB      | 0.986 ± 0.001 | 0.989 ± 0.002 | +0.003 [+0.001, +0.005] | 0.989 ± 0.002 | +0.003 [+0.000, +0.005] | 0.989 ± 0.002 | +0.003 [+0.000, +0.005] |
| CICIDS2017 | KNN     | 0.958 ± 0.012 | 0.971 ± 0.013 | +0.014 [+0.011, +0.016] | 0.971 ± 0.012 | +0.013 [+0.011, +0.016] | 0.971 ± 0.012 | +0.013 [+0.011, +0.016] |
| CICIDS2017 | LGBM    | 0.993 ± 0.001 | 0.993 ± 0.001 | +0.000 [-0.000, +0.000] | 0.993 ± 0.001 | +0.000 [-0.000, +0.001] | 0.993 ± 0.001 | +0.000 [-0.000, +0.001] |
| CICIDS2017 | RF      | 0.989 ± 0.001 | 0.987 ± 0.001 | -0.002 [-0.004, -0.000] | 0.989 ± 0.002 | +0.000 [-0.000, +0.001] | 0.989 ± 0.002 | +0.001 [+0.000, +0.001] |
| CICIDS2017 | SVM     | 0.866 ± 0.004 | 0.939 ± 0.024 | +0.072 [+0.054, +0.093] | 0.949 ± 0.029 | +0.083 [+0.061, +0.105] | 0.960 ± 0.021 | +0.094 [+0.077, +0.107] |
| CICIDS2017 | XGB     | 0.993 ± 0.001 | 0.993 ± 0.001 | +0.000 [-0.000, +0.001] | 0.993 ± 0.001 | +0.000 [-0.000, +0.001] | 0.993 ± 0.001 | +0.000 [-0.000, +0.001] |
| NSL-KDD    | DT      | 0.613 ± 0.013 | 0.617 ± 0.015 | +0.004 [-0.003, +0.009] | 0.647 ± 0.016 | +0.034 [+0.016, +0.052] | 0.660 ± 0.030 | +0.047 [+0.016, +0.082] |
| NSL-KDD    | GB      | 0.624 ± 0.012 | 0.623 ± 0.013 | -0.001 [-0.008, +0.006] | 0.624 ± 0.015 | -0.000 [-0.014, +0.007] | 0.624 ± 0.015 | -0.000 [-0.013, +0.007] |
| NSL-KDD    | KNN     | 0.615 ± 0.007 | 0.606 ± 0.011 | -0.009 [-0.016, -0.001] | 0.605 ± 0.006 | -0.010 [-0.015, -0.002] | 0.605 ± 0.006 | -0.010 [-0.015, -0.003] |
| NSL-KDD    | LGBM    | 0.624 ± 0.016 | 0.625 ± 0.018 | +0.000 [-0.019, +0.024] | 0.615 ± 0.014 | -0.009 [-0.020, -0.000] | 0.618 ± 0.010 | -0.006 [-0.016, +0.005] |
| NSL-KDD    | RF      | 0.611 ± 0.011 | 0.610 ± 0.006 | -0.001 [-0.011, +0.007] | 0.621 ± 0.022 | +0.009 [-0.000, +0.021] | 0.620 ± 0.023 | +0.009 [-0.001, +0.021] |
| NSL-KDD    | SVM     | 0.628 ± 0.006 | 0.621 ± 0.032 | -0.007 [-0.033, +0.019] | 0.609 ± 0.028 | -0.019 [-0.040, +0.002] | 0.608 ± 0.022 | -0.020 [-0.032, -0.004] |
| NSL-KDD    | XGB     | 0.629 ± 0.020 | 0.629 ± 0.008 | +0.000 [-0.014, +0.015] | 0.622 ± 0.010 | -0.006 [-0.017, +0.003] | 0.624 ± 0.012 | -0.005 [-0.017, +0.005] |
| UNSW-NB15  | DT      | 0.736 ± 0.015 | 0.750 ± 0.014 | +0.014 [+0.004, +0.024] | 0.745 ± 0.011 | +0.009 [+0.002, +0.020] | 0.745 ± 0.011 | +0.009 [+0.002, +0.020] |
| UNSW-NB15  | GB      | 0.728 ± 0.002 | 0.753 ± 0.005 | +0.026 [+0.021, +0.028] | 0.756 ± 0.004 | +0.029 [+0.025, +0.031] | 0.755 ± 0.007 | +0.027 [+0.020, +0.032] |
| UNSW-NB15  | KNN     | 0.684 ± 0.005 | 0.708 ± 0.002 | +0.024 [+0.020, +0.028] | 0.707 ± 0.003 | +0.022 [+0.020, +0.025] | 0.698 ± 0.005 | +0.014 [+0.010, +0.017] |
| UNSW-NB15  | LGBM    | 0.760 ± 0.005 | 0.754 ± 0.006 | -0.006 [-0.011, +0.000] | 0.756 ± 0.002 | -0.004 [-0.007, +0.000] | 0.757 ± 0.003 | -0.003 [-0.007, +0.001] |
| UNSW-NB15  | RF      | 0.751 ± 0.005 | 0.746 ± 0.009 | -0.005 [-0.009, -0.001] | 0.750 ± 0.005 | -0.001 [-0.003, +0.002] | 0.748 ± 0.008 | -0.002 [-0.004, +0.001] |
| UNSW-NB15  | SVM     | 0.659 ± 0.001 | 0.676 ± 0.010 | +0.018 [+0.010, +0.025] | 0.677 ± 0.010 | +0.019 [+0.011, +0.027] | 0.678 ± 0.010 | +0.019 [+0.011, +0.027] |
| UNSW-NB15  | XGB     | 0.753 ± 0.007 | 0.758 ± 0.008 | +0.005 [-0.000, +0.011] | 0.757 ± 0.006 | +0.004 [+0.002, +0.007] | 0.757 ± 0.006 | +0.005 [+0.002, +0.007] |

Gain = tuned minus default on the same training subset and test set, paired by seed.


## T7b. Ranking change caused by tuning

| dataset    | contrast              |   kendall_distance |   tau_b |   p_exact |
|:-----------|:----------------------|-------------------:|--------:|----------:|
| CICIDS2017 | default vs tuned k=4  |                  1 |   0.905 |    0.0028 |
| CICIDS2017 | default vs tuned k=12 |                  1 |   0.905 |    0.0028 |
| CICIDS2017 | default vs tuned k=24 |                  0 |   1     |    0.0004 |
| NSL-KDD    | default vs tuned k=4  |                  4 |   0.619 |    0.069  |
| NSL-KDD    | default vs tuned k=12 |                 12 |  -0.143 |    0.7726 |
| NSL-KDD    | default vs tuned k=24 |                 11 |  -0.048 |    1      |
| UNSW-NB15  | default vs tuned k=4  |                  4 |   0.619 |    0.069  |
| UNSW-NB15  | default vs tuned k=12 |                  4 |   0.619 |    0.069  |
| UNSW-NB15  | default vs tuned k=24 |                  3 |   0.714 |    0.0302 |


## T8. Attack-category task: macro-F1 (mean ± SD over 10 seeds, budget 100k, default settings)

| dataset    | DT            | RF            | KNN           | SVM           | GB            | XGB           | LGBM          |
|:-----------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| CICIDS2017 | 0.926 ± 0.029 | 0.934 ± 0.011 | 0.887 ± 0.008 | 0.545 ± 0.022 | 0.803 ± 0.054 | 0.962 ± 0.007 | 0.384 ± 0.159 |
| NSL-KDD    | 0.530 ± 0.034 | 0.501 ± 0.007 | 0.545 ± 0.014 | 0.518 ± 0.013 | 0.560 ± 0.020 | 0.541 ± 0.016 | 0.511 ± 0.043 |
| UNSW-NB15  | 0.487 ± 0.007 | 0.469 ± 0.003 | 0.399 ± 0.004 | 0.339 ± 0.001 | 0.473 ± 0.023 | 0.504 ± 0.007 | 0.432 ± 0.012 |


## T9. LightGBM on CICIDS2017 attack categories: learning rate x iterations (5 seeds)

| config         | macro_F1      |      min |      max |   iters_used |
|:---------------|:--------------|---------:|---------:|-------------:|
| default        | 0.479 ± 0.174 | 0.211471 | 0.673822 |         97   |
| default_repeat | 0.479 ± 0.174 | 0.211471 | 0.673822 |         97   |
| lr0.02_ne100   | 0.947 ± 0.017 | 0.920187 | 0.959045 |        100   |
| lr0.02_ne1000  | 0.960 ± 0.007 | 0.950803 | 0.966684 |       1000   |
| lr0.02_ne300   | 0.956 ± 0.012 | 0.938265 | 0.967146 |        300   |
| lr0.05_ne100   | 0.864 ± 0.080 | 0.744438 | 0.92624  |        100   |
| lr0.05_ne1000  | 0.675 ± 0.363 | 0.150101 | 0.937901 |        703.6 |
| lr0.05_ne300   | 0.674 ± 0.362 | 0.150101 | 0.933152 |        283.6 |
| lr0.1_ne100    | 0.479 ± 0.174 | 0.211471 | 0.673822 |         97   |
| lr0.1_ne1000   | 0.432 ± 0.150 | 0.211471 | 0.613893 |        103   |
| lr0.1_ne300    | 0.432 ± 0.150 | 0.211471 | 0.613893 |        103   |

Exact repeat of the default run: max absolute difference 0.00e+00 (deterministic).


## T10. Same UNSW-NB15 captures, three feature extractions: MCC (mean ± SD, 5 seeds)

| source          |   budget |   features |   test_prev | DT            | RF            | KNN           | SVM           | GB            | XGB           | LGBM          |   mean MCC_std50 |   mean AUC |
|:----------------|---------:|-----------:|------------:|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|-----------------:|-----------:|
| CIC-UNSW-NB15   |    20000 |         78 |   0.0301167 | 0.736 ± 0.010 | 0.757 ± 0.005 | 0.677 ± 0.008 | 0.658 ± 0.006 | 0.748 ± 0.008 | 0.786 ± 0.004 | 0.789 ± 0.003 |            0.75  |      0.973 |
| CIC-UNSW-NB15   |   100000 |         78 |   0.0301167 | 0.777 ± 0.006 | 0.795 ± 0.007 | 0.729 ± 0.011 | 0.675 ± 0.006 | 0.778 ± 0.011 | 0.809 ± 0.003 | 0.823 ± 0.006 |            0.782 |      0.98  |
| NF-UNSW-NB15-v2 |    20000 |         40 |   0.0542333 | 0.911 ± 0.003 | 0.928 ± 0.003 | 0.889 ± 0.006 | 0.904 ± 0.004 | 0.929 ± 0.003 | 0.924 ± 0.003 | 0.928 ± 0.003 |            0.937 |      0.991 |
| NF-UNSW-NB15-v2 |   100000 |         40 |   0.0542333 | 0.924 ± 0.003 | 0.936 ± 0.005 | 0.917 ± 0.002 | 0.914 ± 0.003 | 0.938 ± 0.003 | 0.939 ± 0.003 | 0.943 ± 0.002 |            0.951 |      0.993 |
| UNSW-NB15       |    20000 |         42 |   0.473286  | 0.781 ± 0.004 | 0.823 ± 0.002 | 0.737 ± 0.004 | 0.758 ± 0.003 | 0.809 ± 0.003 | 0.824 ± 0.004 | 0.826 ± 0.003 |            0.794 |      0.962 |
| UNSW-NB15       |   100000 |         42 |   0.473286  | 0.815 ± 0.004 | 0.841 ± 0.002 | 0.754 ± 0.003 | 0.776 ± 0.001 | 0.813 ± 0.003 | 0.846 ± 0.004 | 0.841 ± 0.003 |            0.812 |      0.969 |


## T10b. Ranking change between feature extractions of the same captures

|   budget | contrast                         |   kendall_distance |   tau_b |   p_exact |
|---------:|:---------------------------------|-------------------:|--------:|----------:|
|    20000 | CIC-UNSW-NB15 vs NF-UNSW-NB15-v2 |                  6 |   0.429 |    0.2389 |
|    20000 | CIC-UNSW-NB15 vs UNSW-NB15       |                  1 |   0.905 |    0.0028 |
|    20000 | NF-UNSW-NB15-v2 vs UNSW-NB15     |                  5 |   0.524 |    0.1361 |
|   100000 | CIC-UNSW-NB15 vs NF-UNSW-NB15-v2 |                  1 |   0.905 |    0.0028 |
|   100000 | CIC-UNSW-NB15 vs UNSW-NB15       |                  4 |   0.619 |    0.069  |
|   100000 | NF-UNSW-NB15-v2 vs UNSW-NB15     |                  5 |   0.524 |    0.1361 |


## T11. Transfer on shared features (budget 20k, 5 seeds), with the permuted-label reference

| source                | target                | model   | in_domain_MCC   | target_MCC     | target_AUC    | permuted_AUC   | AUC_minus_perm          | target_recall_1FPR   | target_FPR_at_src_thr   |   no_pos_runs |
|:----------------------|:----------------------|:--------|:----------------|:---------------|:--------------|:---------------|:------------------------|:---------------------|:------------------------|--------------:|
| CIC-UNSW-NB15         | CICIDS2017            | DT      | 0.738 ± 0.012   | 0.101 ± 0.186  | 0.558 ± 0.110 | 0.421 ± 0.052  | +0.137 [+0.047, +0.238] | 0.355 ± 0.180        | 0.239 ± 0.059           |             0 |
| CIC-UNSW-NB15         | CICIDS2017            | RF      | 0.755 ± 0.005   | 0.117 ± 0.139  | 0.636 ± 0.070 | 0.673 ± 0.047  | -0.037 [-0.108, +0.023] | 0.314 ± 0.156        | 0.142 ± 0.030           |             0 |
| CIC-UNSW-NB15         | CICIDS2017            | KNN     | 0.676 ± 0.009   | 0.283 ± 0.090  | 0.646 ± 0.048 | 0.525 ± 0.080  | +0.121 [+0.043, +0.187] | 0.167 ± 0.135        | 0.023 ± 0.020           |             0 |
| CIC-UNSW-NB15         | CICIDS2017            | SVM     | 0.657 ± 0.006   | -0.012 ± 0.012 | 0.654 ± 0.046 | 0.661 ± 0.028  | -0.007 [-0.048, +0.036] | 0.003 ± 0.006        | 0.003 ± 0.005           |             0 |
| CIC-UNSW-NB15         | CICIDS2017            | GB      | 0.747 ± 0.009   | 0.151 ± 0.182  | 0.549 ± 0.092 | 0.572 ± 0.171  | -0.023 [-0.165, +0.135] | 0.212 ± 0.110        | 0.126 ± 0.085           |             0 |
| CIC-UNSW-NB15         | CICIDS2017            | XGB     | 0.787 ± 0.006   | 0.238 ± 0.084  | 0.593 ± 0.037 | 0.344 ± 0.163  | +0.249 [+0.113, +0.371] | 0.438 ± 0.025        | 0.204 ± 0.058           |             0 |
| CIC-UNSW-NB15         | CICIDS2017            | LGBM    | 0.788 ± 0.003   | 0.219 ± 0.053  | 0.595 ± 0.020 | 0.347 ± 0.099  | +0.249 [+0.166, +0.328] | 0.429 ± 0.044        | 0.207 ± 0.042           |             0 |
| CICIDS2017            | CIC-UNSW-NB15         | DT      | 0.984 ± 0.001   | 0.032 ± 0.027  | 0.599 ± 0.083 | 0.509 ± 0.121  | +0.090 [-0.031, +0.203] | 0.282 ± 0.202        | 0.080 ± 0.037           |             0 |
| CICIDS2017            | CIC-UNSW-NB15         | RF      | 0.989 ± 0.001   | 0.006 ± 0.011  | 0.655 ± 0.058 | 0.450 ± 0.115  | +0.205 [+0.114, +0.314] | 0.705 ± 0.098        | 0.498 ± 0.020           |             1 |
| CICIDS2017            | CIC-UNSW-NB15         | KNN     | 0.957 ± 0.011   | -0.049 ± 0.104 | 0.344 ± 0.059 | 0.358 ± 0.124  | -0.013 [-0.114, +0.105] | 0.005 ± 0.009        | 0.188 ± 0.172           |             0 |
| CICIDS2017            | CIC-UNSW-NB15         | SVM     | 0.866 ± 0.004   | 0.019 ± 0.019  | 0.496 ± 0.008 | 0.512 ± 0.072  | -0.016 [-0.080, +0.022] | 0.001 ± 0.001        | 0.000 ± 0.000           |             1 |
| CICIDS2017            | CIC-UNSW-NB15         | GB      | 0.986 ± 0.001   | 0.012 ± 0.021  | 0.783 ± 0.018 | 0.422 ± 0.197  | +0.361 [+0.217, +0.524] | 0.167 ± 0.073        | 0.063 ± 0.022           |             0 |
| CICIDS2017            | CIC-UNSW-NB15         | XGB     | 0.993 ± 0.001   | 0.008 ± 0.022  | 0.630 ± 0.093 | 0.596 ± 0.147  | +0.034 [-0.105, +0.173] | 0.242 ± 0.135        | 0.117 ± 0.042           |             0 |
| CICIDS2017            | CIC-UNSW-NB15         | LGBM    | 0.993 ± 0.001   | 0.033 ± 0.023  | 0.780 ± 0.059 | 0.623 ± 0.112  | +0.157 [+0.059, +0.257] | 0.328 ± 0.158        | 0.097 ± 0.049           |             0 |
| NF-CSE-CIC-IDS2018-v2 | NF-UNSW-NB15-v2       | DT      | 0.919 ± 0.009   | -0.025 ± 0.073 | 0.441 ± 0.065 | 0.597 ± 0.063  | -0.156 [-0.232, -0.089] | 0.051 ± 0.058        | 0.114 ± 0.151           |             0 |
| NF-CSE-CIC-IDS2018-v2 | NF-UNSW-NB15-v2       | RF      | 0.940 ± 0.002   | -0.004 ± 0.003 | 0.451 ± 0.080 | 0.598 ± 0.203  | -0.147 [-0.310, +0.030] | 0.137 ± 0.044        | 0.162 ± 0.157           |             1 |
| NF-CSE-CIC-IDS2018-v2 | NF-UNSW-NB15-v2       | KNN     | 0.939 ± 0.002   | 0.078 ± 0.087  | 0.493 ± 0.057 | 0.540 ± 0.070  | -0.047 [-0.121, +0.021] | 0.207 ± 0.036        | 0.157 ± 0.119           |             0 |
| NF-CSE-CIC-IDS2018-v2 | NF-UNSW-NB15-v2       | SVM     | 0.924 ± 0.003   | 0.009 ± 0.028  | 0.481 ± 0.069 | 0.514 ± 0.087  | -0.033 [-0.124, +0.047] | 0.706 ± 0.019        | 0.747 ± 0.009           |             0 |
| NF-CSE-CIC-IDS2018-v2 | NF-UNSW-NB15-v2       | GB      | 0.940 ± 0.004   | 0.027 ± 0.037  | 0.525 ± 0.093 | 0.504 ± 0.216  | +0.021 [-0.167, +0.196] | 0.057 ± 0.021        | 0.031 ± 0.027           |             0 |
| NF-CSE-CIC-IDS2018-v2 | NF-UNSW-NB15-v2       | XGB     | 0.946 ± 0.001   | 0.002 ± 0.012  | 0.421 ± 0.078 | 0.580 ± 0.249  | -0.159 [-0.326, +0.068] | 0.022 ± 0.024        | 0.016 ± 0.020           |             0 |
| NF-CSE-CIC-IDS2018-v2 | NF-UNSW-NB15-v2       | LGBM    | 0.946 ± 0.001   | 0.008 ± 0.025  | 0.276 ± 0.118 | 0.520 ± 0.186  | -0.244 [-0.409, -0.062] | 0.010 ± 0.006        | 0.065 ± 0.134           |             0 |
| NF-UNSW-NB15-v2       | NF-CSE-CIC-IDS2018-v2 | DT      | 0.909 ± 0.002   | -0.042 ± 0.167 | 0.468 ± 0.125 | 0.254 ± 0.147  | +0.214 [+0.060, +0.361] | 0.146 ± 0.223        | 0.210 ± 0.050           |             0 |
| NF-UNSW-NB15-v2       | NF-CSE-CIC-IDS2018-v2 | RF      | 0.927 ± 0.004   | -0.151 ± 0.017 | 0.616 ± 0.018 | 0.680 ± 0.231  | -0.064 [-0.232, +0.133] | 0.978 ± 0.029        | 0.816 ± 0.250           |             0 |
| NF-UNSW-NB15-v2       | NF-CSE-CIC-IDS2018-v2 | KNN     | 0.889 ± 0.006   | 0.151 ± 0.087  | 0.828 ± 0.029 | 0.493 ± 0.133  | +0.335 [+0.212, +0.420] | 0.449 ± 0.280        | 0.095 ± 0.051           |             0 |
| NF-UNSW-NB15-v2       | NF-CSE-CIC-IDS2018-v2 | SVM     | 0.904 ± 0.004   | -0.128 ± 0.005 | 0.665 ± 0.013 | 0.737 ± 0.116  | -0.072 [-0.143, +0.035] | 0.140 ± 0.185        | 0.236 ± 0.076           |             0 |
| NF-UNSW-NB15-v2       | NF-CSE-CIC-IDS2018-v2 | GB      | 0.929 ± 0.003   | -0.089 ± 0.050 | 0.583 ± 0.052 | 0.332 ± 0.282  | +0.251 [-0.005, +0.419] | 0.068 ± 0.027        | 0.336 ± 0.059           |             0 |
| NF-UNSW-NB15-v2       | NF-CSE-CIC-IDS2018-v2 | XGB     | 0.924 ± 0.003   | -0.144 ± 0.023 | 0.620 ± 0.008 | 0.306 ± 0.170  | +0.314 [+0.189, +0.452] | 0.491 ± 0.201        | 0.363 ± 0.022           |             0 |
| NF-UNSW-NB15-v2       | NF-CSE-CIC-IDS2018-v2 | LGBM    | 0.928 ± 0.002   | -0.117 ± 0.059 | 0.629 ± 0.038 | 0.304 ± 0.305  | +0.325 [+0.059, +0.542] | 0.695 ± 0.176        | 0.377 ± 0.007           |             0 |

Threshold for the 1%-FPR columns chosen on source validation data; its false-alarm rate on the target shows how far it moves.


## T12. Cost at budget 100k (median over seeds; single-thread CPU seconds, pickle size in kB)

| model   |   ('fit_s', 'CICIDS2017') |   ('fit_s', 'NSL-KDD') |   ('fit_s', 'UNSW-NB15') |   ('predict_s', 'CICIDS2017') |   ('predict_s', 'NSL-KDD') |   ('predict_s', 'UNSW-NB15') |   ('size_kb', 'CICIDS2017') |   ('size_kb', 'NSL-KDD') |   ('size_kb', 'UNSW-NB15') |
|:--------|--------------------------:|-----------------------:|-------------------------:|------------------------------:|---------------------------:|-----------------------------:|----------------------------:|-------------------------:|---------------------------:|
| DT      |                      6.68 |                   1.33 |                     2.07 |                          0.02 |                       0.01 |                         0.02 |                       38.5  |                    41.2  |                     354.1  |
| GB      |                    147.07 |                  37.82 |                    70.38 |                          0.53 |                       0.13 |                         0.41 |                      134.2  |                   134.6  |                     134.2  |
| KNN     |                      0.04 |                   0.02 |                     0.02 |                        236.78 |                      61.89 |                       218.11 |                    31250.7  |                 16797.6  |                   17188.2  |
| LGBM    |                      6.24 |                   2.47 |                     3.13 |                          1.03 |                       0.35 |                         1.24 |                      350.5  |                   347.8  |                     347.5  |
| RF      |                     75.71 |                  31.18 |                    49.85 |                          2.45 |                       1.09 |                         4.29 |                    11626    |                 13867.4  |                   97201.8  |
| SVM     |                    147.09 |                  62.23 |                   247.98 |                        155.66 |                      17.41 |                       235.15 |                     5578.75 |                  1234.2  |                    4772.65 |
| XGB     |                      6.59 |                   2.96 |                     3.37 |                          0.43 |                       0.14 |                         0.53 |                      207.1  |                   224.95 |                     294.15 |


Tuning search wall time for all 24 candidates (s, mean over seeds):

| dataset    |   DT |    GB |   KNN |   LGBM |   RF |   SVM |   XGB |
|:-----------|-----:|------:|------:|-------:|-----:|------:|------:|
| CICIDS2017 |   26 | 13249 |    86 |     99 |  407 |   246 |   103 |
| NSL-KDD    |    4 |   248 |    48 |     36 |  109 |   110 |    33 |
| UNSW-NB15  |    4 |   296 |    39 |     68 |  141 |   250 |    58 |

## T13. Uncertainty with identical test records counted once (seed 42, budget 20k; B = 400)

| dataset   | policy   |   n_test |   distinct |   ratio_min |   ratio_max |
|:----------|:---------|---------:|-----------:|------------:|------------:|
| NSL-KDD   | official |    22544 |      22487 |        0.9  |        1.04 |
| NSL-KDD   | pooled   |    22544 |      22528 |        0.9  |        1.06 |
| UNSW-NB15 | official |    82332 |      53946 |        1.18 |        1.33 |
| UNSW-NB15 | pooled   |    82332 |      55455 |        1.04 |        1.21 |

ratio = width of the 95% CI of MCC from the cluster bootstrap (clusters = identical feature vectors) divided by the width
from the ordinary record bootstrap; per model in T13_cluster_bootstrap.csv. CICIDS2017 is not repeated here: the loader removes
exact duplicates within each capture day, and the audit (T0 audit.csv) shows 59,923 to 60,000 distinct vectors per 60,000 test
records, so the two bootstraps coincide. Note: scores were saved as float16; recomputing default-threshold counts from the saved
scores reproduces the run-time counts exactly for 17 of 28 runs; for the rest the predicted labels differ for at most 155 of
82,332 records (0.2%), mostly tree scores of exactly 0.5 (the library's predict() breaks such ties towards the first class)
and float16 rounding. The bootstrap uses the recomputed labels; all other tables use the counts saved at run time.

## Figures (drawn by figs.py from the run files; Okabe-Ito colors; 300 dpi)
- fig1_protocol.png: protocol diagram (our own design, matplotlib shapes only)
- fig2_factor_effects.png: change in MCC caused by split policy, training budget and tuning, per model
- fig3_split_policy.png: MCC per model under the two split policies (budget 20k)
- fig4_tuning_budget.png: tuning-budget curve (default, k = 4, 12, 24)
- fig5_lgbm_grid.png: LightGBM learning rate x iterations, CICIDS2017 categories
- fig6_transfer.png: transfer ROC-AUC on source, target and the permuted-label reference
