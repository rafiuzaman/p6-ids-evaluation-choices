# -*- coding: utf-8 -*-
"""P6 v5.0 (IJIES resubmission, designed 4 Dec 2026): how much do split policy, training budget, tuning budget,
test prevalence and the choice of metric change the conclusions of a classifier benchmark for intrusion detection?
Design note: Paper6/P6_v5_DESIGN.md. Answers IJIES 20267650 reviews R1.1-R1.7 and R2.1-R2.5.

Parts (each appends one row per run to <out>/<part>/runs.csv and is resumable; scores are saved for post-hoc analysis):
  audit   data manifest: SHA-256 of inputs, row counts, class counts, exact duplicates within and across partitions
  core    binary task, default settings, factor grid:
            dataset {NSL-KDD, UNSW-NB15, CICIDS2017} x split policy x training budget {20k, 100k} x seeds x 7 models
            split policy: NSL/UNSW official partitions vs pooled random partition of the same size (new split per seed);
                          CICIDS2017 record-wise random 80/20 vs capture-day holdout (test day Tue/Wed/Thu/Fri)
  tune    (candidates evaluated in parallel, wall time recorded) tuning-budget curve: randomized search with 4, 12 and 24 candidates (nested: best of the first k of one
          24-candidate list), 3-fold CV inside the training budget only; scores on an independent validation split
          (selection-free) and on the test set; budget 20k, official/record split, 5 seeds
  multi   attack-category task, default settings, official/record split, budget 100k, 10 seeds; confusion matrices,
          predicted-label counts, distinct-record support
  lgbm    LightGBM diagnostic on CICIDS2017 multi-class: learning_rate {0.1, 0.05, 0.02} x n_estimators {100, 300, 1000},
          5 seeds, plus an exact repeat of the default run to measure residual nondeterminism
Every model is fitted single-threaded (n_jobs=1) so that times are comparable. Each run has a validation split carved
from the training pool (never used for fitting); its 1%-FPR threshold is applied to the test set.
Usage: python P6_run_v5.0.py --part core --data DIR --out DIR [--quick] [--datasets ...] [--seeds ...]
DIR must contain KDDTrain+.txt, KDDTest+.txt, UNSW_NB15_training-set.csv, UNSW_NB15_testing-set.csv; the CICIDS2017
file cicids2017_days/MachineLearningCSV.zip is looked for in DIR and in its parent (CICIDS2017 MachineLearningCVE release, one CSV per capture file).
"""
import argparse, os, time, json, pickle, hashlib, zipfile, io, warnings, re
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, ParameterSampler
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from scipy.stats import loguniform
warnings.filterwarnings("ignore")

SEEDS = list(range(42, 52)); POOL_SEED = 2026
MODELS = ["DT", "RF", "SVM", "KNN", "GB", "XGB", "LGBM"]
BUDGETS = [20_000, 100_000]; VAL_N = 10_000
CIC_POOL = 300_000          # record-wise CICIDS2017 pool (stratified, fixed), split 80/20 per seed
CIC_DAY_TRAIN = 240_000     # capture-day holdout: training pool cap (other days)
CIC_DAY_TEST = 60_000       # capture-day holdout: test cap (held-out day)
TEST_DAYS = ["Tuesday", "Wednesday", "Thursday", "Friday"]
TUNE_K = [4, 12, 24]; TUNE_SEEDS = SEEDS[:5]; LGBM_LR = [0.1, 0.05, 0.02]; LGBM_NE = [100, 300, 1000]
QUICK = False
TUNE_JOBS = max(1, min(6, (os.cpu_count() or 2) - 1))   # parallel candidates in part 'tune' only

NSL_COLS = ['duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'land', 'wrong_fragment', 'urgent',
    'hot', 'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login', 'is_guest_login',
    'count', 'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
    'dst_host_srv_serror_rate', 'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty']
NSL_CAT = {'DoS': 'back land neptune pod smurf teardrop apache2 mailbomb processtable udpstorm worm',
           'Probe': 'ipsweep nmap portsweep satan mscan saint',
           'R2L': 'ftp_write guess_passwd imap multihop phf spy warezclient warezmaster named sendmail snmpgetattack '
                  'snmpguess xlock xsnoop httptunnel',
           'U2R': 'buffer_overflow loadmodule perl rootkit ps sqlattack xterm'}
NSL_MAP = {a: c for c, s in NSL_CAT.items() for a in s.split()}
CIC_FAM = [("BENIGN", "Normal"), ("DDoS", "DDoS"), ("DoS", "DoS"), ("PortScan", "Port Scanning"), ("Patator", "Brute Force"),
           ("Web Attack", "Web Attacks"), ("Bot", "Bots"), ("Infiltration", "Infiltration"), ("Heartbleed", "Heartbleed")]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ data (deterministic load order; row ids = positions)
def load_nsl(d):
    parts = []
    for fn, part in (("KDDTrain+.txt", "train"), ("KDDTest+.txt", "test")):
        df = pd.read_csv(os.path.join(d, fn), names=NSL_COLS).drop(columns="difficulty")
        lab = df.pop("label").astype(str).str.strip()
        unk = set(lab[(lab != "normal") & ~lab.isin(NSL_MAP)])
        if unk: raise ValueError("unmapped NSL-KDD attacks: %s" % unk)
        df["cat"] = lab.map(lambda v: "Normal" if v == "normal" else NSL_MAP[v]); df["part"] = part
        parts.append(df)
    return pd.concat(parts, ignore_index=True), ["protocol_type", "service", "flag"]


def load_unsw(d):
    parts = []
    for fn, part in (("UNSW_NB15_training-set.csv", "train"), ("UNSW_NB15_testing-set.csv", "test")):
        df = pd.read_csv(os.path.join(d, fn))
        df["cat"] = df.pop("attack_cat").astype(str).str.strip().replace({"": "Normal", "nan": "Normal"})
        df = df.drop(columns=["id", "label"]); df["part"] = part
        parts.append(df)
    return pd.concat(parts, ignore_index=True), ["proto", "service", "state"]


def cic_family(lbl):
    for key, fam in CIC_FAM:
        if key in lbl: return fam
    raise ValueError("unmapped CICIDS2017 label: %r" % lbl)


def load_cic(d):
    """MachineLearningCVE CSVs; day from the file name; inf/NaN rows and exact duplicates (within a day) removed;
    families with < 100 records overall (Infiltration, Heartbleed) dropped."""
    cand = [os.path.join(d, "cicids2017_days", "MachineLearningCSV.zip"),
            os.path.join(os.path.dirname(os.path.abspath(d)), "cicids2017_days", "MachineLearningCSV.zip")]
    zp = next(p for p in cand if os.path.exists(p))
    frames = []
    with zipfile.ZipFile(zp) as z:
        for name in sorted(n for n in z.namelist() if n.lower().endswith(".csv")):
            day = next(dd for dd in DAYS if dd in os.path.basename(name))
            df = pd.read_csv(io.BytesIO(z.read(name)), encoding="latin-1", low_memory=False)
            df.columns = df.columns.str.strip()
            lab = df.pop("Label").astype(str).str.strip()
            df = df.apply(pd.to_numeric, errors="coerce").astype("float32")
            df["cat"] = lab.map(cic_family).values; df["day"] = day
            n0 = len(df)
            df = df.replace([np.inf, -np.inf], np.nan).dropna()
            df = df.drop_duplicates()
            log("CICIDS2017 %s: %d rows, %d after inf/NaN and duplicate removal" % (os.path.basename(name), n0, len(df)))
            if QUICK: df = df.sample(min(len(df), 15_000), random_state=0)
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    vc = df["cat"].value_counts(); small = vc[vc < 100].index.tolist()
    df = df[~df["cat"].isin(small)].reset_index(drop=True)
    log("CICIDS2017 families:", df["cat"].value_counts().to_dict(), "dropped (<100):", small)
    return df, []


def load(name, d):
    if name == "NSL-KDD": return load_nsl(d)
    if name == "UNSW-NB15": return load_unsw(d)
    return load_cic(d)


def strat_sample(idx, y, n, seed):
    if n >= len(idx): return np.sort(idx)
    yy = y[idx]
    ok = pd.Series(yy).map(pd.Series(yy).value_counts()) >= 2
    s, _ = train_test_split(idx[ok.values], train_size=n, stratify=yy[ok.values], random_state=seed)
    return np.sort(s)


def splits(name, df, policy, seed):
    """Returns (train_pool_idx, test_idx) as row positions of df."""
    cat = df["cat"].values; n = len(df); allidx = np.arange(n)
    if name in ("NSL-KDD", "UNSW-NB15"):
        tr = allidx[df["part"].values == "train"]; te = allidx[df["part"].values == "test"]
        if policy == "official": return tr, te
        a, b = train_test_split(allidx, test_size=len(te), stratify=cat, random_state=seed)   # pooled random, same size
        return np.sort(a), np.sort(b)
    if policy == "record":
        pool = strat_sample(allidx, cat, CIC_POOL if not QUICK else 60_000, POOL_SEED)
        a, b = train_test_split(pool, test_size=0.2, stratify=cat[pool], random_state=seed)
        return np.sort(a), np.sort(b)
    day = policy.split(":")[1]                                                                 # "day:Tuesday"
    te_all = allidx[df["day"].values == day]; tr_all = allidx[df["day"].values != day]
    te = strat_sample(te_all, cat, CIC_DAY_TEST if not QUICK else 10_000, POOL_SEED)
    tr = strat_sample(tr_all, cat, CIC_DAY_TRAIN if not QUICK else 40_000, POOL_SEED)
    return tr, te


def policies(name):
    if name in ("NSL-KDD", "UNSW-NB15"): return ["official", "pooled"]
    return ["record"] + ["day:" + d for d in TEST_DAYS]


class Prep:
    """Integer codes for categorical columns learned on the fitted rows only (unseen -> extra code), then scaling."""
    def __init__(self, cats): self.cats = cats
    def fit(self, X):
        self.lv = {c: {v: i for i, v in enumerate(sorted(X[c].astype(str).unique()))} for c in self.cats}
        self.cols = [c for c in X.columns]
        self.sc = StandardScaler().fit(self._enc(X)); return self
    def _enc(self, X):
        X = X.copy()
        for c in self.cats: X[c] = X[c].astype(str).map(self.lv[c]).fillna(len(self.lv[c])).astype(float)
        return X[self.cols].values.astype(np.float64)
    def transform(self, X): return self.sc.transform(self._enc(X)).astype(np.float32)


def feats(df): return df.drop(columns=[c for c in ("cat", "part", "day") if c in df.columns])


# ------------------------------------------------------------------ models (single-threaded)
def make(name, seed, params=None, multiclass=False):
    p = dict(params or {})
    if name == "DT": return DecisionTreeClassifier(**{"max_depth": 20, **p}, random_state=seed)
    if name == "RF": return RandomForestClassifier(**{"n_estimators": 200, "max_depth": 25, **p}, random_state=seed, n_jobs=1)
    if name == "SVM": return SVC(**{"kernel": "rbf", **p})
    if name == "KNN": return KNeighborsClassifier(**{"n_neighbors": 5, **p}, n_jobs=1)
    if name == "GB": return GradientBoostingClassifier(**p, random_state=seed)
    if name == "XGB": return XGBClassifier(**p, random_state=seed, n_jobs=1, eval_metric="mlogloss" if multiclass else "logloss")
    if name == "LGBM": return LGBMClassifier(**p, random_state=seed, n_jobs=1, verbose=-1, deterministic=True, force_row_wise=True)

SPACE = {
    "DT": {"max_depth": [5, 10, 20, 30, None], "min_samples_leaf": [1, 2, 5, 10], "criterion": ["gini", "entropy"]},
    "RF": {"n_estimators": [100, 200, 400], "max_depth": [10, 20, 30, None], "max_features": ["sqrt", "log2", 0.5],
           "min_samples_leaf": [1, 2, 5]},
    "SVM": {"C": loguniform(0.1, 100), "gamma": ["scale", 0.01, 0.1, 1.0]},
    "KNN": {"n_neighbors": [1, 3, 5, 7, 11, 15], "weights": ["uniform", "distance"], "p": [1, 2]},
    "GB": {"n_estimators": [100, 200, 300], "learning_rate": [0.05, 0.1, 0.2], "max_depth": [2, 3, 5], "subsample": [0.8, 1.0]},
    "XGB": {"n_estimators": [200, 400, 600], "max_depth": [3, 6, 9], "learning_rate": [0.05, 0.1, 0.3],
            "subsample": [0.8, 1.0], "colsample_bytree": [0.8, 1.0]},
    "LGBM": {"n_estimators": [200, 400, 600], "num_leaves": [15, 31, 63, 127], "learning_rate": [0.05, 0.1, 0.2],
             "subsample": [0.8, 1.0], "subsample_freq": [1], "colsample_bytree": [0.8, 1.0]}}


def score(m, X):
    """Continuous attack score: positive-class probability, or the SVM decision value."""
    if hasattr(m, "predict_proba") and not isinstance(m, SVC): return m.predict_proba(X)[:, 1]
    return m.decision_function(X)


def fpr_thr(s_benign, fpr=0.01):
    t = np.quantile(s_benign, 1 - fpr)
    return float(np.nextafter(t, np.inf)) if np.mean(s_benign >= t) > fpr else float(t)


def counts(y, yhat):
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))


def model_size_kb(m):
    try: return len(pickle.dumps(m)) / 1024
    except Exception: return np.nan


# ------------------------------------------------------------------ helpers for output
class Out:
    def __init__(self, root, part):
        self.dir = os.path.join(root, part); os.makedirs(self.dir, exist_ok=True)
        self.f = os.path.join(self.dir, "runs.csv")
        self.done = set(pd.read_csv(self.f)["run_id"]) if os.path.exists(self.f) else set()
    def write(self, row):
        pd.DataFrame([row]).to_csv(self.f, mode="a", header=not os.path.exists(self.f), index=False)
        self.done.add(row["run_id"])
    def save(self, name, **arrs): np.savez_compressed(os.path.join(self.dir, name), **arrs)


def prepare(df, cats, tr_pool, te, budget, seed, binary=True):
    """Validation (VAL_N, stratified) carved from the training pool first; then the budget sample from the rest."""
    y_all = (df["cat"].values != "Normal").astype(int) if binary else df["cat"].values
    strat = df["cat"].values
    va = strat_sample(tr_pool, strat, VAL_N if not QUICK else 2_000, seed + 1000)
    rest = np.setdiff1d(tr_pool, va)
    tr = strat_sample(rest, strat, budget if not QUICK else min(budget, 5_000), seed)
    X = feats(df); pp = Prep(cats).fit(X.iloc[tr])
    return tr, va, pp.transform(X.iloc[tr]), y_all[tr], pp.transform(X.iloc[va]), y_all[va], pp.transform(X.iloc[te]), y_all[te]


def eval_binary(m, Xva, yva, Xte, yte):
    t0 = time.process_time(); s_te = score(m, Xte); yhat = m.predict(Xte); pred_s = time.process_time() - t0
    s_va = score(m, Xva); thr = fpr_thr(s_va[yva == 0])
    r = {"auc": roc_auc_score(yte, s_te), "ap": average_precision_score(yte, s_te), "predict_s": round(pred_s, 3),
         "thr_val1": thr}
    r.update({k + "_def": v for k, v in counts(yte, yhat).items()})
    r.update({k + "_v1": v for k, v in counts(yte, (s_te >= thr).astype(int)).items()})
    r.update({k + "_valdef": v for k, v in counts(yva, m.predict(Xva)).items()})
    return r, s_te


# ------------------------------------------------------------------ parts
def part_audit(datasets, d, out):
    o = Out(out, "audit"); rows = []
    files = {"NSL-KDD": ["KDDTrain+.txt", "KDDTest+.txt"], "UNSW-NB15": ["UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"],
             "CICIDS2017": ["cicids2017_days/MachineLearningCSV.zip"]}
    def fp(f):
        p = os.path.join(d, f)
        return p if os.path.exists(p) else os.path.join(os.path.dirname(os.path.abspath(d)), f)
    man = {"inputs": {f: sha256(fp(f)) for ds in datasets for f in files[ds]}}
    for ds in datasets:
        df, cats = load(ds, d); X = feats(df)
        key = pd.util.hash_pandas_object(X, index=False).values
        keyl = pd.util.hash_pandas_object(pd.concat([X, df["cat"]], axis=1), index=False).values
        man[ds] = {"rows": len(df), "features": list(X.columns), "categorical": cats,
                   "classes": df["cat"].value_counts().to_dict()}
        for pol in policies(ds):
            tr, te = splits(ds, df, pol, SEEDS[0])
            ktr, kte = set(key[tr]), key[te]
            row = {"dataset": ds, "policy": pol, "n_train_pool": len(tr), "n_test": len(te),
                   "test_prev": float((df["cat"].values[te] != "Normal").mean()),
                   "dup_within_train": int(len(tr) - len(set(key[tr]))), "dup_within_test": int(len(te) - len(set(kte))),
                   "test_rows_in_train_features": int(np.isin(kte, list(ktr)).sum()),
                   "test_rows_in_train_feat_label": int(np.isin(keyl[te], list(set(keyl[tr]))).sum()),
                   "test_distinct": int(len(set(kte)))}
            for c, n in df["cat"].iloc[te].value_counts().items():
                row["test_n_" + c] = int(n); row["test_distinct_" + c] = int(len(set(key[te][df["cat"].values[te] == c])))
            rows.append(row); log("AUDIT", row)
            np.save(os.path.join(o.dir, "split_%s_%s_seed%d_test.npy" % (ds, pol.replace(":", "-"), SEEDS[0])), te)
    pd.DataFrame(rows).to_csv(os.path.join(o.dir, "audit.csv"), index=False)
    json.dump(man, open(os.path.join(o.dir, "manifest.json"), "w"), indent=1, default=str)


def part_core(datasets, d, out, seeds):
    o = Out(out, "core")
    for ds in datasets:
        df, cats = load(ds, d)
        for pol in policies(ds):
            pseeds = seeds if not pol.startswith("day:") else seeds[:3]
            for seed in pseeds:
                tr_pool, te = splits(ds, df, pol, seed)
                if len(te) == 0 or len(np.unique(df["cat"].values[te] != "Normal")) < 2:
                    log("SKIP %s %s: test set has a single class or is empty" % (ds, pol)); continue
                for budget in BUDGETS:
                    todo = [m for m in MODELS if "%s|%s|%d|%d|%s" % (ds, pol, budget, seed, m) not in o.done]
                    if not todo: continue
                    tr, va, Xtr, ytr, Xva, yva, Xte, yte = prepare(df, cats, tr_pool, te, budget, seed)
                    sp = "%s_%s_b%d_s%d" % (ds, pol.replace(":", "-"), budget, seed)
                    if not os.path.exists(os.path.join(o.dir, "ids_" + sp + ".npz")):
                        o.save("ids_" + sp, train=tr, val=va, test=te)
                    for m in todo:
                        rid = "%s|%s|%d|%d|%s" % (ds, pol, budget, seed, m)
                        clf = make(m, seed); t0 = time.process_time(); clf.fit(Xtr, ytr); fit_s = time.process_time() - t0
                        r, s_te = eval_binary(clf, Xva, yva, Xte, yte)
                        o.save("scores_" + sp + "_" + m, s=s_te.astype(np.float16) if np.abs(s_te).max() < 6e4 else s_te.astype(np.float32))
                        row = {"run_id": rid, "dataset": ds, "policy": pol, "budget": budget, "seed": seed, "model": m,
                               "n_train": len(tr), "n_val": len(va), "n_test": len(te), "test_prev": float(yte.mean()),
                               "train_prev": float(ytr.mean()), "fit_s": round(fit_s, 3), "size_kb": round(model_size_kb(clf), 1)}
                        row.update(r); o.write(row)
                        log("CORE %s: AUC %.4f, MCC-def tp=%d fp=%d, fit %.1fs" % (rid, r["auc"], r["tp_def"], r["fp_def"], fit_s))


def part_tune(datasets, d, out, seeds):
    o = Out(out, "tune")
    for ds in datasets:
        df, cats = load(ds, d)
        pol = "official" if ds != "CICIDS2017" else "record"
        for seed in seeds:
            tr_pool, te = splits(ds, df, pol, seed)
            tr, va, Xtr, ytr, Xva, yva, Xte, yte = prepare(df, cats, tr_pool, te, BUDGETS[0], seed)
            for m in MODELS:
                if all("%s|%d|%s|k%d" % (ds, seed, m, k) in o.done for k in TUNE_K): continue
                cands = list(ParameterSampler(SPACE[m], n_iter=max(TUNE_K), random_state=seed))
                cv = StratifiedKFold(3, shuffle=True, random_state=seed); folds = list(cv.split(Xtr, ytr)); t0 = time.time()
                from joblib import Parallel, delayed
                cvs = Parallel(n_jobs=TUNE_JOBS)(delayed(cv_score)(m, seed, p, Xtr, ytr, folds) for p in cands)
                search_s = time.time() - t0
                base = make(m, seed).fit(Xtr, ytr); rb, _ = eval_binary(base, Xva, yva, Xte, yte)
                for k in TUNE_K:
                    rid = "%s|%d|%s|k%d" % (ds, seed, m, k)
                    if rid in o.done: continue
                    j = int(np.argmax(cvs[:k])); clf = make(m, seed, cands[j]).fit(Xtr, ytr)
                    r, _ = eval_binary(clf, Xva, yva, Xte, yte)
                    row = {"run_id": rid, "dataset": ds, "policy": pol, "budget": BUDGETS[0], "seed": seed, "model": m,
                           "k": k, "best_cv_mcc": cvs[j], "params": json.dumps(cands[j], default=str),
                           "search_wall_s_all24": round(search_s, 1), "search_jobs": TUNE_JOBS}
                    row.update(r); row.update({k2 + "_base": v for k2, v in rb.items() if k2.endswith(("_def", "_valdef")) or k2 in ("auc", "ap")})
                    o.write(row); log("TUNE %s: cv MCC %.4f, test AUC %.4f" % (rid, cvs[j], r["auc"]))
        json.dump({m: {k: str(v) for k, v in SPACE[m].items()} for m in MODELS}, open(os.path.join(o.dir, "space.json"), "w"), indent=1)


def cv_score(m, seed, p, Xtr, ytr, folds):
    f = []
    for a, b in folds:
        c = make(m, seed, p).fit(Xtr[a], ytr[a]); yh = c.predict(Xtr[b])
        f.append(mcc(*[counts(ytr[b], yh)[k] for k in ("tp", "fp", "fn", "tn")]))
    return float(np.mean(f))


def mcc(tp, fp, fn, tn):
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / den) if den > 0 else 0.0


def part_multi(datasets, d, out, seeds, lgbm=False):
    o = Out(out, "lgbm" if lgbm else "multi")
    for ds in (["CICIDS2017"] if lgbm else datasets):
        df, cats = load(ds, d)
        pol = "official" if ds != "CICIDS2017" else "record"
        classes = sorted(df["cat"].unique()); cid = {c: i for i, c in enumerate(classes)}
        configs = [("default", {})] if not lgbm else \
            [("default", {}), ("default_repeat", {})] + [("lr%g_ne%d" % (lr, ne), {"learning_rate": lr, "n_estimators": ne})
                                                         for lr in LGBM_LR for ne in LGBM_NE]
        models = MODELS if not lgbm else ["LGBM"]
        for seed in (seeds if not lgbm else seeds[:5]):
            tr_pool, te = splits(ds, df, pol, seed)
            tr, va, Xtr, ytr, Xva, yva, Xte, yte = prepare(df, cats, tr_pool, te, BUDGETS[1], seed, binary=False)
            ytr_i = np.array([cid[c] for c in ytr]); yte_i = np.array([cid[c] for c in yte])
            tkey = pd.util.hash_pandas_object(feats(df).iloc[te], index=False).values
            for m in models:
                for cname, p in configs:
                    rid = "%s|%d|%s|%s" % (ds, seed, m, cname)
                    if rid in o.done: continue
                    clf = make(m, seed, p, multiclass=True); t0 = time.process_time(); clf.fit(Xtr, ytr_i); fit_s = time.process_time() - t0
                    yh = clf.predict(Xte).astype(int)
                    cm = confusion_matrix(yte_i, yh, labels=range(len(classes)))
                    o.save("cm_%s" % rid.replace("|", "_"), cm=cm, classes=np.array(classes))
                    row = {"run_id": rid, "dataset": ds, "seed": seed, "model": m, "config": cname, "n_train": len(tr),
                           "n_test": len(te), "fit_s": round(fit_s, 2), "accuracy": float(np.trace(cm) / cm.sum())}
                    rec = np.diag(cm) / np.maximum(cm.sum(1), 1); prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
                    f1 = np.where(rec + prec > 0, 2 * rec * prec / np.maximum(rec + prec, 1e-12), 0.0)
                    row["macro_f1"] = float(f1.mean())
                    pc = pd.DataFrame({"run_id": rid, "class": classes, "support": cm.sum(1), "predicted": cm.sum(0),
                                       "tp": np.diag(cm), "recall": rec, "precision": prec, "f1": f1,
                                       "support_distinct": [int(len(set(tkey[yte == c]))) for c in classes]})
                    fc = os.path.join(o.dir, "per_class.csv"); pc.to_csv(fc, mode="a", header=not os.path.exists(fc), index=False)
                    row["n_iter_used"] = int(getattr(clf, "n_estimators_", getattr(clf, "n_estimators", -1)) or -1)
                    o.write(row); log("%s %s: acc %.4f macro-F1 %.4f (%.0fs)" % ("LGBM" if lgbm else "MULTI", rid, row["accuracy"], row["macro_f1"], fit_s))


def main():
    global QUICK
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["audit", "core", "tune", "multi", "lgbm"])
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", default=["NSL-KDD", "UNSW-NB15", "CICIDS2017"])
    ap.add_argument("--seeds", nargs="+", type=int); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(); QUICK = a.quick
    seeds = a.seeds or (TUNE_SEEDS if a.part == "tune" else SEEDS)
    if QUICK: seeds = seeds[:1]
    os.makedirs(a.out, exist_ok=True)
    import platform, sklearn, xgboost, lightgbm
    json.dump({"cpu": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?"),
               "cpu_count": os.cpu_count(), "platform": platform.platform(), "python": platform.python_version(),
               "sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__,
               "numpy": np.__version__, "pandas": pd.__version__},
              open(os.path.join(a.out, "hardware_%s.json" % a.part), "w"), indent=1)
    log("P6 v5.0 part %s, datasets %s, seeds %s, quick=%s" % (a.part, a.datasets, seeds, QUICK))
    if a.part == "audit": part_audit(a.datasets, a.data, a.out)
    elif a.part == "core": part_core(a.datasets, a.data, a.out, seeds)
    elif a.part == "tune": part_tune(a.datasets, a.data, a.out, seeds)
    elif a.part == "multi": part_multi(a.datasets, a.data, a.out, seeds)
    else: part_multi(a.datasets, a.data, a.out, seeds, lgbm=True)
    log("PART %s DONE" % a.part)


if __name__ == "__main__":
    main()
