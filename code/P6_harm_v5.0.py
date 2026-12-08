# -*- coding: utf-8 -*-
"""P6 v5.0, part 'harm' (written 5 Dec 2026): harmonized feature sets of the same captures and transfer on
natively shared features. Reuses the protocol of P6_run_v5.0.py (same models, validation split, 1%-FPR threshold,
counts, scores); the running parts are not touched.

Experiments (one row per run in <out>/harm/runs.csv, resumable):
  same    One capture, three feature extractions: UNSW-NB15 (original partition files, Argus/Bro features),
          NF-UNSW-NB15-v2 (NetFlow v2, Sarhan et al.) and CIC-UNSW-NB15 (CICFlowMeter on the UNSW-NB15 captures).
          Each: exact duplicates removed, fixed stratified pool (POOL_N, POOL_SEED), random 80/20 split per seed,
          budgets 20k and 100k, 7 default models, seeds SEEDS_H.
  transfer  Train on a source, test on a target that uses the same feature definitions:
          CIC-UNSW-NB15 <-> CICIDS2017 (CICFlowMeter features, version-4 names mapped to the 2017 names),
          NF-UNSW-NB15-v2 <-> NF-CSE-CIC-IDS2018-v2 (NetFlow v2 features).
          Threshold from the source validation split (1% FPR); in-domain test of the source reported in the same row;
          permuted-label reference (model trained on permuted source labels, same prevalence) per seed and model.
Identifiers are dropped (IP addresses, source port, flow id, timestamp); the destination port is kept, as in the
CICIDS2017 MachineLearningCVE release.
Inputs in DIR/uq: fe6cb615d161452c_MOHANAD_A4706.zip (NF-UNSW-NB15-v2), b3427ed8ad063a09_MOHANAD_A4706.zip
(NF-CSE-CIC-IDS2018-v2), CICFlowMeter_out.csv (CIC-UNSW-NB15); UNSW-NB15 and CICIDS2017 as for P6_run_v5.0.py.
Usage: python P6_harm_v5.0.py --exp same|transfer|both --data DIR --out DIR [--quick] [--seeds ...]
"""
import argparse, importlib.util, os, sys, time, zipfile, json, io, faulthandler, traceback
faulthandler.enable()
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("p6", os.path.join(HERE, "P6_run_v5.0.py"))
p6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p6)
log = p6.log

SEEDS_H = list(range(42, 47))
POOL_N = 300_000            # stratified pool per harmonized dataset (fixed, POOL_SEED)
RAW_TARGET = 900_000        # rows kept by the proportional first-pass sample of very large files
TRANSFER_BUDGET = 20_000
TARGET_TEST = 60_000
CHUNK = 200_000

NF_DROP = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT"]
CIC4_DROP = ["Flow ID", "Src IP", "Dst IP", "Src Port", "Timestamp"]
# CICFlowMeter version-4 names (CIC-UNSW-NB15) -> CICIDS2017 MachineLearningCVE names
CIC4_TO_2017 = {
 "Dst Port": "Destination Port", "Total Fwd Packet": "Total Fwd Packets", "Total Bwd packets": "Total Backward Packets",
 "Total Length of Fwd Packet": "Total Length of Fwd Packets", "Total Length of Bwd Packet": "Total Length of Bwd Packets",
 "Packet Length Min": "Min Packet Length", "Packet Length Max": "Max Packet Length", "CWR Flag Count": "CWE Flag Count",
 "Fwd Segment Size Avg": "Avg Fwd Segment Size", "Bwd Segment Size Avg": "Avg Bwd Segment Size",
 "Fwd Bytes/Bulk Avg": "Fwd Avg Bytes/Bulk", "Fwd Packet/Bulk Avg": "Fwd Avg Packets/Bulk", "Fwd Bulk Rate Avg": "Fwd Avg Bulk Rate",
 "Bwd Bytes/Bulk Avg": "Bwd Avg Bytes/Bulk", "Bwd Packet/Bulk Avg": "Bwd Avg Packets/Bulk", "Bwd Bulk Rate Avg": "Bwd Avg Bulk Rate",
 "FWD Init Win Bytes": "Init_Win_bytes_forward", "Bwd Init Win Bytes": "Init_Win_bytes_backward",
 "Fwd Act Data Pkts": "act_data_pkt_fwd", "Fwd Seg Size Min": "min_seg_size_forward"}
BENIGN = {"benign", "normal", "0", "benign traffic"}
FAMFIX = {"Backdoors": "Backdoor", " Fuzzers": "Fuzzers"}


def _family(s):
    s = s.astype(str).str.strip()
    s = s.replace(FAMFIX)
    return np.where(s.str.lower().isin(BENIGN), "Normal", s)


def _open(path, inner=None):
    if inner is None: return open(path, "rb")
    z = zipfile.ZipFile(path); name = next(n for n in z.namelist() if n.endswith(inner))
    return z.open(name)


def read_big(name, path, inner, label_col, drop, rename=None, quick=False):
    """Two passes over a large CSV: (1) label counts; (2) proportional Bernoulli sample to about RAW_TARGET rows,
    numeric float32 features, inf/NaN rows removed. Exact duplicates (features + family) removed afterwards."""
    target = 60_000 if quick else RAW_TARGET
    counts = {}
    with _open(path, inner) as fh:
        for ch in pd.read_csv(fh, usecols=[label_col], chunksize=CHUNK, low_memory=False):
            for k, v in pd.Series(_family(ch[label_col])).value_counts().items(): counts[k] = counts.get(k, 0) + v
            if quick and sum(counts.values()) >= 400_000: break
    total = sum(counts.values()); rate = min(1.0, target / total)
    log("%s: %d rows, families %s, first-pass rate %.4f" % (name, total, counts, rate))
    rs = np.random.RandomState(p6.POOL_SEED); keep = []; seen = 0
    with _open(path, inner) as fh:
        for ch in pd.read_csv(fh, chunksize=CHUNK, low_memory=False):
            ch.columns = ch.columns.str.strip()
            fam = _family(ch.pop(label_col))
            for c in drop + ["Label", "Attack"]:
                if c in ch.columns and c != label_col: ch.pop(c)
            if rename: ch = ch.rename(columns=rename)
            sel = rs.rand(len(ch)) < rate
            ch = ch[sel].apply(pd.to_numeric, errors="coerce").astype("float32"); ch["cat"] = fam[sel]
            ch = ch.replace([np.inf, -np.inf], np.nan).dropna()
            keep.append(ch); seen += len(sel)
            if quick and seen >= 400_000: break
    df = pd.concat(keep, ignore_index=True); n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log("%s: %d sampled rows, %d after duplicate removal, %d features" % (name, n0, len(df), df.shape[1] - 1))
    return df


def load_h(name, d, quick=False):
    """Returns (df with 'cat' column, categorical columns)."""
    uq = os.path.join(d, "uq") if os.path.isdir(os.path.join(d, "uq")) else os.path.join(os.path.dirname(os.path.abspath(d)), "uq")
    if name == "UNSW-NB15":
        df, cats = p6.load_unsw(d); df = df.drop(columns=["part"]).drop_duplicates().reset_index(drop=True); return df, cats
    if name == "NF-UNSW-NB15-v2":
        return read_big(name, os.path.join(uq, "fe6cb615d161452c_MOHANAD_A4706.zip"), "NF-UNSW-NB15-v2.csv", "Attack", NF_DROP, quick=quick), []
    if name == "NF-CSE-CIC-IDS2018-v2":
        return read_big(name, os.path.join(uq, "b3427ed8ad063a09_MOHANAD_A4706.zip"), "NF-CSE-CIC-IDS2018-v2.csv", "Attack", NF_DROP, quick=quick), []
    if name == "CIC-UNSW-NB15":
        return read_big(name, os.path.join(uq, "CICFlowMeter_out.csv"), None, "Label", CIC4_DROP, CIC4_TO_2017, quick=quick), []
    if name == "CICIDS2017":
        p6.QUICK = quick; df, cats = p6.load_cic(d); return df.drop(columns=["day"]), cats
    raise ValueError(name)


def pool(df, seed=None):
    allidx = np.arange(len(df))
    return p6.strat_sample(allidx, df["cat"].values, POOL_N if not p6.QUICK else 40_000, p6.POOL_SEED)


def repair_runs(root):
    """runs.csv of 'harm' got transfer rows (49 fields) appended under the 33-column header of the 'same' rows
    (6 Dec 2026). Split them: 'same' rows stay in runs.csv, transfer rows go to runs_transfer.csv with a header."""
    import csv
    f = os.path.join(root, "harm", "runs.csv"); g = os.path.join(root, "harm", "runs_transfer.csv")
    if not os.path.exists(f): return
    rows = list(csv.reader(open(f, newline="")))
    if not rows: return
    head = rows[0]; n = len(head)
    same = [r for r in rows[1:] if len(r) == n]; tr = [r for r in rows[1:] if len(r) != n]
    if not tr: return
    thead = head + ["src_" + c for c in head[17:]]
    bad = [r for r in tr if len(r) != len(thead)]
    if bad: raise RuntimeError("unexpected row lengths %s" % sorted(set(len(r) for r in bad)))
    new = not os.path.exists(g)
    with open(g, "a", newline="") as fh:
        w = csv.writer(fh)
        if new: w.writerow(thead)
        w.writerows(tr)
    os.replace(f, f + ".bak_6Dec")
    with open(f, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(head); w.writerows(same)
    log("repaired harm/runs.csv: %d same rows kept, %d transfer rows moved to runs_transfer.csv" % (len(same), len(tr)))


class TOut(p6.Out):
    """Transfer runs in their own file (their rows have more columns than the 'same' rows)."""
    def __init__(self, root, part):
        self.dir = os.path.join(root, part); os.makedirs(self.dir, exist_ok=True)
        self.f = os.path.join(self.dir, "runs_transfer.csv")
        self.done = set(pd.read_csv(self.f)["run_id"]) if os.path.exists(self.f) else set()


def split8020(pl, cat, seed):
    """Random 80/20 split of the pool, stratified by family; families with fewer than 10 pool rows share one stratum."""
    c = pd.Series(cat[pl]); vc = c.value_counts()
    key = np.where(c.map(vc).values < 10, "rare", c.values)
    a, b = p6.train_test_split(pl, test_size=0.2, stratify=key, random_state=seed)
    return np.sort(a), np.sort(b)


def fit_eval(m, seed, Xtr, ytr, Xva, yva, Xte, yte, perm=False):
    if perm: ytr = np.random.RandomState(seed + 7).permutation(ytr)
    clf = p6.make(m, seed); t0 = time.process_time(); clf.fit(Xtr, ytr); fit_s = time.process_time() - t0
    r, s = p6.eval_binary(clf, Xva, yva, Xte, yte)
    return clf, r, s, fit_s


def exp_same(d, out, seeds, quick):
    o = p6.Out(out, "harm")
    for ds in ["UNSW-NB15", "NF-UNSW-NB15-v2", "CIC-UNSW-NB15"]:
        df, cats = load_h(ds, d, quick); pl = pool(df)
        cat = df["cat"].values
        for seed in seeds:
            a, te = split8020(pl, cat, seed)
            for budget in p6.BUDGETS:
                todo = [m for m in p6.MODELS if "same|%s|%d|%d|%s" % (ds, budget, seed, m) not in o.done]
                if not todo: continue
                tr, va, Xtr, ytr, Xva, yva, Xte, yte = p6.prepare(df, cats, a, te, budget, seed)
                sp = "same_%s_b%d_s%d" % (ds, budget, seed)
                o.save("ids_" + sp, train=tr, val=va, test=te)
                for m in todo:
                    clf, r, s, fit_s = fit_eval(m, seed, Xtr, ytr, Xva, yva, Xte, yte)
                    o.save("scores_" + sp + "_" + m, s=s.astype(np.float32))
                    row = {"run_id": "same|%s|%d|%d|%s" % (ds, budget, seed, m), "exp": "same", "source": ds, "target": ds,
                           "budget": budget, "seed": seed, "model": m, "perm": 0, "n_features": Xtr.shape[1], "n_pool": len(pl),
                           "n_train": len(tr), "n_val": len(va), "n_test": len(te), "train_prev": float(ytr.mean()),
                           "test_prev": float(yte.mean()), "fit_s": round(fit_s, 3), "size_kb": round(p6.model_size_kb(clf), 1)}
                    row.update(r); o.write(row)
                    log("HARM same %s b%d s%d %s: AUC %.4f" % (ds, budget, seed, m, r["auc"]))
        del df


PAIRS = [("CIC-UNSW-NB15", "CICIDS2017"), ("NF-UNSW-NB15-v2", "NF-CSE-CIC-IDS2018-v2")]


def exp_transfer(d, out, seeds, quick, pairs=None):
    o = TOut(out, "harm")
    for pi, (A, B) in enumerate(PAIRS):
        if pairs is not None and pi not in pairs: continue
        data = {}
        for ds in (A, B):
            df, cats = load_h(ds, d, quick); data[ds] = (df, cats, pool(df))
        shared = sorted(set(p6.feats(data[A][0]).columns) & set(p6.feats(data[B][0]).columns))
        dropped = {ds: sorted(set(p6.feats(data[ds][0]).columns) - set(shared)) for ds in (A, B)}
        log("pair %s / %s: %d shared features; dropped %s" % (A, B, len(shared), dropped))
        json.dump({"shared": shared, "dropped": dropped}, open(os.path.join(o.dir, "features_%s__%s.json" % (A, B)), "w"), indent=1)
        for src, tgt in ((A, B), (B, A)):
            sdf, _, spl = data[src]; tdf, _, tpl = data[tgt]
            S = sdf[shared + ["cat"]]; T = tdf[shared + ["cat"]]
            for seed in seeds:
                a, ste = split8020(spl, S["cat"].values, seed)
                tte = p6.strat_sample(tpl, T["cat"].values, TARGET_TEST if not quick else 8_000, seed + 500)
                todo = [(m, pm) for m in p6.MODELS for pm in (0, 1) if "transfer|%s|%s|%d|%s|%d" % (src, tgt, seed, m, pm) not in o.done]
                if not todo: continue
                tr, va, Xtr, ytr, Xva, yva, Xst, yst = p6.prepare(S, [], np.sort(a), np.sort(ste), TRANSFER_BUDGET, seed)
                pp = p6.Prep([]).fit(p6.feats(S).iloc[tr]); Xtt = pp.transform(p6.feats(T).iloc[tte]); ytt = (T["cat"].values[tte] != "Normal").astype(int)
                sp = "transfer_%s__%s_s%d" % (src, tgt, seed)
                o.save("ids_" + sp, train=tr, val=va, src_test=np.sort(ste), tgt_test=tte)
                for m, pm in todo:
                    clf, r, s, fit_s = fit_eval(m, seed, Xtr, ytr, Xva, yva, Xtt, ytt, perm=bool(pm))
                    rin, _ = p6.eval_binary(clf, Xva, yva, Xst, yst)
                    o.save("scores_" + sp + "_" + m + ("_perm" if pm else ""), s=s.astype(np.float32))
                    row = {"run_id": "transfer|%s|%s|%d|%s|%d" % (src, tgt, seed, m, pm), "exp": "transfer", "source": src, "target": tgt,
                           "budget": TRANSFER_BUDGET, "seed": seed, "model": m, "perm": pm, "n_features": len(shared),
                           "n_pool": len(spl), "n_train": len(tr), "n_val": len(va), "n_test": len(tte),
                           "train_prev": float(ytr.mean()), "test_prev": float(ytt.mean()), "fit_s": round(fit_s, 3),
                           "size_kb": round(p6.model_size_kb(clf), 1)}
                    row.update(r); row.update({"src_" + k: v for k, v in rin.items()}); o.write(row)
                    log("HARM transfer %s->%s s%d %s perm=%d: AUC %.4f (in-domain %.4f)" % (src, tgt, seed, m, pm, r["auc"], rin["auc"]))
        del data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["same", "transfer", "both"])
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="+", type=int); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--pairs", nargs="+", type=int, help="transfer pairs to run (0: CIC-UNSW/CICIDS2017, 1: NF-UNSW/NF-2018)")
    a = ap.parse_args(); p6.QUICK = a.quick
    seeds = a.seeds or SEEDS_H
    if a.quick: seeds = seeds[:1]
    os.makedirs(a.out, exist_ok=True); repair_runs(a.out)
    log("P6 v5.0 harm %s, seeds %s, quick=%s" % (a.exp, seeds, a.quick))
    if a.exp in ("same", "both"): exp_same(a.data, a.out, seeds, a.quick)
    if a.exp in ("transfer", "both"): exp_transfer(a.data, a.out, seeds, a.quick, a.pairs)
    log("PART harm %s DONE" % a.exp)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        log("FATAL: " + traceback.format_exc().replace("\n", " | "))
        raise
