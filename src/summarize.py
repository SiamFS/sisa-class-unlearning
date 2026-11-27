"""Aggregate results/raw/*.json into results/summary_*.csv (one row per system x deletion, then mean/std/95% CI).

Rows:   results/summary_deletions.csv   (system, cfg, seed, deleted class, router mode, metrics)
Groups: results/summary_systems.csv     (mean ± std, 95% CI over classes x seeds)
        results/summary_noise_floor.csv (MPS exactness: unlearned-vs-scratch vs scratch-vs-scratch disagreement)
S2 (ours without a learned router) is read from the S3 results' msp/cosine modes; its TTC excludes gate training.
MIA: logistic-regression attack on the deployed system's max-probability score (features: p, log(1-p)),
members = training images of the deleted class, non-members = its test images, 5-fold CV ROC AUC.
Usage: .venv/bin/python -m src.summarize
"""
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def _y_test():
    import pickle
    with open(ROOT / "data" / "cifar-10-batches-py" / "test_batch", "rb") as f:
        return np.asarray(pickle.load(f, encoding="bytes")[b"labels"])


Y_TEST = _y_test()  # official test set, same order as Pool.test (load_split('repo'))


def mia_auc(scores):
    if not scores:
        return np.nan
    m, n = np.asarray(scores["members"], float), np.asarray(scores["nonmembers"], float)
    k = min(len(m), len(n))
    if k < 20:
        return np.nan
    p = np.concatenate([m[:k], n[:k]]).clip(1e-6, 1 - 1e-6)
    X = np.stack([p, np.log1p(-p)], 1); y = np.r_[np.ones(k), np.zeros(k)]
    pr = cross_val_predict(LogisticRegression(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                           method="predict_proba")[:, 1]
    return roc_auc_score(y, pr)


def parse_id(eid):
    ds, system, cfg, dele, seed = eid.split("__")
    return system, cfg, dele.replace("del-", ""), int(seed[1:])


def load():
    out = {}
    for f in sorted(glob.glob(str(RAW / "cifar10__*.json"))):
        d = json.loads(Path(f).read_text())
        out[d["exp_id"]] = d
    return out


def flops_per_sample():
    f = RAW / "bench__flops.json"
    return json.loads(f.read_text())["train_flops_per_sample"] if f.exists() else None


def deletion_rows(R):
    rows = []
    fps = flops_per_sample()
    s0_pred = {}
    for eid, d in R.items():
        system, cfg, dele, seed = parse_id(eid)
        if system == "S0" and dele != "none":
            s0_pred[(seed, dele)] = np.asarray(d["eval"]["gate"].get("pred", []))
    for eid, d in R.items():
        system, cfg, dele, seed = parse_id(eid)
        if dele not in CLASSES or system.endswith("scratch") or system.startswith("seq") or system == "S0budget":
            continue
        c = CLASSES.index(dele)
        dep = d.get("deletion", {})
        auc = mia_auc(d.get("mia_scores"))
        audit = d.get("dependency_audit")
        if audit is None:  # S0: one model trained on D \ D_c by construction; S6 always records its audit
            audit_ok = 1.0 if system.startswith("S0") else np.nan
        else:
            audit_ok = float(all(c not in v for v in audit.values()))
        for mode, ev in d["eval"].items():
            name = system
            if system.startswith("S3") and mode in ("msp", "cosine"):
                name = f"S2-{mode}" + system[2:]
            elif (system.startswith("S4") or system.startswith("S0") or system == "S6") and mode != "gate":
                continue  # S0/S6 have no router: one mode only
            elif system.startswith("S5") and mode == "cal":
                name = system + "-cal"
            ttc = dep.get("ttc_seconds", np.nan)
            if name.startswith("S2"):
                ttc = ttc - dep.get("gate_seconds", 0.0)
            samples = dep.get("specialist_samples", dep.get("samples", np.nan)) + \
                (dep.get("gate_samples", 0) if not name.startswith("S2") else 0)
            gate_samples = 0 if name.startswith("S2") else dep.get("gate_samples", 0)
            pflop = np.nan if fps is None else ((samples - gate_samples) * fps["specialist"] + gate_samples * fps["gate"]) / 1e15
            pred = np.asarray(ev.get("pred", []))
            ref = s0_pred.get((seed, dele))
            agree = np.nan
            if len(pred) and ref is not None and len(ref) == len(pred):
                keep = Y_TEST != c  # agreement with the gold standard on retain images
                agree = float((pred[keep] == ref[keep]).mean())
            rows.append({"system": name, "cfg": cfg, "seed": seed, "deleted": dele, "cls": c, "mode": mode,
                         "retain_acc": ev["retain_acc"], "forget_acc": ev.get(f"forget_acc_{c}", np.nan),
                         "test_acc_all": ev["test_acc_all"], "routing_acc_retain": ev.get("routing_acc_retain", np.nan),
                         "ttc_s": ttc, "samples": samples, "train_pflop": pflop, "slices_trained": dep.get("slices_trained", np.nan),
                         "slices_reused": dep.get("slices_reused", np.nan), "gate_s": dep.get("gate_seconds", np.nan),
                         "mia_auc": auc if mode in ("gate", "mean", "arcane") or system.startswith("S0") else np.nan,
                         "agree_s0": agree, "store_mb": d.get("store_mb", np.nan),
                         "audit_ok": audit_ok if not name.startswith("S2") else
                         float(all(c not in v for k, v in (audit or {}).items() if k != "gate"))})
    df = pd.DataFrame(rows)
    # S4 reuses S3's store, so its measured TTC is a cache hit (seeds 1-2) or an independent rebuild (seed 0). Like S2,
    # its cost is S3's measured specialist work for the same (seed, class) without the gate retrain (DECISIONS 26 Nov).
    s3 = df[(df.system == "S3cap875nat") & (df["mode"] == "gate")].set_index(["seed", "deleted"])
    m4 = df.system == "S4cap875"
    for i in df.index[m4]:
        k = (df.at[i, "seed"], df.at[i, "deleted"])
        if k in s3.index:
            r = s3.loc[k]
            df.at[i, "ttc_s"] = r.ttc_s - r.gate_s
            df.at[i, "samples"] = r.samples - R[next(e for e in R if parse_id(e)[0] == "S3cap875nat" and
                                                     parse_id(e)[2:] == (k[1], k[0]))]["deletion"].get("gate_samples", 0)
            fps = flops_per_sample()
            df.at[i, "train_pflop"] = np.nan if fps is None else df.at[i, "samples"] * fps["specialist"] / 1e15
        else:
            df.at[i, "ttc_s"] = df.at[i, "samples"] = df.at[i, "train_pflop"] = np.nan
    return df


def ci95(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 3:
        return np.nan
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def group(df):
    g = []
    metrics = ["audit_ok", "retain_acc", "forget_acc", "ttc_s", "samples", "train_pflop", "mia_auc", "agree_s0", "slices_trained", "store_mb"]
    for (system, cfg), sub in df.groupby(["system", "cfg"]):
        row = {"system": system, "cfg": cfg, "n": len(sub), "seeds": sub.seed.nunique(), "classes": sub.cls.nunique()}
        for m in metrics:
            row[f"{m}_mean"] = sub[m].mean(); row[f"{m}_std"] = sub[m].std(ddof=1) if len(sub) > 1 else np.nan
            row[f"{m}_ci95"] = ci95(sub[m])
        g.append(row)
    return pd.DataFrame(g)


def noise_floor(R):
    rows = []
    by = defaultdict(dict)
    for eid, d in R.items():
        system, cfg, dele, seed = parse_id(eid)
        if system != "S3scratch":
            continue
        by[(seed, dele)][d["rep"]] = d
    for (seed, dele), reps in by.items():
        un = np.asarray(next(iter(reps.values()))["unlearned_eval"]["gate"]["pred"])
        sc = {r: np.asarray(v["eval"]["gate"]["pred"]) for r, v in reps.items()}
        row = {"seed": seed, "deleted": dele, "reps": len(sc)}
        for r, p in sc.items():
            row[f"disagree_unlearned_scratch{r}"] = float((un != p).mean())
            row[f"retain_acc_scratch{r}"] = reps[r]["eval"]["gate"]["retain_acc"]
        row["retain_acc_unlearned"] = next(iter(reps.values()))["unlearned_eval"]["gate"]["retain_acc"]
        if 0 in sc and 1 in sc:
            row["disagree_scratch0_scratch1"] = float((sc[0] != sc[1]).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    R = load()
    df = deletion_rows(R)
    if df.empty:
        print("no deletion results yet"); return
    df.sort_values(["system", "cfg", "seed", "cls"]).to_csv(ROOT / "results" / "summary_deletions.csv", index=False)
    G = group(df); G.to_csv(ROOT / "results" / "summary_systems.csv", index=False)
    nf = noise_floor(R)
    if not nf.empty:
        nf.to_csv(ROOT / "results" / "summary_noise_floor.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(G[["system", "cfg", "n", "retain_acc_mean", "forget_acc_mean", "ttc_s_mean", "mia_auc_mean", "agree_s0_mean"]])
        if not nf.empty:
            print(nf)


if __name__ == "__main__":
    main()
