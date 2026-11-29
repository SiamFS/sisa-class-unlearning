"""Paper tables and number macros, generated from results/raw (via src/summarize.py). No hand-typed results.
Writes: paper/generated/macros.tex, paper/tables/main.tex, paper/tables/traceability.tex
Usage: .venv/bin/python -m src.make_tables   (runs summarize first)
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src import summarize as S

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "paper" / "generated"; TAB = ROOT / "paper" / "tables"

# display name, summary system id, cfg, exactness label
SYSTEMS = [("S0 monolithic retrain", "S0", "resnet20mono", "exact"),
           ("S1 SISA, random", "S1", "K2R1random", "exact"),
           ("S2 ours, max-softmax router", "S2-mspcap875nat", "K2sem_cap875_natural", "exact"),
           ("S3 ours, gate retrained", "S3cap875nat", "K2sem_cap875_natural", "exact"),
           ("S4 ours, stale gate", "S4cap875", "K2sem_cap875_natural", "exact except gate"),
           ("S5 ARCANE-style", "S5", "arcane_e50_m1", "exact"),
           ("S6 fine-tune (approx.)", "S6", "finetune_e5_lr0.0001", "approximate")]
TAGS = {"S0": "Szero", "S1": "Sone", "S2-mspcap875nat": "Stwo", "S3cap875nat": "Sthree", "S4cap875": "Sfour",
        "S5": "Sfive", "S6": "Ssix"}
BENCH_KEY = {"S0": "S0", "S1": "S1", "S2-mspcap875nat": "S2", "S3cap875nat": "S3", "S4cap875": "S3", "S5": "S5", "S6": "S0"}


def fmt(x, d=1, pct=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{100 * x:.{d}f}" if pct else f"{x:.{d}f}"


def base_store_mb(sid, cfg, bench_row):
    """Storage the deployed system needs to honour requests: its original lineage store (specialist/slice and gate
    checkpoints) from the del-none result; for S0/S5/S6 nothing beyond the deployed models is needed."""
    raw = ROOT / "results" / "raw"
    base_sid = {"S2-mspcap875nat": "S3cap875nat", "S4cap875": "S3cap875nat"}.get(sid, sid)
    base_cfg = cfg
    f = raw / f"cifar10__{base_sid}__{base_cfg}__del-none__s0.json"
    if base_sid in ("S1", "S3cap875nat") and f.exists():
        return json.loads(f.read_text()).get("store_mb")
    return bench_row.get("model_mb") if bench_row else None


def availability(macros):
    """Degraded mode during a rebuild (F15): only the shards that never held c serve; seed 0."""
    f = ROOT / "results" / "raw" / "cifar10__availability__S3cap875nat__del-all__s0.json"
    if not f.exists():
        return
    rows = [r for r in json.loads(f.read_text())["rows"] if r["mode"] == "unaffected_shards"]
    n_av = sorted({len(r["available_classes"]) for r in rows})
    macros["AvailClasses"] = " or ".join(map(str, n_av))
    acc_av = [r["degraded_acc_available"] for r in rows]; acc_all = [r["degraded_acc_all_retain"] for r in rows]
    macros["AvailAccAvailMin"] = fmt(min(acc_av), 1, True); macros["AvailAccAvailMax"] = fmt(max(acc_av), 1, True)
    macros["AvailAccAllMin"] = fmt(min(acc_all), 1, True); macros["AvailAccAllMax"] = fmt(max(acc_all), 1, True)


def ttc_check(g, s0):
    """Pre-registered R-TTC: mean TTC <= 0.5x S0 in wall-clock time AND in samples processed. 'fail$^\\dagger$' marks a
    row that passes when training FLOPs replace samples (post-hoc: samples count a 16x16 gate image like a
    specialist image; DECISIONS 28 Nov)."""
    wall = g.ttc_s_mean <= 0.5 * float(s0.ttc_s_mean.iloc[0])
    samp = g.samples_mean <= 0.5 * float(s0.samples_mean.iloc[0])
    flop = g.train_pflop_mean <= 0.5 * float(s0.train_pflop_mean.iloc[0])
    if wall and samp:
        return True
    return "\\textbf{fail}$^\\dagger$" if wall and flop else False


TRACE_EXTRA = [("S3 cap 0.5", "S3cap500nat", "K2sem_cap500_natural", "S3"),
               ("S3 $K{=}5$", "S3cap875natK5sem", "K5sem_cap875_natural", "S3K5")]


def s0_budget(G, macros, raw=None):
    """Self-review O1: S0 stopped at an epoch budget (src.s0_budget) vs S3 operating points at the same TTC.
    For each S3 point, the largest budget whose mean TTC (same seeds) does not exceed S3's mean TTC."""
    raw = raw or ROOT / "results" / "raw"
    pts = []
    for f in sorted(raw.glob("cifar10__S0budget__resnet20mono_plateau_trunc__*.json")):
        d = json.loads(f.read_text())
        seed = int(f.stem.rsplit("__s", 1)[1])
        for p in d["points"]:
            pts.append({"seed": seed, "deleted": d["deleted"][0], "E": p["epochs"], "ttc": p["ttc_seconds"],
                        "retain": p["retain_acc"], "forget": p["forget_acc"]})
    if not pts:
        return None
    P = pd.DataFrame(pts)
    macros["BudgetSeeds"] = str(P.seed.nunique()); macros["BudgetN"] = str(P.groupby("E").size().min())
    curve = P.groupby("E").agg(ttc=("ttc", "mean"), retain=("retain", "mean"), retain_std=("retain", "std"),
                               forget=("forget", "max"), n=("retain", "size")).reset_index()
    D = pd.read_csv(ROOT / "results" / "summary_deletions.csv")
    out = []
    for key, sysn in (("High", "S3cap875nat"), ("Mid", "S3cap500nat"), ("Low", "S3cap300nat"), ("Kfive", "S3cap875natK5sem")):
        d = D[(D.system == sysn) & (D["mode"] == "gate") & D.seed.isin(P.seed.unique())]
        if not len(d):
            continue
        ttc, ret = d.ttc_s.mean(), d.retain_acc.mean()
        ok = curve[curve.ttc <= ttc]
        if not len(ok):
            continue
        b = ok.iloc[-1]
        macros[f"Budget{key}Epochs"] = str(int(b.E)); macros[f"Budget{key}TTC"] = fmt(b.ttc, 0)
        macros[f"Budget{key}Retain"] = fmt(b.retain, 1, True); macros[f"Budget{key}SthreeRetain"] = fmt(ret, 1, True)
        macros[f"Budget{key}SthreeTTC"] = fmt(ttc, 0); macros[f"Budget{key}Gap"] = fmt(b.retain - ret, 1, True)
        pa = P[P.E == b.E].set_index(["seed", "deleted"]).retain  # paired by (seed, deleted class)
        pb = d.set_index(["seed", "cls"]).retain_acc
        j = pa.index.intersection(pb.index)
        macros[f"Budget{key}Wins"] = str(int((pa[j] > pb[j]).sum())); macros[f"Budget{key}Pairs"] = str(len(j))
        out.append((key, sysn, ttc, ret, int(b.E), b.ttc, b.retain))
    print(curve.to_string(index=False)); print(out)
    return curve, out


def stopping_rule(macros):
    """F51: the same shorter stopping rule (patience 3) for S0 and S3, on the seeds both have."""
    D = pd.read_csv(ROOT / "results" / "summary_deletions.csv")
    D = D[D["mode"] == "gate"]
    a, b = D[D.system == "S0p3"], D[D.system == "S3cap875natp3"]
    seeds = sorted(set(a.seed) & set(b.seed))
    if not seeds:
        return
    a, b = a[a.seed.isin(seeds)], b[b.seed.isin(seeds)]
    s0, s3 = D[(D.system == "S0") & D.seed.isin(seeds)], D[(D.system == "S3cap875nat") & D.seed.isin(seeds)]
    macros["PthreeSeeds"] = str(len(seeds))
    for tag, d in (("SzeroPthree", a), ("SthreePthree", b), ("SzeroPten", s0), ("SthreePten", s3)):
        macros[f"{tag}Retain"] = fmt(d.retain_acc.mean(), 1, True); macros[f"{tag}TTC"] = fmt(d.ttc_s.mean(), 0)
    macros["PthreeSpeedup"] = fmt(a.ttc_s.mean() / b.ttc_s.mean(), 2)
    macros["PtenSpeedup"] = fmt(s0.ttc_s.mean() / s3.ttc_s.mean(), 2)
    macros["PthreeGap"] = fmt(a.retain_acc.mean() - b.retain_acc.mean(), 1, True)
    macros["PtenGap"] = fmt(s0.retain_acc.mean() - s3.retain_acc.mean(), 1, True)
    # S0 early-stopped curve (s0_budget, same seeds) interpolated at S3p3's TTC
    pts = []
    for f in sorted((ROOT / "results" / "raw").glob("cifar10__S0budget__resnet20mono_plateau_trunc__*.json")):
        if int(f.stem.rsplit("__s", 1)[1]) in seeds:
            pts += [(p["epochs"], p["ttc_seconds"], p["retain_acc"]) for p in json.loads(f.read_text())["points"]]
    if pts:
        C = pd.DataFrame(pts, columns=["E", "ttc", "ret"]).groupby("E").mean()
        macros["BudgetAtPthree"] = fmt(float(np.interp(b.ttc_s.mean(), C.ttc, C.ret)), 1, True)


def seq_budget(macros):
    """Request sequences: S3 (slice reuse) vs the stopped monolith retrained after every request (src.s0_budget_seq),
    paired by (seed, order, step); E = largest budget whose mean cumulative TTC does not exceed S3's."""
    raw = ROOT / "results" / "raw"
    rows = []
    for f in sorted(raw.glob("cifar10__S0budgetseq__*.json")):
        g = raw / f.name.replace("S0budgetseq", "seqS3")
        if not g.exists():
            continue
        s0, s3 = json.loads(f.read_text()), json.loads(g.read_text())
        for a, b in zip(s0["steps"], s3["steps"]):
            for p in a["points"]:
                rows.append({"run": f.stem, "step": a["step"], "E": p["epochs"], "s0_ttc": p["ttc_seconds"],
                             "s0_ret": p["retain_acc"], "s3_ttc": b["deletion"]["ttc_seconds"],
                             "s3_ret": b["eval"]["gate"]["retain_acc"]})
    if not rows:
        return
    R = pd.DataFrame(rows)
    cum = R.groupby(["E", "run"])[["s0_ttc", "s3_ttc"]].sum().groupby("E").mean()
    ok = cum[cum.s0_ttc <= cum.s3_ttc]
    E = int(ok.index.max()) if len(ok) else int(cum.index.min())
    d = R[R.E == E]
    macros["SeqBudgetRuns"] = str(d.run.nunique()); macros["SeqBudgetE"] = str(E)
    macros["SeqBudgetCum"] = fmt(cum.loc[E, "s0_ttc"], 0); macros["SeqBudgetSthreeCum"] = fmt(cum.loc[E, "s3_ttc"], 0)
    macros["SeqBudgetRetain"] = fmt(d.s0_ret.mean(), 1, True); macros["SeqBudgetSthreeRetain"] = fmt(d.s3_ret.mean(), 1, True)
    macros["SeqBudgetWins"] = str(int((d.s0_ret > d.s3_ret).sum())); macros["SeqBudgetPairs"] = str(len(d))
    print("seq budget:", E, cum.to_dict(), d.s0_ret.mean(), d.s3_ret.mean())
    # stricter reading: per-run budget, E_run = largest E with S0 cum <= that run's S3 cum (smallest E if none fits)
    rc = R.groupby(["run", "E"])[["s0_ttc", "s3_ttc"]].sum().reset_index()
    pick, fit = {}, 0
    for run, g in rc.groupby("run"):
        ok = g[g.s0_ttc <= g.s3_ttc]
        fit += bool(len(ok))
        pick[run] = int(ok.E.max()) if len(ok) else int(g.E.min())
    m = R[[pick[r] == e for r, e in zip(R.run, R.E)]]
    macros["SeqRunBudgetFit"] = str(fit)
    macros["SeqRunBudgetEmin"] = str(min(pick.values())); macros["SeqRunBudgetEmax"] = str(max(pick.values()))
    macros["SeqRunBudgetRetain"] = fmt(m.s0_ret.mean(), 1, True)
    macros["SeqRunBudgetWins"] = str(int((m.s0_ret > m.s3_ret).sum())); macros["SeqRunBudgetPairs"] = str(len(m))
    print("seq budget per run:", pick, m.s0_ret.mean(), m.s3_ret.mean())


def tight_deadline(macros):
    """F54: S3 K=5 patience 3 vs S0 stopped after 1-4 epochs, paired by (seed, deleted class) on the seeds both have.
    E = largest budget whose mean TTC does not exceed S3's; 'Next' = one epoch more."""
    raw = ROOT / "results" / "raw"
    P = {}
    for f in raw.glob("cifar10__S0budget__resnet20mono_plateau_trunc_E1-2-3-4__del-*__s*.json"):
        d = json.loads(f.read_text()); seed = int(f.stem.rsplit("__s", 1)[1])
        for p in d["points"]:
            P.setdefault(p["epochs"], {})[(seed, d["deleted"][0])] = (p["ttc_seconds"], p["retain_acc"])
    S = {}
    for f in raw.glob("cifar10__S3cap875natK5semp3__K5sem_cap875_natural_p3__del-*__s*.json"):
        if "del-none" in f.name:
            continue
        d = json.loads(f.read_text()); seed = int(f.stem.rsplit("__s", 1)[1])
        S[(seed, d["deleted"][0])] = (d["deletion"]["ttc_seconds"], d["eval"]["gate"]["retain_acc"])
    j = sorted(set(S) & set.intersection(*[set(v) for v in P.values()])) if P else []
    if not j:
        return
    st = np.mean([S[k][0] for k in j])
    macros["TightSeeds"] = str(len({k[0] for k in j})); macros["TightPairs"] = str(len(j))
    macros["TightSthreeTTC"] = fmt(st, 0); macros["TightSthreeRetain"] = fmt(np.mean([S[k][1] for k in j]), 1, True)
    ok = [E for E in P if np.mean([P[E][k][0] for k in j]) <= st]
    E = max(ok) if ok else min(P)
    for tag, e in (("", E), ("Next", E + 1)):
        if e not in P:
            continue
        macros[f"Tight{tag}E"] = str(e); macros[f"Tight{tag}TTC"] = fmt(np.mean([P[e][k][0] for k in j]), 0)
        macros[f"Tight{tag}Retain"] = fmt(np.mean([P[e][k][1] for k in j]), 1, True)
        macros[f"Tight{tag}Wins"] = str(sum(S[k][1] > P[e][k][1] for k in j))  # S3 more accurate
    macros["TightGap"] = fmt(np.mean([S[k][1] for k in j]) - np.mean([P[E][k][1] for k in j]), 1, True)
    D = pd.read_csv(ROOT / "results" / "summary_deletions.csv")
    s0 = D[(D.system == "S0") & (D["mode"] == "gate") & D.seed.isin({k[0] for k in j})].ttc_s.mean()
    macros["TightFracSzero"] = fmt(st / s0, 0, True)  # deadline as % of a full-schedule S0 retrain
    print("tight deadline:", {k: v for k, v in macros.items() if k.startswith("Tight")})


def cifar100(macros):
    """Generality check (DECISIONS 29 Nov): CIFAR-100 with 20 superclasses, S3 K=2 vs S0 (full schedule) vs S0 stopped
    at an epoch budget, paired by (seed, deleted class). Macros prefixed Cc (no digits allowed in macro names)."""
    raw = ROOT / "results" / "raw"
    def dels(sysn, cfg):
        out = {}
        for f in raw.glob(f"cifar100c__{sysn}__{cfg}__del-*__s*.json"):
            if "del-none" in f.name:
                continue
            d = json.loads(f.read_text()); seed = int(f.stem.rsplit("__s", 1)[1])
            out[(seed, d["deleted"][0])] = (d["deletion"]["ttc_seconds"], d["eval"]["gate"]["retain_acc"])
        return out
    s3, s0 = dels("S3cap875nat", "K2sem_cap875_natural"), dels("S0", "resnet20mono")
    pts = {}
    for f in raw.glob("cifar100c__S0budget__resnet20mono_plateau_trunc__del-*__s*.json"):
        d = json.loads(f.read_text()); seed = int(f.stem.rsplit("__s", 1)[1])
        for p in d["points"]:
            pts.setdefault(p["epochs"], {})[(seed, d["deleted"][0])] = (p["ttc_seconds"], p["retain_acc"])
    # pool only seeds complete in all three systems (20 requests each), so a half-finished seed never shifts the macros
    def done(d, s):
        return sum(k[0] == s for k in d) == 20
    seeds = sorted(s for s in {k[0] for k in s3} if done(s3, s) and done(s0, s) and any(done(d, s) for d in pts.values()))
    j = sorted(k for k in set(s3) & set(s0) if k[0] in seeds)
    if not j:
        return
    macros["CcPairs"] = str(len(j)); macros["CcSeeds"] = str(len(seeds))
    macros["CcSeedPhrase"] = {1: "one seed", 2: "two seeds", 3: "three seeds"}[len(seeds)]
    for tag, d in (("Szero", s0), ("Sthree", s3)):
        macros[f"Cc{tag}TTC"] = fmt(np.mean([d[k][0] for k in j]), 0)
        macros[f"Cc{tag}Retain"] = fmt(np.mean([d[k][1] for k in j]), 1, True)
    macros["CcSpeedup"] = fmt(np.mean([s0[k][0] for k in j]) / np.mean([s3[k][0] for k in j]), 2)
    macros["CcSthreeTTCmin"] = fmt(min(s3[k][0] for k in j), 0); macros["CcSthreeTTCmax"] = fmt(max(s3[k][0] for k in j), 0)
    macros["CcSlowerThanSzero"] = str(sum(s3[k][0] > s0[k][0] for k in j))
    s3ttc = np.mean([s3[k][0] for k in j])
    ok = [E for E, d in pts.items() if set(j) <= set(d) and np.mean([d[k][0] for k in j]) <= s3ttc]
    if ok:
        E = max(ok); d = pts[E]
        macros["CcBudgetE"] = str(E); macros["CcBudgetTTC"] = fmt(np.mean([d[k][0] for k in j]), 0)
        macros["CcBudgetRetain"] = fmt(np.mean([d[k][1] for k in j]), 1, True)
        macros["CcBudgetWins"] = str(sum(d[k][1] > s3[k][1] for k in j))
    print("cifar100c:", {k: v for k, v in macros.items() if k.startswith("Cc")})


def exactness(macros):
    """Exactness evidence: CPU bitwise proof (all classes) and full-scale MPS scratch comparisons."""
    raw = ROOT / "results" / "raw"
    cpu = raw / "exactness_proof__cpu__seed0.json"
    if cpu.exists():
        d = json.loads(cpu.read_text())
        s = d["summary"]
        macros["CpuProofClasses"] = str(s["n_classes"]) if s["all_exact"] else "NOT ALL"
        macros["CpuProofSFourFlagged"] = "yes" if s["S4_flagged_not_exact"] else "NO"
        macros["CpuProofScale"] = d["scale"].split(":")[1].replace("per class", "").strip()  # train/val/test per class
        macros["CpuProofEpochs"] = str(d["config"]["specialist"]["max_epochs"])
    nf = ROOT / "results" / "summary_noise_floor.csv"
    if nf.exists():
        n = pd.read_csv(nf)
        cols = [c for c in n.columns if c.startswith("disagree_unlearned")]
        zero = int((n[cols].fillna(0).max(axis=1) == 0).sum())
        macros["MpsExactClasses"] = str(zero); macros["MpsTestedClasses"] = str(len(n))
        macros["MpsScratchPairs"] = str(int(n.get("disagree_scratch0_scratch1", pd.Series(dtype=float)).notna().sum()))
    w = sorted(raw.glob("cifar10__S3scratchweights__*.json"))
    if w:
        comp = json.loads(w[-1].read_text())["comparison"]
        macros["MpsMaxWeightDiff"] = fmt(max(v["max_abs_weight_diff"] for v in comp.values()), 0)


def p1a(macros):
    """Reproduction / gate-audit numbers on the original system (2x5, dog)."""
    raw = ROOT / "results" / "raw"
    ga = raw / "p1a__f8b5c9f__K2R5__gate-audit-dog__s0.json"
    if ga.exists():
        g = json.loads(ga.read_text())
        macros["OldStaleRoutedOwner"] = fmt(g["stale_gate"]["deleted_routed_to_former_owner"], 1, True)
        macros["OldRetrainedRoutedOwner"] = fmt(g["retrained_gate"]["deleted_routed_to_former_owner"], 1, True)
        macros["OldStaleRetain"] = fmt(g["stale_gate"]["retain_acc_no_rejection"], 1, True)
        macros["OldRetrainedRetain"] = fmt(g["retrained_gate"]["retain_acc_no_rejection"], 1, True)
        macros["OldAcceptedFrac"] = fmt(1 - g["stale_gate"]["rejected_frac"], 1, True)
        macros["OldAllImagesAcc"] = fmt(g["stale_gate"]["all_acc_no_rejection"], 1, True)
        macros["OldAcceptedAcc"] = fmt(g["stale_gate"]["all_acc_accepted_only"], 1, True)
    so = raw / "p1a__f8b5c9f__K2R5solo__del-dog__s0.json"
    m1 = raw / "p1a__model1__sisanet__del-dog__s0.json"
    if so.exists() and m1.exists():
        s, m = json.loads(so.read_text()), json.loads(m1.read_text())
        sl, gt, full = s["after"]["retrain_s_pure"], s["before"]["gate_train_s_pure"], m["retrain_without"]["cost"]["wall_seconds"]
        n = len(s["after"]["retrained_slice_models_saved"])
        macros["OldSliceRetrain"] = fmt(sl, 1); macros["OldGateRetrain"] = fmt(gt, 1); macros["OldFullRetrain"] = fmt(full, 1)
        macros["OldPerSliceSpeedup"] = fmt(full / (sl / n), 1); macros["OldEndToEndSpeedup"] = fmt(full / (sl + gt), 1)
        macros["OldModelOneRetain"] = fmt(m["retrain_without"]["retain_acc"], 1, True)
        macros["OldModelFourRetain"] = fmt(s["after"]["retain_acc"], 1, True)
        macros["OldPerSliceAvg"] = fmt(sl / n, 1)
    gaps = []
    for k, r, paper in ((3, "Three", 0.7312), (5, "Five", 0.7255)):  # paper Table II values (arXiv:2604.27804)
        f = raw / f"p1a__f8b5c9f__K2R{k}__del-dog__s0.json"
        if f.exists():
            acc = json.loads(f.read_text())["before"]["system_acc"]
            macros[f"OldAccBefore{r}"] = fmt(acc, 2, True); gaps.append(paper - acc)
    if gaps:
        macros["OldGapMin"] = fmt(min(gaps), 1, True); macros["OldGapMax"] = fmt(max(gaps), 1, True)


def tradeoff(G, macros, s0_ttc):
    """C2 table: replay cap and slice order for S3 (expected TTC weighted by the assumed Zipf request distribution)."""
    from src.run_s3 import deletion_likelihood
    D = pd.read_csv(ROOT / "results" / "summary_deletions.csv")
    p = deletion_likelihood()
    s0 = D[D.system == "S0"].groupby("cls").ttc_s.mean()
    s0_exp = sum(p[c] * s0.get(c, np.nan) for c in range(10))
    rows = []
    for sid, label, key in (("S3cap875nat", "0.875, natural", "CapHigh"), ("S3cap500nat", "0.5, natural", "CapMid"),
                            ("S3cap300nat", "0.3, natural", "CapLow"), ("S3cap875by", "0.875, by likelihood", "Order")):
        d = D[D.system == sid]
        if d.empty:
            continue
        per = d.groupby("cls").ttc_s.mean()
        exp = sum(p[c] * per.get(c, np.nan) for c in range(10))
        ret = d.retain_acc.mean(); ttc = d.ttc_s.mean()
        macros[f"Sthree{key}Retain"] = fmt(ret, 1, True); macros[f"Sthree{key}TTC"] = fmt(ttc, 0)
        macros[f"Sthree{key}Speedup"] = fmt(s0_ttc / ttc, 2); macros[f"Sthree{key}ExpTTC"] = fmt(exp, 0)
        macros[f"Sthree{key}ExpSpeedup"] = fmt(s0_exp / exp, 2)
        rows.append(f"{label} & {d.seed.nunique()} & {fmt(ret, 1, True)} & {fmt(ttc, 0)} & {fmt(s0_ttc / ttc, 2)}$\\times$ & "
                    f"{fmt(exp, 0)} & {fmt(s0_exp / exp, 2)}$\\times$ \\\\")
    macros["SzeroExpTTC"] = fmt(s0_exp, 0)
    # worst case: per-class S3/S0 TTC ratio (both averaged over the seeds they share)
    s0d = D[D.system == "S0"]
    for sid, pre in (("S3cap875nat", "Sthree"), ("S3cap500nat", "SthreeCapMid"), ("S3cap300nat", "SthreeCapLow")):
        s3 = D[D.system == sid]
        sh = sorted(set(s3.seed) & set(s0d.seed))
        if not sh:
            continue
        per = s3[s3.seed.isin(sh)].groupby("deleted").ttc_s.mean()
        r = (s0d[s0d.seed.isin(sh)].groupby("deleted").ttc_s.mean() / per).dropna()
        macros[f"{pre}SlowerClasses"] = str(int((r < 1).sum())); macros[f"{pre}WorstSpeedup"] = fmt(r.min(), 2)
        macros[f"{pre}WorstClass"] = r.idxmin(); macros[f"{pre}BestSpeedup"] = fmt(r.max(), 1)
        macros[f"{pre}WorstTTC"] = fmt(per.max(), 0)
    # slice-order effect on the seeds both orders were run with (rows above may average different seed sets)
    nat, by = D[D.system == "S3cap875nat"], D[D.system == "S3cap875by"]
    full = lambda d: {s for s, g in d.groupby("seed") if g.cls.nunique() == 10}  # skip seeds still running
    common = sorted(full(nat) & full(by))
    if common:
        e = {k: sum(p[c] * d[d.seed.isin(common)].groupby("cls").ttc_s.mean().get(c, np.nan) for c in range(10))
             for k, d in (("nat", nat), ("by", by))}
        macros["OrderMatchedNatExpTTC"] = fmt(e["nat"], 0); macros["OrderMatchedByExpTTC"] = fmt(e["by"], 0)
        macros["OrderMatchedSaving"] = fmt(100 * (1 - e["by"] / e["nat"]), 0)
        macros["OrderMatchedSeeds"] = str(len(common))
    (TAB / "tradeoff.tex").write_text(
        "% generated by src/make_tables.py\n\\begin{table}[t]\\centering\\footnotesize\n"
        "\\caption{S3 design knobs: replay cap and slice order. TTC in s (mean over classes); expected TTC weighted by the "
        "assumed Zipf deletion distribution; speed-ups relative to S0's mean (E[TTC]: S0's own Zipf-weighted) retrain time.}\\label{tab:tradeoff}\n"
        "\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{@{}lrrrrrr@{}}\\toprule\n"
        "Cap, order & Seeds & Retain & TTC & vs S0 & E[TTC] & vs S0 \\\\\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\\end{tabular}\\end{table}\n")


def design_space(macros, s0_ttc):
    """S3 placement/shard-count/replay variants and SISA K=5 (cap 0.875 unless named); speed-ups vs S0 on shared seeds."""
    D = pd.read_csv(ROOT / "results" / "summary_deletions.csv")
    s0 = D[D.system == "S0"]
    for sid, cfg, key in (("S3cap875natK2bal", None, "DsBal"), ("S3cap875natK3sem", None, "DsKthree"),
                          ("S3cap875natK5sem", None, "DsKfive"), ("S3cap0nat", None, "DsNoReplay"),
                          ("S1", "K5R1random", "DsSisaKfive")):
        d = D[D.system == sid]
        if cfg is not None:
            d = d[d.cfg == cfg]
        if d.empty:
            continue
        sh = sorted(set(d.seed) & set(s0.seed))
        r = (s0[s0.seed.isin(sh)].groupby("deleted").ttc_s.mean() / d[d.seed.isin(sh)].groupby("deleted").ttc_s.mean()).dropna()
        macros[f"{key}Retain"] = fmt(d.retain_acc.mean(), 1, True); macros[f"{key}TTC"] = fmt(d.ttc_s.mean(), 0)
        macros[f"{key}Speedup"] = fmt(s0[s0.seed.isin(sh)].ttc_s.mean() / d.ttc_s.mean(), 2)
        macros[f"{key}WorstSpeedup"] = fmt(r.min(), 2); macros[f"{key}Seeds"] = str(d.seed.nunique())
    par = [json.loads(f.read_text())["deletion"]["ideal_parallel_seconds"]
           for f in (ROOT / "results" / "raw").glob("cifar10__S1__K5R1random__del-*.json") if "del-none" not in f.name]
    if par:
        macros["DsSisaKfiveParTTC"] = fmt(float(np.mean(par)), 0)


def mia_paired(macros):
    """S6 vs S0 membership signal, paired by (seed, deleted class)."""
    D = pd.read_csv(ROOT / "results" / "summary_deletions.csv")
    a = D[D.system == "S6"].set_index(["seed", "deleted"]).mia_auc
    b = D[D.system == "S0"].set_index(["seed", "deleted"]).mia_auc
    d = (a - b).dropna()
    if len(d):
        macros["SsixMiaAboveSzero"] = str(int((d > 0).sum())); macros["SsixMiaPairs"] = str(len(d))
        macros["SsixMiaPairedDiff"] = fmt(d.mean(), 3)


def streams(macros, s0_ttc):
    """Request streams: measured 5-request sequences (S3) and the model-based Poisson workload (src/workload.py)."""
    cum = []
    for f in sorted((ROOT / "results" / "raw").glob("cifar10__seqS3__*.json")):
        d = json.loads(f.read_text())
        cum.append(sum(s["deletion"]["ttc_seconds"] for s in d["steps"]))
    if cum:
        macros["SeqRuns"] = str(len(cum)); macros["SeqSthreeCum"] = fmt(np.mean(cum), 0)
        macros["SeqSthreeCumMin"] = fmt(min(cum), 0); macros["SeqSthreeCumMax"] = fmt(max(cum), 0)
        macros["SeqSzeroCum"] = fmt(5 * s0_ttc, 0); macros["SeqSpeedup"] = fmt(5 * s0_ttc / np.mean(cum), 2)
    last = [json.loads(f.read_text())["steps"][-1]["eval"]["arcane"]["retain_acc"]
            for f in sorted((ROOT / "results" / "raw").glob("cifar10__seqS5__*.json"))]
    if last:  # S5 after five requests: zero cost, accuracy over the 5 remaining classes
        macros["SeqSfiveRuns"] = str(len(last)); macros["SeqSfiveLastRetain"] = fmt(float(np.mean(last)), 1, True)
    W = [json.loads(f.read_text()) for f in sorted((ROOT / "results" / "raw").glob("cifar10__workload__poisson__*.json"))]
    if not W:
        return
    runs = pd.DataFrame([r for w in W for r in w["runs"]])
    g = runs.groupby(["system", "rate_per_h", "policy"])[["mean_latency_s", "p95_latency_s", "utilisation"]].mean()
    for sysn, tag in (("S0", "Zero"), ("S1", "One"), ("S3", "Three")):
        for rate, rk in ((1, "Low"), (8, "High")):
            for pol, pk in (("immediate", "Imm"), ("window 1800", "Win")):
                if (sysn, rate, pol) in g.index:
                    r = g.loc[(sysn, rate, pol)]
                    macros[f"Wl{tag}{rk}{pk}Mean"] = fmt(r.mean_latency_s, 0)
                    macros[f"Wl{tag}{rk}{pk}Ptile"] = fmt(r.p95_latency_s, 0)
                    macros[f"Wl{tag}{rk}{pk}Util"] = fmt(r.utilisation, 2)
    v = [(x["model_s"], x["measured_s"]) for w in W for x in w["s3_model_validation"]]
    macros["WlModelBias"] = fmt(100 * (np.mean([a for a, _ in v]) / np.mean([b for _, b in v]) - 1), 0)
    macros["WlSeeds"] = str(len(W))


def main():
    S.main()
    GEN.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
    G = pd.read_csv(ROOT / "results" / "summary_systems.csv")
    bench = {}
    bp = ROOT / "results" / "raw" / "bench__inference.json"
    if bp.exists():
        bench = json.loads(bp.read_text())["systems"]
    macros = {}
    rows, trace, ns = [], [], []
    s0 = G[(G.system == "S0") & (G.cfg == "resnet20mono")]
    s0_ttc = float(s0.ttc_s_mean.iloc[0]) if len(s0) else float("nan")
    s0_ret = float(s0.retain_acc_mean.iloc[0]) if len(s0) else float("nan")
    s0_auc = float(s0.mia_auc_mean.iloc[0]) if len(s0) else float("nan")
    for name, sid, cfg, exact in SYSTEMS:
        g = G[(G.system == sid) & (G.cfg == cfg)]
        if not len(g):
            continue
        g = g.iloc[0]; b = bench.get(BENCH_KEY[sid], {})
        tag = TAGS[sid]
        macros[f"{tag}Retain"] = fmt(g.retain_acc_mean, 1, True)  # same precision as the tables and the other Retain macros
        macros[f"{tag}RetainStd"] = fmt(g.retain_acc_std, 1, True)
        macros[f"{tag}TTC"] = fmt(g.ttc_s_mean, 0) if g.ttc_s_mean >= 10 else fmt(g.ttc_s_mean, 2)
        macros[f"{tag}Speedup"] = fmt(s0_ttc / g.ttc_s_mean, 2) if g.ttc_s_mean > 0 else "--"
        macros[f"{tag}MIA"] = fmt(g.mia_auc_mean, 3)
        macros[f"{tag}Pflop"] = fmt(g.train_pflop_mean, 2)
        if g.train_pflop_mean > 0 and len(s0):
            macros[f"{tag}FlopSpeedup"] = fmt(float(s0.train_pflop_mean.iloc[0]) / g.train_pflop_mean, 2)
        macros[f"{tag}N"] = str(int(g.n)); ns.append(int(g.n))
        store = base_store_mb(sid, cfg, b)
        approx0 = lambda v, d: "$\\approx$0" if v < 10 ** -d else fmt(v, d)  # S5: a deletion drops one model
        rows.append(f"{name} & {fmt(g.retain_acc_mean, 1, True)}$\\pm${fmt(g.retain_acc_std, 1, True)} & "
                    f"{fmt(g.forget_acc_mean, 1, True)} & {approx0(g.ttc_s_mean, 0)} & "
                    f"{approx0(g.train_pflop_mean, 2)} & {fmt(g.mia_auc_mean, 3)} & {fmt(g.agree_s0_mean, 1, True)} & "
                    f"{fmt(b.get('latency_b1_ms_median'), 1)} & {fmt(store, 1)} & {exact} \\\\")
        lat_ok = (b.get("latency_b1_ms_median", np.nan) <= 2 * bench.get("S0", {}).get("latency_b1_ms_median", np.nan)
                  and b.get("throughput_b1000_img_s", 0) >= 0.5 * bench.get("S0", {}).get("throughput_b1000_img_s", np.inf)) if b else None
        checks = {"R-ERASE": bool(g.audit_ok_mean == 1.0) if not math.isnan(g.audit_ok_mean) else None,
                  "R-FORGET": None if math.isnan(g.mia_auc_mean) else bool(g.forget_acc_mean == 0 and abs(g.mia_auc_mean - s0_auc) <= 0.05),
                  "R-UTIL": g.retain_acc_mean >= s0_ret - 0.03,
                  "R-TTC": "ref" if sid == "S0" else ttc_check(g, s0),
                  "R-STORE": None if store is None else bool(store <= 25),
                  "R-LAT": lat_ok}
        cell = lambda v: "--" if v is None else (v if isinstance(v, str) else ("pass" if v else "\\textbf{fail}"))
        trace.append(f"{name.split(' ')[0]} & " + " & ".join(cell(checks[k]) for k in checks) + " \\\\")
    bench5 = {}
    bp5 = ROOT / "results" / "raw" / "bench__inference__K5.json"
    if bp5.exists():
        bench5 = json.loads(bp5.read_text())["systems"]
    for name, sid, cfg, bkey in TRACE_EXTRA:  # trace-only rows: S3 operating points other than the default
        g = G[(G.system == sid) & (G.cfg == cfg)]
        if not len(g):
            continue
        g = g.iloc[0]
        b = bench.get("S3", {}) if bkey == "S3" else bench5.get("S3", {})
        lat_ok = (b.get("latency_b1_ms_median", np.nan) <= 2 * bench.get("S0", {}).get("latency_b1_ms_median", np.nan)
                  and b.get("throughput_b1000_img_s", 0) >= 0.5 * bench.get("S0", {}).get("throughput_b1000_img_s", np.inf)) if b else None
        f = ROOT / "results" / "raw" / f"cifar10__{sid}__{cfg}__del-none__s0.json"
        store = json.loads(f.read_text()).get("store_mb") if f.exists() else None
        checks = {"R-ERASE": bool(g.audit_ok_mean == 1.0) if not math.isnan(g.audit_ok_mean) else None,
                  "R-FORGET": None if math.isnan(g.mia_auc_mean) else bool(g.forget_acc_mean == 0 and abs(g.mia_auc_mean - s0_auc) <= 0.05),
                  "R-UTIL": g.retain_acc_mean >= s0_ret - 0.03, "R-TTC": ttc_check(g, s0),
                  "R-STORE": None if store is None else bool(store <= 25), "R-LAT": lat_ok}
        trace.append(f"{name} & " + " & ".join(cell(checks[k]) for k in checks) + " \\\\")
    macros["SzeroRetrainTTC"] = fmt(s0_ttc, 0)
    n_txt = (f"n\\,=\\,{ns[0]} deletions per row" if len(set(ns)) == 1 else
             "n per row: " + ", ".join(map(str, ns)))
    macros["SzeroRetain"] = fmt(s0_ret, 1, True)
    fp = ROOT / "results" / "raw" / "bench__flops.json"
    if fp.exists():
        f = json.loads(fp.read_text())["train_flops_per_sample"]
        macros["GateFlopShare"] = fmt(f["gate"] / f["specialist"], 2)
    nb = G[(G.system == "S5") & (G.cfg == "arcane_e50_m1_nobn")]
    if len(nb):
        macros["SfiveNobnRetain"] = fmt(float(nb.retain_acc_mean.iloc[0]), 1, True)
    g2, g3 = G[G.system == "S2-mspcap875nat"], G[G.system == "S3cap875nat"]
    if len(g2) and len(g3):
        macros["GateGain"] = fmt(float(g3.retain_acc_mean.iloc[0] - g2.retain_acc_mean.iloc[0]), 0, True)
    tradeoff(G, macros, s0_ttc)
    streams(macros, s0_ttc)
    mia_paired(macros)
    design_space(macros, s0_ttc)
    p1a(macros)
    exactness(macros)
    availability(macros)
    s0_budget(G, macros)
    stopping_rule(macros)
    seq_budget(macros)
    tight_deadline(macros)
    cifar100(macros)
    (GEN / "macros.tex").write_text("% generated by src/make_tables.py\n" +
                                    "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    (TAB / "main.tex").write_text(
        "% generated by src/make_tables.py\n\\begin{table*}[t]\\centering\\footnotesize\n"
        "\\caption{Class deletion on CIFAR-10: mean over deleted classes and seeds (" + n_txt + "). Retain/forget "
        "accuracy in \\%, TTC = time-to-compliance in s on the M5 Pro, FLOP = training FLOPs per deletion "
        "($10^{15}$, forward+backward, from samples processed per component type), MIA = attack AUC on deleted-class training images, agreement with S0 on retain images in \\%, latency = batch-1 inference in ms, store = checkpoints kept to serve requests in MB; $\\pm$ = std over the deletions (class and seed variance pooled). S2/S4 TTC and FLOPs are S3's measured specialist work without the gate retraining.}\\label{tab:main}\n"
        "\\begin{tabular}{@{}lrrrrrrrrl@{}}\\toprule\n"
        "System & Retain & Forget & TTC & FLOP & MIA & Agree & Lat. & Store & Exactness \\\\\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\\end{tabular}\\end{table*}\n")
    (TAB / "traceability.tex").write_text(
        "% generated by src/make_tables.py\n\\begin{table}[t]\\centering\\footnotesize\n"
        "\\caption{Requirement traceability: pass/fail per system (thresholds in Table~\\ref{tab:req}). TTC as "
        "pre-registered: wall-clock \\emph{and} samples $\\leq 0.5\\times$ S0. $^\\dagger$: passes if training FLOPs replace "
        "samples (post hoc; a gate sample costs \\GateFlopShare{} of a specialist sample).}\\label{tab:trace}\n"
        "\\setlength{\\tabcolsep}{2.5pt}\\begin{tabular}{@{}lcccccc@{}}\\toprule\n"
        "Sys. & ERASE & FORGET & UTIL & TTC & STORE & LAT \\\\\\midrule\n" + "\n".join(trace) +
        "\n\\bottomrule\\end{tabular}\\end{table}\n")
    print(f"wrote {len(macros)} macros, {len(rows)} table rows")


if __name__ == "__main__":
    main()
