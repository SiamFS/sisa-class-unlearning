"""Paper figures (figs/*.pdf) from results/summary_*.csv and results/raw. Single IEEE column (3.5 in).
Fixed categorical order per system (validated palette; contrast relief = direct labels + distinct markers, so
the figures stay readable in grayscale print).
Usage: .venv/bin/python -m src.plots
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "figs"; RES = ROOT / "results"
SYS = {  # summary id -> (label, colour, marker); colour follows the system, never its rank
    "S0": ("S0", "#2a78d6", "o"), "S1": ("S1", "#eb6834", "s"), "S2-mspcap875nat": ("S2", "#1baf7a", "^"),
    "S3cap875nat": ("S3", "#eda100", "D"), "S4cap875": ("S4", "#e87ba4", "v"), "S5": ("S5", "#008300", "P"),
    "S6": ("S6", "#6250d6", "X")}
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.5, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42, "lines.linewidth": 1.4})


def save(fig, name):
    FIGS.mkdir(exist_ok=True); fig.tight_layout(pad=0.3); fig.savefig(FIGS / f"{name}.pdf"); plt.close(fig)
    print("wrote figs/" + name + ".pdf")


def pareto(G):
    """Retain accuracy vs TTC, linear zoom on the competitive region; systems far outside it are listed in a note."""
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ylo, xhi, off = 69.0, 650.0, []
    pts = {}
    for sid, (lab, col, mk) in SYS.items():
        g = G[G.system == sid]
        if sid in ("S1", "S5"):  # main configs only; design-space variants share the system id
            g = g[g.cfg.isin(["K2R1random", "arcane_e50_m1"])]
        if g.empty:
            continue
        g = g.iloc[0]; x, y = g.ttc_s_mean, 100 * g.retain_acc_mean
        if y < ylo:
            off.append(f"{lab}: {y:.1f}%, {x:.0f} s"); continue
        pts[lab] = (x, y)
        ax.errorbar(x, y, yerr=100 * (g.retain_acc_std if g.n > 1 else 0), fmt=mk, color=col, ms=6, mec="white",
                    mew=0.8, elinewidth=0.8, capsize=1.5, zorder=3)
    offs = {"S0": (4, 4), "S1": (4, -10), "S3": (5, 2), "S4": (-6, 8)}
    for lab, (x, y) in pts.items():
        ax.annotate(lab, (x, y), xytext=offs.get(lab, (4, 3)), textcoords="offset points", color=INK, fontsize=6.5)
    cap = G[G.system.str.match(r"^S3cap\d+nat$")].copy()
    if len(cap) > 1:
        cap["c"] = cap.system.str.extract(r"cap(\d+)").astype(int); cap = cap.sort_values("c")
        for _, r in cap[100 * cap.retain_acc_mean < ylo].iterrows():  # e.g. cap 0 (no replay) collapses
            off.append(f"S3 cap {r.c/1000:g}: {100 * r.retain_acc_mean:.1f}%, {r.ttc_s_mean:.0f} s")
        cap = cap[100 * cap.retain_acc_mean >= ylo]
        ax.plot(cap.ttc_s_mean, 100 * cap.retain_acc_mean, color="#eda100", lw=0.9, ls="--", marker="D", ms=3.5, zorder=2)
        for _, r in cap.iterrows():
            if r.c != 875:
                ax.annotate(f"S3, cap {r.c/1000:g}", (r.ttc_s_mean, 100 * r.retain_acc_mean), xytext=(4, -9),
                            textcoords="offset points", color=INK2, fontsize=6)
    # shard-count sweep at cap 0.875 (K=2 is the main S3 point); dotted so it reads apart from the cap line in print
    ks = [(2, G[G.system == "S3cap875nat"])] + [(k, G[G.system == f"S3cap875natK{k}sem"]) for k in (3, 5)]
    ks = [(k, g.iloc[0]) for k, g in ks if len(g)]
    if len(ks) > 1:
        ax.plot([g.ttc_s_mean for _, g in ks], [100 * g.retain_acc_mean for _, g in ks], color="#eda100", lw=0.9,
                ls=":", marker="s", ms=3.5, mfc="white", zorder=2)
        for k, g in ks[1:]:
            ax.annotate(f"S3, K={k}" + ("" if g.n >= 30 else f" (n={int(g.n)})"), (g.ttc_s_mean, 100 * g.retain_acc_mean),
                        xytext=(14, -17) if k == 3 else (4, 3), ha="left",
                        textcoords="offset points", color=INK2, fontsize=6)
    # S0 stopped at an epoch budget (src.s0_budget; self-review O1): the monolith's own accuracy-vs-time curve
    bud = []
    for f in sorted((ROOT / "results" / "raw").glob("cifar10__S0budget__resnet20mono_plateau_trunc_*.json")):
        bud += [(p["epochs"], p["ttc_seconds"], p["retain_acc"]) for p in json.loads(f.read_text())["points"]]
    if bud:
        B = pd.DataFrame(bud, columns=["E", "ttc", "ret"]).groupby("E").mean().reset_index()
        ax.plot(B.ttc, 100 * B.ret, color=SYS["S0"][1], lw=0.9, ls="-", marker="o", ms=2.2, zorder=2)
        r = B.iloc[(B.ttc - 245).abs().argmin()]
        ax.annotate("S0 stopped early", (r.ttc, 100 * r.ret), xytext=(-2, 5), ha="right", textcoords="offset points",
                    color=INK2, fontsize=6)
    p3 = G[G.system == "S3cap875natK5semp3"]  # F54: K=5 with patience 3, the tight-deadline point
    if len(p3):
        g = p3.iloc[0]
        ax.plot(g.ttc_s_mean, 100 * g.retain_acc_mean, marker="D", ms=3.5, mfc="white", mec="#eda100", ls="", zorder=3)
        ax.annotate("S3, K=5, patience 3", (g.ttc_s_mean, 100 * g.retain_acc_mean), xytext=(5, -3), textcoords="offset points",
                    color=INK2, fontsize=6)
    ax.set_xlim(0, xhi); ax.set_ylim(ylo, 92)
    ax.set_xlabel("Time-to-compliance per class deletion (s)"); ax.set_ylabel("Retain accuracy (%)")
    if off:
        ax.text(0.98, 0.04, "below axis: " + "; ".join(off), transform=ax.transAxes, ha="right", va="bottom",
                fontsize=5.8, color=INK2)
    save(fig, "pareto")


def per_class(D):
    d = D[D.system.isin(["S0", "S3cap875nat", "S1"])]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    order = ["S0", "S1", "S3cap875nat"]; w = 0.27
    for i, sid in enumerate([s for s in order if s in set(d.system)]):
        m = d[d.system == sid].groupby("cls").ttc_s.agg(["mean", "std"]).reindex(range(10))
        lab, col, _ = SYS[sid]
        ax.bar(np.arange(10) + (i - 1) * w, m["mean"], w * 0.92, yerr=m["std"].fillna(0), color=col, label=lab,
               error_kw={"elinewidth": 0.6, "capsize": 1})
    ax.set_xticks(range(10)); ax.set_xticklabels(["plane", "auto", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"], rotation=0)
    ax.set_ylabel("TTC (s)"); ax.legend(frameon=False, ncol=3, loc="upper left"); ax.grid(axis="x", visible=False)
    save(fig, "per_class_ttc")


def sequential():
    rows = []
    for f in glob.glob(str(RES / "raw" / "cifar10__seq*.json")):
        d = json.loads(Path(f).read_text())
        mode = "gate" if d["system"] == "S3" else "arcane"
        cum = 0.0
        for st in d["steps"]:
            cum += st["deletion"]["ttc_seconds"]
            rows.append({"system": d["system"], "step": st["step"], "retain": 100 * st["eval"][mode]["retain_acc"], "cum": cum})
    if not rows:
        return
    df = pd.DataFrame(rows).groupby(["system", "step"]).agg(["mean", "std"]).reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.7))
    for sysn, sid in (("S3", "S3cap875nat"), ("S5", "S5")):
        s = df[df.system == sysn]
        if s.empty:
            continue
        lab, col, mk = SYS[sid]
        axs[0].errorbar(s.step, s[("retain", "mean")], yerr=s[("retain", "std")].fillna(0), color=col, marker=mk, ms=4, label=lab, capsize=1)
        axs[1].plot(s.step, s[("cum", "mean")] / 60, color=col, marker=mk, ms=4, label=lab)
    axs[0].set_xlabel("Requests processed"); axs[0].set_ylabel("Retain accuracy (%)")
    axs[1].set_xlabel("Requests processed"); axs[1].set_ylabel("Cumulative TTC (min)")
    s0 = pd.read_csv(RES / "summary_deletions.csv")
    s0 = s0[s0.system == "S0"].ttc_s.mean()
    if not np.isnan(s0):
        steps = np.arange(1, 6)
        axs[1].plot(steps, steps * s0 / 60, color=SYS["S0"][1], ls="--", marker=SYS["S0"][2], ms=3.5,
                    label="S0 (modelled)")
    axs[0].legend(frameon=False); axs[1].legend(frameon=False, fontsize=6)
    save(fig, "sequential")


def inference(G):
    bp = RES / "raw" / "bench__inference.json"
    if not bp.exists():
        return
    b = json.loads(bp.read_text())["systems"]
    keys = [k for k in ("S0", "S1", "S2", "S3", "S5") if k in b]
    sid = {"S0": "S0", "S1": "S1", "S2": "S2-mspcap875nat", "S3": "S3cap875nat", "S5": "S5"}
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.6))
    for i, k in enumerate(keys):
        col = SYS[sid[k]][1]
        axs[0].bar(i, b[k]["latency_b1_ms_median"], 0.7, color=col)
        axs[1].bar(i, b[k]["model_mb"], 0.7, color=col)
    for ax, yl in zip(axs, ("Batch-1 latency (ms)", "Deployed models (MB)")):
        ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys); ax.set_ylabel(yl); ax.grid(axis="x", visible=False)
    save(fig, "inference_storage")


def main():
    G = pd.read_csv(RES / "summary_systems.csv"); D = pd.read_csv(RES / "summary_deletions.csv")
    pareto(G); per_class(D); sequential(); inference(G)


if __name__ == "__main__":
    main()
