"""Redraws Figures 3-5 of the paper (needs only: pip install matplotlib numpy).

    python3 make_figures.py

Writes, next to this script:
  <name>.pdf  used by main.tex (\\includegraphics{figures/<name>.pdf})
  <name>.svg  same figure with editable text (Inkscape, Illustrator, Figma)
  <name>.png  300-dpi preview (slides, documents)

Fig. 3 = original_audit, Fig. 4 = per_class_ttc, Fig. 5 = pareto.
DATA holds the measured numbers behind each figure (from the paper's results/raw, same values as the tables in
main.tex). Change wording, colours, sizes or label positions in the functions below; figure width 3.5 in = one
IEEE column. Keep the numbers as they are unless the experiments change.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------------------------- data
# ttc_s = time-to-compliance in seconds, retain_pct = retain accuracy in %, std_pct = std over deletions.
DATA = {
    "pareto": {
        "systems": [
            {"label": "S0", "ttc_s": 541.42, "retain_pct": 90.371, "std_pct": 0.887},
            {"label": "S1", "ttc_s": 565.31, "retain_pct": 89.354, "std_pct": 0.907},
            {"label": "S2", "ttc_s": 284.46, "retain_pct": 68.401, "std_pct": 4.273},
            {"label": "S3", "ttc_s": 326.25, "retain_pct": 86.003, "std_pct": 0.977},
            {"label": "S4", "ttc_s": 284.46, "retain_pct": 85.91, "std_pct": 0.971},
            {"label": "S5", "ttc_s": 0.0, "retain_pct": 14.029, "std_pct": 0.667},
            {"label": "S6", "ttc_s": 46.03, "retain_pct": 90.439, "std_pct": 0.903},
        ],
        "s3_cap_sweep": [
            {"cap": 0.0, "ttc_s": 65.64, "retain_pct": 20.988},
            {"cap": 0.3, "ttc_s": 177.73, "retain_pct": 82.98},
            {"cap": 0.5, "ttc_s": 222.8, "retain_pct": 85.255},
            {"cap": 0.875, "ttc_s": 326.25, "retain_pct": 86.003},
        ],
        "s3_shard_sweep": [
            {"K": 2, "ttc_s": 326.25, "retain_pct": 86.003, "n": 30},
            {"K": 3, "ttc_s": 303.85, "retain_pct": 85.163, "n": 30},
            {"K": 5, "ttc_s": 61.12, "retain_pct": 77.451, "n": 30},
        ],
        "s0_stopped_early": [
            {"epochs": 1, "ttc_s": 9.6, "retain_pct": 56.541},
            {"epochs": 2, "ttc_s": 19.12, "retain_pct": 65.741},
            {"epochs": 3, "ttc_s": 28.53, "retain_pct": 70.788},
            {"epochs": 4, "ttc_s": 38.01, "retain_pct": 75.307},
            {"epochs": 5, "ttc_s": 49.87, "retain_pct": 77.471},
            {"epochs": 7, "ttc_s": 69.72, "retain_pct": 80.253},
            {"epochs": 10, "ttc_s": 99.51, "retain_pct": 82.906},
            {"epochs": 15, "ttc_s": 149.16, "retain_pct": 85.71},
            {"epochs": 20, "ttc_s": 198.81, "retain_pct": 86.972},
            {"epochs": 24, "ttc_s": 238.55, "retain_pct": 87.902},
            {"epochs": 30, "ttc_s": 298.17, "retain_pct": 88.783},
            {"epochs": 35, "ttc_s": 347.86, "retain_pct": 89.605},
        ],
        "s3_k5_patience3": {"ttc_s": 28.69, "retain_pct": 73.855},
    },
    "per_class_ttc": {
        "S0": {   # class: [mean, std] in seconds, over 3 seeds
            "plane": [528.04, 165.26],
            "auto": [557.33, 44.33],
            "bird": [545.25, 137.7],
            "cat": [533.01, 49.72],
            "deer": [517.68, 80.36],
            "dog": [583.39, 95.28],
            "frog": [461.47, 38.21],
            "horse": [555.39, 103.96],
            "ship": [508.76, 64.55],
            "truck": [623.86, 66.55],
        },
        "S1": {   # class: [mean, std] in seconds, over 3 seeds
            "plane": [612.03, 84.84],
            "auto": [595.53, 27.28],
            "bird": [569.68, 24.83],
            "cat": [552.71, 65.78],
            "deer": [573.28, 63.21],
            "dog": [631.68, 56.69],
            "frog": [576.56, 91.81],
            "horse": [581.05, 42.49],
            "ship": [579.15, 70.84],
            "truck": [610.05, 50.33],
        },
        "S3": {   # class: [mean, std] in seconds, over 3 seeds
            "plane": [286.8, 73.77],
            "auto": [267.47, 30.51],
            "bird": [637.26, 66.88],
            "cat": [610.19, 13.07],
            "deer": [566.28, 60.12],
            "dog": [389.41, 37.21],
            "frog": [269.85, 52.4],
            "horse": [38.57, 6.15],
            "ship": [158.53, 31.18],
            "truck": [38.1, 4.44],
        },
    },
    "original_audit": {
        "full_retrain_s": 106.245,
        "slice_retrain_s": 18.49,
        "gate_retrain_s": 30.09,
        "slices_retrained": 2,
        "stale_gate_pct": [78.667, 0.0, 73.454],
        "retrained_gate_pct": [84.0, 0.0, 75.065],
    },
}

# ----------------------------------------------------------------------------------------------- style
# One colour and marker per system, the same in every figure.
STYLE = {"S0": ("#2a78d6", "o"), "S1": ("#eb6834", "s"), "S2": ("#1baf7a", "^"), "S3": ("#eda100", "D"),
         "S4": ("#e87ba4", "v"), "S5": ("#008300", "P"), "S6": ("#6250d6", "X")}
INK, INK2 = "#0b0b0b", "#52514e"   # text, secondary text
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.5, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                     "lines.linewidth": 1.4})


def save(fig, name):
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300 if ext == "png" else "figure")
    plt.close(fig)
    print(f"wrote {name}.pdf / .svg / .png")


def original_audit():
    """Fig. 3: original system, deleting 'dog'. (a) what the claimed speed-up divided by; (b) stale vs retrained gate."""
    d = DATA["original_audit"]
    full, sl, gt, n = d["full_retrain_s"], d["slice_retrain_s"], d["gate_retrain_s"], d["slices_retrained"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.3), gridspec_kw={"width_ratios": [1.15, 1]})
    a.barh(2, full, 0.6, color=STYLE["S0"][0])
    a.barh(1, sl, 0.6, color=STYLE["S3"][0]); a.barh(1, gt, 0.6, left=sl, color=STYLE["S4"][0])
    a.barh(0, sl / n, 0.6, color=STYLE["S3"][0], hatch="////", edgecolor="white", lw=0)
    a.annotate("slices", (sl / 2, 1), ha="center", va="center", fontsize=5.8, color=INK)
    a.annotate("gate", (sl + gt / 2, 1), ha="center", va="center", fontsize=5.8, color=INK)
    a.annotate(f"{full / (sl + gt):.1f}$\\times$", (sl + gt, 1), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6.5)
    a.annotate(f"{full / (sl / n):.1f}$\\times$ claimed", (sl / n, 0), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6.5)
    a.set_yticks([0, 1, 2]); a.set_yticklabels(["per slice\n(original)", "end to end", "full retrain"])
    a.set_xlabel("Seconds to delete one class"); a.grid(axis="y", visible=False); a.set_title("(a) cost accounting", fontsize=6.5)
    labels = ["class to\nold shard", "forget\nacc.", "retain\nacc."]
    x = np.arange(len(labels)); w = 0.38
    for off, v, lab, col in ((-w / 2, d["stale_gate_pct"], "stale gate", STYLE["S4"][0]),
                             (w / 2, d["retrained_gate_pct"], "retrained", STYLE["S3"][0])):
        b.bar(x + off, v, w * 0.95, color=col, label=lab)
        for xi, vi in zip(x + off, v):
            b.annotate(f"{vi:.0f}", (xi, vi), xytext=(0, 1), textcoords="offset points", ha="center", fontsize=5.5, color=INK2)
    b.set_xticks(x); b.set_xticklabels(labels); b.set_ylim(0, 128); b.set_yticks([0, 25, 50, 75, 100]); b.set_ylabel("%")
    b.grid(axis="x", visible=False); b.legend(frameon=False, fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, 1.0), handlelength=1)
    b.set_title("(b) behavioural tests", fontsize=6.5)
    save(fig, "original_audit")


def per_class_ttc():
    """Fig. 4: TTC per deleted class, classes in S3's slice order (vehicle shard, then animal shard)."""
    d = DATA["per_class_ttc"]
    order = ["plane", "auto", "ship", "truck", "bird", "cat", "deer", "dog", "frog", "horse"]
    xs = np.array([0, 1, 2, 3, 4.6, 5.6, 6.6, 7.6, 8.6, 9.6])   # gap between the two shards
    fig, ax = plt.subplots(figsize=(3.5, 1.6))
    w = 0.27
    for i, sysn in enumerate(["S0", "S1", "S3"]):
        mean = [d[sysn][c][0] for c in order]; std = [d[sysn][c][1] for c in order]
        ax.bar(xs + (i - 1) * w, mean, w * 0.92, yerr=std, color=STYLE[sysn][0], label=sysn,
               error_kw={"elinewidth": 0.6, "capsize": 1})
    ax.axvline(3.8, color=INK2, lw=0.6, ls=":")
    for xc, t in ((1.5, "vehicle shard, slice 1$\\rightarrow$4"), (7.1, "animal shard, slice 1$\\rightarrow$6")):
        ax.text(xc, -0.21, t, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6, color=INK2)
    ax.set_xticks(xs); ax.set_xticklabels(order, rotation=0)
    ax.set_ylabel("TTC (s)"); ax.legend(frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(1, 1.12)); ax.grid(axis="x", visible=False)
    save(fig, "per_class_ttc")


def pareto():
    """Fig. 5: retain accuracy vs time-to-compliance; points below the y-axis range are listed in a note."""
    d = DATA["pareto"]
    fig, ax = plt.subplots(figsize=(3.5, 2.15))
    ylo, xhi, below = 69.0, 650.0, []
    pts = {}
    for s in d["systems"]:
        lab, x, y = s["label"], s["ttc_s"], s["retain_pct"]
        if y < ylo:
            below.append(f"{lab}: {y:.1f}%, {x:.0f} s"); continue
        pts[lab] = (x, y)
        col, mk = STYLE[lab]
        ax.errorbar(x, y, yerr=s["std_pct"], fmt=mk, color=col, ms=6, mec="white", mew=0.8, elinewidth=0.8,
                    capsize=1.5, zorder=3)
    label_offset = {"S0": (4, 4), "S1": (4, -10), "S3": (5, 2), "S4": (-6, 8)}   # in points; others (4, 3)
    for lab, (x, y) in pts.items():
        ax.annotate(lab, (x, y), xytext=label_offset.get(lab, (4, 3)), textcoords="offset points", color=INK, fontsize=6.5)
    # S3 replay-cap sweep (dashed)
    cap = [c for c in d["s3_cap_sweep"] if c["retain_pct"] >= ylo]
    below += [f"S3 cap {c['cap']:g}: {c['retain_pct']:.1f}%, {c['ttc_s']:.0f} s" for c in d["s3_cap_sweep"] if c["retain_pct"] < ylo]
    ax.plot([c["ttc_s"] for c in cap], [c["retain_pct"] for c in cap], color=STYLE["S3"][0], lw=0.9, ls="--",
            marker="D", ms=3.5, zorder=2)
    for c in cap:
        if c["cap"] != 0.875:
            ax.annotate(f"S3, cap {c['cap']:g}", (c["ttc_s"], c["retain_pct"]), xytext=(4, -9), textcoords="offset points",
                        color=INK2, fontsize=6)
    # S3 shard-count sweep at cap 0.875 (dotted); K=2 is the main S3 point
    ks = d["s3_shard_sweep"]
    ax.plot([k["ttc_s"] for k in ks], [k["retain_pct"] for k in ks], color=STYLE["S3"][0], lw=0.9, ls=":", marker="s",
            ms=3.5, mfc="white", zorder=2)
    for k in ks[1:]:
        ax.annotate(f"S3, K={k['K']}" + ("" if k["n"] >= 30 else f" (n={k['n']})"), (k["ttc_s"], k["retain_pct"]),
                    xytext=(14, -17) if k["K"] == 3 else (4, 3), ha="left", textcoords="offset points", color=INK2, fontsize=6)
    # S0 retrain stopped after a fixed number of epochs (solid)
    b = d["s0_stopped_early"]
    ax.plot([p["ttc_s"] for p in b], [p["retain_pct"] for p in b], color=STYLE["S0"][0], lw=0.9, ls="-", marker="o", ms=2.2, zorder=2)
    p = min(b, key=lambda p: abs(p["ttc_s"] - 245))
    ax.annotate("S0 stopped early", (p["ttc_s"], p["retain_pct"]), xytext=(-2, 5), ha="right", textcoords="offset points",
                color=INK2, fontsize=6)
    # S3 with K=5 and patience 3 (open diamond)
    p3 = d["s3_k5_patience3"]
    ax.plot(p3["ttc_s"], p3["retain_pct"], marker="D", ms=3.5, mfc="white", mec=STYLE["S3"][0], ls="", zorder=3)
    ax.annotate("S3, K=5, patience 3", (p3["ttc_s"], p3["retain_pct"]), xytext=(5, -3), textcoords="offset points",
                color=INK2, fontsize=6)
    ax.set_xlim(0, xhi); ax.set_ylim(ylo, 92)
    ax.set_xlabel("Time-to-compliance per class deletion (s)"); ax.set_ylabel("Retain accuracy (%)")
    if below:
        ax.text(0.98, 0.04, "below axis: " + "; ".join(below), transform=ax.transAxes, ha="right", va="bottom",
                fontsize=5.8, color=INK2)
    save(fig, "pareto")


if __name__ == "__main__":
    original_audit()
    per_class_ttc()
    pareto()
