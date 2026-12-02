"""P1A: parse the ORIGINAL code's logs (commit f8b5c9f run on the M5 Pro by scripts/p1a_repro.sh) into
results/raw/p1a__f8b5c9f__K<k>R<r>__del-<cls>__s0.json, and copy the logs to results/logs/.
Every number is read from the original pipeline's own printed output (regex), never typed by hand.
Usage: .venv/bin/python -m src.p1a_collect 2 5 dog [solo]
"""
import re
import shutil
import sys

from src import common as C


def grab(text, pattern, cast=float, last=True):
    m = re.findall(pattern, text)
    if not m:
        return None
    return cast(m[-1] if last else m[0])


def main(k, r, cls, tag=""):
    sfx = f"_{tag}" if tag else ""
    logs = {s: C.ROOT / "logs" / f"p1a_{k}x{r}{sfx}.{s}.log" for s in ("data", "train", "unlearn")}
    tr, un = logs["train"].read_text(), logs["unlearn"].read_text()
    out_dir = C.ROOT / "results" / "logs"; out_dir.mkdir(parents=True, exist_ok=True)
    for s, p in logs.items():
        shutil.copy(p, out_dir / p.name)
    dist = dict((n, int(v)) for n, v in re.findall(r"^\s+(\w+): (\d+) samples \(", un, flags=re.M))
    res = {
        "source": "original code, commit f8b5c9f (work/repro_f8b5c9f); patched device->mps, torch seed 0, K/R in config.py",
        "config": {"num_shards": k, "num_slices": r, "deleted": cls, "split": "paper 42k/6k/12k (original code)"},
        "before": {
            "system_acc": grab(tr, r"Final SISA System Accuracy: ([\d.]+)"),
            "gate_train_s_pure": grab(tr, r"Gating Network Training Time \(pure\): ([\d.]+)"),
            "base_train_s_pure": grab(tr, r"Base Model Training Time \(pure\): ([\d.]+)"),
            "base_train_s_with_eval": grab(tr, r"Base Model Training Time \(with eval\): ([\d.]+)"),
            "total_train_s": grab(tr, r"Total Training Time: ([\d.]+)"),
            "deleted_class_acc": grab(un, rf"Pre-unlearning '{cls}' accuracy: ([\d.]+)"),
        },
        "after": {
            "acc_all_test_incl_deleted": grab(un, r"SISA Overall Accuracy \(All Classes\): ([\d.]+)"),
            "n_classified_all": grab(un, r"accuracy\s+[\d.]+\s+(\d+)\n", int, last=False),
            "retain_acc": grab(un, r"Active Classes Overall Accuracy: ([\d.]+)"),
            "deleted_class_acc": grab(un, rf"Post-unlearning '{cls}' accuracy: ([\d.]+)"),
            "deleted_pred_distribution": dist,
            "retrain_s_pure": grab(un, r"Retraining Time \(pure\): ([\d.]+)"),
            "retrain_s_with_eval": grab(un, r"Retraining Time Only: ([\d.]+)"),
            "pure_unlearning_s": grab(un, r"Pure Unlearning Time: ([\d.]+)"),
            "total_process_s": grab(un, r"Total Process Time: ([\d.]+)"),
            "retrained_slice_models_saved": sorted(set(re.findall(r"Model saved: \S+/(shard_\d+/slice_\d+)_model", un))),
            "gate_retrained": "Skipping gating network retraining" not in un,
        },
        "logs": [f"results/logs/{p.name}" for p in logs.values()],
    }
    eid = f"p1a__f8b5c9f__K{k}R{r}{tag}__del-{cls}__s0"
    C.write_result(eid, res)
    print(eid, res["before"], res["after"])


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], *sys.argv[4:5])
