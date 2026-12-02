"""Backfill test-set predictions into S3/S4 deletion results written before predictions were saved (seed 0 run).
Rebuilds each deleted system from the lineage store (cached, no training) and adds eval[mode]['pred'].
Accuracies are recomputed and must match the stored ones (assertion), so nothing else changes.
Usage: .venv/bin/python -m src.backfill_preds --seed 0
"""
import argparse
import json

from src import common as C
from src.system import ErasureSystem, Pool, Store, SystemConfig
from src.run_s3 import evaluate


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    pool = Pool(C.load_split("repo")); store = Store(C.CKPT_DIR / f"S3cap875nat_seed{a.seed}")
    for c in range(10):
        p = C.result_path(C.exp_id("cifar10", "S3cap875nat", "K2sem_cap875_natural", C.CIFAR10_CLASSES[c], a.seed))
        d = json.loads(p.read_text())
        if "pred" in d["eval"]["gate"]:
            continue
        s = ErasureSystem(SystemConfig(seed=a.seed), pool, store)
        rep = s.delete([c]); assert rep["slices_trained"] == 0 and not rep["gate_trained"]
        ev = evaluate(s, pool, deleted=[c])
        for m in ev:
            assert abs(ev[m]["retain_acc"] - d["eval"][m]["retain_acc"]) < 2e-3, (c, m)
            d["eval"][m]["pred"] = ev[m]["pred"]
        d["backfilled_pred"] = True
        p.write_text(json.dumps(d, indent=2)); print("backfilled", p.name, flush=True)


if __name__ == "__main__":
    main()
