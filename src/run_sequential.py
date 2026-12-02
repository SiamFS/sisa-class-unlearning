"""Sequential deletion workload (MUST): a stream of class-deletion requests c_1, c_2, ..., c_n processed one at a time.
S3 (gate retrained) and S5 (ARCANE) are run for real: after each request the system is rebuilt through its lineage
store and evaluated. S0 / S1 costs per step are modelled in src/summarize.py from their measured single deletions
(each of their steps is a full retrain on the remaining data), so they are not rerun here.

Request orders: --order k picks a seeded random permutation of the 10 classes (first --steps of it).
Usage: .venv/bin/python -m src.run_sequential --system S3 --seed 0 --order 0 [--steps 5]
"""
import argparse

import numpy as np

from src import common as C
from src.system import ErasureSystem, Pool, Store, SystemConfig, derive_seed, lineage_key
from src.run_s3 import evaluate
from src.arcane import Arcane


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="S3", choices=["S3", "S5"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--order", type=int, default=0)
    ap.add_argument("--steps", type=int, default=5)
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    seq = [int(c) for c in np.random.default_rng(derive_seed("request-order", a.order) % 2**32).permutation(10)[:a.steps]]
    eid = f"cifar10__seq{a.system}__order{a.order}_steps{a.steps}__del-{'-'.join(C.CIFAR10_CLASSES[c] for c in seq)}__s{a.seed}"
    if C.result_exists(eid):
        return
    pool = Pool(C.load_split("repo"))
    if a.system == "S3":
        # A deployment only holds the ORIGINAL system's components: seed a private store with exactly those, so that
        # later requests cannot hit components cached by other experiments (e.g. the single-deletion coverage run).
        import shutil
        cfg = SystemConfig(seed=a.seed)
        src = C.CKPT_DIR / f"S3cap875nat_seed{a.seed}"
        dst = C.CKPT_DIR / f"seq_S3_seed{a.seed}_order{a.order}"
        shutil.rmtree(dst, ignore_errors=True); dst.mkdir(parents=True)
        probe = ErasureSystem(cfg, pool, Store(src), log=log)
        keys = [probe._specialist_key(s, g[:j + 1]) for s, g in enumerate(probe.plan()) for j in range(len(g))]
        keys.append("gate-" + lineage_key("gate", cfg.seed, probe.plan()))
        for k in keys:
            shutil.copy(src / f"{k}.pt", dst / f"{k}.pt")
        sys_ = ErasureSystem(cfg, pool, Store(dst), log=log)
        rep0 = sys_.build(); assert rep0["slices_trained"] == 0 and not rep0["gate_trained"]
        modes = ("gate", "msp")
    else:
        sys_ = Arcane(pool, Store(C.CKPT_DIR / f"S5_seed{a.seed}"), a.seed, log=log)
        sys_.build(); modes = ("arcane", "cal")
    steps = []
    for i, c in enumerate(seq):
        rep = sys_.delete([c])
        deleted = seq[:i + 1]
        ev = evaluate(sys_, pool, deleted=deleted, modes=modes)
        for m in ev.values():
            m.pop("pred", None)
        steps.append({"step": i + 1, "request": c, "deleted": deleted, "deletion": rep, "eval": ev,
                      "dependency_audit": getattr(sys_, "registry", {}).get("components")})
        log(f"step {i+1}: delete {C.CIFAR10_CLASSES[c]} TTC {rep['ttc_seconds']:.1f}s "
            f"retain {ev[modes[0]]['retain_acc']:.4f}")
    C.write_result(eid, {"system": a.system, "seed": a.seed, "order": seq, "steps": steps})
    log(f"wrote {eid}")


if __name__ == "__main__":
    try:
        main()
    except C.PauseRequested as e:
        print("PAUSED:", e)
