"""MPS scratch references for S3 (statistical exactness, C3).

On MPS, kernels are not bit-reproducible, so exactness is shown as: the unlearned system is no further from a
from-scratch system than two from-scratch systems are from each other (the MPS noise floor).
For (seed, class c, repetition r) this builds S3 on D \\ D_c with an EMPTY store (never saw c) and records its
test predictions. It also reconstructs the unlearned system from the run_s3 lineage store (cached, seconds) to get
its predictions. Comparison is done in src/summarize.py: disagreement(unlearned, scratch_r) vs
disagreement(scratch_0, scratch_1).

Usage: .venv/bin/python -m src.scratch_ref --seed 0 --cls 5 --rep 0
"""
import argparse

from src import common as C
from src.system import ErasureSystem, Pool, Store, SystemConfig
from src.run_s3 import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cls", type=int, default=5)
    ap.add_argument("--rep", type=int, default=0)
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    pool = Pool(C.load_split("repo"))
    cfg = SystemConfig(seed=a.seed)
    name = C.CIFAR10_CLASSES[a.cls]
    eid = C.exp_id("cifar10", "S3scratch", f"K2sem_cap875_natural_rep{a.rep}", name, a.seed)
    if C.result_exists(eid):
        return
    # scratch: an empty, private store; the plan simply never contains c
    sc = ErasureSystem(cfg, pool, Store(C.CKPT_DIR / f"scratch_S3_seed{a.seed}_del{a.cls}_rep{a.rep}"), log=log)
    sc.deleted = [a.cls]
    rep = sc.build()
    out = {"config": cfg.to_dict(), "deleted": [a.cls], "rep": a.rep, "build": rep,
           "eval": evaluate(sc, pool, deleted=[a.cls]), "dependency_audit": sc.registry["components"]}
    # unlearned system for the same request, reconstructed from the run_s3 store (no training if run_s3 finished)
    un = ErasureSystem(cfg, pool, Store(C.CKPT_DIR / f"S3cap875nat_seed{a.seed}"), log=log)
    urep = un.delete([a.cls])
    out["unlearned_rebuild_slices_trained"] = urep["slices_trained"]
    out["unlearned_eval"] = evaluate(un, pool, deleted=[a.cls])
    C.write_result(eid, out)
    log(f"wrote {eid}")


if __name__ == "__main__":
    try:
        main()
    except C.PauseRequested as e:
        print("PAUSED:", e)
