"""S3 coverage experiment (main system, gate retrained): build the system for one seed, then delete EVERY class
(each deletion independently, from the original system) and record verification + cost metrics.

Resumable and idempotent: specialist/gate checkpoints live in a persistent lineage store
(checkpoints/<variant>_seed<s>/), and every (seed, class) result is results/raw/<exp_id>.json.
A deletion rebuild reuses all stored components whose lineage excludes the class -> exact by construction
(bitwise proof: src/exactness_proof.py on CPU).

Usage: .venv/bin/python -m src.run_s3 --seed 0 [--replay-cap 0.875] [--slice-order natural|by_deletion_likelihood] [--classes all]
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from src import common as C
from src.system import ErasureSystem, Pool, Recipe, Store, SystemConfig


@torch.no_grad()
def evaluate(sys_, pool, deleted=(), modes=("gate", "msp", "cosine")):
    y = pool.test.y
    out = {}
    for mode in modes:
        p, P = sys_.predict(pool.test, mode)
        keep = ~torch.isin(y, torch.tensor(list(deleted), device=y.device)) if deleted else torch.ones_like(y, dtype=torch.bool)
        res = {"test_acc_all": (p == y).float().mean().item(), "retain_acc": (p[keep] == y[keep]).float().mean().item(),
               "per_class_acc": [(p[y == c] == c).float().mean().item() for c in range(C.NUM_CLASSES)],
               "pred": p.cpu().tolist()}  # test-set predictions: agreement with S0 / scratch references
        if mode == "gate":
            route = torch.cat([sys_.gate(xb).argmax(1) for xb, _ in pool.test.batches(1000, False, False)])
            shard_of = torch.tensor([next(s for s, g in enumerate(sys_.plan()) if c in g) if c not in deleted else -1
                                     for c in range(C.NUM_CLASSES)], device=y.device)
            res["routing_acc_retain"] = (route[keep] == shard_of[y[keep]]).float().mean().item()
        for c in deleted:
            m = y == c
            res[f"forget_acc_{c}"] = (p[m] == c).float().mean().item()
            res[f"forget_pred_hist_{c}"] = torch.bincount(p[m], minlength=C.NUM_CLASSES).tolist()
        out[mode] = res
    return out


@torch.no_grad()
def mia_scores(sys_, pool, c, n=1000):
    """Scores for a later MIA: max-probability of the deployed system on class-c TRAIN members vs TEST non-members."""
    g = torch.Generator().manual_seed(1234 + c)
    mem = pool.tr_idx[c][torch.randperm(len(pool.tr_idx[c]), generator=g)[:n].to(C.DEVICE)]
    non = torch.nonzero(pool.test.y == c).flatten()[:n]
    def score(data, ids):
        d = C.DeviceData.__new__(C.DeviceData); d.x, d.y, d.mean, d.std, d.device = data.x[ids], data.y[ids], data.mean, data.std, data.device
        _, P = sys_.predict(d, getattr(sys_, "default_mode", "gate")); return P.max(1).values.cpu().numpy().round(5).tolist()
    return {"members": score(pool.train, mem), "nonmembers": score(pool.test, non)}


def deletion_likelihood(kind="zipf"):
    """Assumed, known-in-advance class-deletion request distribution (ARCANE's 'erasure probability'): Zipf(1) over a
    fixed seeded ranking of the classes. The SAME distribution weights the expected TTC of both slice orders."""
    from src.system import derive_seed
    assert C.NUM_CLASSES == 10, "deletion-likelihood order is defined for CIFAR-10 only"
    rank = np.random.default_rng(derive_seed("deletion-likelihood", kind) % 2**32).permutation(10)
    w = 1.0 / (np.arange(C.NUM_CLASSES) + 1.0)
    return {int(c): float(w[i] / w.sum()) for i, c in enumerate(rank)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replay-cap", type=float, default=0.875)
    ap.add_argument("--slice-order", default="natural")
    ap.add_argument("--classes", default="all")
    ap.add_argument("--retrain-gate", type=int, default=1)
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--placement", default="semantic", choices=["semantic", "balanced"])
    ap.add_argument("--patience", type=int, default=10, help="early-stopping patience of specialists and gate")
    ap.add_argument("--likelihood", default="zipf", help="deletion-request distribution for --slice-order by_deletion_likelihood")
    a = ap.parse_args()
    lik = deletion_likelihood(a.likelihood) if a.slice_order == "by_deletion_likelihood" else None
    variant = f"S3cap{int(a.replay_cap*1000)}{a.slice_order[:3]}" if a.retrain_gate else f"S4cap{int(a.replay_cap*1000)}"
    if a.shards != 2 or a.placement != "semantic":  # design-space variants (default ids unchanged)
        variant += f"K{a.shards}{a.placement[:3]}"
    if a.patience != 10:  # stopping-rule variant (self-review O1)
        variant += f"p{a.patience}"
    cfg = SystemConfig(seed=a.seed, replay_cap=a.replay_cap, slice_order=a.slice_order, retrain_gate=bool(a.retrain_gate),
                       deletion_likelihood=lik, num_shards=a.shards, placement=a.placement,
                       specialist=Recipe(patience=a.patience), gate=Recipe(batch_size=128, patience=a.patience))
    pool = Pool(C.load_split("repo"))
    store = Store(C.ROOT / "checkpoints" / f"{C.DS_TAG}{variant.replace('S4', 'S3') + ('' if a.retrain_gate else a.slice_order[:3])}_seed{a.seed}")  # S4 reuses the S3 store
    cfgname = f"K{a.shards}{a.placement[:3]}_cap{int(a.replay_cap*1000)}_{a.slice_order}" + (f"_p{a.patience}" if a.patience != 10 else "")
    log = lambda s: print(s, flush=True)

    base_id = C.exp_id(C.DATASET, variant, cfgname, None, a.seed)
    original = ErasureSystem(cfg, pool, store, log=log)
    rep0 = original.build()
    if not C.result_exists(base_id):
        C.write_result(base_id, {"config": cfg.to_dict(), "plan": original.full_plan, "build": rep0,
                                 "eval": evaluate(original, pool), "store_mb": store.size_mb(),
                                 "params": {k: C.count_params(m) for k, m in original.components().items()}})
        log(f"wrote {base_id}")
    classes = range(C.NUM_CLASSES) if a.classes == "all" else [int(c) for c in a.classes.split(",")]
    for c in classes:
        eid = C.exp_id(C.DATASET, variant, cfgname, C.CLASSES[c], a.seed)
        if C.result_exists(eid):
            continue
        s = ErasureSystem(cfg, pool, store, log=log)
        if not a.retrain_gate:
            s.gate = original.gate; s.gate_lineage = original.gate_lineage
        rep = s.delete([c])
        C.write_result(eid, {"config": cfg.to_dict(), "deleted": [c], "plan_after": s.plan(), "deletion": rep,
                             "eval": evaluate(s, pool, deleted=[c]), "mia_scores": mia_scores(s, pool, c),
                             "dependency_audit": s.registry["components"], "store_mb": store.size_mb()})
        log(f"wrote {eid}: TTC {rep['ttc_seconds']:.0f}s, trained {rep['slices_trained']} reused {rep['slices_reused']}")


if __name__ == "__main__":
    try:
        main()
    except C.PauseRequested as e:
        print("PAUSED:", e)
