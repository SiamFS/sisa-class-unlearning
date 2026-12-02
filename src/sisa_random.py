"""S1: SISA with RANDOM placement (Bourtoule et al., 2021) on the same ResNet-20 trunk, cosine head and recipe.

K shards, each a seeded random 1/K of the training set (assignment fixed before training, independent of labels);
one ResNet-20 per shard; aggregation = mean of the shards' softmax outputs (label space of the remaining classes).
Whole-class deletion: every shard holds samples of class c, so every shard is retrained without c.
Slices: R = 1. Under random placement every slice of every shard contains class c, so slice checkpoints give no
saving for a class-level request (retraining restarts at slice 0) and R > 1 only adds training cost; R = 1 is
SISA's most favourable setting for this workload (DECISIONS.md, 25 Nov).
Components are lineage-keyed (seed, K, shard, remaining classes) in a content-addressed store, as in src/system.py,
so the deletion rebuild equals a from-scratch build on D \\ D_c (exact).

Usage: .venv/bin/python -m src.sisa_random --seed 0 [--shards 2] [--classes all]
"""
import argparse
import time

import torch
import torch.nn.functional as F

from src import common as C
from src.system import Pool, Recipe, Specialist, Store, _fit, derive_seed, lineage_key
from src.run_s3 import evaluate, mia_scores


def shard_ids(pool: Pool, seed: int, k: int):
    """Random, label-independent shard assignment of every training sample (fixed before any training)."""
    g = torch.Generator().manual_seed(derive_seed(seed, "sisa-random-shards", k))
    perm = torch.randperm(len(pool.train), generator=g).to(C.DEVICE)
    return [perm[s::k] for s in range(k)]


def train_shard(pool: Pool, ids, classes, seed: int, k: int, s: int, r: Recipe, log):
    key = derive_seed(seed, "sisa-random", k, s, sorted(classes))
    model = Specialist(seed, 100 + s).to(C.DEVICE)
    for c in sorted(classes):
        model.head.add_class(c, seed)
    lut = torch.full((10,), -1, dtype=torch.long, device=C.DEVICE)
    for i, c in enumerate(model.head.order):
        lut[c] = i
    va = torch.cat([pool.va_idx[c] for c in sorted(classes)])

    def batches(ep):
        g = torch.Generator().manual_seed(derive_seed(key, "order", ep))
        perm = ids[torch.randperm(len(ids), generator=g).to(ids.device)]
        for i in range(0, len(perm), r.batch_size):
            b = perm[i:i + r.batch_size]
            xb = pool.norm(pool.train, b)
            yield (C.augment_crop_flip(xb) if r.augment else xb), lut[pool.train.y[b]]

    @torch.no_grad()
    def val():
        model.eval(); ok = 0
        for i in range(0, len(va), 1000):
            b = va[i:i + 1000]; ok += (model(pool.norm(pool.val, b)).argmax(1) == lut[pool.val.y[b]]).sum().item()
        return ok / len(va)

    return _fit(model, model.parameters(), batches, val, r, key, log)


class SISARandom:
    default_mode = "mean"

    def __init__(self, pool, store, seed=0, k=2, recipe=None, log=print):
        self.pool, self.store, self.seed, self.k, self.r, self.log = pool, store, seed, k, recipe or Recipe(), log
        self.shards = shard_ids(pool, seed, k)
        self.deleted, self.models = [], []

    def classes(self):
        return [c for c in range(10) if c not in self.deleted]

    def build(self):
        rep = {"shards_trained": 0, "shards_reused": 0, "samples": 0, "steps": 0, "train_seconds": 0.0,
               "shard_seconds": [], "shards": []}
        t0 = time.perf_counter(); C.sync()
        cls = self.classes(); self.models = []
        for s, ids in enumerate(self.shards):
            keep = ids[torch.isin(self.pool.train.y[ids], torch.tensor(cls, device=C.DEVICE))]
            key = lineage_key("sisa-random", self.seed, self.k, s, cls, self.r.__dict__)
            hit = self.store.get(key)
            m = Specialist(self.seed, 100 + s)
            for c in cls:
                m.head.add_class(c, self.seed)
            if hit is not None:
                m.load_state_dict(hit["state"]); m.to(C.DEVICE); rep["shards_reused"] += 1
            else:
                m, st = train_shard(self.pool, keep, cls, self.seed, self.k, s, self.r, self.log)
                self.store.put(key, {"state": {a: v.detach().cpu().clone() for a, v in m.state_dict().items()}, "stats": st})
                rep["shards_trained"] += 1; rep["samples"] += st["samples"]; rep["steps"] += st["steps"]
                rep["train_seconds"] += st["seconds"]; rep["shard_seconds"].append(st["seconds"])
                rep["shards"].append({"shard": s, "n_samples": len(keep), "epochs": st["epochs"],
                                      "seconds": st["seconds"], "best_val_acc": st["best_val_acc"]})
                self.log(f"  S1 shard {s} ({len(keep)} samples) trained: {st['epochs']} ep, val {st['best_val_acc']:.4f}, {st['seconds']:.0f}s")
            self.models.append(m.eval())
        C.sync(); rep["wall_seconds"] = time.perf_counter() - t0
        # ideal-parallel makespan: shards are independent and could train concurrently
        rep["ideal_parallel_seconds"] = max(rep["shard_seconds"], default=0.0)
        return rep

    def delete(self, classes):
        t0 = time.perf_counter()
        self.deleted = sorted(set(self.deleted) | set(int(c) for c in classes))
        rep = self.build(); rep["ttc_seconds"] = time.perf_counter() - t0
        return rep

    # evaluate()/mia_scores() interface
    def plan(self):
        return [self.classes()]

    @torch.no_grad()
    def predict(self, data, mode="mean", batch=1000):
        cols = torch.tensor(self.classes(), device=C.DEVICE)
        P = []
        for xb, _ in data.batches(batch, False, False):
            p = torch.zeros(len(xb), 10, device=C.DEVICE)
            p[:, cols] = torch.stack([F.softmax(m(xb), 1) for m in self.models]).mean(0)
            P.append(p)
        P = torch.cat(P)
        return P.argmax(1), P

    def components(self):
        return {f"shard_{s}": m for s, m in enumerate(self.models)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--classes", default="all")
    a = ap.parse_args()
    pool = Pool(C.load_split("repo")); log = lambda s: print(s, flush=True)
    store = Store(C.CKPT_DIR / f"S1K{a.shards}_seed{a.seed}")
    cfg = f"K{a.shards}R1random"
    base = C.exp_id("cifar10", "S1", cfg, None, a.seed)
    orig = SISARandom(pool, store, a.seed, a.shards, log=log)
    rep0 = orig.build()
    if not C.result_exists(base):
        C.write_result(base, {"config": {"seed": a.seed, "shards": a.shards, "slices": 1, "recipe": orig.r.__dict__,
                                         "aggregation": "mean softmax"},
                              "build": rep0, "eval": evaluate(orig, pool, modes=("mean",)), "store_mb": store.size_mb(),
                              "params": {k: C.count_params(m) for k, m in orig.components().items()}})
        log(f"wrote {base}")
    for c in (range(10) if a.classes == "all" else [int(x) for x in a.classes.split(",")]):
        eid = C.exp_id("cifar10", "S1", cfg, C.CIFAR10_CLASSES[c], a.seed)
        if C.result_exists(eid):
            continue
        s = SISARandom(pool, store, a.seed, a.shards, log=log)
        rep = s.delete([c])
        C.write_result(eid, {"config": {"seed": a.seed, "shards": a.shards, "slices": 1}, "deleted": [c], "deletion": rep,
                             "eval": evaluate(s, pool, deleted=[c], modes=("mean",)), "mia_scores": mia_scores(s, pool, c),
                             "dependency_audit": {k: s.classes() for k in s.components()}, "store_mb": store.size_mb()})
        log(f"wrote {eid}: TTC {rep['ttc_seconds']:.0f}s, shards retrained {rep['shards_trained']}")


if __name__ == "__main__":
    try:
        main()
    except C.PauseRequested as e:
        print("PAUSED:", e)
