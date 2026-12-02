"""Exactness proof harness (C3 / R2.1, R3.1, R3.2).

Claim: after a class-deletion request, the deployed system (every specialist AND the gate) is IDENTICAL to the system
trained from scratch on D \\ D_c under the same placement plan and seeds.

Test (deterministic CPU kernels, reduced scale so all 10 classes run in minutes):
  original  = build(plan)                         -> store A
  unlearned = delete(c) via the controller        -> reuses store A wherever the lineage excludes c
  scratch   = build(plan \\ c) with an EMPTY store -> never saw c
  pass iff  max |w_unlearned - w_scratch| == 0 for every parameter and buffer of every component,
            and predictions on the test set are identical.
Negative controls (the test must be able to FAIL):
  NC1 S4 (gate not retrained): gate differs from the scratch gate -> correctly flagged NOT exact.
  NC2 unaffected-shard reuse: the shard that never held c is bit-identical to the original (no retraining was needed),
      while the affected shard differs from the original (it was really retrained).
  NC3 sequential deletions: delete c1 then c2 == scratch without {c1, c2}.
Usage: ERASE_DEVICE=cpu .venv/bin/python -m src.exactness_proof [--classes 0,5] [--epochs 2]
"""
import argparse
import copy
import json
import os
import time

os.environ.setdefault("ERASE_DEVICE", "cpu")

import numpy as np
import torch

from src import common as C
from src.system import ErasureSystem, Pool, Recipe, Store, SystemConfig


def tiny_split(n_train=150, n_val=40, n_test=100, seed=0):
    s = C.load_split("repo")
    rng = np.random.default_rng(seed)
    def take(x, y, n):
        idx = np.sort(np.concatenate([rng.permutation(np.flatnonzero(y == c))[:n] for c in range(10)]))
        return x[idx], y[idx], idx
    xt, yt, it = take(s.x_train, s.y_train, n_train)
    xv, yv, _ = take(s.x_val, s.y_val, n_val)
    xe, ye, _ = take(s.x_test, s.y_test, n_test)
    return C.Split("tiny", xt, yt, xv, yv, xe, ye, it)


def max_diff(a: torch.nn.Module, b: torch.nn.Module):
    sa, sb = a.state_dict(), b.state_dict()
    if sa.keys() != sb.keys():
        return {"keys_match": False, "max_abs": float("inf"), "n_tensors": len(sa)}
    m, mf, nd = 0.0, 0.0, 0
    for k in sa:
        if sa[k].shape != sb[k].shape:
            return {"keys_match": True, "shapes_match": False, "max_abs": float("inf"), "n_tensors": len(sa)}
        if sa[k].numel():
            d = (sa[k].double() - sb[k].double()).abs()
            m = max(m, d.max().item()); nd += int((d > 0).sum().item())
            if sa[k].is_floating_point():  # weights, BN statistics (excludes integer batch counters)
                mf = max(mf, d.max().item())
    return {"keys_match": True, "shapes_match": True, "max_abs": m, "max_abs_float": mf, "n_values_differing": nd,
            "n_tensors": len(sa), "n_values": sum(v.numel() for v in sa.values())}


def compare(sys_a, sys_b, pool):
    out = {name: max_diff(m, sys_b.components()[name]) for name, m in sys_a.components().items()}
    pa, _ = sys_a.predict(pool.test); pb, _ = sys_b.predict(pool.test)
    out["test_predictions_identical"] = bool((pa == pb).all().item())
    out["exact"] = all(v["max_abs"] == 0.0 for k, v in out.items() if isinstance(v, dict)) and out["test_predictions_identical"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", default="all")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert C.DEVICE.type == "cpu", "the bitwise proof must run with ERASE_DEVICE=cpu (deterministic kernels)"
    rec = Recipe(max_epochs=a.epochs, min_epochs=1, patience=1)
    cfg = SystemConfig(seed=a.seed, specialist=rec, gate=Recipe(batch_size=128, max_epochs=a.epochs, min_epochs=1, patience=1))
    pool = Pool(tiny_split())
    quiet = lambda s: None
    t0 = time.time()
    store_a = Store(None)
    original = ErasureSystem(cfg, pool, store_a, log=quiet); original.build()
    print("plan", original.full_plan, f"original built in {time.time()-t0:.0f}s")
    classes = list(range(10)) if a.classes == "all" else [int(c) for c in a.classes.split(",")]
    rows = []
    for c in classes:
        t = time.time()
        unl = ErasureSystem(cfg, pool, store_a, log=quiet); unl.gate = original.gate
        rep = unl.delete([c])
        scratch = ErasureSystem(cfg, pool, Store(None), log=quiet); scratch.deleted = [c]; scratch.build()
        res = compare(unl, scratch, pool)
        # NC1: S4 keeps the original gate
        s4 = ErasureSystem(replace(cfg, retrain_gate=False), pool, store_a, log=quiet); s4.gate = copy.deepcopy(original.gate)
        s4.deleted = [c]; s4.build()
        nc1 = max_diff(s4.gate, scratch.gate)  # float-weight diff reported separately
        # NC2: shard reuse vs the original system
        shard_c = next(s for s, g in enumerate(original.full_plan) if c in g)
        nc2 = {f"specialist_{s}_vs_original": max_diff(unl.specialists[s], original.specialists[s])["max_abs"]
               if sorted(unl.specialists[s].head.order) == sorted(original.specialists[s].head.order) else "head changed (retrained)"
               for s in range(len(original.full_plan))}
        row = {"deleted_class": c, "name": C.CIFAR10_CLASSES[c], "affected_shard": shard_c,
               "slice_position": original.full_plan[shard_c].index(c), "slices_reused": rep["slices_reused"],
               "slices_trained": rep["slices_trained"], "gate_retrained": rep["gate_trained"],
               "unlearned_vs_scratch": res, "NC1_S4_gate_maxabs_vs_scratch": nc1["max_abs"], "NC1_S4_gate_float_maxabs": nc1["max_abs_float"], "NC1_S4_gate_values_differing": nc1["n_values_differing"], "NC2": nc2,
               "seconds": time.time() - t}
        rows.append(row)
        print(f"del {C.CIFAR10_CLASSES[c]:10s} exact={res['exact']} reused={rep['slices_reused']} trained={rep['slices_trained']} "
              f"| S4 gate float diff={nc1["max_abs_float"]:.3e} ({nc1["n_values_differing"]} values) | NC2={nc2} | {row['seconds']:.0f}s")
    # NC3: sequential deletion of two classes
    c1, c2 = (classes + [9, 2])[:2] if len(classes) >= 2 else (classes[0], 9 if classes[0] != 9 else 2)
    seq = ErasureSystem(cfg, pool, store_a, log=quiet); seq.delete([c1]); seq.delete([c2])
    scr2 = ErasureSystem(cfg, pool, Store(None), log=quiet); scr2.deleted = sorted({c1, c2}); scr2.build()
    nc3 = compare(seq, scr2, pool)
    print(f"sequential delete {c1} then {c2}: exact={nc3['exact']}")
    summary = {"all_exact": all(r["unlearned_vs_scratch"]["exact"] for r in rows) and nc3["exact"],
               "S4_flagged_not_exact": all(r["NC1_S4_gate_maxabs_vs_scratch"] > 0 for r in rows),
               "n_classes": len(rows)}
    print("SUMMARY", summary)
    C.write_result(f"exactness_proof__cpu__seed{a.seed}", {"config": cfg.to_dict(), "scale": "tiny: 150/40/100 per class",
                   "device": "cpu deterministic", "rows": rows, "sequential": {"classes": [c1, c2], **nc3}, "summary": summary})


from dataclasses import replace  # noqa: E402

if __name__ == "__main__":
    main()
