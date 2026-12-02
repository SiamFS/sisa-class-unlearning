"""Deletion-workload simulation (SHOULD: Poisson arrivals + batching policy) driven by MEASURED per-step costs.

Cost model per architecture (all inputs from results/raw, seed-wise):
  S0, S1 : any batch of requests = one full retrain on the remaining data  -> measured mean TTC of a single deletion
  S3     : batch Q -> for every shard holding a class of Q, retrain from the earliest deleted slice on, + gate retrain;
           slice times taken from the original build (`build.slices`), gate time = mean measured gate retrain.
           (A model, not a measurement: it ignores that retrained slices have slightly fewer classes.)
  S5     : ~0 (drop models): measured mean TTC.
Stationary approximation: every request costs as if deleted from the original 10-class system (classes are
recycled so long streams stay meaningful).
The single deletion server processes batches FIFO. Policies: 'immediate' (each request its own batch, queued while
busy) and 'window W' (requests arriving in a window of W seconds are processed together).
Outputs per (system, rate, policy): mean/95th-percentile compliance latency (arrival -> compliant), server utilisation,
total compute seconds. Also validates the S3 model against the measured single-deletion TTCs.
Usage: .venv/bin/python -m src.workload --seed 0
"""
import argparse
import json

import numpy as np

from src import common as C

CL = C.CIFAR10_CLASSES


def load(seed):
    def get(eid):
        p = C.result_path(eid)
        return json.loads(p.read_text()) if p.exists() else None
    base = get(C.exp_id("cifar10", "S3cap875nat", "K2sem_cap875_natural", None, seed))
    dels = {sid: [get(C.exp_id("cifar10", sid, cfg, CL[c], seed)) for c in range(10)]
            for sid, cfg in (("S0", "resnet20mono"), ("S1", "K2R1random"), ("S3cap875nat", "K2sem_cap875_natural"),
                             ("S5", "arcane_e50_m1"))}
    return base, dels


def s3_cost_fn(base, dels):
    plan = base["plan"]
    slice_s = {(sl["shard"], len(sl["lineage"]) - 1): sl["seconds"] for sl in base["build"]["slices"]}
    gate = np.mean([d["deletion"]["gate_seconds"] for d in dels if d])

    def cost(Q):
        t = gate
        for s, g in enumerate(plan):
            pos = [g.index(c) for c in Q if c in g]
            if pos:
                t += sum(slice_s[(s, j)] for j in range(min(pos) + 1, len(g)))  # slices after the earliest deleted one
        return t
    return cost


def simulate(cost, rate, policy, horizon, rng, classes=10):
    arrivals = np.cumsum(rng.exponential(1 / rate, size=int(rate * horizon * 3) + 10))
    arrivals = arrivals[arrivals < horizon]
    reqs = [(t, int(c)) for t, c in zip(arrivals, rng.permutation(np.resize(np.arange(classes), len(arrivals))))]
    free, lat, busy, i = 0.0, [], 0.0, 0
    while i < len(reqs):
        if policy == "immediate":
            batch = [reqs[i]]; start = max(free, reqs[i][0]); i += 1
        else:
            w = float(policy.split()[1]); win_end = (np.floor(reqs[i][0] / w) + 1) * w
            batch = []
            while i < len(reqs) and reqs[i][0] < win_end:
                batch.append(reqs[i]); i += 1
            start = max(free, win_end)
        dt = cost({c for _, c in batch}); free = start + dt; busy += dt
        lat += [free - t for t, _ in batch]
    lat = np.array(lat) if lat else np.array([np.nan])
    return {"n_requests": len(reqs), "mean_latency_s": float(lat.mean()), "p95_latency_s": float(np.percentile(lat, 95)),
            "utilisation": busy / max(free, horizon), "compute_s": busy}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizon-h", type=float, default=48.0)
    a = ap.parse_args()
    base, dels = load(a.seed)
    costs = {}
    for sid in ("S0", "S1", "S5"):
        d = [x for x in dels[sid] if x]
        if d:
            m = float(np.mean([x["deletion"]["ttc_seconds"] for x in d])); costs[sid] = (lambda Q, m=m: m)
    s3d = [x for x in dels["S3cap875nat"] if x]
    validation = None
    if base and s3d:
        costs["S3"] = s3_cost_fn(base, s3d)
        validation = [{"class": x["deleted"][0], "measured_s": x["deletion"]["ttc_seconds"],
                       "model_s": costs["S3"]({x["deleted"][0]})} for x in s3d]
    out = {"seed": a.seed, "horizon_h": a.horizon_h, "s3_model_validation": validation, "runs": []}
    horizon = a.horizon_h * 3600
    for rate_per_h in (0.5, 1, 2, 4, 8):
        for policy in ("immediate", "window 1800", "window 7200"):
            for sid, cost in costs.items():
                r = simulate(cost, rate_per_h / 3600, policy, horizon, np.random.default_rng(1000 + a.seed))
                out["runs"].append({"system": sid, "rate_per_h": rate_per_h, "policy": policy, **r})
    C.write_result(f"cifar10__workload__poisson__del-stream__s{a.seed}", out)
    for r in out["runs"]:
        if r["policy"] == "immediate":
            print(r)


if __name__ == "__main__":
    main()
