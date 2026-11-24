"""Inference cost per architecture on the M5 Pro (R-LAT): batch-1 latency, large-batch throughput, model evaluations
per query, parameters, checkpoint size. Weights do not change the cost, so freshly initialised models of each
architecture are timed (no store needed). Run ALONE on the GPU (it is a queue item).

Systems: S0 (1 ResNet-20), S1 (K ResNet-20, all evaluated, mean softmax), S2 (2 specialists, all evaluated,
max-softmax), S3/S4 (gate -> ONE specialist; at large batch the batch is split by route), S5 (10 one-class nets).
Usage: .venv/bin/python -m src.bench_inference
"""
import time

import numpy as np
import torch
import torch.nn.functional as F

from src import common as C
from src.system import Gate, Specialist
from src.arcane import OneClassNet


def spec(seed, s, classes):
    m = Specialist(seed, s)
    for c in classes:
        m.head.add_class(c, seed)
    return m.to(C.DEVICE).eval()


def build():
    plan = [[0, 1, 8, 9], [2, 3, 4, 5, 6, 7]]
    mono = spec(0, 99, range(10))
    sisa = [spec(0, 100 + s, range(10)) for s in range(2)]
    sp = [spec(0, s, g) for s, g in enumerate(plan)]
    gate = Gate(2, 0, "bench").to(C.DEVICE).eval()
    oc = [OneClassNet(0, c).to(C.DEVICE).eval() for c in range(10)]

    def s0(x):
        return F.softmax(mono(x), 1)

    def s1(x):
        return torch.stack([F.softmax(m(x), 1) for m in sisa]).mean(0)

    def s2(x):
        outs = [F.softmax(m(x), 1) for m in sp]
        return torch.stack([o.max(1).values for o in outs], 1).argmax(1)

    def s3(x):
        route = gate(x).argmax(1)
        if len(x) == 1:
            return F.softmax(sp[int(route.item())](x), 1)
        out = []
        for s, m in enumerate(sp):
            sel = route == s
            if sel.any():
                out.append(F.softmax(m(x[sel]), 1))
        return out

    def s5(x):
        return torch.stack([m.score(x) for m in oc], 1).argmin(1)

    params = {"S0": C.count_params(mono), "S1": sum(C.count_params(m) for m in sisa),
              "S2": sum(C.count_params(m) for m in sp), "S3": sum(C.count_params(m) for m in sp) + C.count_params(gate),
              "S5": sum(C.count_params(m) for m in oc)}
    evals = {"S0": "1 ResNet-20", "S1": "2 ResNet-20", "S2": "2 ResNet-20",
             "S3": "gate + 1 ResNet-20", "S5": "10 one-class ResNet-20"}
    mb = {"S0": C.model_size_mb(mono), "S1": sum(C.model_size_mb(m) for m in sisa),
          "S2": sum(C.model_size_mb(m) for m in sp), "S3": sum(C.model_size_mb(m) for m in sp) + C.model_size_mb(gate),
          "S5": sum(C.model_size_mb(m) for m in oc)}
    return {"S0": s0, "S1": s1, "S2": s2, "S3": s3, "S5": s5}, params, evals, mb


@torch.no_grad()
def time_fn(fn, x, reps, warm=10):
    for _ in range(warm):
        fn(x)
    C.sync(); ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(x); C.sync(); ts.append(time.perf_counter() - t0)
    return np.array(ts)


def main():
    eid = "bench__inference"
    if C.result_exists(eid):
        return
    fns, params, evals, mb = build()
    split = C.load_split("repo")
    x = C.DeviceData(split.x_test[:1000], split.y_test[:1000])
    x1000 = x._norm(x.x); x1 = x1000[:1]
    out = {}
    for k, fn in fns.items():
        lat = time_fn(fn, x1, 300)
        big = time_fn(fn, x1000, 30)
        out[k] = {"latency_b1_ms_median": float(np.median(lat) * 1e3), "latency_b1_ms_p95": float(np.percentile(lat, 95) * 1e3),
                  "throughput_b1000_img_s": float(1000 / np.median(big)), "params": params[k],
                  "model_mb": mb[k], "evaluations_per_query": evals[k]}
        print(k, out[k], flush=True)
    if C.DEVICE.type == "mps":
        out["mps_driver_allocated_mb"] = torch.mps.driver_allocated_memory() / 2**20
    C.write_result(eid, {"systems": out, "note": "S4 has the same inference path as S3; S2 cost excludes the gate"})


if __name__ == "__main__":
    main()
