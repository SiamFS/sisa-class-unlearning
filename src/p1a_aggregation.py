"""P1.3(e) Aggregation audit on the ORIGINAL system (f8b5c9f, after unlearning one class): the paper defines the
aggregation twice -- Eq. (3) max confidence over shards and Eq. (19) sum of probabilities -- while the code's gated
path routes each image to ONE shard. All three rules are evaluated on the same (post-unlearning) shard models.
Read-only on work/p1a_<K>x<R>_gateaudit (stale gate kept as gating_model_stale.pth by src/p1a_gate_audit.py).
Usage: .venv/bin/python -m src.p1a_aggregation 2 5 dog
"""
import json
import os
import sys

import numpy as np
import torch

from src import common as C


def main(k, r, cls):
    dst = C.ROOT / "work" / f"p1a_{k}x{r}_gateaudit"
    sys.path.insert(0, str(dst)); os.chdir(dst / "unlearning")
    from training.create_model import load_model_pytorch, create_gating_model, DEVICE
    base = dst / "projects" / "cifar10_sisa_pytorch"
    meta = json.loads((base / "sisa_data" / "metadata.json").read_text())
    mean, std = torch.tensor(meta["normalization_mean"]).view(1, 3, 1, 1), torch.tensor(meta["normalization_std"]).view(1, 3, 1, 1)
    c = C.CIFAR10_CLASSES.index(cls)
    x = torch.from_numpy(np.load(base / "sisa_data" / "test_data" / "x_test.npy"))
    y = np.load(base / "sisa_data" / "test_data" / "y_test.npy")
    xt = ((x - mean) / std).float()
    models = [load_model_pytorch(str(base / "models" / f"shard_{s+1}" / f"final_model_shard{s+1}_custom_cnn.pth"))[0].eval()
              for s in range(k)]
    gates = {}
    for name, f in (("stale_gate", dst / "gating_model_stale.pth"), ("retrained_gate", base / "models" / "gating_model.pth")):
        g = create_gating_model(k); g.load_state_dict(torch.load(f, map_location=DEVICE)["model_state_dict"]); gates[name] = g.eval()
    preds = {n: [] for n in ("eq3_max_confidence", "eq19_sum_probabilities", "stale_gate", "retrained_gate")}
    with torch.no_grad():
        for i in range(0, len(xt), 1000):
            xb = xt[i:i + 1000].to(DEVICE)
            P = torch.stack([torch.softmax(m(xb), 1) for m in models])  # K, B, 10
            conf, arg = P.max(2)                                          # K, B
            best = conf.argmax(0)
            preds["eq3_max_confidence"].append(arg.gather(0, best.unsqueeze(0))[0].cpu())
            preds["eq19_sum_probabilities"].append(P.sum(0).argmax(1).cpu())
            for n, g in gates.items():
                route = g(xb).argmax(1)
                preds[n].append(P[route, torch.arange(len(xb), device=DEVICE)].argmax(1).cpu())
    keep = y != c
    res = {}
    for n, p in preds.items():
        p = torch.cat(p).numpy()
        res[n] = {"retain_acc": float((p[keep] == y[keep]).mean()), "all_acc": float((p == y).mean()),
                  "deleted_class_acc": float((p[y == c] == c).mean())}
        print(n, res[n])
    C.write_result(f"p1a__f8b5c9f__K{k}R{r}__aggregation-{cls}__s0",
                   {"config": {"K": k, "R": r, "deleted": cls}, "rules": res,
                    "note": "no confidence rejection; all 12k test images; post-unlearning shard models"})


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
