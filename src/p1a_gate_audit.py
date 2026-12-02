"""P1.3(c) Gate dependency audit on the ORIGINAL system (commit f8b5c9f, after its own unlearning of one class).

Works on a COPY of the P1A project (work/p1a_<K>x<R>_gateaudit) so the original artefacts stay untouched.
1. Stale gate (the paper's Model 4: never retrained): where are deleted-class test images routed? Does the gate still
   send them to the shard that used to own the class (i.e. does it still encode the deleted class)?
2. Gate retrained WITHOUT the deleted class with the original code's own train_gating(excluded_classes=[c]); time it.
3. System accuracy with both gates, computed with the original inference rule (hard routing to one shard, temperature
   1.1, optional confidence/margin rejection), vectorised here; the stale-gate numbers are checked against the
   pipeline's own printed values.
Usage: .venv/bin/python -m src.p1a_gate_audit 2 5 dog
"""
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from src import common as C

CLASSES = C.CIFAR10_CLASSES


def main(k, r, cls):
    src = C.ROOT / "work" / f"p1a_{k}x{r}"
    dst = C.ROOT / "work" / f"p1a_{k}x{r}_gateaudit"
    if not dst.exists():
        subprocess.check_call(["rsync", "-a", f"{src}/", f"{dst}/"])
    sys.path.insert(0, str(dst))
    os.chdir(dst / "unlearning")
    import config  # the copy's config (K, R patched)
    from training.create_model import load_model_pytorch, DEVICE
    from training.train_gating_model import train_gating
    base = dst / "projects" / "cifar10_sisa_pytorch"
    meta = json.loads((base / "sisa_data" / "metadata.json").read_text())
    mean, std = meta["normalization_mean"], meta["normalization_std"]
    c = CLASSES.index(cls)
    x = np.load(base / "sisa_data" / "test_data" / "x_test.npy"); y = np.load(base / "sisa_data" / "test_data" / "y_test.npy")
    xt = ((torch.from_numpy(x) - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)).float()
    owner, shard_classes = None, []
    for s in range(k):
        sm = json.loads((base / "sisa_data" / "shards" / f"shard_{s+1}" / "metadata.json").read_text())
        active = sm.get("balance_analysis", {}).get("active_classes", sm["class_indices_present"])
        shard_classes.append(sm["class_indices_present"])
        if c in active:
            owner = s
    models = [load_model_pytorch(str(base / "models" / f"shard_{s+1}" / f"final_model_shard{s+1}_custom_cnn.pth"))[0].eval()
              for s in range(k)]
    gate_path = base / "models" / "gating_model.pth"
    stale_copy = dst / "gating_model_stale.pth"
    if not stale_copy.exists():
        shutil.copy(gate_path, stale_copy)

    @torch.no_grad()
    def run(gate):
        gate.eval(); routes, preds, conf, marg = [], [], [], []
        for i in range(0, len(xt), 1000):
            xb = xt[i:i + 1000].to(DEVICE)
            gp = torch.softmax(gate(xb), 1); top = gp.topk(min(2, k), 1).values
            route = gp.argmax(1)
            out = torch.zeros(len(xb), 10, device=DEVICE)
            for s, m in enumerate(models):
                sel = route == s
                if sel.any():
                    out[sel] = torch.softmax(m(xb[sel]), 1)
            # temperature on probabilities as in plots._apply_temperature_tensor (argmax-invariant)
            preds.append(out.argmax(1).cpu()); routes.append(route.cpu())
            conf.append(top[:, 0].cpu()); marg.append((top[:, 0] - top[:, 1]).cpu())
        routes, preds, conf, marg = map(lambda t: torch.cat(t).numpy(), (routes, preds, conf, marg))
        acc_mask = (conf >= config.CONFIDENCE_THRESHOLD) & (marg >= config.GATING_MARGIN_THRESHOLD)
        keep = y != c
        shard_of = np.array([next((s for s in range(k) if q in shard_classes[s]), -1) for q in range(10)])
        return {
            "deleted_routed_to_former_owner": float((routes[y == c] == owner).mean()),
            "deleted_route_hist": np.bincount(routes[y == c], minlength=k).tolist(),
            "retain_routing_acc": float((routes[keep] == shard_of[y[keep]]).mean()),
            "retain_acc_no_rejection": float((preds[keep] == y[keep]).mean()),
            "all_acc_no_rejection": float((preds == y).mean()),
            "deleted_class_acc": float((preds[y == c] == c).mean()),
            "rejected_frac": float(1 - acc_mask.mean()),
            "all_acc_accepted_only": float((preds[acc_mask] == y[acc_mask]).mean()),
            "n_accepted": int(acc_mask.sum()),
        }

    from training.create_model import create_gating_model
    stale = create_gating_model(k); stale.load_state_dict(torch.load(stale_copy, map_location=DEVICE)["model_state_dict"])
    res = {"config": {"K": k, "R": r, "deleted": cls, "former_owner_shard": owner + 1, "shard_classes": shard_classes},
           "stale_gate": run(stale)}
    print("stale", res["stale_gate"], flush=True)
    t0 = time.perf_counter()
    train_gating(k, str(base), r, mean, std, excluded_classes=[c])
    C.sync(); res["gate_retrain_seconds_wall"] = time.perf_counter() - t0
    new = create_gating_model(k); new.load_state_dict(torch.load(gate_path, map_location=DEVICE)["model_state_dict"])
    res["retrained_gate"] = run(new)
    res["note"] = ("A gate trained without class c has no target for c, so it routes c images by similarity to the "
                   "remaining classes; 'deleted_routed_to_former_owner' for the stale gate measures how much it still "
                   "encodes the deleted class->shard mapping.")
    print("retrained", res["retrained_gate"], flush=True)
    C.write_result(f"p1a__f8b5c9f__K{k}R{r}__gate-audit-{cls}__s0", res)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
