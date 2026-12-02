"""S6 (SHOULD): approximate unlearning baseline, clearly labelled APPROXIMATE.
Start from the S0 monolithic model trained on all classes, remove the deleted class's head row (the class-keyed
cosine head makes this a clean operation), then fine-tune on the retain training data for a few epochs.
The trunk was trained on class c, so this is NOT exact: the dependency audit lists the trunk as having seen c.
It is the cheapest "fine-tune on retain data" baseline; it gives context for TTC and MIA, not a guarantee.
Usage: .venv/bin/python -m src.s6_finetune --seed 0 [--epochs 5] [--lr 1e-4]
"""
import argparse
import time

import torch
import torch.nn as nn

from src import common as C
from src.system import Pool, Specialist, derive_seed, seed_all
from src.run_s0 import Mono
from src.run_s3 import evaluate, mia_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--classes", default="all")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    pool = Pool(C.load_split("repo"))
    ck = torch.load(C.CKPT_DIR / f"S0_seed{a.seed}" / "base.pt", map_location="cpu")
    cfg = f"finetune_e{a.epochs}_lr{a.lr:g}"
    for c in (range(10) if a.classes == "all" else [int(x) for x in a.classes.split(",")]):
        eid = C.exp_id("cifar10", "S6", cfg, C.CIFAR10_CLASSES[c], a.seed)
        if C.result_exists(eid):
            continue
        t0 = time.perf_counter(); C.sync()
        m = Specialist(a.seed, 99)
        for k in ck["order"]:
            m.head.add_class(k, a.seed)
        m.load_state_dict(ck["state"])
        del m.head.rows[str(c)]; m.head.order.remove(c)  # the deleted class can no longer be predicted
        m.to(C.DEVICE)
        keep = sorted(m.head.order)
        lut = torch.full((10,), -1, dtype=torch.long, device=C.DEVICE)
        for i, k in enumerate(m.head.order):
            lut[k] = i
        tr = torch.cat([pool.tr_idx[k] for k in keep])
        seed_all(derive_seed(a.seed, "s6", c))
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=5e-4)
        crit = nn.CrossEntropyLoss(label_smoothing=0.15)
        samples = 0
        for ep in range(a.epochs):
            m.train()
            g = torch.Generator().manual_seed(derive_seed(a.seed, "s6-order", c, ep))
            perm = tr[torch.randperm(len(tr), generator=g).to(tr.device)]
            for i in range(0, len(perm), 64):
                ids = perm[i:i + 64]
                xb = C.augment_crop_flip(pool.norm(pool.train, ids))
                opt.zero_grad(set_to_none=True); crit(m(xb), lut[pool.train.y[ids]]).backward(); opt.step()
                samples += len(ids)
            if C.PAUSE_FILE.exists():
                raise C.PauseRequested("pause during S6")
        C.sync(); ttc = time.perf_counter() - t0
        sysm = Mono(m.eval(), keep)
        C.write_result(eid, {"config": vars(a), "deleted": [c], "approximate": True,
                             "deletion": {"ttc_seconds": ttc, "samples": samples, "epochs": a.epochs},
                             "eval": evaluate(sysm, pool, deleted=[c], modes=("gate",)), "mia_scores": mia_scores(sysm, pool, c),
                             "dependency_audit": {"monolithic_trunk": list(range(10)), "head": keep}})
        log(f"wrote {eid}: TTC {ttc:.0f}s")


if __name__ == "__main__":
    try:
        main()
    except C.PauseRequested as e:
        print("PAUSED:", e)
