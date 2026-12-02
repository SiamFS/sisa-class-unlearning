"""S0: monolithic ResNet-20 (same trunk, cosine head, recipe and seeding as the specialists) + naive retrain.
Original model on all 10 classes, then for each class c a model retrained from scratch without c
(= the gold-standard exact unlearning and the TTC baseline: time-to-compliance = full retrain).
Usage: .venv/bin/python -m src.run_s0 --seed 0 [--classes all]
"""
import argparse

import torch

from src import common as C
from src.system import Pool, Recipe, Specialist, _fit, derive_seed
from src.run_s3 import mia_scores


class Mono:
    """Wrapper so run_s3.evaluate/mia_scores work: a 1-shard 'system' whose gate always routes to shard 0."""

    def __init__(self, model, classes):
        self.specialists = [model]; self._classes = classes

        class _G(torch.nn.Module):
            def forward(self, x):
                return torch.zeros(len(x), 1, device=x.device)
        self.gate = _G()

    def plan(self):
        return [self._classes]

    def predict(self, data, mode="gate", batch=1000):
        m = self.specialists[0]; m.eval()
        P = []
        with torch.no_grad():
            for xb, _ in data.batches(batch, False, False):
                p = torch.zeros(len(xb), C.NUM_CLASSES, device=C.DEVICE)
                p[:, torch.tensor(m.head.order, device=C.DEVICE)] = torch.softmax(m(xb), 1)
                P.append(p)
        P = torch.cat(P)
        return P.argmax(1), P


def train_mono(pool, classes, seed, r: Recipe, log, hook=None):
    """hook(model, val_acc) is called after every epoch's validation (src.s0_budget); it does not change training."""
    key = derive_seed(seed, "monolithic", sorted(classes))
    model = Specialist(seed, 99).to(C.DEVICE)  # shard id 99 = monolithic trunk seed
    for c in sorted(classes):
        model.head.add_class(c, seed)
    lut = torch.full((C.NUM_CLASSES,), -1, dtype=torch.long, device=C.DEVICE)
    for i, c in enumerate(model.head.order):
        lut[c] = i
    tr = torch.cat([pool.tr_idx[c] for c in classes]); va = torch.cat([pool.va_idx[c] for c in classes])

    def batches(ep):
        g = torch.Generator().manual_seed(derive_seed(key, "order", ep))
        perm = tr[torch.randperm(len(tr), generator=g).to(tr.device)]
        for i in range(0, len(perm), r.batch_size):
            ids = perm[i:i + r.batch_size]
            xb = pool.norm(pool.train, ids)
            yield (C.augment_crop_flip(xb) if r.augment else xb), lut[pool.train.y[ids]]

    @torch.no_grad()
    def val():
        model.eval(); ok = 0
        for i in range(0, len(va), 1000):
            ids = va[i:i + 1000]; ok += (model(pool.norm(pool.val, ids)).argmax(1) == lut[pool.val.y[ids]]).sum().item()
        if hook is not None:
            hook(model, ok / len(va))
        return ok / len(va)

    return _fit(model, model.parameters(), batches, val, r, key, log)


def main():
    from src.run_s3 import evaluate
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classes", default="all")
    ap.add_argument("--patience", type=int, default=10, help="early-stopping patience (self-review O1 variant)")
    a = ap.parse_args()
    pool = Pool(C.load_split("repo")); r = Recipe(patience=a.patience); log = lambda s: print(s, flush=True)
    sysname = "S0" if a.patience == 10 else f"S0p{a.patience}"  # own system name: summarize/make_tables match S0 exactly
    base = C.exp_id(C.DATASET, sysname, "resnet20mono", None, a.seed)
    ck = C.CKPT_DIR / f"{C.DS_TAG}{sysname}_seed{a.seed}" / "base.pt"  # kept for the approximate baseline S6 (fine-tune on retain data)
    if not C.result_exists(base) or not ck.exists():
        m, st = train_mono(pool, list(range(C.NUM_CLASSES)), a.seed, r, log)
        ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": {k: v.detach().cpu() for k, v in m.state_dict().items()}, "order": list(m.head.order)}, ck)
        if not C.result_exists(base):
            C.write_result(base, {"recipe": r.__dict__, "train": st, "eval": evaluate(Mono(m, list(range(C.NUM_CLASSES))), pool),
                                  "params": C.count_params(m)})
            log(f"wrote {base}: {st['epochs']} epochs {st['seconds']:.0f}s")
    for c in (range(C.NUM_CLASSES) if a.classes == "all" else [int(x) for x in a.classes.split(",")]):
        eid = C.exp_id(C.DATASET, sysname, "resnet20mono", C.CLASSES[c], a.seed)
        if C.result_exists(eid):
            continue
        keep = [k for k in range(C.NUM_CLASSES) if k != c]
        m, st = train_mono(pool, keep, a.seed, r, log)
        sysm = Mono(m, keep)
        C.write_result(eid, {"recipe": r.__dict__, "deleted": [c], "deletion": {"ttc_seconds": st["seconds"], **st},
                             "eval": evaluate(sysm, pool, deleted=[c]), "mia_scores": mia_scores(sysm, pool, c)})
        log(f"wrote {eid}: TTC {st['seconds']:.0f}s")


if __name__ == "__main__":
    try:
        main()
    except C.PauseRequested as e:
        print("PAUSED:", e)
