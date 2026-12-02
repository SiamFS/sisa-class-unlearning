"""Availability during a deletion (SHOULD): what can S3 serve, compliantly, while it is rebuilding after del(c)?
The old gate and the specialist holding c are NOT compliant during the rebuild; the specialists whose lineage
excludes c are. Degraded mode = serve with the unaffected specialists only, routed by max-softmax among them
(untrained router, so no stale component is used). Images of classes owned by the affected shard cannot be served
correctly and count as errors. Reported per deleted class: classes still available, accuracy on all retain images,
accuracy on available-class images, and the length of the degraded window (= TTC from run_s3).
S0 and S1 have no compliant component during retraining (0 classes available); S5 has no degraded window (TTC ~ 0).
Usage: .venv/bin/python -m src.availability --seed 0
"""
import argparse
import json

import torch

from src import common as C
from src.system import ErasureSystem, Pool, Store, SystemConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    eid = f"cifar10__availability__S3cap875nat__del-all__s{a.seed}"
    if C.result_exists(eid):
        return
    pool = Pool(C.load_split("repo"))
    sys_ = ErasureSystem(SystemConfig(seed=a.seed), pool, Store(C.CKPT_DIR / f"S3cap875nat_seed{a.seed}"))
    rep = sys_.build()
    assert rep["slices_trained"] == 0, "run after run_s3 has finished for this seed"
    plan = sys_.plan(); y = pool.test.y
    with torch.no_grad():
        outs = [torch.cat([m(xb) for xb, _ in pool.test.batches(1000, False, False)]) for m in sys_.specialists]
    from src.system import Specialist

    def prefix_model(s, lineage):  # the stored checkpoint of shard s after `lineage` (compliant if c not in it)
        hit = sys_.store.get(sys_._specialist_key(s, lineage))
        m = Specialist(a.seed, s)
        for k in hit["order"]:
            m.head.add_class(k, a.seed)
        m.load_state_dict(hit["state"]); return m.to(C.DEVICE).eval()

    rows = []
    for c, mode in [(c, mode) for c in range(10) for mode in ("unaffected_shards", "plus_prefix_checkpoint")]:
        s_aff = next(s for s, g in enumerate(plan) if c in g)
        ok = [s for s in range(len(plan)) if s != s_aff]
        cand = [(sys_.specialists[s], outs[s], plan[s]) for s in ok]
        j = plan[s_aff].index(c)
        if mode == "plus_prefix_checkpoint" and j > 0:
            m = prefix_model(s_aff, plan[s_aff][:j])
            with torch.no_grad():
                o = torch.cat([m(xb) for xb, _ in pool.test.batches(1000, False, False)])
            cand.append((m, o, plan[s_aff][:j]))
        best = torch.full((len(y),), -1.0, device=y.device); pred = torch.full((len(y),), -1, device=y.device, dtype=torch.long)
        for m, o, _ in cand:
            p = torch.softmax(o, 1); conf, arg = p.max(1)
            cls = torch.tensor(m.head.order, device=y.device)[arg]
            better = conf > best; best = torch.where(better, conf, best); pred = torch.where(better, cls, pred)
        avail = sorted(k for _, _, g in cand for k in g)
        keep = y != c
        av = torch.isin(y, torch.tensor(avail, device=y.device)) if avail else torch.zeros_like(keep)
        ttc = None
        rp = C.result_path(C.exp_id("cifar10", "S3cap875nat", "K2sem_cap875_natural", C.CIFAR10_CLASSES[c], a.seed))
        if rp.exists():
            ttc = json.loads(rp.read_text())["deletion"]["ttc_seconds"]
        rows.append({"deleted": c, "mode": mode, "affected_shard": s_aff, "available_classes": avail,
                     "frac_remaining_classes_available": len(avail) / 9,
                     "degraded_acc_all_retain": float((pred[keep] == y[keep]).float().mean()),
                     "degraded_acc_available": float((pred[av] == y[av]).float().mean()) if av.any() else None,
                     "degraded_window_s": ttc})
        print(rows[-1], flush=True)
    C.write_result(eid, {"seed": a.seed, "plan": plan, "rows": rows})


if __name__ == "__main__":
    main()
