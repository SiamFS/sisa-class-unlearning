"""S5: ARCANE-style per-class placement (Yan et al., IJCAI 2022), reimplemented (no official code found).

Reproduced components (Sec. 3 of the ARCANE paper):
  - partition by class: one sub-model f_i per class, trained ONLY on class i;
  - one-class classifier: deep one-class objective (Eq. 1)  min 1/n sum ||f_i(x) - r_i||^2 + weight decay, Adam;
  - decision aggregation: the class whose sub-model gives the LOWEST anomaly score ||f_i(x) - r_i||^2 wins
    (this also covers ARCANE's "single claimant" case);
  - training-state saving over m blocks (state saved after every block; --blocks m).
Not reproduced: representative data selection (joint entropy) and erasure-probability sorting. Both act on
single-sample requests inside a class; a class-level request removes the whole sub-model, so neither changes TTC here.
Choices the paper leaves open (DECISIONS.md, 25 Nov):
  - backbone = the same ResNet-20 trunk as every other system, with bias-free affine-free BatchNorm and a bias-free
    64->32 projection (Ruff et al. 2018: bias terms allow the trivial collapsed solution);
  - r_i: the paper says "the average of the representations of samples in one batch"; a per-batch moving centre
    admits the collapsed solution, so r_i is fixed as the mean representation of the first training batch at init
    (in the neighbourhood of the initial outputs, as the paper states);
  - 50 epochs, batch 64 (paper), Adam lr 1e-4, weight decay 5e-6 (Deep SVDD defaults), crop+flip augmentation (parity).
Optional calibrated variant (NOT part of ARCANE, labelled 'cal'): each score is divided by that sub-model's mean
validation score on its own class; uses only class-i data, so exactness is unaffected.
Class deletion = drop sub-model f_c from the ensemble (no training). No trained component saw c afterwards -> exact.

Usage: .venv/bin/python -m src.arcane --seed 0 [--blocks 1] [--epochs 50]
"""
import argparse
import time

import torch
import torch.nn as nn

from src import common as C
from src.system import Pool, ResNetCIFAR, Store, derive_seed, lineage_key, seed_all
from src.run_s3 import evaluate, mia_scores


def _no_bn(mod: nn.Module):
    """Collapse-remedy variant: no BatchNorm at all (BN running means act as hidden biases that permit the
    constant-output solution; Ruff et al. 2018 require a bias-free network)."""
    for name, ch in mod.named_children():
        if isinstance(ch, nn.BatchNorm2d):
            setattr(mod, name, nn.Identity())
        else:
            _no_bn(ch)
    return mod


def _strip_affine(mod: nn.Module):
    for name, ch in mod.named_children():
        if isinstance(ch, nn.BatchNorm2d):
            setattr(mod, name, nn.BatchNorm2d(ch.num_features, affine=False))
        else:
            _strip_affine(ch)
    return mod


class OneClassNet(nn.Module):
    def __init__(self, seed: int, c: int, rep_dim: int = 32, variant: str = "base"):
        super().__init__()
        seed_all(derive_seed(seed, "arcane-init", c))
        self.trunk = _no_bn(ResNetCIFAR(3)) if variant == "nobn" else _strip_affine(ResNetCIFAR(3))
        self.variant = variant
        self.proj = nn.Linear(self.trunk.out_dim, rep_dim, bias=False)
        self.register_buffer("center", torch.zeros(rep_dim))
        self.register_buffer("scale", torch.ones(()))  # calibration (cal variant only)

    def forward(self, x):
        return self.proj(self.trunk(x))

    def score(self, x):
        return ((self(x) - self.center) ** 2).sum(1)


def train_one_class(pool: Pool, c: int, seed: int, epochs: int, blocks: int, store: Store, log, bs=64,
                    lr=1e-4, wd=5e-6, variant="base"):
    """Train f_c on class c only, over `blocks` sequential data blocks; the state after each block is stored."""
    key_base = derive_seed(seed, "arcane", c)
    ids = pool.tr_idx[c]
    g0 = torch.Generator().manual_seed(derive_seed(key_base, "blocks"))
    perm = ids[torch.randperm(len(ids), generator=g0).to(ids.device)]
    blk = [perm[j::blocks] for j in range(blocks)]
    model = OneClassNet(seed, c, variant=variant).to(C.DEVICE)
    with torch.no_grad():  # fixed centre from initial outputs (first batch, eval-mode BN would be untrained -> train mode)
        model.train(); model.center.copy_(model(pool.norm(pool.train, perm[:bs])).mean(0))
    seed_all(derive_seed(key_base, "opt"))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    samples = steps = 0; t0 = time.perf_counter(); C.sync(); hist = []
    ep_per_block = max(1, epochs // blocks)
    for j in range(blocks):
        bkey = lineage_key("arcane", seed, c, blocks, epochs, j, *([variant] if variant != "base" else []))
        hit = store.get(bkey)
        if hit is not None:
            model.load_state_dict(hit["state"]); opt.load_state_dict(hit["opt"]); hist = hit["hist"]
            samples, steps = hit["samples"], hit["steps"]; continue
        for ep in range(ep_per_block):
            model.train(); seed_all(derive_seed(key_base, "epoch", j, ep))
            g = torch.Generator().manual_seed(derive_seed(key_base, "order", j, ep))
            # ARCANE feeds block B_j only, starting from the state saved after B_{j-1}
            b_ids = blk[j][torch.randperm(len(blk[j]), generator=g).to(ids.device)]
            tot = 0.0
            for i in range(0, len(b_ids), bs):
                b = b_ids[i:i + bs]
                xb = C.augment_crop_flip(pool.norm(pool.train, b))
                opt.zero_grad(set_to_none=True)
                loss = ((model(xb) - model.center) ** 2).sum(1).mean()
                loss.backward(); opt.step()
                samples += len(b); steps += 1; tot += loss.item() * len(b)
            hist.append({"block": j, "epoch": ep + 1, "train_loss": tot / len(b_ids)})
            if C.PAUSE_FILE.exists():
                raise C.PauseRequested("pause during ARCANE training")
        store.put(bkey, {"state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                         "opt": opt.state_dict(), "hist": hist, "samples": samples, "steps": steps})
    C.sync()
    model.eval()
    with torch.no_grad():  # calibration constant from class-c VALIDATION data only
        va = pool.va_idx[c]
        model.scale.copy_(torch.cat([model.score(pool.norm(pool.val, va[i:i + 1000])) for i in range(0, len(va), 1000)]).mean())
    return model, {"epochs": len(hist), "samples": samples, "steps": steps, "seconds": time.perf_counter() - t0,
                   "final_train_loss": hist[-1]["train_loss"] if hist else None, "val_mean_score": model.scale.item()}


@torch.no_grad()
def diagnostic(sys_, pool):
    """Per-model one-class quality: AUC of own-class vs other-class test images, and output spread (collapse check)."""
    from sklearn.metrics import roc_auc_score
    y = pool.test.y.cpu().numpy(); out = {}
    for c, m in sys_.models.items():
        f = torch.cat([m(xb) for xb, _ in pool.test.batches(1000, False, False)])
        s = ((f - m.center) ** 2).sum(1).cpu().numpy()
        out[c] = {"auc_own_vs_rest": float(roc_auc_score(y == c, -s)), "feature_std": float(f.std(0).mean())}
    return out


class Arcane:
    default_mode = "arcane"

    def __init__(self, pool, store, seed=0, epochs=50, blocks=1, log=print, variant="base"):
        self.pool, self.store, self.seed, self.epochs, self.blocks, self.log = pool, store, seed, epochs, blocks, log
        self.variant = variant
        self.models: dict[int, OneClassNet] = {}
        self.deleted = []

    def build(self):
        rep = {"models_trained": 0, "samples": 0, "train_seconds": 0.0, "model_seconds": [], "models": []}
        t0 = time.perf_counter(); C.sync()
        for c in range(10):
            if c in self.deleted or c in self.models:
                continue
            m, st = train_one_class(self.pool, c, self.seed, self.epochs, self.blocks, self.store, self.log,
                                    variant=self.variant)
            self.models[c] = m
            rep["models_trained"] += 1; rep["samples"] += st["samples"]; rep["train_seconds"] += st["seconds"]
            rep["model_seconds"].append(st["seconds"]); rep["models"].append({"class": c, **st})
            self.log(f"  S5 class {c}: {st['epochs']} ep, loss {st['final_train_loss']:.4g}, {st['seconds']:.0f}s")
        C.sync(); rep["wall_seconds"] = time.perf_counter() - t0
        rep["ideal_parallel_seconds"] = max(rep["model_seconds"], default=0.0)
        return rep

    def delete(self, classes):
        """Deletion controller: drop the sub-model of each deleted class from the deployed ensemble."""
        t0 = time.perf_counter()
        for c in classes:
            self.deleted.append(int(c)); self.models.pop(int(c), None)
        rep = {"models_trained": 0, "samples": 0, "train_seconds": 0.0}
        C.sync(); rep["ttc_seconds"] = time.perf_counter() - t0
        return rep

    def plan(self):
        return [sorted(self.models)]

    @torch.no_grad()
    def predict(self, data, mode="arcane", batch=1000):
        cls = sorted(self.models); cols = torch.tensor(cls, device=C.DEVICE)
        P = []
        for xb, _ in data.batches(batch, False, False):
            S = torch.stack([self.models[c].score(xb) / (self.models[c].scale if mode == "cal" else 1.0) for c in cls], 1)
            p = torch.zeros(len(xb), 10, device=C.DEVICE)
            p[:, cols] = torch.softmax(-S, 1)  # argmax == lowest anomaly score; softmax only for MIA confidence
            P.append(p)
        P = torch.cat(P)
        return P.argmax(1), P

    def components(self):
        return {f"oneclass_{c}": m for c, m in self.models.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--classes", default="all")
    ap.add_argument("--variant", default="base", choices=["base", "nobn"])
    a = ap.parse_args()
    pool = Pool(C.load_split("repo")); log = lambda s: print(s, flush=True)
    store = Store(C.CKPT_DIR / f"S5_seed{a.seed}")
    cfg = f"arcane_e{a.epochs}_m{a.blocks}" + ("" if a.variant == "base" else f"_{a.variant}")
    modes = ("arcane", "cal")
    orig = Arcane(pool, store, a.seed, a.epochs, a.blocks, log, a.variant)
    rep0 = orig.build()
    base = C.exp_id("cifar10", "S5", cfg, None, a.seed)
    if not C.result_exists(base):
        C.write_result(base, {"config": vars(a), "build": rep0, "eval": evaluate(orig, pool, modes=modes),
                              "one_class_diagnostic": diagnostic(orig, pool),
                              "store_mb": store.size_mb(),
                              "params": {k: C.count_params(m) for k, m in orig.components().items()}})
        log(f"wrote {base}")
    for c in (range(10) if a.classes == "all" else [int(x) for x in a.classes.split(",")]):
        eid = C.exp_id("cifar10", "S5", cfg, C.CIFAR10_CLASSES[c], a.seed)
        if C.result_exists(eid):
            continue
        s = Arcane(pool, store, a.seed, a.epochs, a.blocks, log, a.variant)
        s.models = {k: v for k, v in orig.models.items()}  # deployed system = the original ensemble
        rep = s.delete([c])
        C.write_result(eid, {"config": vars(a), "deleted": [c], "deletion": rep,
                             "eval": evaluate(s, pool, deleted=[c], modes=modes), "mia_scores": mia_scores(s, pool, c),
                             "dependency_audit": {k: [int(k.split('_')[1])] for k in s.components()},
                             "store_mb": store.size_mb()})
        log(f"wrote {eid}: TTC {rep['ttc_seconds']*1000:.1f} ms")


if __name__ == "__main__":
    try:
        main()
    except C.PauseRequested as e:
        print("PAUSED:", e)
