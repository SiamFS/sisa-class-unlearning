"""Erasure-ready class-aware sharded system (S2/S3/S4) with lineage-keyed components.

Design idea (the exactness argument, PROMPT.md C3):
  Every trained component is a deterministic function of (its training-data lineage, a seed derived from that lineage):
    specialist checkpoint after slice j of shard s  = F(seed, s, [c_0..c_j])      (one class per slice)
    gate                                            = G(seed, remaining classes, placement)
  Components are stored in a content-addressed store keyed by lineage. A deletion request for class c removes c from
  the data plan and REBUILDS the system through the store: every component whose lineage excludes c is reused
  (the SISA "retrain from the first affected slice" rule falls out automatically), every component whose lineage
  contained c is recomputed without it. Training from scratch on D \\ D_c is the same rebuild with an empty store.
  Hence: unlearned system == scratch system, exactly, whenever F and G are deterministic (CPU, deterministic kernels).
  Nothing hidden may leak across lineages: no global RNG stream, class-keyed head rows (no row for an unseen class),
  fixed normalisation constants, per-class replay buffers drawn independently, validation restricted to the lineage.

Architecture and recipe follow Siam Ferdous's resnet-backbone branch (work/siam_resnet, 6eb713b + working tree):
ResNet-20 specialists with a cosine classifier, a 1-block-per-stage ResNet gate on 16x16 input, class-balanced replay
(ratio j/(j+1) capped at 0.875), AdamW lr 8e-4 wd 5e-4, plateau LR schedule, early stopping on val accuracy
(patience 10, min 10 epochs), label smoothing 0.15, batch 64 (gate 128), WordNet semantic placement.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src import common as C


# ----------------------------------------------------------------------------- deterministic seeds
def derive_seed(*parts) -> int:
    """Stable 63-bit seed from any parts (strings, ints, tuples). Same lineage -> same seed, in any process."""
    h = hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def seed_all(s: int) -> torch.Generator:
    torch.manual_seed(s)
    if C.DEVICE.type == "mps":
        torch.mps.manual_seed(s)
    return torch.Generator().manual_seed(s)


def lineage_key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:20]


# ----------------------------------------------------------------------------- models
class Block(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(o)
        self.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(o)
        self.sc = None if (stride == 1 and i == o) else nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        out = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(out)) + (x if self.sc is None else self.sc(x)))


class ResNetCIFAR(nn.Module):
    """He et al. CIFAR ResNet: widths 16/32/64, `n` blocks per stage (n=3 -> ResNet-20 trunk)."""

    def __init__(self, n: int = 3, widths=(16, 32, 64)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU())
        layers, i = [], widths[0]
        for k, o in enumerate(widths):
            for b in range(n):
                layers.append(Block(i, o, 2 if (b == 0 and k > 0) else 1)); i = o
        self.layers = nn.Sequential(*layers)
        self.out_dim = widths[-1]

    def forward(self, x):
        return F.adaptive_avg_pool2d(self.layers(self.stem(x)), 1).flatten(1)


class ClassKeyedCosineHead(nn.Module):
    """Cosine classifier whose rows are keyed by GLOBAL class id and initialised from their own seed.
    A class that is not in the lineage simply has no row (no shape or RNG dependence on it)."""

    def __init__(self, dim: int, scale: float = 16.0):
        super().__init__()
        self.dim = dim
        self.rows = nn.ParameterDict()
        self.scale = nn.Parameter(torch.tensor(float(scale)))
        self.order: list[int] = []

    def add_class(self, c: int, seed: int):
        g = torch.Generator().manual_seed(derive_seed(seed, "head-row", c))
        self.rows[str(c)] = nn.Parameter((torch.randn(self.dim, generator=g) * 0.01).to(self.scale.device))
        self.order.append(c)

    def forward(self, f):
        W = torch.stack([self.rows[str(c)] for c in self.order])
        return self.scale * (F.normalize(f, dim=1) @ F.normalize(W, dim=1).t())


class Specialist(nn.Module):
    def __init__(self, seed: int, shard: int, n_blocks: int = 3):
        super().__init__()
        seed_all(derive_seed(seed, "specialist-trunk", shard))
        self.trunk = ResNetCIFAR(n_blocks)
        self.head = ClassKeyedCosineHead(self.trunk.out_dim)

    def forward(self, x):
        return self.head(self.trunk(x))


class Gate(nn.Module):
    """Router: 1 block per stage ResNet on a downsampled image -> K shard logits."""

    def __init__(self, k: int, seed: int, lineage: str, input_size: int = 16):
        super().__init__()
        seed_all(derive_seed(seed, "gate-init", lineage))
        self.input_size = input_size
        self.trunk = ResNetCIFAR(1)
        self.fc = nn.Linear(self.trunk.out_dim, k)

    def forward(self, x):
        if self.input_size and x.shape[-1] != self.input_size:
            x = F.interpolate(x, size=self.input_size, mode="bilinear", align_corners=False)
        return self.fc(self.trunk(x))


# ----------------------------------------------------------------------------- configuration
@dataclass
class Recipe:
    batch_size: int = 64
    lr: float = 8e-4
    weight_decay: float = 5e-4
    label_smoothing: float = 0.15
    max_epochs: int = 100
    min_epochs: int = 10
    patience: int = 10
    min_delta: float = 1e-3
    plateau_factor: float = 0.5
    plateau_patience: int = 3
    augment: bool = True


@dataclass
class SystemConfig:
    seed: int = 0
    num_shards: int = 2
    placement: str = "semantic"          # semantic | balanced | explicit
    explicit_shards: list | None = None  # e.g. [[0,1,8,9],[2,3,4,5,6,7]]
    slice_order: str = "natural"         # natural | given (explicit_shards order) | by_deletion_likelihood
    deletion_likelihood: dict | None = None  # class -> probability (most likely deleted goes LAST)
    replay_cap: float = 0.875
    replay_per_class: int = 5000
    n_blocks: int = 3                    # 3 -> ResNet-20 specialist
    gate_input: int = 16
    retrain_gate: bool = True            # False = S4 (approximate)
    specialist: Recipe = field(default_factory=Recipe)
    gate: Recipe = field(default_factory=lambda: Recipe(batch_size=128))

    def to_dict(self):
        return asdict(self)


def semantic_placement(class_names: list[str], k: int) -> list[list[int]]:
    """WordNet Wu-Palmer agglomerative grouping of class NAMES (no image data), as in Siam's W17."""
    from nltk.corpus import wordnet as wn
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    # one WordNet noun per name; CIFAR-100 superclasses use their head noun (fixed before any training, names only)
    alias = {"automobile": "car", "aquatic_mammals": "aquatic_mammal", "flowers": "flower", "food_containers": "container",
             "fruit_and_vegetables": "fruit", "household_electrical_devices": "home_appliance",
             "household_furniture": "furniture", "insects": "insect", "large_carnivores": "carnivore",
             "large_man-made_outdoor_things": "structure", "large_natural_outdoor_scenes": "geological_formation",
             "large_omnivores_and_herbivores": "herbivore", "medium_mammals": "mammal",
             "non-insect_invertebrates": "invertebrate", "people": "person", "reptiles": "reptile",
             "small_mammals": "rodent", "trees": "tree", "vehicles_1": "vehicle", "vehicles_2": "vehicle"}
    look = lambda w: wn.synsets(w.replace("_", " "), pos="n") or wn.synsets(w, pos="n")  # multi-word lemmas need "_"
    syn = [look(alias.get(n, n))[0] for n in class_names]
    m = len(syn); D = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            D[i, j] = D[j, i] = 1.0 - syn[i].wup_similarity(syn[j])
    labels = fcluster(linkage(squareform(D), "average"), k, criterion="maxclust")
    groups = [sorted(int(i) for i in np.flatnonzero(labels == g)) for g in sorted(set(labels))]
    return sorted(groups, key=lambda g: g[0])


def make_plan(cfg: SystemConfig, class_names: list[str]) -> list[list[int]]:
    """Placement plan: ordered class list per shard. Depends only on class NAMES and config (fixed before training)."""
    if cfg.placement == "explicit":
        plan = [list(g) for g in cfg.explicit_shards]
    elif cfg.placement == "semantic":
        plan = semantic_placement(class_names, cfg.num_shards)
    elif cfg.placement == "balanced":  # original repo: alternate classes over shards
        plan = [[c for c in range(len(class_names)) if c % cfg.num_shards == s] for s in range(cfg.num_shards)]
    else:
        raise ValueError(cfg.placement)
    if cfg.slice_order == "by_deletion_likelihood":
        p = cfg.deletion_likelihood or {}
        plan = [sorted(g, key=lambda c: (p.get(c, 0.0), c)) for g in plan]  # most likely deleted -> last slice
    return plan


# ----------------------------------------------------------------------------- data views
class Pool:
    """Per-class index of the split (on device), so every component reads exactly its lineage's samples."""

    def __init__(self, split: C.Split):
        self.train = C.DeviceData(split.x_train, split.y_train)
        self.val = C.DeviceData(split.x_val, split.y_val)
        self.test = C.DeviceData(split.x_test, split.y_test)
        self.tr_idx = {c: torch.from_numpy(np.flatnonzero(split.y_train == c)).to(C.DEVICE) for c in range(C.NUM_CLASSES)}
        self.va_idx = {c: torch.from_numpy(np.flatnonzero(split.y_val == c)).to(C.DEVICE) for c in range(C.NUM_CLASSES)}

    def norm(self, data: C.DeviceData, idx):
        return data._norm(data.x[idx])


# ----------------------------------------------------------------------------- lineage store
class Store:
    """Content-addressed component store: key = lineage hash. Holds state_dicts (CPU) + training metadata."""

    def __init__(self, root: Path | None):
        self.root = Path(root) if root else None
        self.mem: dict[str, dict] = {}
        if self.root:
            self.root.mkdir(parents=True, exist_ok=True)

    def get(self, key):
        if key in self.mem:
            return self.mem[key]
        if self.root and (self.root / f"{key}.pt").exists():
            self.mem[key] = torch.load(self.root / f"{key}.pt", map_location="cpu", weights_only=False)
            return self.mem[key]
        return None

    def put(self, key, obj):
        self.mem[key] = obj
        if self.root:
            tmp = self.root / f"{key}.pt.tmp"; torch.save(obj, tmp); tmp.replace(self.root / f"{key}.pt")

    def size_mb(self):
        if not self.root:
            return None
        return sum(p.stat().st_size for p in self.root.glob("*.pt")) / 2**20


# ----------------------------------------------------------------------------- training primitives
def _fit(model, params, batches_fn, val_fn, r: Recipe, seed: int, log):
    """Generic deterministic fit: AdamW + plateau, early stopping on val accuracy, restore best.
    batches_fn(epoch) yields (x, y_local). val_fn() -> accuracy. Returns (model, stats)."""
    seed_all(derive_seed(seed, "opt"))
    opt = torch.optim.AdamW(params, lr=r.lr, weight_decay=r.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=r.plateau_factor,
                                                       patience=r.plateau_patience, min_lr=1e-6)
    crit = nn.CrossEntropyLoss(label_smoothing=r.label_smoothing)
    best, best_state, bad, hist = -1.0, None, 0, []
    samples = steps = 0
    t0 = time.perf_counter(); C.sync()
    for ep in range(r.max_epochs):
        model.train()
        seed_all(derive_seed(seed, "epoch", ep))  # dropout / augmentation randomness of this epoch
        for xb, yb in batches_fn(ep):
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb); loss.backward(); opt.step()
            samples += len(yb); steps += 1
        acc = val_fn()
        sched.step(acc)
        hist.append({"epoch": ep + 1, "val_acc": acc})
        if acc > best + r.min_delta:
            best, bad = acc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep + 1 >= r.min_epochs and bad >= r.patience:
            break
        if C.PAUSE_FILE.exists():  # shift ended: abandon this slice; completed slices are already in the store
            raise C.PauseRequested("pause during slice training")
    if best_state is not None:
        model.load_state_dict(best_state)
    C.sync()
    return model, {"epochs": len(hist), "best_val_acc": best, "samples": samples, "steps": steps,
                   "seconds": time.perf_counter() - t0, "history": hist}


def replay_buffer_ids(pool: Pool, c: int, seed: int, cap: int) -> torch.Tensor:
    """Per-class replay subset: a fixed seeded permutation of class c's own sample ids (independent of other classes)."""
    g = torch.Generator().manual_seed(derive_seed(seed, "replay-buffer", c))
    idx = pool.tr_idx[c]
    return idx[torch.randperm(len(idx), generator=g)[:cap].to(idx.device)]


def train_slice(model: Specialist, pool: Pool, cfg: SystemConfig, shard: int, lineage: list[int], log):
    """Train the slice whose newest class is lineage[-1], starting from the model of lineage[:-1]."""
    r = cfg.specialist
    c_new, prev = lineage[-1], lineage[:-1]
    skey = derive_seed(cfg.seed, "slice", shard, lineage)
    model.head.add_class(c_new, cfg.seed)
    local = {c: i for i, c in enumerate(model.head.order)}
    lut = torch.full((C.NUM_CLASSES,), -1, dtype=torch.long, device=C.DEVICE)
    for c, i in local.items():
        lut[c] = i
    main_ids = pool.tr_idx[c_new]
    buffers = [replay_buffer_ids(pool, c, cfg.seed, cfg.replay_per_class) for c in prev]
    if buffers:
        flat_buf = torch.cat(buffers)
        lens = torch.tensor([len(b) for b in buffers])
        offs = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.long), lens[:-1]]), 0)
    ratio = min(len(prev) / (len(prev) + 1), cfg.replay_cap) if prev else 0.0
    n_main = max(1, int(round(r.batch_size * (1 - ratio)))); n_rep = r.batch_size - n_main if prev else 0
    val_ids = torch.cat([pool.va_idx[c] for c in lineage])

    def batches(ep):
        g = torch.Generator().manual_seed(derive_seed(skey, "order", ep))
        perm = main_ids[torch.randperm(len(main_ids), generator=g).to(main_ids.device)]
        for i in range(0, len(perm), n_main):
            ids = perm[i:i + n_main]
            if n_rep:
                cls = torch.randint(0, len(buffers), (n_rep,), generator=g)       # class-balanced: uniform class
                pos = (torch.rand(n_rep, generator=g) * lens[cls]).long()          # then uniform sample in its buffer
                ids = torch.cat([ids, flat_buf[(offs[cls] + pos).to(flat_buf.device)]])
            xb = pool.norm(pool.train, ids)
            if r.augment:
                xb = C.augment_crop_flip(xb)
            yield xb, lut[pool.train.y[ids]]

    @torch.no_grad()
    def val():
        model.eval(); correct = 0
        for i in range(0, len(val_ids), 1000):
            ids = val_ids[i:i + 1000]
            correct += (model(pool.norm(pool.val, ids)).argmax(1) == lut[pool.val.y[ids]]).sum().item()
        return correct / max(len(val_ids), 1)

    model, st = _fit(model, model.parameters(), batches, val, r, skey, log)
    st.update({"shard": shard, "lineage": list(lineage), "replay_ratio": ratio, "main_per_batch": n_main})
    return model, st


def train_gate(pool: Pool, cfg: SystemConfig, plan: list[list[int]], log):
    r = cfg.gate
    classes = sorted(c for g in plan for c in g)
    lin = lineage_key("gate", cfg.seed, plan)
    gate = Gate(len(plan), cfg.seed, lin, cfg.gate_input).to(C.DEVICE)
    shard_of = torch.full((C.NUM_CLASSES,), -1, dtype=torch.long, device=C.DEVICE)
    for s, g in enumerate(plan):
        for c in g:
            shard_of[c] = s
    tr = torch.cat([pool.tr_idx[c] for c in classes]); va = torch.cat([pool.va_idx[c] for c in classes])
    gkey = derive_seed(cfg.seed, "gate", lin)

    def batches(ep):
        g = torch.Generator().manual_seed(derive_seed(gkey, "order", ep))
        perm = tr[torch.randperm(len(tr), generator=g).to(tr.device)]
        for i in range(0, len(perm), r.batch_size):
            ids = perm[i:i + r.batch_size]
            xb = pool.norm(pool.train, ids)
            if r.augment:  # flip only (Siam: crop padding 0 for the gate)
                flip = torch.rand(len(ids), device=C.DEVICE) < 0.5
                xb = torch.where(flip.view(-1, 1, 1, 1), xb.flip(3), xb)
            yield xb, shard_of[pool.train.y[ids]]

    @torch.no_grad()
    def val():
        gate.eval(); correct = 0
        for i in range(0, len(va), 1000):
            ids = va[i:i + 1000]
            correct += (gate(pool.norm(pool.val, ids)).argmax(1) == shard_of[pool.val.y[ids]]).sum().item()
        return correct / len(va)

    gate, st = _fit(gate, gate.parameters(), batches, val, r, gkey, log)
    st["lineage_classes"] = classes
    return gate, st, lin


# ----------------------------------------------------------------------------- the system
class ErasureSystem:
    """Builds/rebuilds the deployed system from a placement plan through the lineage store."""

    def __init__(self, cfg: SystemConfig, pool: Pool, store: Store, class_names=C.CLASSES, log=print):
        self.cfg, self.pool, self.store, self.log = cfg, pool, store, log
        self.full_plan = make_plan(cfg, class_names)
        self.deleted: list[int] = []
        self.specialists: list[Specialist] = []
        self.gate: Gate | None = None
        self.gate_lineage = None
        self.registry = {}   # class -> (shard, slice position) ; component -> lineage (dependency audit)

    def plan(self):
        return [[c for c in g if c not in self.deleted] for g in self.full_plan]

    def _specialist_key(self, shard, lineage):
        return lineage_key("specialist", self.cfg.seed, shard, list(lineage), self.cfg.n_blocks, self.cfg.replay_cap,
                           self.cfg.replay_per_class, asdict(self.cfg.specialist))

    def build(self, reuse_gate_if_not_retrain=True) -> dict:
        """(Re)build every component for the current plan. Returns a cost report."""
        rep = {"slices_trained": 0, "slices_reused": 0, "specialist_samples": 0, "specialist_steps": 0,
               "specialist_seconds": 0.0, "gate_trained": False, "gate_seconds": 0.0, "gate_samples": 0, "slices": []}
        t0 = time.perf_counter(); C.sync()
        self.specialists = []
        for s, classes in enumerate(self.plan()):
            model = None
            for j in range(len(classes)):
                lin = classes[:j + 1]
                key = self._specialist_key(s, lin)
                hit = self.store.get(key)
                if hit is not None:
                    model = Specialist(self.cfg.seed, s, self.cfg.n_blocks)
                    for c in hit["order"]:
                        model.head.add_class(c, self.cfg.seed)
                    model.load_state_dict(hit["state"]); model.to(C.DEVICE)
                    rep["slices_reused"] += 1
                    continue
                if model is None:
                    model = Specialist(self.cfg.seed, s, self.cfg.n_blocks).to(C.DEVICE)
                model, st = train_slice(model, self.pool, self.cfg, s, lin, self.log)
                self.store.put(key, {"state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                                     "order": list(model.head.order), "stats": st})
                rep["slices_trained"] += 1; rep["specialist_samples"] += st["samples"]
                rep["specialist_steps"] += st["steps"]; rep["specialist_seconds"] += st["seconds"]
                rep["slices"].append({k: st[k] for k in ("shard", "lineage", "epochs", "seconds", "samples", "best_val_acc")})
                self.log(f"  shard {s} slice {lin} trained: {st['epochs']} ep, val {st['best_val_acc']:.4f}, {st['seconds']:.1f}s")
            self.specialists.append(model.eval())
        gate_lin = lineage_key("gate", self.cfg.seed, self.plan())
        if self.gate is not None and not self.cfg.retrain_gate and reuse_gate_if_not_retrain:
            # S4: keep the stale gate (approximate). Its lineage is still every class it was trained on.
            self.gate_lineage = self.gate_lineage or sorted(c for g in self.full_plan for c in g)
        else:
            hit = self.store.get("gate-" + gate_lin)
            if hit is not None:
                self.gate = Gate(len(self.plan()), self.cfg.seed, gate_lin, self.cfg.gate_input)
                self.gate.load_state_dict(hit["state"]); self.gate.to(C.DEVICE).eval()
                self.gate_lineage = hit["stats"]["lineage_classes"]
            else:
                g, st, _ = train_gate(self.pool, self.cfg, self.plan(), self.log)
                self.store.put("gate-" + gate_lin, {"state": {k: v.detach().cpu().clone() for k, v in g.state_dict().items()},
                                                   "stats": st})
                self.gate = g.eval(); self.gate_lineage = st["lineage_classes"]
                rep.update({"gate_trained": True, "gate_seconds": st["seconds"], "gate_samples": st["samples"],
                            "gate_epochs": st["epochs"], "gate_val_acc": st["best_val_acc"]})
                self.log(f"  gate trained: {st['epochs']} ep, routing val {st['best_val_acc']:.4f}, {st['seconds']:.1f}s")
        C.sync(); rep["wall_seconds"] = time.perf_counter() - t0
        self.registry = {"plan": self.plan(), "deleted": list(self.deleted),
                         "components": {**{f"specialist_{s}": sorted(m.head.order) for s, m in enumerate(self.specialists)},
                                        "gate": list(self.gate_lineage)}}
        return rep

    def delete(self, classes) -> dict:
        """Deletion controller: request -> registry update -> rebuild through the store (TTC measured end to end)."""
        t0 = time.perf_counter()
        self.deleted = sorted(set(self.deleted) | set(int(c) for c in classes))
        rep = self.build()
        rep["ttc_seconds"] = time.perf_counter() - t0
        return rep

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict(self, data: C.DeviceData, mode: str = "gate", batch: int = 1000):
        """mode: gate (route with the gate) | msp (max softmax over shards) | cosine (max cosine over owned classes)."""
        preds, probs_out = [], []
        for xb, _ in data.batches(batch, shuffle=False, augment=False):
            outs = [m(xb) for m in self.specialists]
            P = torch.zeros(len(xb), C.NUM_CLASSES, device=C.DEVICE)
            if mode == "gate":
                route = self.gate(xb).argmax(1)
                for s, (m, o) in enumerate(zip(self.specialists, outs)):
                    sel = route == s
                    if sel.any():
                        P[sel.nonzero(as_tuple=True)[0].unsqueeze(1), torch.tensor(m.head.order, device=C.DEVICE)] = F.softmax(o[sel], 1)
            else:
                best = torch.full((len(xb),), -1e9, device=C.DEVICE); win = torch.zeros(len(xb), dtype=torch.long, device=C.DEVICE)
                for s, (m, o) in enumerate(zip(self.specialists, outs)):
                    score = F.softmax(o, 1).max(1).values if mode == "msp" else (o / m.head.scale).max(1).values
                    better = score > best; best = torch.where(better, score, best); win = torch.where(better, torch.full_like(win, s), win)
                for s, (m, o) in enumerate(zip(self.specialists, outs)):
                    sel = win == s
                    if sel.any():
                        P[sel.nonzero(as_tuple=True)[0].unsqueeze(1), torch.tensor(m.head.order, device=C.DEVICE)] = F.softmax(o[sel], 1)
            probs_out.append(P); preds.append(P.argmax(1))
        return torch.cat(preds), torch.cat(probs_out)

    def components(self) -> dict:
        d = {f"specialist_{s}": m for s, m in enumerate(self.specialists)}
        d["gate"] = self.gate
        return d
