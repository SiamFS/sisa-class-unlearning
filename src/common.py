"""Shared utilities: data/splits, model zoo, training with early stopping, evaluation,
experiment ids, result files, timing and hardware-independent cost counters.

Design rules (PROMPT.md):
- CIFAR is held in memory as uint8 tensors on the device; augmentation (random crop + flip) runs on-device.
- Splits use a fixed split seed, independent of the training seed.
- Training obeys results/PAUSE: checked at every epoch end -> resumable checkpoint, then PauseRequested.
- Timing calls torch.mps.synchronize() before reading the clock.
- Every result goes to results/raw/<exp_id>.json with config, seed, git commit, hardware, versions, timings, counters.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_RAW = ROOT / "results" / "raw"
CKPT_DIR = ROOT / "checkpoints"
PAUSE_FILE = ROOT / "results" / "PAUSE"
COOLDOWN_FILE = ROOT / "results" / "COOLDOWN"  # thermal rest, requested by scripts/cooldown.sh every WORK_H hours


def cooldown_wait():
    """Thermal rest at a SAFE point (between experiments, never inside a timed deletion, so TTC stays clean).
    results/COOLDOWN holds REST_MIN=<m>; the first process that reaches a safe point starts the rest (adds REST_UNTIL),
    sleeps until then, and removes the file. Never raises; PAUSE (shift end) cuts the rest short."""
    try:
        if not COOLDOWN_FILE.exists():
            return
        kv = dict(l.split("=", 1) for l in COOLDOWN_FILE.read_text().split() if "=" in l)
        until = float(kv.get("REST_UNTIL", 0))
        if not until:
            until = time.time() + 60 * float(kv.get("REST_MIN", 30))
            COOLDOWN_FILE.write_text(f"REST_MIN={kv.get('REST_MIN', 30)}\nREST_UNTIL={until:.0f}\n")
        print(time.strftime("%H:%M"), f"COOLDOWN: resting until {time.strftime('%H:%M', time.localtime(until))}", flush=True)
        while time.time() < until and COOLDOWN_FILE.exists() and not PAUSE_FILE.exists():
            time.sleep(15)
        COOLDOWN_FILE.unlink(missing_ok=True)
        print(time.strftime("%H:%M"), "COOLDOWN over: resuming", flush=True)
    except Exception as e:  # a rest must never break an experiment
        print("cooldown_wait error (ignored):", e, flush=True)
CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
CIFAR100_COARSE = ["aquatic_mammals", "fish", "flowers", "food_containers", "fruit_and_vegetables",
                   "household_electrical_devices", "household_furniture", "insects", "large_carnivores",
                   "large_man-made_outdoor_things", "large_natural_outdoor_scenes", "large_omnivores_and_herbivores",
                   "medium_mammals", "non-insect_invertebrates", "people", "reptiles", "small_mammals", "trees",
                   "vehicles_1", "vehicles_2"]
# Dataset switch (generality check, Shift 5): ERASE_DATASET=cifar100c = CIFAR-100 with its 20 superclasses as labels.
# Default cifar10 leaves every id, store and number of the main study unchanged.
DATASET = os.environ.get("ERASE_DATASET", "cifar10")
assert DATASET in ("cifar10", "cifar100c"), DATASET
CLASSES = CIFAR10_CLASSES if DATASET == "cifar10" else CIFAR100_COARSE
NUM_CLASSES = len(CLASSES)
DS_TAG = "" if DATASET == "cifar10" else DATASET + "_"  # prefix of checkpoint-store directories
SPLIT_SEED = 42  # fixed: identical split for every method and training seed


# ----------------------------------------------------------------------------- device / timing
def get_device() -> torch.device:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    forced = os.environ.get("ERASE_DEVICE")  # e.g. ERASE_DEVICE=cpu for the deterministic exactness proof
    if forced:
        if forced == "cpu":
            torch.use_deterministic_algorithms(True)
            torch.set_num_threads(int(os.environ.get("ERASE_THREADS", "4")))
        return torch.device(forced)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DEVICE = get_device()


def sync(device: torch.device = DEVICE) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


class Timer:
    """with Timer() as t: ...; t.seconds  (device-synchronised wall clock)."""

    def __enter__(self):
        sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        sync()
        self.seconds = time.perf_counter() - self.t0


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if DEVICE.type == "mps":
        torch.mps.manual_seed(seed)


# ----------------------------------------------------------------------------- data
def _load_cifar10_numpy():
    base = DATA_DIR / "cifar-10-batches-py"
    if not base.exists():
        raise FileNotFoundError(f"{base} missing: extract data/cifar-10-python.tar.gz first")

    def load(name):
        with open(base / name, "rb") as f:
            d = pickle.load(f, encoding="bytes")
        return d[b"data"].reshape(-1, 3, 32, 32), np.array(d[b"labels"], dtype=np.int64)

    parts = [load(f"data_batch_{i}") for i in range(1, 6)]
    x_tr = np.concatenate([p[0] for p in parts]); y_tr = np.concatenate([p[1] for p in parts])
    x_te, y_te = load("test_batch")
    return x_tr, y_tr, x_te, y_te


def _load_cifar100_coarse_numpy():
    base = DATA_DIR / "cifar-100-python"
    if not base.exists():
        raise FileNotFoundError(f"{base} missing: extract cifar-100-python.tar.gz into data/ first")

    def load(name):
        with open(base / name, "rb") as f:
            d = pickle.load(f, encoding="bytes")
        return d[b"data"].reshape(-1, 3, 32, 32), np.array(d[b"coarse_labels"], dtype=np.int64)

    x_tr, y_tr = load("train"); x_te, y_te = load("test")
    return x_tr, y_tr, x_te, y_te


def _stratified_split(y: np.ndarray, frac: float, rng: np.random.Generator):
    """Return (idx_a, idx_b) with ~frac of each class in b."""
    a, b = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        k = int(round(len(idx) * frac))
        b.append(idx[:k]); a.append(idx[k:])
    return np.sort(np.concatenate(a)), np.sort(np.concatenate(b))


@dataclass
class Split:
    name: str
    x_train: np.ndarray; y_train: np.ndarray
    x_val: np.ndarray; y_val: np.ndarray
    x_test: np.ndarray; y_test: np.ndarray
    train_ids: np.ndarray  # stable global ids of training samples (for registries / deletion)


def load_split(name: str = "paper") -> Split:
    """'paper': 60k merged, stratified 70/10/20 (42k/6k/12k) — matches arXiv:2604.27804 / commit f8b5c9f in size.
    'repo':  official 10k test held out; 50k split 90/10 (45k/5k) — matches the original repo HEAD in size.
    Exact sample membership differs from the original code (sklearn split); sizes and stratification match."""
    x_tr, y_tr, x_te, y_te = _load_cifar10_numpy() if DATASET == "cifar10" else _load_cifar100_coarse_numpy()
    assert DATASET == "cifar10" or name == "repo", "cifar100c supports the 'repo' split only"
    rng = np.random.default_rng(SPLIT_SEED)
    if name == "paper":
        x_all = np.concatenate([x_tr, x_te]); y_all = np.concatenate([y_tr, y_te])
        rest, test = _stratified_split(y_all, 0.20, rng)
        train, val = _stratified_split(y_all[rest], 0.10 / 0.80, rng)
        train, val = rest[train], rest[val]
        return Split(name, x_all[train], y_all[train], x_all[val], y_all[val], x_all[test], y_all[test], train)
    if name == "repo":
        train, val = _stratified_split(y_tr, 0.10, rng)
        return Split(name, x_tr[train], y_tr[train], x_tr[val], y_tr[val], x_te, y_te, train)
    raise ValueError(name)


CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465] if DATASET == "cifar10" else [0.5071, 0.4865, 0.4409]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616] if DATASET == "cifar10" else [0.2673, 0.2564, 0.2762]).view(1, 3, 1, 1)


class DeviceData:
    """uint8 images + labels resident on the device; batches are normalised (and augmented) on-device."""

    def __init__(self, x: np.ndarray, y: np.ndarray, device: torch.device = DEVICE):
        self.x = torch.from_numpy(np.ascontiguousarray(x)).to(device)  # uint8 N,3,32,32
        self.y = torch.from_numpy(y).to(device)
        self.mean = CIFAR_MEAN.to(device); self.std = CIFAR_STD.to(device)
        self.device = device

    def __len__(self):
        return len(self.y)

    def _norm(self, xb):
        return (xb.float().div_(255.0) - self.mean) / self.std

    def batches(self, batch_size: int, shuffle: bool, augment: bool, generator: torch.Generator | None = None):
        n = len(self)
        order = torch.randperm(n, device="cpu", generator=generator).to(self.device) if shuffle \
            else torch.arange(n, device=self.device)
        for i in range(0, n, batch_size):
            idx = order[i:i + batch_size]
            xb = self._norm(self.x[idx]); yb = self.y[idx]
            if augment:
                xb = augment_crop_flip(xb)
            yield xb, yb


def augment_crop_flip(x: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """Random crop (pad 4, reflect) + horizontal flip, fully on-device."""
    n, _, h, w = x.shape
    xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    dx = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    dy = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    rows = (dy.view(n, 1) + torch.arange(h, device=x.device).view(1, h))  # n,h
    cols = (dx.view(n, 1) + torch.arange(w, device=x.device).view(1, w))  # n,w
    xp = xp[torch.arange(n, device=x.device).view(n, 1, 1), :, rows.view(n, h, 1), cols.view(n, 1, w)]  # n,h,w,c
    xp = xp.permute(0, 3, 1, 2)
    flip = torch.rand(n, device=x.device) < 0.5
    xp[flip] = xp[flip].flip(3)
    return xp.contiguous()


# ----------------------------------------------------------------------------- models
class SISANet(nn.Module):
    """Replica of the original repo's shard model (621,322 params for 10 classes)."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        self.conv_layer = nn.Sequential(*block(3, 32), *block(32, 64), *block(64, 128))
        self.fc_layer = nn.Sequential(nn.Dropout(0.5), nn.Linear(2048, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
                                      nn.Dropout(0.5), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.fc_layer(self.conv_layer(x).flatten(1))


class GatingNet(nn.Module):
    """Replica of the original repo's gate (544,258 params for K=2)."""

    def __init__(self, num_shards: int):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2))
        self.fc = nn.Sequential(nn.Linear(4096, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, num_shards))

    def forward(self, x):
        return self.fc(self.f(x).flatten(1))


class BasicBlock(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(o)
        self.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(o)
        self.sc = nn.Sequential() if stride == 1 and i == o else nn.Sequential(
            nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        out = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(out)) + self.sc(x))


class ResNet18(nn.Module):
    """CIFAR ResNet-18 (3x3 stem, no max-pool), width multiplier w (w=1 -> 11.2M params)."""

    def __init__(self, num_classes: int = 10, w: float = 1.0):
        super().__init__()
        c = [int(64 * w), int(128 * w), int(256 * w), int(512 * w)]
        self.stem = nn.Sequential(nn.Conv2d(3, c[0], 3, 1, 1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU())
        layers, i = [], c[0]
        for k, o in enumerate(c):
            for s in ([1, 1] if k == 0 else [2, 1]):
                layers.append(BasicBlock(i, o, s)); i = o
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(c[3], num_classes)

    def forward(self, x):
        x = self.layers(self.stem(x))
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


def make_model(arch: str, num_classes: int = 10) -> nn.Module:
    if arch == "sisanet":
        return SISANet(num_classes)
    if arch == "resnet18":
        return ResNet18(num_classes)
    if arch == "resnet18_half":
        return ResNet18(num_classes, w=0.5)
    raise ValueError(arch)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def model_size_mb(m: nn.Module) -> float:
    return sum(p.numel() * p.element_size() for p in m.state_dict().values()) / 2**20


# ----------------------------------------------------------------------------- training
class PauseRequested(Exception):
    """Raised after a checkpoint is written because results/PAUSE exists (shift ended)."""


@dataclass
class Cost:
    """Hardware-independent cost counters."""
    samples_processed: int = 0
    epochs: int = 0
    optimizer_steps: int = 0
    wall_seconds: float = 0.0

    def add(self, other: "Cost") -> "Cost":
        return Cost(self.samples_processed + other.samples_processed, self.epochs + other.epochs,
                    self.optimizer_steps + other.optimizer_steps, self.wall_seconds + other.wall_seconds)


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 128
    lr: float = 0.05
    weight_decay: float = 5e-4
    optimizer: str = "sgd"          # sgd (momentum 0.9, nesterov) | adam
    schedule: str = "cosine"        # cosine | none
    label_smoothing: float = 0.0
    patience: int = 7               # early stopping on val loss
    min_delta: float = 5e-4
    augment: bool = True


def _optimizer(model, cfg: TrainConfig):
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9, nesterov=True, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    raise ValueError(cfg.optimizer)


@torch.no_grad()
def evaluate(model: nn.Module, data: DeviceData, batch_size: int = 1000, criterion=None) -> dict:
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    for xb, yb in data.batches(batch_size, shuffle=False, augment=False):
        out = model(xb)
        if criterion is not None:
            loss_sum += criterion(out, yb).item() * len(yb)
        correct += (out.argmax(1) == yb).sum().item(); n += len(yb)
    return {"acc": correct / max(n, 1), "loss": loss_sum / max(n, 1) if criterion else None, "n": n}


@torch.no_grad()
def predict_proba(model: nn.Module, data: DeviceData, batch_size: int = 1000) -> torch.Tensor:
    model.eval()
    return torch.cat([F.softmax(model(xb), 1) for xb, _ in data.batches(batch_size, False, False)])


def train(model: nn.Module, train_data: DeviceData, val_data: DeviceData, cfg: TrainConfig, seed: int,
          ckpt_path: Path | None = None, log=print, replay_fn=None) -> tuple[nn.Module, Cost, list]:
    """Train with early stopping on val loss (restore best). Resumable from ckpt_path.
    replay_fn(batch_size) -> (xb, yb) optional extra normalised samples concatenated to each batch.
    Raises PauseRequested after checkpointing when results/PAUSE exists."""
    model.to(DEVICE)
    opt = _optimizer(model, cfg)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs) if cfg.schedule == "cosine" else None
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    g = torch.Generator().manual_seed(seed)
    state = {"epoch": 0, "best_loss": float("inf"), "best_state": None, "bad": 0, "history": [],
             "cost": asdict(Cost())}
    if ckpt_path and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        if sched and ck.get("sched"):
            sched.load_state_dict(ck["sched"])
        g.set_state(ck["gen"].cpu()); state = ck["state"]
        log(f"resumed from {ckpt_path} at epoch {state['epoch']}")
    cost = Cost(**state["cost"])
    while state["epoch"] < cfg.epochs:
        model.train()
        t0 = time.perf_counter(); sync()
        tl, tc, tn = 0.0, 0, 0
        for xb, yb in train_data.batches(cfg.batch_size, shuffle=True, augment=cfg.augment, generator=g):
            if replay_fn is not None:
                rx, ry = replay_fn(len(yb))
                if rx is not None:
                    xb = torch.cat([xb, rx]); yb = torch.cat([yb, ry])
            opt.zero_grad(set_to_none=True)
            out = model(xb); loss = crit(out, yb)
            loss.backward(); opt.step()
            tl += loss.item() * len(yb); tc += (out.argmax(1) == yb).sum().item(); tn += len(yb)
            cost.optimizer_steps += 1
        if sched:
            sched.step()
        v = evaluate(model, val_data, criterion=crit) if len(val_data) else {"acc": None, "loss": tl / tn}
        sync(); dt = time.perf_counter() - t0
        cost.samples_processed += tn; cost.epochs += 1; cost.wall_seconds += dt
        state["epoch"] += 1
        state["history"].append({"epoch": state["epoch"], "train_loss": tl / tn, "train_acc": tc / tn,
                                 "val_loss": v["loss"], "val_acc": v["acc"], "seconds": dt})
        log(f"epoch {state['epoch']:3d} train {tl/tn:.4f}/{tc/tn:.4f} val {v['loss']:.4f}/{v['acc']} {dt:.1f}s")
        if v["loss"] < state["best_loss"] - cfg.min_delta:
            state["best_loss"] = v["loss"]; state["bad"] = 0
            state["best_state"] = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            state["bad"] += 1
        stop = state["bad"] >= cfg.patience
        state["cost"] = asdict(cost)
        if ckpt_path and (PAUSE_FILE.exists() or not stop):
            Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict() if sched else None, "gen": g.get_state(), "state": state},
                       ckpt_path)
        if stop:
            log(f"early stop at epoch {state['epoch']}")
            break
        if PAUSE_FILE.exists():
            log("PAUSE requested: checkpoint written, exiting")
            raise PauseRequested(str(ckpt_path))
    if state["best_state"] is not None:
        model.load_state_dict(state["best_state"])
    if ckpt_path and Path(ckpt_path).exists():
        Path(ckpt_path).unlink()  # finished: the result file is the record
    return model, cost, state["history"]


# ----------------------------------------------------------------------------- experiment ids / results
def exp_id(dataset: str, system: str, config: str, deleted: str | None, seed: int) -> str:
    """e.g. cifar10__S2__K2R5rho30__del-dog__s0"""
    return f"{dataset}__{system}__{config}__del-{deleted or 'none'}__s{seed}"


def result_path(eid: str) -> Path:
    return RESULTS_RAW / f"{eid}.json"


def result_exists(eid: str) -> bool:
    return result_path(eid).exists()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def environment_info() -> dict:
    import torchvision
    try:
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        chip = platform.processor()
    return {"chip": chip, "platform": platform.platform(), "python": sys.version.split()[0],
            "torch": torch.__version__, "torchvision": torchvision.__version__, "numpy": np.__version__,
            "device": str(DEVICE)}


def write_result(eid: str, payload: dict) -> Path:
    """Atomic write of results/raw/<eid>.json with provenance."""
    RESULTS_RAW.mkdir(parents=True, exist_ok=True)
    payload = {"exp_id": eid, "git_commit": git_commit(), "environment": environment_info(),
               "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **payload}
    p = result_path(eid); tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=_json_default))
    tmp.replace(p)
    cooldown_wait()  # safe point: result saved, next experiment's timer not started yet
    return p


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Cost):
        return asdict(o)
    raise TypeError(type(o))


def array_digest(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:12]
