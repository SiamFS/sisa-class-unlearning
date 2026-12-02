# Analysis of the original code (P0.3)

Source: https://github.com/SiamFS/sisa-class-unlearning, cloned read-only to `work/original_repo`.
HEAD = `ef7cdb9` (2026-08-31). **Paper-era commit = `f8b5c9f` "V5.1" (2025-10-08)** — see §1.
Written 2026-11-24 from reading the code (not yet executed). Items marked VERIFY need a run.

## 1. Which version produced the paper's numbers?
| Commit | Date | Split in `load_dataset()` | Sizes |
|---|---|---|---|
| ef7cdb9 (HEAD) | 2026-08-31 | official 10k test held out; 50k pool split 90/10 | 45k / 5k / 10k |
| f5890fd | 2026-08-27 | official test held out; pool split 88/12 | 44k / 6k / 10k |
| **f8b5c9f (V5.1)** | 2025-10-08 | **train+test merged (60k); 70/30, then 30% split 1:2** | **42k / 6k / 12k** |

The paper's 70/10/20 split (42k/6k/12k) matches only `f8b5c9f`, so the paper's numbers come from that commit (or an
earlier one) and **not** from HEAD. f8b5c9f's default config is 2 shards × 5 slices (HEAD: 2×3), which matches Table I's
"2×5, 30% replay". Phase 1 should reproduce **f8b5c9f** first (paper split). HEAD can serve as a cleaned-up second
reference. VERIFY: whether older commits (9b1e925 and earlier) also produce 42k/6k/12k under different file names.

## 2. What the code implements (HEAD; f8b5c9f has the same structure)
Pipeline: `data_processing/entry_data_processing.py` → `training/entry_training.py` → `unlearning/sisa_unlearning.py --class-name X` → `search.py`.

**Sharding (`sharding.py`) — class-ISOLATED shards, not random.** Every class goes whole into exactly one shard. The
classes are sorted by size (all equal on CIFAR-10, so the order is 0..9) and assigned greedily to the least-loaded
shard. With 2 shards: shard 1 = {0,2,4,6,8} (airplane, bird, deer, frog, ship) and shard 2 = {1,3,5,7,9} (automobile,
cat, **dog**, horse, truck). `NUM_SHARDS > num_classes` is rejected. The paper describes the class-aware design as being
about *slices*; in code the shards are class-disjoint too. A class deletion therefore touches ONE shard.

**Slicing (`slicing.py`) — class-sequential, equal-size slices.** Within a shard the classes are concatenated in label
order and cut into `num_slices` equal chunks, so **a class can straddle two slices** (2×3: 22.5k per shard → 7.5k per
slice, 4.5k per class). The paper's "each slice holds a disjoint set of classes" is only approximately true. The deleted
class's first slice decides where retraining starts.

**Training (`entry_training.py`, `train_model.py`).** Per shard, slices are trained incrementally: slice j starts from
slice j−1's checkpoint (`slice_{j}_model_*.pth` saved after each slice). `active_classes` = the classes seen up to slice
j; validation is filtered to them. Replay: a class-wise buffer of earlier slices; each batch = (1−ρ)·64 slice samples +
ρ·64 replay samples (ρ = REPLAY_RATIO = 0.3). `USE_SMART_REPLAY=True` selects `smart_replay.py` (importance ×
temporal-decay sampling, ≤ 1000 samples per class). Every shard model has a full 10-way output head.

**Shard model `SISANet`.** 3 × [Conv3×3 → BN → ReLU → MaxPool] (32/64/128 ch) → Dropout 0.5 → FC 2048→256 → BN → ReLU →
Dropout 0.5 → FC 256→10. 621,322 parameters (counted). This is a small CNN; it explains the ~82% baseline.

**Gate `GatingNetwork`.** 2 × [Conv → BN → ReLU → MaxPool] (32/64) → FC 4096→128 → Dropout 0.2 → FC 128→K. 544,258 parameters at K=2 (counted) — almost as large as a shard model, so gate+1 shard (1.17 M) ≈ querying both shards (1.24 M) at K=2: the "cheaper inference" claim needs measuring (C2). Trained as a
K-way *shard classifier*: label = `class_to_shard_map[y]`, data = all training slices, its own internal 80/20
stratified split (not the official validation set). Adam, lr = 8e-4, batch 128, early stopping on val loss.

**Inference / aggregation (`plots._run_sisa_batch`).** The gate's argmax picks ONE shard; the prediction is the argmax
of that shard model's softmax over all 10 classes. Optional margin/threshold logic (`CONFIDENCE_THRESHOLD=0.60`,
`GATING_MARGIN_THRESHOLD=0.08`). **Neither of the paper's Eq. 3 (max confidence over shards) nor Eq. 19 (sum of
probabilities) is what the gated path does: it is hard routing.** VERIFY how Model 2/3 (no gate) were aggregated; that
code is not in the repo (§4).

**Unlearning (`sisa_unlearning.py`).** (1) data removal: the class's samples are deleted from the slice files and
metadata; slice states = empty / has_data / deleted. (2) Only the affected shard is retrained from the first affected
slice onward, starting from the previous slice's checkpoint; the replay buffer is filtered to drop the deleted class.
(3) `_retrain_gating_network()` returns immediately when `UNLEARNING_RETRAIN_GATING=False` (default), so
`gating_update_time = 0` and **the gate keeps weights fitted on dog images, with dog → shard 2 still encoded**. When the
flag is True, the gate is retrained with `excluded_classes=[c]` and its time is added.
Timing: `pure_unlearning_time = data_removal + retraining (all affected slices, wall-clock incl. per-slice eval) +
gate_update`. VERIFY how the paper's "per-slice average" was derived (it does not appear in this code path; it may come
from logs or plots).

**MIA (`_membership_inference_attack`).** A loss-threshold attack: members = deleted-class *training* samples (up to
`MIA_MAX_MEMBER_SAMPLES=2000`, captured before deletion); non-members = deleted-class *test* samples; both are scored
through gate + shard models; AUC of −loss; the groups are balanced. The pass rule is |AUC − 0.5| ≤ 0.05. Notes: (a) no
logistic-regression attack model; (b) the target should be the *retrain-from-scratch (S0)* AUC, not 0.5; (c) only one
attack feature (loss). Reuse the members/non-members construction and replace the pass rule with comparison to S0.

## 3. Hyperparameters → `results/original_hyperparams.md`

## 4. Code ↔ paper disagreements (each feeds the repro report)
1. **Split**: HEAD 45k/5k/10k vs paper 42k/6k/12k → use f8b5c9f (§1).
2. **Shards are class-isolated**, not just slices; the paper does not say this clearly.
3. **Slices are not class-disjoint** (equal-size cuts let a class straddle a boundary).
4. **Aggregation**: the code uses hard gate routing; the paper gives Eq. 3 (max) and Eq. 19 (sum) — neither is the gated path.
5. **Gate never retrained by default** (R2.1/R3.1 confirmed in code): `UNLEARNING_RETRAIN_GATING=False`.
6. **Gate training split**: the gate uses an internal 80/20 split of the training slices, not the 6k validation set.
7. **Unlearning label smoothing at f8b5c9f = 0.05 vs training 0.15** — the before/after comparison mixes an objective
   change with unlearning (HEAD fixed it: UNLEARNING_LABEL_SMOOTHING = LABEL_SMOOTHING).
8. **Models 1–3 are not in the repo** (no baseline CNN full-retrain script, no balanced-slicing SISA, no no-gate
   ensemble) in ANY commit. They must be reimplemented in `src/` from the paper's description using the same SISANet.
9. **Hardware/hyperparameters missing from the paper** are in config (below): Adam, lr 8e-4, wd 5e-4, batch 64,
   ≤ 80 epochs, patience 7, label smoothing 0.15.
10. **MIA target** is 0.5, not the retrain-from-scratch value; it is a loss-threshold attack, not a learned attack.
11. **Device**: `DEVICE = cuda if available else cpu` (create_model.py) → patch to MPS for reproduction
    (`torch.device('mps')`), plus `torch.mps.manual_seed` in `set_seed`. CPU fallback would be very slow.
12. **Data location**: `config.get_data_dir()` = `<repo>/data`. Point the reproduction at our `data/` (CIFAR-10 already
    downloaded there) via a symlink in the reproduction worktree, not by re-downloading.

## 5. Plan consequence for Phase 1
- Make a git worktree of f8b5c9f in `work/repro_f8b5c9f/` (never commit/push it), patch ONLY the device (+ seed) and the
  data dir, and run its pipeline for 2×3, 2×5, 3×3, 3×5 with dog → that gives Model 4 (gate not retrained) on the paper split.
- Rerun with `UNLEARNING_RETRAIN_GATING`-equivalent ON (f8b5c9f may lack the flag → use HEAD's `_retrain_gating_network`
  logic or our src/ implementation) for the gate audit.
- Models 1–3: implement in `src/` with the identical SISANet and recipe.
