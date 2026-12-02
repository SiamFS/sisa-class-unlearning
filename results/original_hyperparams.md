# Original hyperparameters (from config.py; HEAD ef7cdb9 vs paper-era f8b5c9f)

| Parameter | f8b5c9f (paper) | HEAD ef7cdb9 | Notes |
|---|---|---|---|
| Split (train/val/test) | 42k / 6k / 12k (60k merged, 70/10/20, seed 42, stratified) | 45k / 5k / 10k (official test held out) | paper = f8b5c9f |
| NUM_SHARDS × NUM_SLICES (default) | 2 × 5 | 2 × 3 | CLI `--num-shards/--num-slices` |
| Shard model | SISANet, 3 conv blocks 32/64/128 + FC 256, dropout 0.5 | same | 621,322 params |
| Gate | 2 conv 32/64 + FC 128, dropout 0.2 | same | 544,258 params (K=2) |
| Optimizer | Adam, weight decay 5e-4 | Adam, weight decay 5e-4 | no LR schedule |
| LEARNING_RATE | 8e-4 | 8e-4 | |
| BATCH_SIZE | 64 | 64 | gate: 128 |
| MAX_EPOCHS | 80 | 80 | gate: 25 at f8b5c9f, 80 at HEAD |
| Early stopping | val loss, patience 7, min_delta 5e-4, restore best | same | gate patience 4 at f8b5c9f, 7 at HEAD |
| LABEL_SMOOTHING (training) | 0.15 | 0.15 | |
| UNLEARNING_LABEL_SMOOTHING | **0.05** | 0.15 (= training) | f8b5c9f confounds the before/after comparison |
| UNLEARNING_LEARNING_RATE | 4e-4 | 4e-4 | |
| UNLEARNING patience / min_delta | 7 / 5e-4 | 7 / 5e-4 | |
| REPLAY_RATIO (training / unlearning) | 0.3 / 0.3 | 0.3 / 0.3 | fraction of each 64-batch |
| USE_SMART_REPLAY | True | True | ≤ 1000 samples per class; decay 0.95; weights 0.7 importance / 0.3 temporal |
| Augmentation | flip + color jitter (0.2/0.2/0.2/0.1 at f8b5c9f) | adaptive levels (minimal/light/moderate), no crop | no random crop |
| CONFIDENCE_THRESHOLD / GATING_MARGIN | 0.60 / 0.08 | 0.60 / 0.08 | routing guard |
| UNLEARNING_RETRAIN_GATING | flag absent (gate never retrained) | False (default) | R2.1 / R3.1 |
| MIA | — (VERIFY at f8b5c9f) | loss-threshold AUC, ≤ 2000 members, pass if \|AUC−0.5\| ≤ 0.05 | |
| RANDOM_SEED | 42 | 42 | DETERMINISTIC_CUDNN True (no effect on MPS) |
| Device | cuda / cpu | cuda / cpu | patch to mps |
