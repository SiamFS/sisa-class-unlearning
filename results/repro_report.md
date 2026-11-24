# Reproduction report (Phase 1) — audits a–e and Gate A

Written 25 Nov 2026 (Shift 1). Original code = commit **f8b5c9f** (paper era, 42k/6k/12k split), run unchanged on
the M5 Pro except: device → MPS, `torch.manual_seed(0)` (the original seeds nothing in torch), K/R in `config.py`,
and one symlink so the unlearning script finds `training.txt` (`scripts/p1a_repro.sh`). Deleted class: dog; 1 seed.
All numbers below are read from `results/raw/p1a__*.json` (parsed from the original pipeline's own output by
`src/p1a_collect.py`, or computed by `src/p1a_gate_audit.py` / `src/p1a_aggregation.py`). Table: `results/p1a_table.md`.

**Timing caveat.** The first P1A runs shared the GPU with the main S3 job, so their wall-clock times are inflated.
All timings quoted below come from the solo reruns (`p1a_2x{3,5}solo`). The solo runs also give a second accuracy
sample: 70.97% (2×3) and 71.89% (2×5) before deletion (MPS non-determinism), consistent with (a).

## a) Does the reproduction match?
Model 4 (gated), dog deleted:

| Setup | Acc before: paper → M5 | Acc after (paper's definition): paper → M5 |
|---|---|---|
| 2×3 | 73.12 → 71.72 (−1.40) | 70.12 → 69.68 (−0.44) |
| 2×5 | 72.55 → 70.37 (−2.18) | 70.17 → 68.88 (−1.29) |

Within 0.4–2.2 points with one seed, on a different GPU backend, with torch seeding added. **Verdict: reproduced
within plausible seed/hardware noise.** The split is the paper's (the code merges train+test: 70/30 then 1:2 →
42k/6k/12k), so the reviewers' remark that numbers "depend on the split" is settled: the paper used f8b5c9f's split.
Two definitions in the original evaluation inflate the headline numbers and are fixed in the main study:
1. "Accuracy after unlearning" is computed on **accepted predictions only**: images whose gate confidence < 0.60 or
   top-2 margin < 0.08 are dropped from the denominator (2×5: 10,750 of 12,000 accepted; the 1,250 rejected images
   are not counted as errors). With all images counted, 2×5 after-accuracy is 66.11%, not 68.88%.
2. The test set still contains the deleted class (1,200 dog images that can only be wrong). Retain accuracy (dog
   excluded) is 73.45% (2×5) / 74.16% (2×3).

## b) Which configuration produced Table I (73.1%, 55.4 s)? (R3.5)
Checked against the PDF text: Table I (2 shards × 5 slices, 30% replay) reports 73.1% / 70.7% / 55.4 s. No Table II
row has these values. The 2×5 rows are Model 3 (replay, no gate) 64.17% / 63.74 s and Model 4 (gate) 72.55% / 93.11 s.
73.1% is numerically closest to **2×3 Model 4 (73.12%)**, whose train time (95.53 s) does not match 55.4 s, and
55.4 s lies between the 2×5 Model 2 (39.03 s) and Model 3 (63.74 s) times. The code at f8b5c9f has no replay-ratio
sweep and Models 1–3 are in no commit, so Table I cannot be regenerated. **Conclusion: Table I does not correspond to
any Table II configuration and cannot be traced to code; the conclusion's 73.1% claim is unsupported.** Table I is
dropped from the revision; the replay trade-off is re-measured (replay-cap sweep on the main system).

## c) Gate dependency audit (R2.1, R3.1)
`p1a__f8b5c9f__K2R{3,5}__gate-audit-dog__s0.json`. The original unlearning prints "Skipping gating network
retraining": the deployed gate is the one trained with the class→shard map that includes dog.
- The stale gate routes **78.7%** of dog test images to dog's former shard (shard 2 = {automobile, cat, dog, horse, truck}).
- A gate **retrained without dog** (the original code's own `train_gating(excluded_classes=[dog])`) still routes
  **84.0%** of dog images to that shard, because dogs look like cats, which live there.
- Retain accuracy: stale 73.45% → retrained 75.06% (2×5); 74.16% → 75.34% (2×3). Gate retraining: 63.6 s / 56.7 s
  (shared GPU; inflated).
**Verdict: the original Model 4 is NOT exact** — a deployed trained component (the gate) was fitted on dog data.
Importantly, the audit also shows that **behavioural tests cannot detect this**: routing of deleted-class images is
nearly the same for a gate that saw dog and one that never did, just as an empty confusion-matrix column says nothing
(dog accuracy is 0% for both). Exactness must be verified by lineage (which data each deployed component was trained
on) plus equivalence with a from-scratch build — the V&V procedure adopted in `results/requirements.md` (R-ERASE).
Retraining the gate costs little and slightly improves retain accuracy, so S3 retrains it on every deletion.

## d) Cost-accounting audit (R3.3)
Solo timings (alone on the GPU): `p1a__f8b5c9f__K2R{3,5}solo__del-dog__s0.json`; Model 1 (baseline CNN, reimplemented,
same network/hyperparameters, paper split): `p1a__model1__sisanet__del-dog__s0.json` (82.41% vs paper 81.67%).
2×5, dog: the original deletion retrains dog's slice and the one after it (shard 2 slices 3–4; slice 2's model is
removed). Three accountings of the same deletion on the M5 Pro:

| Accounting | Ours (M5 Pro, solo) | vs Model 1 full retrain (106.24 s) | Paper |
|---|---|---|---|
| (1) per-slice average (paper's "A.RT") | 18.49 s / 2 slices = 9.2 s | 11.5× | 16.10 s vs 69.86 s = 4.3× |
| (2) end-to-end, slices + gate retrain (needed for exactness, (c)) | 18.49 + 30.09 = 48.6 s | 2.2× | not reported |
| (3) end-to-end, original Model 4 as run (stale gate, not exact) | 18.49 s | 5.7× | — |

(2) is the honest number and the one used in the main study (`ttc_seconds`, all steps, plus samples processed).
The per-slice average overstates the saving about 5× relative to (2). Model 1 is also far more accurate after the
deletion (85.19% retain accuracy vs 74.62% for Model 4 at 2×5): the original sharded design bought its speed with
~10 points of accuracy. Gate training (30 s) costs more than the retrained slices (18 s).

## e) Aggregation rule
`p1a__f8b5c9f__K2R{3,5}__aggregation-dog__s0.json`, post-unlearning shard models, all 12k test images:

| Rule | 2×5 retain acc | 2×3 retain acc |
|---|---|---|
| Eq. (3) max confidence over shards | 58.14% | 60.19% |
| Eq. (19) sum of probabilities | 57.89% | 59.80% |
| gate, hard routing to one shard (what the code does), stale gate | 73.45% | 74.16% |
| gate, hard routing, gate retrained without dog | 75.06% | 75.34% |

Eq. (3) and Eq. (19) differ by < 0.4 points; learned routing adds ~15 points. **Decision:** one rule per system:
learned hard routing for the gated systems (S3/S4), max-softmax over shards (Eq. 3) for the router-free variant (S2),
mean softmax for random SISA (S1), minimum anomaly score for ARCANE (S5). Eq. (19) is not used.

## Gate A verdict
**Reproduction succeeded within noise; the original system's claims are partly invalid** (not exact because of the
gate; savings inflated by per-slice accounting; after-accuracy inflated by rejecting uncertain predictions; Table I
untraceable). This is consistent with the plan already in force: the main study uses the lineage-keyed
reimplementation (S3, gate retrained, exact by construction; `results/exactness_proof.md`) on the 45k/5k/10k split with
the official test set held out, end-to-end TTC, and all images counted. Continue with Phase 2 as planned.
