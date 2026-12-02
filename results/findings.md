# Findings (evidence-linked; the paper's Results/Discussion are written from this file)

Each finding: claim · numbers · source files · supports / contradicts our design. Updated after each experiment group
with `src/summarize.py` (`results/summary_*.csv`).

## Group P1 — reproduction of the original system (25 Nov, Shift 1)
F1. **The original paper's numbers reproduce within noise on the M5 Pro.** Model 4 accuracy before deletion
71.72% (2×3) / 70.37% (2×5) vs paper 73.12 / 72.55; after-deletion (paper's definition) 69.68 / 68.88 vs 70.12 / 70.17.
Source: `raw/p1a__f8b5c9f__K2R{3,5}__del-dog__s0.json`, `p1a_table.md`. Neutral (validates the starting point).

F2. **The original evaluation inflated after-deletion accuracy** by excluding rejected (low gate confidence)
predictions: 2×5 counts 10,750 of 12,000 images; with all images 66.11% instead of 68.88%.
Source: `raw/p1a__f8b5c9f__K2R5__gate-audit-dog__s0.json` (stale_gate). Contradicts the original paper; motivates
counting every image.

F3. **Behavioural tests cannot verify router exactness.** The stale gate routes 78.7% of dog test images to dog's
former shard; a gate retrained without dog routes 84.0%. Dog accuracy is 0% in both. Retraining the gate improves
retain accuracy (73.45 → 75.06%, 2×5). Source: `raw/p1a__*__gate-audit-dog__s0.json`. Supports lineage-based V&V
(R-ERASE) and gate retraining (S3).

F4. **Aggregation rule matters little without a router, a lot with one.** Eq. 3 (max confidence) 58.14% vs Eq. 19
(sum) 57.89% retain accuracy; learned hard routing 73.45–75.06% (2×5). Source: `raw/p1a__*__aggregation-dog__s0.json`.
Supports keeping a learned router.

## Group S3 seed 0 — main system, all 10 classes (25 Nov, Shift 1; seeds 1–2 pending)
F5. **S3 keeps 86.0% retain accuracy after a class deletion** (mean of 10 classes, seed 0; range 84.7–87.6%);
original 10-class system 85.52% test accuracy, routing accuracy 94.1%. Forget accuracy 0 for every class (the class
row no longer exists). Source: `summary_deletions.csv` (S3cap875nat), `raw/cifar10__S3cap875nat__*__s0.json`.
S0 comparison pending (R-UTIL).

F6. **TTC is decided by slice position, not by the class.** Mean TTC 337 s; a class in the last slice costs only the
gate retrain (horse 45 s, truck 42 s); a class in the first slice of the 6-class shard costs 689 s (bird, 5 slices
retrained). Gate retraining is 31–62 s per deletion. Source: `summary_deletions.csv`. Supports the slice-order
experiment (MUST, queued) as the main C2 lever; S0 baseline pending (R-TTC).

F7. **The learned router is worth ~17 points.** Same specialists, max-softmax routing (S2) 68.6% vs gate (S3) 86.0%
retain accuracy; cosine-prototype routing 38.1%. S2 saves only the gate retrain (292 vs 337 s). Source:
`summary_systems.csv`. Supports S3 over S2.

F8. **MIA on deleted-class training images is at chance for S3** (mean AUC 0.500, range 0.477–0.543, seed 0).
Expected: the deployed system has no row for the class, so deleted images get confidence spread over other classes
alike for members and non-members. Target = S0 AUC (pending). Source: `summary_deletions.csv`.

## Group S0 seed 0 + inference benchmark + P1A cost audit (25 Nov, Shift 1)
F9. **At the default replay cap (0.875) S3 fails both pre-registered efficiency/utility thresholds against S0.**
S0 (monolithic ResNet-20 retrained without c): retain 90.4%, mean TTC 538 s (439–692 s). S3: retain 86.0% (−4.4 points;
R-UTIL needs ≥ −3), TTC 337 s = 1.60× faster (R-TTC needs ≥ 2×). Seed 0 only. Source: `summary_systems.csv`.
**Contradicts** the original paper's 4–7× claim; motivates the replay-cap and slice-order experiments (queued).

F10. **MIA target met trivially:** S0 AUC 0.496 vs S3 0.500 (seed 0); both systems have no output for c.
Source: `summary_systems.csv`. Supports R-FORGET for S3 (not discriminative between exact systems).

F11. **Inference: the gate keeps S3 close to a single model; ARCANE does not.** Batch-1 latency S0 1.80 ms,
S3 2.65 ms (1.47×), S1/S2 4.0 ms (2.2×: every shard evaluated), S5 16.1 ms (8.9×: ten models); throughput at batch
1000: S0 36.7k, S3 31.1k, S1/S2 18.1k, S5 3.7k img/s. Deployed model size 1.05 / 2.39 / 2.09 / 10.45 MB.
Source: `raw/bench__inference.json`. Supports S3 for R-LAT (pass); S1/S2 marginally fail, S5 fails.

F12. **Old cost accounting overstated the saving ~5×.** Original 2×5 system (solo timings): per-slice average 9.2 s
(11.5× vs Model 1's 106.2 s full retrain), end-to-end incl. the gate retraining needed for exactness 48.6 s (2.2×).
Model 1 keeps 85.2% retain accuracy vs 74.6% for the old sharded Model 4. Source: `raw/p1a__*solo*`,
`raw/p1a__model1__*`, `repro_report.md` d. Contradicts the original paper; supports end-to-end TTC.

## Group S4, availability, replay cap 0.5 (seed 0; 25 Nov, Shift 1)
F13. **Replay cap is the main cost lever and is cheap in accuracy.** Cap 0.875 → 0.5: mean TTC 337 → 225 s
(speed-up vs S0 1.60× → 2.40×, now passing R-TTC) for −0.9 points retain accuracy (86.0 → 85.1%). R-UTIL (−3 vs S0)
still fails (−5.3). Source: `summary_systems.csv` (S3cap500nat). Supports the C2 trade-off framing. Cap 0.3 running.

F14. **Retraining the gate buys exactness, not accuracy.** S4 (stale gate) retain 85.99% vs S3 86.03%; the gate retrain
is 31–62 s of S3's TTC. Source: `summary_systems.csv` (S4cap875; seed-0 S4 specialists were an independent build,
see DECISIONS 25 Nov). Supports the paper's point that the stale router is invisible to accuracy checks (F3).

F15. **Degraded mode during a rebuild keeps part of the service compliant.** Serving only the shard that never held
c keeps 4/9 (c in the animal shard) or 6/9 (c in the vehicle shard) of the remaining classes available at 95.2% /
87.6% accuracy on those classes (retain accuracy over all remaining classes 42.3% / 58.4%). Adding the affected
shard's last compliant checkpoint under max-softmax routing does NOT help (it often hurts: a one-class checkpoint
outputs probability 1 and wins every query, 11.1% retain accuracy). Source: `raw/cifar10__availability__S3cap875nat__del-all__s0.json`.
Negative result for naive prefix serving; a router over available components would be needed.

## Group replay cap 0.3 + slice ordering (seed 0; 25 Nov, Shift 1)
F16. **Replay-cap sweep (S3, seed 0):** cap 0.875 / 0.5 / 0.3 → retain 86.0 / 85.1 / 83.4%, mean TTC 337 / 225 / 183 s,
speed-up vs S0 (538 s) 1.60 / 2.40 / 2.94×. Each halving of replay saves ~1/3 of TTC for ~1–2 points. No setting
reaches S0's 90.4% (R-UTIL fails at all caps). Source: `summary_systems.csv`. Core C2 trade-off curve.

F17. **Ordering slices by deletion likelihood cuts expected TTC by 24% at no accuracy cost.** Under the assumed
Zipf request distribution, expected TTC 281 s (natural order) → 213 s (likely-deleted classes last); S0 543 s, so
2.55× vs 1.93×. Retain 85.95% vs 86.03%. Uniform-average TTC barely moves (324 vs 337 s): the gain exists only if
the request distribution is known. Source: `summary_deletions.csv` (S3cap875by vs S3cap875nat), weights
`src/run_s3.deletion_likelihood`. Supports the order decision in the architecture.

## Group S1 seed 0 + S5 seed 0 (25 Nov, Shift 1)
F18. **Random-placement SISA keeps accuracy but saves no time on class requests.** S1 (K=2, R=1): retain 89.5%
(S0 90.4%, S3 86.0%), mean TTC 559 s ≈ S0's 538 s (every shard holds every class, so every shard retrains), batch-1
latency 4.0 ms (both shards evaluated). Ideal-parallel TTC (both shards retrained at once on two devices) would be 304 s: slightly faster than S3 on one device at cap 0.875 (337 s), slower than S3 at cap 0.5 (225 s), and it needs twice the hardware; initial build 742 s sequential, 385 s ideal-parallel.
Source: `summary_systems.csv` (S1), `raw/cifar10__S1__*__s0.json`. Neutral-to-supporting: S3 is the only design with a
real TTC saving at moderate accuracy cost; S1 is the accuracy-preserving but non-saving point.

F19. **Our ARCANE reimplementation does not reproduce the paper's accuracy.** Faithful one-class objective
(ResNet-20, fixed centre, affine-free BN, 50 epochs): 12.8% test accuracy (10 classes), retain 14.1% after a
deletion; per-model own-class-vs-rest AUC 0.41–0.69 (mean 0.548) and output spread 0.004 → near-collapsed
representations. TTC is ~0 (drop the model). ARCANE reports 89.3% on CIFAR-10 with a Wide ResNet. Source:
`raw/cifar10__S5__arcane_e50_m1__*`, `raw/cifar10__S5diag__*`. A bias-free (no-BN) remedy variant is running. Must
be reported as a reimplementation limitation, not as evidence against ARCANE's design.

F20. **The collapse is not an implementation detail of BatchNorm.** Bias-free remedy (no BN at all): 15.0% test
accuracy, own-vs-rest AUC 0.564, output spread 0.0046 (still collapsed). Source: `raw/cifar10__S5__arcane_e50_m1_nobn__*`.
Interpretation for the design space: per-class placement removes every negative example from every component; with
in-distribution data only and a one-class objective, the components cannot separate classes on CIFAR-10. ARCANE's
reported 89.3% could not be reproduced (no official code; Wide ResNet not used; possible undocumented details). The
paper must state this plainly and present S5 as "ARCANE-style, our reimplementation".

## Group exactness at full scale on MPS (seed 0; 25 Nov, Shift 1)
F21. **The unlearned S3 system is bitwise identical to a from-scratch build, at full scale, on the MPS GPU.**
For del(airplane) and del(dog), two independent scratch builds (empty stores, never saw the class) and the unlearned
system (rebuilt through the store of the original system) agree on 100% of the 10,000 test predictions, and every
parameter and buffer of all 10 deployed components (9 specialist checkpoints + gate) is identical (max |Δw| = 0).
The two scratch builds are also identical to each other, i.e. the MPS noise floor is zero for this pipeline
(torch 2.15, M5 Pro). This upgrades the planned statistical test to bitwise exactness; it relies on observed MPS
determinism in this setup, which PyTorch does not guarantee in general. Source: `summary_noise_floor.csv`,
`raw/cifar10__S3scratch__*`, `raw/cifar10__S3scratchweights__*`. Strongly supports C3 / R-ERASE.

## Group sequential workload (seed 0; 25 Nov, Shift 1)
F22. **Sequential requests get cheaper for S3 because rebuilds leave reusable prefixes.** Five requests in three random
orders, store seeded with only the original components: per-request TTC 20–611 s; cumulative after five requests
964 s on average (528–1,189 s). A monolithic system pays a full retrain per request (S0 single-deletion mean 538 s;
≈2,690 s for five, modelled from measured single deletions, not run). Retain accuracy rises as classes are removed
(e.g. 87.6 → 92.5%) because fewer classes remain. Source: `raw/cifar10__seqS3__*__s0.json` (first, cache-contaminated
runs set aside in `results/superseded/`). Supports S3 under request streams.

F23. **ARCANE-style S5 handles streams at zero cost but stays inaccurate:** retain 14–16% after one request, 19.5–25.5%
after five (fewer classes left to confuse). Source: `raw/cifar10__seqS5__*__s0.json`.

F24. **Seed 1 confirms seed 0** (seeds 0+1, 20 deletions each): S3 retain 85.96%, mean TTC 328 s; S0 retain 90.40%, TTC 545 s (S3 1.66× faster, −4.4 points). Source:
`summary_systems.csv`. S1/S5 seeds 1–2 and all seed-2 runs pending.

## Group S3 seed 2 — main system complete at 3 seeds (26 Nov, Shift 2)
F25. **S3 is stable across seeds.** 30 deletions (10 classes × seeds 0–2): retain 86.00% (95% CI ±0.36; per seed
86.03 / 85.89 / 86.09), mean TTC 326 s (±81 s; the spread is the slice-position effect of F6, per seed 337 / 320 / 322),
MIA AUC 0.495, lineage audit OK 30/30. Seed 2's automobile deletion was interrupted by the shift-end PAUSE; the abandoned
slice was retrained from scratch after the restart, so its TTC (244 s = 74 + 130 + 39 s of training) is a full measurement.
Seed-2 build time is clean (no concurrent GPU jobs). Source: `summary_systems.csv`, `summary_deletions.csv` (S3cap875nat).
S0 seed 2 running; the 3-seed S0-vs-S3 comparison replaces F24 when it lands.

## Group S0 seed 2 — S0 vs S3 at 3 seeds (26 Nov, Shift 2; supersedes F24)
F26. **3 seeds confirm F9: at cap 0.875 S3 is 1.66× faster than naive retraining and 4.4 points less accurate.**
30 paired deletions (10 classes × seeds 0–2): S0 retain 90.37% (±0.33), TTC 541 s (±33; per seed 538 / 553 / 534);
S3 retain 86.00% (±0.36), TTC 326 s (±81). Paired accuracy gap −4.37 points (R-UTIL ≥ −3: FAIL); ratio of mean
TTCs 1.66× (R-TTC ≥ 2×: FAIL). MIA AUC S0 0.501, S3 0.495 (both at chance); S3 agrees with S0 on 85.5% of test
predictions. Source: `summary_systems.csv`, `summary_deletions.csv`.

F27. **Negative result: for 3 of 10 classes an S3 deletion is SLOWER than retraining the monolith.** Mean over seeds,
S3 vs S0 TTC: bird 637 vs 545 s (0.86×, 5 slices retrained), cat 610 vs 533 (0.87×, 4), deer 566 vs 518 (0.91×, 3);
then dog 1.50×, frog 1.71×, airplane 1.84×, automobile 2.08×, ship 3.21×, horse 14.4×, truck 16.4× (0 slices, gate
only). The worst-case paired speed-up is 0.70×. Cause: an early-slice class forces retraining of every later slice,
and with replay 0.875 each slice nearly re-trains on its whole prefix. Implication for the architecture: worst-case
TTC is bounded by the rebuild of the largest shard, not by S0; the replay cap (F16) and slice order (F17) are what
turn the average saving into a worst-case one. Source: `summary_deletions.csv` (S3cap875nat vs S0, paired by seed and class).

## Group S4 + S5 seeds 1–2 (26 Nov, Shift 2)
F28. **3 seeds confirm F14: retraining the gate costs ~42 s and buys exactness, not accuracy.** S4 (stale gate) retain
85.91% (±0.36) vs S3 86.00% (±0.36), n = 30 each; lineage audit fails for S4 on 30/30 (gate saw c), passes for S3.
S4 TTC 284 s (1.90× vs S0, the same as S2), derived from S3's measured specialist work because S4 seeds 1–2 re-used
S3's store (measured 0.2 s = cache hits; see DECISIONS 26 Nov and pitfall in F22). An exact system at this cost does not exist:
the 42 s is the price of exactness. Source: `summary_systems.csv` (S4cap875), `summary_deletions.csv`.

F29. **S5 (ARCANE-style) collapse is seed-stable:** retain 14.03% (±0.25), n = 30, 3 seeds (seed 0 alone: 14.1%);
calibrated variant 14.17%. TTC ≈ 0. Confirms F19 is not a seed artefact. Source: `summary_systems.csv` (S5, S5-cal).

## Group S1 seeds 1–2 + Poisson workload (26 Nov, Shift 2)
F30. **3 seeds confirm F18: random SISA preserves accuracy and saves nothing.** S1 retain 89.35% (±0.34; per seed
89.48 / 89.30 / 89.28), TTC 565 s (±25) = 0.96× S0 (541 s); agreement with S0 90.2%, MIA AUC 0.496. n = 30. Main-table
ordering at 3 seeds: S0 90.37% / 541 s; S1 89.35% / 565 s; S3 86.00% / 326 s; S4 85.91% / 284 s (not exact); S5 14.0% / 0 s.
Source: `summary_systems.csv`.

F31. **Under request streams S3's advantage is latency at high load with immediate processing; batching erases it.**
Simulated Poisson arrivals, 3 seeds, measured per-seed costs (`raw/cifar10__workload__poisson__del-stream__s{0,1,2}.json`).
Immediate processing, mean / p95 compliance latency (s): 1 req/h S0 601 / 949, S1 632 / 1007, S3 491 / 1097;
4 req/h S0 974 / 2223, S3 675 / 1536; 8 req/h S0 21,080 / 37,633 and S1 25,583 / 45,945 (saturated, utilisation 1.0)
vs S3 3,309 / 8,775 (utilisation 0.90). At low load S3 has the lower mean but the HIGHER p95 (worst-case classes, F27).
With 30-min batching windows S0's cost is one retrain per batch regardless of its size, while S3's grows with the
earliest deleted slice: 8 req/h S0 1,441 / 2,247 vs S3 1,867 / 2,791 (S3 worse). Caveat: the S3 batch cost model
overestimates measured single-deletion TTC by 29% on average (model 421 s vs measured 326 s, 30 classes×seeds;
per-class ratio 0.73–1.83), so the S3 figures are pessimistic; the batching result must be reported as model-based.
Implication: the architecture's value is for systems that must answer each request promptly (a per-request
deadline); a system that may batch requests over hours gains little from class-aware slicing.

## Group replay cap 0.5 seeds 1–2 (26 Nov, Shift 2)
F32. **Cap 0.5 at 3 seeds: 85.26% (±0.36) retain, TTC 223 s (±52) = 2.43× vs S0, and it bounds the worst case.**
No class is slower than a retrain at cap 0.5 (worst: cat 440 s = 1.22× faster than S0), vs 3 slower classes at cap 0.875
(worst bird 637 s, 0.86×; F27). Cap 0.3 (seed 0 only so far): worst cat 388 s, 1.23×. Cost of the bound: −0.74 points
retain vs cap 0.875. R-TTC (≥ 2×) passes at cap 0.5; R-UTIL (≥ −3 points vs S0) still fails (−5.1). Source:
`summary_systems.csv`, `summary_deletions.csv` (S3cap500nat), macros `SthreeCapMid*`.

## Group replay cap 0.3 seeds 1–2 — cap sweep complete at 3 seeds (26 Nov, Shift 2; supersedes F16 numbers)
F33. **Replay-cap trade-off curve, 3 seeds × 10 classes each (n = 30 per point):**
cap 0.875 / 0.5 / 0.3 → retain 86.00 / 85.26 / 82.98% (±0.36 / ±0.36 / ±0.54), mean TTC 326 / 223 / 178 s, speed-up vs
S0 1.66 / 2.43 / 3.05×, worst-case speed-up 0.86 / 1.22 / 1.62×. Going 0.875 → 0.5 costs 0.74 points for −32% TTC;
0.5 → 0.3 costs 2.28 points for a further −20%: diminishing returns below 0.5, so 0.5 is the knee of the curve.
No cap reaches R-UTIL (S0 90.37%). Source: `summary_systems.csv` (S3cap{875,500,300}nat), `paper/tables/tradeoff.tex`.

## Group slice order seeds 1–2 — C2 knobs complete at 3 seeds (26 Nov, Shift 2; supersedes F17 numbers)
F34. **Slice order by deletion likelihood cuts expected TTC by 31% at identical accuracy (3 seeds).** Under the assumed
Zipf request distribution, E[TTC] 300 s (natural order) → 208 s (likely classes last), seed-matched over 3 complete
seeds; retain accuracy 86.00% for both (±0.36); uniform-average TTC unchanged (326 vs 327 s). The gain is entirely
from matching the order to the request distribution; with uniform requests ordering is neutral. Seed 0 alone gave 24%.
Source: `summary_deletions.csv` (S3cap875by vs S3cap875nat), macros `OrderMatched*`.

## Group sequential S3 seeds 1–2 (26 Nov, Shift 2; supersedes F22 numbers)
F35. **Request sequences at 3 seeds: five requests cost S3 983 s on average (528–1,263 s, 9 runs = 3 orders × 3
seeds) vs 2,707 s for five S0 retrains (modelled from measured single deletions) = 2.76×.** The order dominates:
per-order totals are consistent across seeds (order 0: 528 / 671 / 579 s; order 1: 1,189 / 1,078 / 1,120;
order 2: 1,176 / 1,239 / 1,263). Requests whose class sits in an already-rebuilt or last slice cost only the gate
retrain (20–46 s). Final retain accuracy over the 5 remaining classes 90.3–92.5%. Source:
`raw/cifar10__seqS3__*__s{0,1,2}.json`, macros `Seq*`.

## Group full-scale exactness, more classes (26 Nov, Shift 2; extends F21)
F36. **Bitwise exactness on MPS now holds for 6/6 classes tested** (airplane, automobile, bird, cat, deer, dog; seed 0):
unlearned S3 vs a from-scratch build that never saw the class → 0 disagreeing test predictions and max |Δw| = 0 over
all deployed components. Bird and cat are the most expensive deletions (5 and 4 slices rebuilt, F27), so exactness
holds also when most of a shard is rebuilt. Deer (added 26 Nov 15:20): 0 disagreeing test predictions, identical retain
accuracy (85.94%), and the dependency audit shows class 4 in no deployed component. Weight level re-verified 26 Nov 15:17 for all 8 completed scratch builds (6 classes, incl. both reps of
airplane/dog): 10/10 components, ~2.54 M values each, 0 differing (`results/mps_weight_check.md`, by
`src/mps_weight_check.py`). Remaining 4 classes queued (resume Shift 3). Source:
`summary_noise_floor.csv`, `raw/cifar10__S3scratch*__s0.json`, macro `MpsExactClasses`.

## Group full-scale exactness complete (27 Nov, Shift 3; supersedes the counts in F21/F36)
F37. **Bitwise exactness on MPS holds for all 10 classes (seed 0).** Frog, horse, ship and truck added 27 Nov 00:56–01:43:
0 disagreeing test predictions for each. Weight level (`src/mps_weight_check.py`, 27 Nov 01:45): 12 scratch builds
(10 classes + second reps of airplane and dog) × 10 deployed components, 2.54 M values each, 0 differing, max |Δw| = 0.
This holds both for deletions that rebuild most of a shard (bird, cat) and for those that rebuild only the gate (horse,
truck). Still observed determinism of this stack (torch 2.15, M5 Pro), not a PyTorch guarantee; scratch-vs-scratch
disagreement 0 for both repeated classes. Source: `summary_noise_floor.csv`, `mps_weight_check.md`, macros
`MpsExactClasses` = `MpsTestedClasses` = 10. Strongly supports C3 / R-ERASE.

## Group S6 approximate baseline, 3 seeds (27 Nov, Shift 3)
F38. **Approximate unlearning by fine-tuning (S6) beats every exact design on accuracy and TTC, and is not exact.**
S6 = S0's model, deleted head row removed, 5 epochs AdamW 1e-4 on retain data: retain 90.44% (±0.34, n = 30; S0
90.37%), TTC 46 s (±0.2) = 11.8× faster than S0 and 7.1× faster than S3 at cap 0.875; agreement with S0 90.2%;
202,500 samples processed vs 2.34 M for S0. Forget accuracy 0 is trivial (the row is gone). The lineage audit fails
30/30 (the trunk was trained on c), and residual membership signal is measurable: MIA AUC 0.536 vs S0 0.501; paired by
(seed, class) S6 − S0 = +0.034 (sd 0.026), positive in 27/30; 19/30 S6 AUCs exceed the largest S0 AUC (0.525).
Per pre-registered R-FORGET (mean AUC within ±0.05 of S0) S6 passes; the threshold was set before S6 ran and is not
changed. Implication: if exactness is not a hard requirement, fine-tuning dominates the exact frontier; the exact
designs (S0, S3) are what one pays for a guarantee that an audit can check. Source: `summary_systems.csv` (S6),
`summary_deletions.csv`, `raw/cifar10__S6__finetune_e5_lr0.0001__*`. Contradicts any claim that S3 is the best design
overall; supports the framing "exactness is a requirement with a price" (Gate B regime must say "exact").

## Group design space: placement (seed 0; 27 Nov, Shift 3)
F39. **Semantic grouping of classes into shards is worth ~6 points of accuracy; balanced placement buys a bounded
worst case.** Balanced placement (classes {0,2,4,6,8} / {1,3,5,7,9}, 5 + 5, mixing vehicles and animals) vs semantic
(4 vehicles / 6 animals), cap 0.875, seed 0, n = 10 each: original system 79.5% vs 85.5% test accuracy, gate routing
accuracy 85.8% vs 94.1%; after a deletion retain 80.30% vs 86.03%, mean TTC 290 vs 337 s (S0 538 s: 1.86× vs 1.60×),
worst class 487 vs 689 s, worst-case speed-up 1.09× vs 0.71×, classes slower than S0 0 vs 3. Mechanism: the router's
task is easier when shards are semantically coherent; the TTC ceiling is set by the largest shard (5 vs 6 classes).
Cap 0.5 (F32) bounds the worst case at −0.74 points; balanced placement bounds it at −5.7 points, so the cap is the
better lever. Seed 0 only. Source: `raw/cifar10__S3cap875natK2bal__*__s0.json`, `summary_deletions.csv`. Supports the
semantic placement decision.

F40. **More shards help only the classes whose shard shrinks; the largest shard sets the worst case.** K=3 semantic
({airplane, ship}, {automobile, truck}, 6 animals), cap 0.875, seed 0: original 84.5% test acc (K=2 85.5%), routing
92.7% (94.1%); after a deletion retain 85.06% vs 86.03%, mean TTC 304 vs 337 s (1.77× vs 1.60× S0). Vehicle deletions
drop to 32–58 s (≤ 1 slice), but the animal shard is unchanged in composition, so bird / cat still rebuild 5 / 4 slices:
worst case 841 s (0.65× S0), 3 classes slower than S0, as for K=2. The same 5-slice rebuild took 841 s instead of 689 s
because the shard's derived training seed differs, and early stopping ran 53–59 instead of 36–40 epochs per slice
(+43% samples on the last slice); the gate retrain is also longer (48 vs 31 s, 3 outputs). So per-request TTC carries
±20% variance from early stopping alone, independent of hardware. Seed 0 only. Source:
`raw/cifar10__S3cap875natK3sem__*__s0.json`. Neutral: K is not a worst-case lever under semantic grouping unless the
largest group is split; the replay cap is.

F41. **K=5 (semantic pairs) moves S3 toward the per-class end: 8.6× faster than S0 with a 6.4× worst case, for −8.8
points.** Shards {airplane, ship}, {automobile, truck}, {bird, frog}, {cat, dog}, {deer, horse}, cap 0.875, seed 0:
original 76.4% test acc, routing 81.3% (max-softmax routing 38.7%); after a deletion retain 77.28%, mean TTC 62 s (8.6× vs seed-0 S0)
(55–76 s; ≤ 1 slice + gate), no class slower than S0, build ~20 min total. Shard granularity therefore spans the whole
spectrum between S0 and S5 (14.0% / ≈0 s): K=2 86.0% / 337 s, K=3 85.1% / 304 s, K=5 77.3% / 62 s. The accuracy loss
comes from routing (the gate must pick 1 of 5 shards; routing 94 → 81%), not from the specialists. K=5 is a new
non-dominated exact point between S3 cap 0.3 (83.0% / 178 s) and S5. Seed 0 only; seeds 1–2 queued (Shift 3).
Source: `raw/cifar10__S3cap875natK5sem__*__s0.json`. Supports C2 (placement granularity is a second design knob next
to the replay cap) and the B1 framing.

F42. **Replay is essential: without it the sequential specialists forget and the system collapses.** Cap 0.0 (no
replay), K=2 semantic, seed 0: original system 19.0% test accuracy although the gate still routes 94.1% of images to
the right shard; after a deletion retain 20.99%, mean TTC 67 s (5.7× worst-case speed-up vs S0). Each slice is trained
only on its new classes, so the final specialist of a shard recognises only its last slice's classes (catastrophic
forgetting). The cap curve is therefore 86.0 / 83.4 / 21.0% at cap 0.875 / 0.3 / 0 (seed 0): the accuracy cost of
lowering replay is small down to 0.3 and catastrophic at 0. Source: `raw/cifar10__S3cap0nat__*__s0.json`. Supports
replay as a necessary component of the architecture (reviewers asked what replay buys).

F43. **More random shards make SISA less accurate and no cheaper on one device.** S1 K=5 (R=1), seed 0, n = 10: retain
86.51% (K=2 89.35% at 3 seeds; seed 0 89.48%), TTC 588 s (K=2 565 s; S0 541 s), samples processed per deletion 2.37 M vs
2.35 M: every shard holds every class, so a class request still retrains all data. Ideal-parallel TTC on 5 devices
136 s (K=2 on 2 devices 304 s) — faster than S3 at cap 0.875 on one device, but with 5× the hardware and 3.6 points
below S0; MIA AUC 0.492. Seed 0 only. Source: `raw/cifar10__S1__K5R1random__*__s0.json`. Supports F18/F30: random
placement can buy class-request speed only with parallel hardware, never with less work.

## Group K=5 seeds 1–2 (27 Nov, Shift 3; supersedes F41 numbers)
F44. **K=5 at 3 seeds confirms F41:** retain 77.45% (95% CI ±0.58, n = 30), mean TTC 61 s (±11) = 8.86× vs S0 on the
same seeds, worst-case per-class speed-up 7.24× (no class slower than S0), MIA AUC 0.497, lineage audit OK 30/30.
Gate is essential here: max-softmax routing over 5 shards gives 11.1% (S2), cosine 21.6%. Source: `summary_systems.csv`
(S3cap875natK5sem), macros `DsKfive*`.

## Group no-replay seeds 1–2 (27 Nov, Shift 3; supersedes F42 numbers)
F45. **No replay at 3 seeds confirms F42:** retain 21.0% (n = 30), mean TTC 66 s (8.25× vs S0, worst case 5.62×).
Replay is what makes sequential slicing usable; the collapse is seed-stable. Source: `summary_systems.csv`
(S3cap0nat), macros `DsNoReplay*`.

## Group balanced placement seeds 1–2 (27 Nov, Shift 3; supersedes F39 numbers)
F46. **Balanced placement at 3 seeds confirms F39:** retain 80.18% (95% CI ±0.50, n = 30) vs semantic 86.00% (−5.8
points), mean TTC 285 s (1.90× vs S0) vs 326 s, worst-case per-class speed-up 1.23× (no class slower than S0) vs 0.86×.
Same conclusion: the replay cap bounds the worst case far more cheaply (cap 0.5: 85.26%, worst 1.22×). Source:
`summary_systems.csv` (S3cap875natK2bal), macros `DsBal*`.

## Group K=3 seeds 1–2 — S3 design space complete at 3 seeds (27 Nov, Shift 3; supersedes F40 numbers)
F47. **K=3 at 3 seeds confirms F40:** retain 85.16% (95% CI ±0.35, n = 30), mean TTC 304 s (1.78× vs S0), worst-case
per-class speed-up 0.71× (the six-animal shard still sets it). All S3 design-space points (balanced, K=3, K=5, no replay)
now have 3 seeds; SISA K=5 seed 0 only (seeds 1–2 running, resume Shift 4). Source: `summary_systems.csv`
(S3cap875natK3sem), macros `DsKthree*`.

## Group self-review O1: cost metric and stopping rule (28 Nov, Shift 4)
F48. **Training FLOPs, not samples, are the hardware-independent cost.** Per training sample (forward+backward,
`raw/bench__flops.json`): specialist / S0 / S1 ResNet-20 244.0 MFLOP, gate 18.5 MFLOP (16×16 input) = 0.08×.
Samples per deletion hid this (S3 2.27 M vs S0 2.34 M, −3%), because the gate retrain processes ~1.1 M cheap samples.
In FLOPs: S0 0.57 PFLOP, S1 0.58, S3 0.31 (1.87× fewer than S0; wall-clock 1.66×), S2/S4 0.29. Table I now shows
FLOPs. Source: `summary_systems.csv` (train_pflop), macros `*Pflop`, `*FlopSpeedup`, `GateFlopShare`.

F49 (PROVISIONAL, from validation logs only; test-set runs queued). **The patience-10 stopping rule spends a long
tail on the last point, for S0 and for S3.** S0 retrains (n = 30) stop after 57.9 epochs on average, best at 51.1,
within 1 pt of best val accuracy at 35.3 (61%). S3 specialist slices (n = 93, seeds 0–2) stop after 35.4, best at
27.3, within 1 pt at 18.0 (51%). S0's val accuracy truncated at 326 s (S3's mean TTC) is 90.0% vs 91.2% at its end;
at 223 s (cap 0.5), 88.1%; at 150 s, 86.3%. So an S0 stopped at S3's time budget is likely MORE accurate than S3
(86.0% / 85.3%). But truncating S3's slices would also make S3 cheaper, so the fair test is the same stopping
rule for both. Queued: `s0_budget` (seed 0–2) and S0/S3 at patience 3 (seed 0). Gate B depends on the outcome.

F50 (seed 0; seeds 1–2 queued). **A monolithic retrain stopped at S3's time budget is more accurate than S3 at
every K=2 operating point; at K=5 it ties.** `s0_budget`: the same S0 recipe and trajectory (val history identical to the
S0 retrain, so MPS determinism holds), best-val checkpoint evaluated on test after E epochs (n = 10 classes):
E=5 77.0% / 51 s; 7: 80.5% / 72 s; 10: 83.0% / 102 s; 15: 85.9% / 153 s; 20: 87.1% / 204 s; 24: 87.7% / 245 s;
30: 88.6% / 306 s; 35: 89.4% / 357 s. Forget accuracy 0 throughout (exact by construction).
Against S3 on seed 0 (S3 seed-0 TTCs, slightly inflated by the 25 Nov concurrency), at a budget ≤ S3's TTC:
- cap 0.875: 86.0% / 337 s vs S0 88.6% / 306 s (+2.6 points);
- cap 0.5: 85.1% / 225 s vs 87.1% / 204 s (+2.0);
- cap 0.3: 83.4% / 183 s vs 85.9% / 153 s (+2.5);
- K=5: 77.3% / 62 s vs 77.0% / 51 s (−0.3, at 18% less time).

S3's wall-clock advantage in Table I therefore comes from comparing it with an S0 that runs patience-10 early
stopping to the end, not from less necessary work. Open question (F51, queued): does S3 also get cheaper at
equal accuracy loss under a shorter stopping rule? Until then, the "S3 is the only exact design faster than
retraining at useful accuracy" claim is NOT supported. Source: `raw/cifar10__S0budget__*`, `make_tables.s0_budget`.

F51 (seed 0; seeds 1–2 queued). **Under the same stopping rule S3 keeps its relative speed-up, but no S3 point lies
above the monolith's own accuracy-vs-time curve.** Patience 3 for every component (S0p3, S3cap875natp3), n = 10:
S0 86.27% / 197 s / 0.197 PFLOP; S3 83.38% / 120 s / 0.109 PFLOP. So S3 is 1.64× faster than S0 at patience 3,
vs 1.60× at patience 10 (seed 0: 538 s vs 337 s), and the accuracy gap shrinks from 4.4 to 2.9 points. Per class,
S3 is slower than S0p3 for cat (0.76×) and deer (0.56×).
Against the S0 budget curve (F50), S0 interpolated at 120 s gives ~84.0% vs S3p3 83.4%: S3 is on or slightly below
the curve. Every S3 point measured (caps 0.875/0.5/0.3 at −2.0 to −2.6 points, K=5 −0.3, patience 3 ≈ −0.6) is on
or below it. **Interpretation:** class-aware placement trades accuracy for deletion time at about the same rate as
simply stopping the monolithic retrain earlier. Its speed-up is real but is not an advantage over a monolith whose
stopping rule is chosen for the time budget. Source: `summary_deletions.csv` (S0p3, S3cap875natp3; seed 0).

F50 at 3 seeds (28 Nov 06:20; supersedes the seed-0 numbers). S0 stopped after E epochs, n = 30 per E:
E=5 77.5% / 50 s; 7: 80.3% / 70 s; 10: 82.9% / 100 s; 15: 85.7% / 149 s; 20: 87.0% / 199 s; 24: 87.9% / 239 s;
30: 88.8% / 298 s; 35: 89.6% / 348 s. Against S3 at budget ≤ S3's mean TTC, paired by (seed, class):
- cap 0.875: +2.78 points (S0 better in 30/30, Wilcoxon p = 1.7e-6);
- cap 0.5: +1.72 (28/30, p = 2.4e-6);
- cap 0.3: +2.73 (30/30, p = 1.9e-9);
- K=5: +0.02 (16/30, p = 0.97), a tie, with S0 at 50 s vs 61 s.

**Robust: no S3 operating point is above the early-stopped monolith.** Source: `raw/cifar10__S0budget__*`, macros
`Budget*` (make_tables.s0_budget).

F51 at 3 seeds (28 Nov 09:07; supersedes the seed-0 numbers). Patience 3 for every component, n = 30:
S0p3 86.4% / 204 s, S3p3 83.5% / 130 s → S3 is 1.57× faster (vs 1.66× at patience 10, same seeds) at −2.9 points
(vs −4.4). It is slower than S0p3 in 7/30 deletions, and S0 is more accurate in 28/30. The S0 early-stopped curve
(F50, 3 seeds), interpolated at 130 s, gives 84.6% vs S3p3's 83.5%: still below the curve. The verdict is unchanged.
Source: macros `Pthree*`, `BudgetAtPthree`; `summary_deletions.csv` (S0p3, S3cap875natp3).

## SISA K=5 at 3 seeds; K=5 inference (28 Nov, Shift 4; supersedes F43 numbers)
F52. **SISA K=5 at 3 seeds confirms F43:** retain 86.4% (n = 30), mean TTC 611 s (0.89× vs S0, worst 0.71×); ideal
5-device makespan 148 s. **K=5 inference** (`raw/bench__inference__K5.json`): S3 with K=5 has batch-1 latency 2.73 ms
and 27.2k img/s at batch 1000 (S0 1.80 ms / 35.1k), so it passes R-LAT. Random SISA with 5 shards: 9.02 ms /
7.2k (fails). Storage 5.5 MB of models. Source: macros `DsSisaKfive*`, traceability row "S3 K=5".

F53 (seed 0, 3 orders; seeds 1–2 running). **Slice reuse across request sequences does not beat a stopped monolith.**
`s0_budget_seq`: after each of the five requests of every measured S3 sequence, S0 is retrained on the remaining
classes and stopped after E epochs. At E=20: cumulative 765 s vs S3's 964 s, mean step retain 90.1% vs 88.8%, S0 more
accurate in 12/15 steps. The monolith's per-request cost also falls as classes are removed (197 → 109 s), and it is
uniform, while S3's ranges from 20 to 611 s. Source: `raw/cifar10__S0budgetseq__*`, macros `SeqBudget*`.
F53 seed 1 (28 Nov 23:55, 3 orders): replicates seed 0. At E=20: cumulative 768 s vs S3's 996 s, mean step retain
90.3% vs 89.0%, S0 more accurate in 13/15 steps; at E=15 (576 s, 58% of S3's time) S0 is level (88.8% vs 89.0%,
9/15). Seed 2 order 0 (S3's cheapest sequence, 579 s): E=15 fits the budget and S0 wins 4/5 steps (88.2% vs 87.5%).
Seed 2 orders 1–2 running. Note: the macro picks one E from the mean cumulative TTC over all runs; per-run budget
matching (largest E with S0 cum ≤ that run's S3 cum) is the stricter reading — check both when seed 2 lands.
F53 FINAL (29 Nov 00:50, 3 seeds x 3 orders = 9 sequences, 45 steps). Mean-budget reading (E=20 for all): S0 756 s
cumulative vs S3 983 s, mean step retain 90.1% vs 88.8%, S0 more accurate in 37/45 steps. Stricter per-sequence
reading (largest E with S0 cum <= that sequence's S3 cum; E=10-20, fits in 9/9): S0 89.4% vs 88.8%, 30/45 steps.
Slice reuse across request sequences does not beat a stopped monolith under either reading. Macros SeqBudget*, SeqRunBudget*.

## F54 (29 Nov 01:25, seed 0 only; seeds 1-2 queued) — tight-deadline regime: placement wins only below ~35 s
`s0_budget --budgets 1,2,3,4` vs `run_s3 --shards 5 --patience 3`, seed 0, 10 classes.
S3 K=5 p3: 28.4 s mean TTC (18-40 s), 73.8% retain. Stopped S0: E=1 9 s 57.0%, E=2 19 s 65.6%, E=3 28 s 70.0%,
E=4 37 s 75.7%. At equal mean time (E=3) S3 is +3.8 points and more accurate in 8/10 paired deletions; one epoch
later S0 is ahead in 10/10. So class-aware placement has a narrow winning regime: deadlines of about 5% of a full
retrain at ~74% accuracy. Early-epoch S0 accuracy is noisy (60.6-73.5% at E=3), so wait for seeds 1-2.
Source: raw/cifar10__S0budget__resnet20mono_plateau_trunc_E1-2-3-4__*, raw/cifar10__S3cap875natK5semp3__*.
F54 FINAL (29 Nov 02:05, 3 seeds, 30 paired deletions): S3 K=5 p3 29 s / 73.9% vs S0 E=3 29 s / 70.8% (S3 ahead
28/30, +3.1 points); S0 E=4 38 s / 75.3% (S3 ahead 6/30). Deadline = 5% of a full-schedule S0 retrain. The only
measured regime where class-aware placement beats a stopped monolith. Macros Tight* (make_tables.tight_deadline).

## F55 (29 Nov 10:25, seed 0, all 20 classes) — second dataset: on CIFAR-100 superclasses placement saves nothing
CIFAR-100 with its 20 superclasses as labels (45k/5k/10k, same recipe/backbone, DECISIONS 29 Nov). Semantic
placement K=2 gives 12 organism / 8 object classes. S3: base build 2049 s, test 63.5%, gate routing 83.5%, store 22 MB;
deletions 629 s mean (41-1347 s), retain 63.5%. S0: base 74.5% (57 epochs, 592 s); retrains 649 s mean, retain 75.0%.
S3 is 1.03x faster on average, slower than a full retrain in 10/20 requests, and 11.5 points less accurate: the
full-schedule monolith already dominates, so the CIFAR-10 saving does not carry over to 20 classes at K=2 (longer
slice chains, more replay, harder routing). Stopped-S0 curve running (10:22). One seed. Macros Cc* (make_tables.cifar100).
Source: raw/cifar100c__S3cap875nat__*__s0, raw/cifar100c__S0__resnet20mono__*__s0.
F55 addendum (12:20): stopped S0 on CIFAR-100c seed 0: after 35 epochs 346 s (55% of S3's 629 s) at 73.2%, more
accurate than S3 in 20/20 paired requests. Source raw/cifar100c__S0budget__*__s0. Macros CcBudget*.
F55 seed 1, S3 (30 Nov 01:53, all 20 classes): base build 2023 s, test 63.3% (msp 58.0%), routing 83.0%; deletions
635 s mean (47-1343 s), retain 63.5% -> within 1% / 0.0 pts of seed 0. S0 seed 1 running since 01:53; pooled
macros update only once S0 + stopped S0 seed 1 are complete. Source raw/cifar100c__S3cap875nat__*__s1.
F55 seed 1, S0 (30 Nov 05:45, all 20 classes): base 74.5% (61 epochs, 633 s); retrains 661 s mean (503-880 s), retain
75.0%. Paired with S3 seed 1 (20 req): S3 1.04x faster on average (seed 0: 1.03x), slower than a full retrain in 9/20,
less accurate in 20/20 (-11.5 pts) -> seed 0 replicated. Stopped S0 seed 1 running since 05:45.
Source raw/cifar100c__S0__resnet20mono__*__s1.
F55 seed 1, stopped S0 (30 Nov 07:41): seeds 0-1 pooled (40 paired requests, make_tables): S3 632 s / 63.5% vs S0
655 s / 75.0% (1.04x, S3 slower in 19/40); S0 stopped at 35 epochs 346 s / 72.9%, more accurate in 40/40. Paper text
("two seeds", "no faster", "vanishes") checked in the PDF: holds. Seed 2 running since 07:41.
Source raw/cifar100c__S0budget__*__s1.
F55 seed 2, S3 (30 Nov 12:18, all 20 classes): base build 1995 s (specialists 1957 + gate 38), test 62.4%, store
22 MB; deletions 639 s mean (49-1294 s), retain 63.5% -> within 1.5% TTC / 0.0 pts retain of seeds 0-1. S0 seed 2
running since 12:18 (pauses 16:00 -> Shift 7), then stopped S0 seed 2. Source raw/cifar100c__S3cap875nat__*__s2.
F55 seed 2, S0 (1 Dec 03:00, all 20 classes; resumed after the Shift 6 pause at 16/20): retrains 663 s mean (533-853 s),
retain 75.2%. Paired with S3 seed 2 (20 req): S3 1.04x faster on average (seeds 0/1: 1.03x/1.04x), slower than a full
retrain in 9/20, less accurate in 20/20 (-11.7 pts) -> seeds 0-1 replicated. Stopped S0 seed 2 running since 03:00.
Source raw/cifar100c__S0__resnet20mono__*__s2.
F55 seed 2, stopped S0 (1 Dec 04:56) -> F55 FINAL, 3 seeds pooled (60 paired requests, make_tables): S3 634 s / 63.5% vs
S0 658 s / 75.1% (1.04x; S3 slower in 28/60, range 41-1347 s); S0 stopped at 35 epochs 346 s / 72.9%, more accurate
than S3 in 60/60. Paper text ("three seeds" by macro, "no faster", "saved nothing", "vanishes") checked in the PDF:
holds (pooled speed-up unchanged at 1.04x). Source raw/cifar100c__S0budget__*__s2.
