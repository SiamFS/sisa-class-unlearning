# Gate B (PROMPT.md §7) — VERDICT B2 (28 Nov 06:25, Shift 4); history: B1 provisional 27 Nov -> B3 03:20 -> B2

## 28 Nov update: verdict moved from B1 to B3 (mixed)
F50 (self-review O1): S0 stopped at S3's time budget is more accurate than S3 at caps 0.875 / 0.5 / 0.3
(+2.0 to +2.6 points at ≤ S3's TTC, seed 0) and ties K=5. The B1 argument below ("S3 occupies the whole middle of
the frontier") only holds against an S0 that runs its full patience-10 schedule.
The single most informative extra experiment (B3 rule) is already running: the same shorter stopping rule
(patience 3) for S0 AND S3, seed 0 (F51). If S3 at patience 3 keeps its time advantage at similar accuracy loss,
B1 survives in a narrower regime. If not, the verdict is B2: a design-space and V&V study, whose results are the
stale router invisible to behavioural tests, the cost-accounting lessons (per-slice vs end-to-end; samples vs FLOPs;
stopping rule vs architecture), lineage-store exactness, and S6 vs exact designs.
s0_budget seeds 1–2 follow; decide by end of Shift 4 if possible, at the latest at Milestone 2.

### 28 Nov 04:25 — F51 landed (seed 0): leaning B2
Under patience 3 for both, S3 keeps a 1.64× speed-up at −2.9 points, but every S3 point is on or below S0's
early-stopped curve (F50/F51). Placement buys about what stopping earlier buys, so it is NOT Pareto-competitive
against a budget-aware monolith in any measured regime. K=5 ties the curve, no better. Remaining S3-specific
properties that a monolith lacks:
- reuse across a request sequence (F35: rebuilt slices serve later requests);
- the order knob (F34);
- cost known per class in advance.
None of these is shown to beat the S0 curve. **Provisional verdict B2** (design-space and V&V study), to be
confirmed when s0_budget seeds 1–2 and the patience-3 seeds 1–2 land (~09:00). The B2 paper is supported:
- the stale router is invisible to behavioural tests (F3);
- exactness by a lineage store, bitwise at full scale (F37);
- cost-accounting lessons: per-slice vs end-to-end (P1A), samples vs FLOPs (F48), the stopping rule vs the
  architecture (F50/F51);
- placement/replay/router ablations (F39–F47);
- exact vs approximate (F38);
- ARCANE-style collapse (F20).


Status: provisional. Rewritten as final at Milestone 2 (by 3 Dec) once S6 (approximate baseline) and the design-space
runs (placement balanced, K=3/5, no replay, SISA K=5) are in. All numbers: `summary_systems.csv`, `findings.md`
(n = 30 = 10 classes × 3 seeds unless noted).

## Evidence (exact systems only; S4 is excluded because it fails R-ERASE)
| System | retain acc | mean TTC | speed-up vs S0 | worst-case speed-up | batch-1 latency | source |
|---|---|---|---|---|---|---|
| S0 monolithic retrain | 90.37% | 541 s | 1.00× | 1.00× | 1.80 ms | F26, F11 |
| S1 SISA random (K=2) | 89.35% | 565 s | 0.96× | — | 4.0 ms | F30, F11 |
| S3 cap 0.875 | 86.00% | 326 s | 1.66× | 0.86× (3/10 classes slower) | 2.65 ms | F26, F27 |
| S3 cap 0.5 | 85.26% | 223 s | 2.43× | 1.22× | 2.65 ms | F32, F33 |
| S3 cap 0.3 | 82.98% | 178 s | 3.05× | 1.62× | 2.65 ms | F33 |
| S3 K=5 pairs (3 seeds) | 77.45% | 61 s | 8.86× | 7.24× | — | F44 |
| S3 K=3 (3 seeds) | 85.16% | 304 s | 1.78× | 0.71× | — | F47 |
| S3 balanced placement (3 seeds) | 80.18% | 285 s | 1.90× | 1.23× | — | F46 |
| S3 no replay (3 seeds) | 21.0% | 66 s | 8.25× | 5.62× | — | F45 |
| S1 SISA random K=5 (seed 0) | 86.5% | 588 s (136 s on 5 devices) | 0.91× | 0.69× | — | F43 |
| S2 (no learned router) | 68.4% | ~284 s | ~1.9× | — | 4.0 ms | F7 |
| S5 ARCANE-style (ours) | 14.0% | ≈0 s | — | — | 16.1 ms | F29, F11 |
| *S6 fine-tune (APPROXIMATE, not on the exact frontier)* | *90.44%* | *46 s* | *11.8×* | — | *1.8 ms* | F38 |

Order by deletion likelihood: E[TTC] −31% at unchanged accuracy (F34). Sequences of 5 requests: S3 983 s vs 2,707 s
modelled for S0 (2.76×, F35). Exactness: bitwise on CPU and on MPS at full scale for 10/10 classes (F21, F37).

## Pareto analysis (retain accuracy vs mean TTC)
Non-dominated exact designs: S0, S3 at caps 0.875 / 0.5 / 0.3, S3 K=5 (77.45% / 61 s), and S5 (only because its TTC
is 0). S3 K=3, balanced placement and no replay are dominated by the cap sweep / K=5; SISA K=5 is dominated by S0.
- S1 is dominated by S0 (lower accuracy and higher TTC, 2.2× the inference latency).
- S2 is dominated by S3 at cap 0.3 (more accurate and faster).
- S3 occupies the whole middle of the frontier: it is the only design with TTC well below S0 and accuracy above 80%.
  Against S5 it is ~72 points more accurate; against S1 it is 1.7–2.5× faster for 3.4–6.4 points less accuracy.

Regimes where S3 does NOT win (must be stated in the paper):
- Accuracy-bound deployments: S0 is 4.4 points better; no cap meets R-UTIL (≥ −3 points).
- Batched request processing (30-min windows): S0's one retrain per batch beats S3 (F31; model-based, S3 model +29%
  pessimistic).
- Worst-case TTC at the default cap 0.875 (3/10 classes slower than a retrain); fixed by cap ≤ 0.5.

## Verdict: B1 (provisional)
Our design is Pareto-competitive in a stated regime: **exact class-level deletion with prompt per-request compliance
and a 4–7-point accuracy budget**, where it is 1.7–3.1× faster than retraining (2.4× with a bounded worst case at cap
0.5) with near-single-model inference cost, and it is the only exact design on that part of the frontier. Frame
(PROMPT.md §7, B1): "placement is the key design decision; here is the trade-off space and where each design wins".
The negative results (R-UTIL fails at every cap; batching favours S0; worst case at cap 0.875) are part of the
contribution (C4), not caveats to hide.

Title (pending final verdict): option 1 in `reviews/title_options.md` (default B1 title).

## What could change the verdict before 3 Dec
- S6 landed (F38): it dominates every exact design (90.44% / 46 s) but fails the lineage audit 30/30 and has a
  measurable residual MIA signal (+0.034 AUC vs S0, 27/30 paired). The verdict stands ONLY with "exact" in the regime;
  the paper must say plainly that without an exactness requirement fine-tuning is the better choice.
- Design-space seed 0 landed (F39-F43): it strengthens B1 — class-aware placement now spans the frontier from 86% / 326 s
  to 77% / 62 s, the only exact designs between S0 and S5. Seeds 1-2 queued; re-check once they land.

### 28 Nov 06:25 — VERDICT: B2
F50 at 3 seeds: the early-stopped S0 is more accurate than S3 in 30/30, 28/30 and 30/30 paired deletions at caps
0.875/0.5/0.3 (+1.7 to +2.8 points, p ≤ 2.4e-6) within S3's time, and ties K=5 (16/30, p = 0.97) in 18% less time.
Class-aware placement is dominated, or matched at best, by a budget-aware monolithic retrain in every measured regime.
F51 (patience-3 pair) seeds 1–2 are still running, as a robustness check only; they can change the size of the
"same rule" speed-up, not the verdict, because the S0 curve already lies above S3p3 on seed 0.
Paper: design-space and V&V study, B2 title (option 4). The data support this version (see the list above), so no
NEEDS_USER. The author should know that the headline changed from "our design wins in a regime" to "placement buys
time at the rate of early stopping; here is what each component costs and how to verify it" (SHIFT_REPORT).

### 28 Nov 11:45 — F51/F53 confirm B2
- F51 at 3 seeds: same patience 3: S3 1.57× faster, 1.1 points under S0's curve.
- F53 (seed 0): request sequences, where S3 reuses slices, are also won by the stopped monolith (765 s / 90.1% vs
  964 s / 88.8%).

Last regime under test: very tight deadlines (< 50 s, below S0's 5-epoch point). Queued: monolith after 1–4 epochs
vs S3 K=5 at patience 3. If S3 K=5 lies above the monolith curve there, B2 gets one narrow positive regime ("only
for deadlines shorter than ~5 monolith epochs"); the verdict stays B2.

### 29 Nov 02:05 — F54 at 3 seeds: B2 stands, with one narrow positive regime
S3 K=5 patience 3 answers in 29 s (5% of a full S0 retrain) at 73.9%; S0 stopped after 3 epochs (29 s) has 70.8%;
S3 more accurate in 28/30 paired deletions. One epoch later (38 s) S0 has 75.3% (S3 ahead in only 6/30). So
class-aware placement lies above the monolith curve only for deadlines of about half a minute at ~74% accuracy.
Verdict unchanged (B2). Abstract/intro/results/discussion/conclusion now say "except the tightest deadline" (macros Tight*).

### 29 Nov 10:30 — F55 (CIFAR-100 superclasses, seed 0): B2 reinforced
With 20 classes at K=2, S3 is 1.03x faster than a full-schedule retrain (629 vs 649 s; slower in 10/20) and 11.5
points less accurate (63.5 vs 75.0%). The B1 claim does not generalise; B2 (design-space + V&V study) stands.
