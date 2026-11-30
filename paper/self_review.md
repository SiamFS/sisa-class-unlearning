# Skeptical self-review (P4.9) — first pass, 28 Nov 2026 (Shift 4)

Independent reviewer (sub-agent) read the full draft, macros, findings, requirements and the ICCIT reviews, once as
a SysCon systems engineer and once as an ML/unlearning reviewer. Its verdict on the 28 Nov draft: **borderline,
leaning reject**. The evaluation is honest and well instrumented, but the headline oversells S3 and has a weak point
(O1). A second pass is planned for Shift 11, after the fixes.

Status: **open** / **experiment queued** / **fixed (where)** / **answered (where)**.

## Five strongest objections

### O1. Is S0 a weak, untuned baseline? Is "samples processed" a hardware-independent cost metric? — ANSWERED (F50/F51 at 3 seeds, final): the objection holds
"S3 processes 2.27 M samples vs S0's 2.34 M (3% less): the wall-clock saving comes from the gate's cheap 16×16
samples, so the samples count mixes work items of very different cost. And nobody asks how accurate S0 is when
given S3's time budget."
- Verified from logs (no GPU): S0 retrains reach within 1 pt of their best val accuracy at 61% of their epochs.
  Truncated at 326 s (S3's mean TTC), the same S0 runs have val 90.0% vs 91.2% at their end; at 223 s, 88.1%.
  So a budget-stopped S0 is probably more accurate than S3 (86.0% / 85.3%) at equal TTC. **This could overturn
  the headline.**
- The comparison is asymmetric, though: S3's slices carry a similar patience tail (within 1 pt at 51% of their
  epochs).
- Queued (Shift 4):
  1. `src.s0_budget` — S0 test accuracy at epoch budgets 5–35, seed 0, then seeds 1–2.
  2. `run_s0 --patience 3` and `run_s3 --patience 3` (seed 0) — the same shorter stopping rule for both.
- Text fix still to do: replace or explain "samples". Analytic training FLOPs per component (gate vs specialist)
  need no GPU.
- Gate B is re-decided after these runs.

### O2. "Useful accuracy" and "the only design" contradict the pre-registered requirements — fixed by the B2 rewrite (28 Nov)
S3 fails R-UTIL at every cap and fails R-TTC at the default cap. "Only" is false without qualifiers:
- S6 is faster and more accurate;
- SISA on K devices in parallel is faster;
- S2 is faster at 68%.

Fix: name the regime (exact, per request, one device, 4–7-point accuracy budget) and add "exact" / "on one device"
to every "only". Say in the abstract that S3 misses R-UTIL. Add cap 0.5 and K=5 rows to the traceability table.
Wording depends on the O1 outcome, so it is done after the O1 runs.

### O3. S5 (ARCANE) is a strawman at chance level; the per-class end of the spectrum is unmeasured — text fixed (no-BN number results.tex l.36, method.tex l.15); K=10 point not run
- results.tex attributes the collapse to the design, not to our reimplementation.
- The promised no-BN variant (F20: 15.0%) is not reported.

Fix: reword, report the no-BN number in one clause, and mention the backbone difference. Optional experiment: a
K=10 class-aware point (exact, one class per shard, gate retrained) as a per-class point that works (~1–2 GPU-h).

### O4. The MIA cannot discriminate between exact systems; R-FORGET passes S6, which leaks — text fixed (method.tex l.45 sanity check; results.tex l.44 tolerance); stronger attack not run
For row-removing systems the max-confidence MIA is at chance by construction (F10 already says "met trivially").
S6's +0.034 paired signal passes the loose ±0.05 tolerance.

Fix (text): say that the MIA is a sanity check and that the guarantee comes from lineage; add one V&V lesson (the
tolerance was too loose to catch S6).
Optional, CPU only, needs saved full outputs: a stronger attack (full softmax vector / loss). S2 has no MIA value:
explain this in the table note (an untrained router has no "deployed confidence" mode recorded).

### O5. Systems novelty: content-addressed caching is known; one dataset, one laptop; unsupported availability claim; no storage numbers — mostly fixed (availability = F15 numbers architecture.tex l.92; Store column in Table I; lineage-as-proof architecture.tex l.74-77; CIFAR-100c F55); OPEN: no build-system/provenance citation (candidate mokhov2018build verified 30 Nov, see reference_audit.md; add in Shift 11 if space)
- The availability claim (architecture.tex, last sentence) contradicts F15: only 4/9 or 6/9 classes are served,
  with 42–58% retain accuracy over all remaining classes.
- STORE is marked pass, but no storage number appears in the paper.
- No build-system or provenance related work is cited.

Fix: state the F15 numbers as a negative result. Put store MB in a table. Add one sentence on what is new: the
lineage key includes replay draws and all randomness, so the cache is also the exactness proof. Any new citation
must be verified (P4.6 rules).
Scaling (CIFAR-100 superclasses) is out of budget unless GPU time remains after Milestone 2.

## Smaller items (to fix; ✓ = done)
- [x] (29 Nov) Abstract and conclusion: "bitwise identical" needs a qualifier (S3, seed 0, observed MPS determinism). The CPU
      proof covers all classes.
- [x] (results.tex S6 paragraph states both) S6 has a "measurable membership signal" (abstract) but FORGET = pass (traceability): state both.
- [x] Intro and related work say routing is "almost identical": the numbers are 78.7% vs 84.0%; say "similar, 0%
      accuracy either way".
- [x] "Batching removes its advantage" is a simulation result: say "in simulation".
- [x] Macro precision mismatch: "86.00–83.0%" (\SthreeRetain 2 decimals, \SthreeCapLowRetain 1).
- [x] results.tex: "within noise" (P1A) → "within 1.4–2.2 points (one seed)".
- [x] results.tex: the per-slice sentence about the original cost accounting is garbled; give both numbers.
- [x] results.tex: add S6 to the audit-fail list.
- [x] results.tex: MPS exactness was tested for seed 0 only; say so.
- [x] (29 Nov) results.tex: SISA K=5 "less accurate" — name the comparator (vs SISA K=2; it is more accurate than S3).
      Drop "(one seed)" once seeds 1–2 land.
- [x] Table I: S2/S4 TTC and samples are derived from S3 (DECISIONS 26 Nov), not measured; add a note. Seed-0 S3
      timing overlap (DECISIONS 25 Nov): disclose it, or report the build time from seeds 1–2.
- [x] Table I: S5 TTC is printed as "0.000" / "0.00"; use "≈0". The caption must say that ± is the std over the 30
      deletions (pools class and seed variance).
- [x] Tradeoff table: E[TTC] speed-up uses S0's own Zipf-weighted TTC (528 s); say so in the caption.
- [x] (29 Nov: Eq. 3 cited; ρ_max tied to caps 0.875/0.5/0.3; unclosed quote fixed) architecture.tex: "the paper's Eq. 3" → cite mahi2026sisa. Tie ρ_max to "cap 0.875/0.5/0.3".
- [x] (sizes + hyperparameter scope done; 29 Nov: scratch-vs-scratch count stated via \MpsScratchPairs; S5 sequences are reported in sec:res-streams) method.tex: CPU proof data sizes; scratch-vs-scratch only for 2 classes; S5 sequences promised but not
      reported (F23); hyperparameters were chosen on earlier runs that saw all classes (say that the exactness claim
      covers training, not hyperparameter selection).
- [x] discussion.tex: "Three of the four problems": the results list three, so the fourth is unnamed.
- [x] (one clause in method.tex: SCRUB/SalUn would not pass a lineage audit either) R2.6 (existing methods): only fine-tuning is run. Either justify it or run SCRUB on the S0 checkpoints (~1 GPU-h).
- [x] (B2 reframing leads with the non-obvious results) R2.5 ("almost trivial"): lead the introduction with the non-obvious results (F27 slower-than-retrain classes; F3
      invisible stale gate).
- [x] (30 Nov) Remove "PROVISIONAL DRAFT" comments once each section has been re-checked (intro: K=5 at 77.5% contradicted ">80%",
      now "77.5-86.0%, CIFAR-10, one device"; GPU bitwise qualified "one seed"; discussion: samples -> FLOPs).

## Second pass (1 Dec 2026, Shift 7) — full read of all sections + rendered pp. 6-7
- [x] "proven on CPU" / "on CPU by construction" (abstract, intro C3, conclusion) overclaimed: the CPU check is a test at
      reduced scale (150/40/100 images per class, 2 epochs). Now "tested on deterministic CPU kernels at reduced scale".
- [x] Abstract (~320 words) had one four-line sentence; split into shorter sentences, no claim or qualifier removed.
- [x] results.tex cap-0.5 sentence rendered "at cap 0.5 0 requests" (macro = 0); now "0 of the ten requests".
- [x] results.tex l.31 "only exact design that saves time at >80%" vs the stopped S0: qualified by "under this common
      recipe" and l.67 points to Sec. VI-E; kept.
- [x] Response to reviewers: header, stale two-seed F53 sentence, CPU/MPS scope, "in simulation" fixed.
- [ ] OPEN (author): double-blind status on EDAS (SUBMISSION_CHECKLIST item 1); the PDF cites "our earlier work".
- [ ] OPEN (Shift 11): O5 provenance citation (mokhov2018build verified) if page 8 has room.
- [ ] OPEN (seed 2): re-check "no faster" (abstract) / "saved nothing" (discussion) / "vanishes" (results) vs pooled CcSpeedup.

## Fix log
- 30 Nov 04:40: status headers of O3-O5 brought in line with the text (fixes were already in; checked by grep).
- 28 Nov: Table I shows training FLOPs instead of samples (F48) and a store column. The traceability table checks
  R-TTC as pre-registered (wall AND samples; this had silently been wall-clock only), with a dagger for the FLOPs
  reading, and adds rows for S3 cap 0.5 and K=5 (O2, partly).
- 28 Nov: availability claim replaced by the F15 numbers (O5, partly). S5 wording + no-BN number (O3, partly). MIA
  described as a sanity check (O4, partly). Intro C4 now says S3 misses R-UTIL, and misses R-TTC as pre-registered.
- 29 Nov 10:30: O5 (one dataset) partly answered: CIFAR-100 superclasses seed 0 (F55), S3 no faster than a full retrain and 11.5 points less accurate; results, discussion (threats), method, abstract.
- 29 Nov 02:05: F54 (3 seeds) qualifies the headline: placement beats the stopped monolith at the tightest deadline only (29 s, +3.1 points, 28/30); abstract, C2, results, discussion, conclusion updated.
- 28 Nov 04:20–05:00: O1 measured (F50 s0_budget, F51 patience-3 pair). An S0 stopped at S3's time budget is at
  least as accurate at every point. Gate B moved to B2 (provisional). Paper rewritten: new subsection "Architecture
  or stopping rule?", abstract, C2/C4, design guidance, conclusion, Pareto figure with S0's early-stopped curve, and
  the B2 title. O2 resolved by the reframing (no "only/useful" headline left; "only" survives once, qualified by
  "under the common recipe").
