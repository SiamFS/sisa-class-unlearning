# Exactness proof (generated from results/raw/exactness_proof__cpu__seed0.json)

Device: cpu deterministic; scale: tiny: 150/40/100 per class; git 8514c2b; written 2026-11-24T20:13:54+0600.

Unlearned = deletion controller (rebuild through the lineage store); Scratch = fresh build without the class (empty store).
Max |Δ| is over every parameter and buffer of every component (both specialists + gate).

| deleted class | shard | slice pos | slices reused / retrained | gate retrained | max abs Δ (unlearned vs scratch) | values differing | test predictions identical | S4 stale gate: max float Δ (values differing) |
|---|---|---|---|---|---|---|---|---|
| airplane | 0 | 0 | 6 / 3 | True | 0.0 | 0 | True | 1.157 (78203) |
| automobile | 0 | 1 | 7 / 2 | True | 0.0 | 0 | True | 1.243 (78203) |
| bird | 1 | 0 | 4 / 5 | True | 0.0 | 0 | True | 1.226 (78203) |
| cat | 1 | 1 | 5 / 4 | True | 0.0 | 0 | True | 1.512 (78203) |
| deer | 1 | 2 | 6 / 3 | True | 0.0 | 0 | True | 1.142 (78203) |
| dog | 1 | 3 | 7 / 2 | True | 0.0 | 0 | True | 1.520 (78203) |
| frog | 1 | 4 | 8 / 1 | True | 0.0 | 0 | True | 1.407 (78203) |
| horse | 1 | 5 | 9 / 0 | True | 0.0 | 0 | True | 1.415 (78203) |
| ship | 0 | 2 | 8 / 1 | True | 0.0 | 0 | True | 1.386 (78203) |
| truck | 0 | 3 | 9 / 0 | True | 0.0 | 0 | True | 1.310 (78203) |

Sequential deletion [0, 1] vs scratch without both: exact = True.

**Summary: {'all_exact': True, 'S4_flagged_not_exact': True, 'n_classes': 10}**
