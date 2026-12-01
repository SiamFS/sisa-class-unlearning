# Reference audit (P4.6) — every citation in paper/refs.bib

Status: **V** = title/authors/venue/year confirmed by web search (date); **K** = canonical paper, details checked against
the original PDF's reference or our own PDF copy. Re-check page numbers before the freeze.

| Key | What it supports in the paper | Status | Source |
|---|---|---|---|
| bourtoule2021sisa | SISA design (shard/isolate/slice/aggregate) | K (PDF in papers/) | arXiv:1912.03817; IEEE S&P 2021 pp.141–159 |
| yan2022arcane | ARCANE design, Eq. (1), aggregation, experiment settings | K (PDF in papers/) | doi:10.24963/ijcai.2022/556 |
| thudi2022auditable | unlearning auditable only via the algorithm | V 24 Nov | USENIX Security 2022 pp.4007–4022 |
| mahi2026sisa | our original system | K | arXiv:2604.27804 |
| krizhevsky2009cifar | CIFAR-10 | K | U. Toronto tech report 2009 |
| he2016resnet | ResNet-20 trunk | K | CVPR 2016 pp.770–778 |
| yeom2018privacy | confidence/loss MIA recipe | K | IEEE CSF 2018 pp.268–282 |
| shokri2017membership | membership inference | K | IEEE S&P 2017 pp.3–18 |
| cao2015forget | first systems framing of forgetting | V 24 Nov | IEEE S&P 2015 pp.463–480 |
| chen2022graph | GraphEraser, learned aggregation | V 24 Nov | doi:10.1145/3548606.3559352 |
| chen2022rec | RecEraser, adaptive aggregation | V 24 Nov | doi:10.1145/3485447.3511997 |
| su2023knot | KNOT clustered federated unlearning | V 24 Nov | doi:10.1109/INFOCOM53939.2023.10229075 |
| schelter2021hedgecut | low-latency unlearning as a system requirement | V 24 Nov | doi:10.1145/3448016.3457239 |
| schelter2020amnesia | decremental updates for fast forgetting | V 25 Nov | https://www.cidrdb.org/cidr2020/papers/p32-schelter-cidr20.pdf |
| shastri2020gdpr | GDPR → system capabilities, overhead | V 24 Nov | doi:10.14778/3384345.3384354 |
| chen2021jeopardize | unlearning can leak via before/after comparison | V 24 Nov | doi:10.1145/3460120.3484756 |
| graves2021amnesiac | approximate unlearning (amnesiac) | V 25 Nov | doi:10.1609/aaai.v35i13.17371 |
| kurmanji2023scrub | SCRUB | V 25 Nov | NeurIPS 2023; arXiv:2302.09880 |
| fan2024salun | SalUn (correct name; the original paper miscited it as "GBAU") | V 25 Nov | ICLR 2024; arXiv:2310.12508 |
| ruff2018deep | Deep SVDD: bias-free network to avoid hypersphere collapse (S5 remedy) | V 25 Nov | PMLR 80:4393–4402, https://proceedings.mlr.press/v80/ruff18a.html |
| golatkar2020eternal | weight scrubbing (pages differ between sources: omitted) | V 25 Nov | CVPR 2020 open access |
| mokhov2018build | store rebuilds only invalidated components, as build systems do (architecture.tex, store subsection; O5) | V 30 Nov + Crossref re-check 1 Dec | doi:10.1145/3236774; PACMPL 2(ICFP), 2018, pp. 1–29 |
| dukler2023safe | SAFE shard graphs: accuracy vs forgetting cost of shard design (related, 2 Dec) | V 2 Dec (Crossref) | doi:10.1109/ICCV51070.2023.01569; ICCV 2023 pp. 17062–17072 |
| chowdhury2025s3t | S3T: sequential slices + PEFT layers, exact unlearning (related, 2 Dec) | V 2 Dec | ICLR 2025; arXiv:2406.16257 |
| hu2024eraser | ERASER: serving-aware unlearning design space in MLaaS (related, 2 Dec) | V 2 Dec (Crossref) | doi:10.1145/3658644.3670398; CCS 2024 pp. 3883–3897 |
| schelter2024snapcase | Snapcase: model as materialised view over training data (related, 2 Dec) | V 2 Dec (Crossref; Crossref title misspells "Snarcase", paper says Snapcase) | doi:10.14778/3685800.3685853; PVLDB 17(12) pp. 4273–4276 |
| chen2023boundary | Boundary Unlearning: class-level approximate unlearning (related, 2 Dec) | V 2 Dec (Crossref) | doi:10.1109/CVPR52729.2023.00750; CVPR 2023 pp. 7766–7775 |
| eisenhofer2025verifiable | cryptographic proofs of unlearning (related, 2 Dec) | V 2 Dec (dblp; Crossref re-check) | IEEE SaTML 2025 pp. 479–496, doi:10.1109/SaTML64287.2025.00033; arXiv:2210.09126 |
| ebrahimpour2026leakage | class-unlearning evaluations miss leakage via remaining classes (related, 2 Dec) | V 2 Dec | ICML 2026, PMLR 306:27569–27593 |
| ding2026ease | concurrent: efficient unlearning vs early-stopped retrain control (related, 2 Dec) | V 2 Dec (preprint, not peer reviewed). The paper is on federated multimodal unlearning; the cited point is its App. D "Compute-Matched Retrain Comparison" (retrain early-stopped at 25/50/75% of rounds vs. the method), checked in the PDF 2 Dec | arXiv:2605.00733 (May 2026) |

Independent re-check of the 8 refs added 2 Dec (shift session, 2 Dec 03:30): Crossref (SAFE, ERASER, Snapcase, Boundary,
Eisenhofer), PMLR v306 listing + abstract (Ebrahimpour-Boroojeny), OpenReview venue "ICLR 2025 Poster" (S3T), arXiv API +
PDF (EASE). Titles, authors, venues, pages match refs.bib; each sentence in related.tex matches the source's abstract.
30/30 entries cited.

Not cited (unverified or unnecessary): Polyzotis et al. SIGMOD Record 2018; Clipper; sparsely-gated MoE; CheckFreq.

Other O5 candidate, verified 30 Nov via Crossref API, NOT in refs.bib (mokhov2018build was added 1 Dec, 22/22 cited):
| mokhov2020buildjfp | extended version | V 30 Nov | Mokhov, Mitchell, Peyton Jones, "Build systems à la carte: Theory and practice", J. Funct. Program. 30, e11, 2020, doi:10.1017/S0956796820000088 |
