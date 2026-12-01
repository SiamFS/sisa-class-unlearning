# Submission checklist (for the author) — IEEE SysCon 2027, academic track

Draft written 28 Nov (Shift 4); re-check every item at the freeze (6 Dec 16:00). Claude does not submit; the author does.

## Deadlines
- [ ] Initial submission: **8 Dec 2026** on EDAS (https://edas.info/N35729). Notification 6 Jan 2027.
- [ ] Final paper + author registration: 21 Feb 2027. Submitting = commitment that one author registers, travels to
      Vancouver (12–15 Apr 2027) and presents. Confirm with co-authors who will go and who pays before submitting.

## Before uploading
- [ ] **Blind review?** Not stated on the SysCon site (checked 24 Nov). Check the EDAS submission page. The PDF is NOT
      anonymised (author names, Brac University emails, GitHub URL in "Code availability"). If EDAS says double-blind:
      remove the author block, replace the repo URL with "available after review", and cite our own arXiv paper
      (mahi2026sisa) in the third person — the introduction currently says "Our earlier work" and "our original
      system"; these must be rephrased ("Mahi et al. proposed ...") for a blind version.
- [ ] **Author list and order** (7 authors, `paper/main.tex` lines 23–28): Ishrak Hamim Mahi, Siam Ferdous, Md Sakib
      Sadman Badhon, Nabid Hasan Omi, Md Habibun Nabi Hemel, Farig Yousuf Sadeque, Md. Tanzim Reza. Confirm names,
      order, affiliations and emails with every co-author. All 7 must be added on EDAS too.
- [ ] Co-authors have read the final PDF (Siam in particular: the implementation base is his `resnet-backbone` branch).
- [ ] **Make the repo public BEFORE uploading the PDF** (reviewers must be able to open the link), unless review is
      double-blind:
      `gh repo edit IshrakHamim/erasure-ready-unlearning --visibility public --accept-visibility-change-consequences`
      License is already MIT (all 7 authors); Siam has agreed to reuse of his code. Check the README renders and that
      no private files (STATE.md, RUNNING.md, logs with local paths) are in the repo — `scripts/check_push.sh` checks this.
- [ ] **AI-use disclosure.** IEEE's author policy asks that use of AI-generated content (text, figures, code) be
      disclosed in the Acknowledgments. The paper has no Acknowledgments yet; the author decides the wording (~2 lines).
      Page 8 is full (2 Dec: ~3 pt free), so adding it needs a matching cut — ask Claude to make the cut once the
      wording is fixed. Confirm the requirement on the SysCon/EDAS author instructions.
- [ ] Final commit hash recorded in STATE.md (P4.11).

## EDAS form
- [ ] Track: **Academic** (full manuscript up to 8 pages; an extended abstract must be at least 4 pages).
- [ ] Topic area (choose ONE): **Systems Architecture** (first choice); alternative: Systems Integration & Verification.
- [ ] Title: copy from `paper/main.tex` line 21.
- [ ] Short abstract: paste `paper/sections/abstract.tex` without LaTeX macros — use the numbers from the compiled PDF.
- [ ] Upload `paper/main.pdf`.

## PDF checks (Claude runs these at the freeze; re-check after any edit)
- [ ] ≤ 8 pages including references (`pdfinfo paper/main.pdf | grep Pages`).
- [ ] All fonts embedded (`pdffonts paper/main.pdf`: every row "emb yes").
- [ ] Body font is Times (`pdffonts paper/main.pdf | grep -c LMRoman` prints 0; text = TeXGyreTermesX, math = newtx;
      DejaVuSans comes only from the matplotlib figure). Fixed 1 Dec: under tectonic the paper had been in Latin Modern.
- [ ] No red `[..]` placeholders (`\num{}`), no "??" references, no TODO/REVISIT text in the PDF
      (`pdftotext paper/main.pdf - | grep -nE '\?\?|TODO|REVISIT|\[num'`).
- [ ] US letter, IEEEtran `conference` class (unchanged).
- [ ] No stretched columns: `cd paper && tectonic -X compile main.tex 2>&1 | grep -c 'badness 10000'` prints 0. The
      `\vspace{0pt plus 1fill}` before "Requirement traceability" (results.tex) keeps p. 7's left-column slack at the
      column foot (added 2 Dec); if text before it changes, remove it and look at p. 7 again.
- [ ] IEEE PDF eXpress: probably only for the FINAL version (Feb 2027); not needed for the initial submission unless
      EDAS asks.

## Online versions (arXiv)
- [ ] If this version is posted online (e.g. as a new arXiv version of 2604.27804 or a new arXiv paper), it needs the
      IEEE copyright notice required by SysCon once accepted. Do not post it to another venue while under review:
      no simultaneous submission (fallbacks after 6 Jan: IJCNN 2027, ECML-PKDD 2027 — see `reviews/venues.md`).
