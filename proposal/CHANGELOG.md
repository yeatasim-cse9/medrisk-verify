# MedRisk-Verify — Revised Proposal: Change Log

**Date:** 7 December 2026
**Files:** `MedRisk_Verify_Revised_Proposal.pdf` (17 pages, A4) +
`MedRisk_Verify_Revised_Proposal.tex` (editable LaTeX source, same folder)
**Revises:** `Medrisk_Verify_Final_Proposal.pdf` (10 pages, December 2026)
**Constraints honoured throughout:** 100% public data, 0 newly collected human
annotations, Kaggle-only compute.

Page numbers below are the printed page numbers of the revised PDF
(PDF page = printed page + 1; the title page is unnumbered).

## Facts verified before rewriting (web, 7 December 2026)

| Claim | Result |
|---|---|
| HealthContradict repository licence | The public repo `github.com/tinaboya/HealthContradict` (commit `97925bf`, checked 7 Dec 2026) contains **no LICENSE file**. The paper states the dataset is openly available, but with no licence the default is that redistribution is not permitted. Recorded in §3 (p. 3) with a dated decision point, not assumed away. |
| Kaggle free GPU quota | ≈ **30 GPU-quota-hours/week**, resetting Saturday 00:00 UTC; hardware now **GPU T4 x2** (2 × 16 GB; P100 retired 15 Sep 2026); longest session **12 h**; one quota-hour charged per wall-clock hour even with two cards; ≈ 20 GB saved disk. Recorded in §7 (pp. 9–10) as ref. [20]. |

## Gap-review items → fixes

### §1 of the review — 81 questions, certification arithmetically impossible (Blocking)
- **Fix:** pooled design. Primary guarantee is now a single pooled group at
  α = 0.10; per-group thresholds are descriptive only (§6.1, p. 7; §6.3, p. 8).
- Feasibility arithmetic shown explicitly (§6.3, p. 8): pooled CRC needs n ≥ 9;
  k = 0 certification at δ\* = 0.05 needs n ≥ 29 (0.9²⁹ ≈ 0.047 ≤ 0.05);
  single-split calibration n ≈ 36, so 36 ≥ 29. The old group-level target
  (n ≥ 72 for Clinical-Action at α = 0.05) is named as infeasible and withdrawn.
- Primary H2 evaluation is 3-fold cross-fitting over the 81 question-clusters
  (§6.4, pp. 8–9): 54 calibration / 27 test per fold; per-fold δ\*fold = 0.05/3
  ≈ 0.0167 needs n ≥ 39 (0.9³⁹ ≈ 0.0164), and 54 ≥ 39. Single 25/45/30 split
  (≈ 20/36/24 clusters) kept as sensitivity analysis.
- Week-1 audit must confirm the connected-component count (≈ 81) and group
  counts before any threshold is computed (§3, p. 3; §4.2, p. 4).

### §2 of the review — D(E) and w(u) near-inactive (Blocking / Major)
- **Fix D(E):** new multi-source conflict condition X₂ = {d⁺₁, d⁺₂, d⁻₁, d⁻₂}
  built from other instances of the same question (Table 3, p. 4; §5.2, p. 6).
  Pre-committed audit: fraction of dev X₂ items with D > 0.1 reported;
  D is a contribution claim only if ≥ 20% pass, else diagnostic only.
- **Fix w(u):** pre-committed audit (§5.1, p. 6): fraction of dev items with
  w < 1 reported; if < 20%, the qualifier component is diagnostic only.

### §3 of the review — cluster estimand undefined (Major)
- **Fix:** frozen item set (§4.1, p. 4): Z(G)/U(G) use exactly ten canonical
  items per question (S, C, X in both orders, I₀ — for proposed answer yes
  and for proposed answer no). X₂ items and duplicate controls are scored but
  **excluded** from Z/U; duplicates are diagnostic only.
- Answer = no promoted from diagnostic to **co-primary** with identical
  thresholds (§4.1, p. 4).
- Utility renamed **“evidence-consistent retention”** throughout, with the
  73.5% factually-no balance explained (§4.1, p. 4).

### §4 of the review — evidence handling underspecified (Major)
- **Fix:** deterministic window rule (§5.1, pp. 5–6): 1–2 sentence sliding
  windows, stride 1 sentence, ranked by token overlap with the question,
  top 6 per source; full-context baseline separate, truncated to 512 tokens,
  labelled non-matched.
- Maxima bias stated, with a window-count-matched control in E5 (§5.1, p. 6).
- Frozen stance prompt appended **verbatim** (Appendix B, p. 14), with the
  single-token check and direct validation against published stances on dev.
- Clinical-Action lexicon and qualifier slot patterns appended **verbatim**
  (Appendix C, pp. 14–15), including negation handling (explicit incompatible
  values only; missing ≠ contradiction).

### §5 of the review — transfer inputs undefined (Major)
- **Fix:** V = X maps to NEI for 3-way Macro-F1; 4-way reported separately
  (§5.2, p. 6).
- SciFact evidence = **gold abstracts** as primary; retrieval over the
  5,183-abstract corpus is an optional full-programme diagnostic only
  (§7, pp. 9–10).
- MedHallu corrected everywhere: **10,000 total; 1,000 pqa_labeled primary**
  (Table 2, p. 3; §7, p. 10). Qwen-generation confound stated explicitly; E4
  requires a **non-Qwen scorer** (DeBERTa/MiniCheck) comparison and reports
  both (§7, p. 10).
- Native split protocols specified: SciFact train/dev only, grouped by claim,
  no abstract overlap; HealthFC English subset, grouped by question (§7, p. 10).

### §6 of the review — statistical and baseline gaps
- **Notation:** δ\* (per-policy) vs δ_total (family-wise) used distinctly
  throughout §6.3 (p. 8) and Proposition 2; pooled δ\* = 0.05, δ_total = 0.10.
- **Confirmatory discipline:** H1 ≥ +3 pp Macro-F1 with 95% CI excluding 0;
  H3a non-inferiority margin −2 pp; H3b MedHallu AUPRC gain with CI excluding
  0; Holm across H1/H2/H3a (§2, pp. 2–3).
- **Nested bootstrap:** thresholds re-derived within each resample, so
  calibration uncertainty is included (§6.4, p. 9).
- Finite-benchmark caveat paragraph added (§6.1, p. 7); α = 0.05/0.15 justified
  as research budgets, with the α = 0.05 group target withdrawn for infeasibility
  (§6.2–6.3, pp. 7–8).
- Comparator release scores defined in [0, 1] for joint-context Qwen, hard gate,
  a(1 − b), plus a fitted logistic baseline on (a, b, k, D) (§5.2, pp. 6–7).
- Proposition 1 scoped: holds for the formula with windows fixed; pipeline-level
  monotonicity not claimed (§5.2, p. 7).

### §7 of the review — scope, licence, timeline
- **Licence:** real finding recorded (no LICENSE file; §3, p. 3) + written
  confirmation requested + **decision point 14 Dec 2026** + supervisor topic
  decision by **18 Dec 2026** if terms block use.
- **GPU budget:** real throughput basis (Table 5, p. 10): item/window/token
  counts per block (N1–N6), 500 tokens/s/card planning throughput, T4 x2,
  12 h session limit, 20 GB disk (cache target ≤ 5 GB). Expected ≈ 8
  quota-hours for the thesis, ≈ 17 h for the full programme; preregistered cap
  **40 quota-hours** (revised down from 80). Weekly-quota pacing shown
  (5 quota weeks in the 30-day window, ≈ 150 quota-hours available).
  Cut-first rule: retrieval diagnostic, secondary grids, 7B check (§7, p. 10).
- **Reference [15]:** author order fixed to Salem, Böhm, Pontes, Ferrugem
  (ref. [15], p. 16); all other references checked against the original
  (no other author-order errors found). Kaggle limits added as ref. [20].
- **E5 distractor test** added, citing Chen et al. [17] (§7, p. 10).
- **7B check:** development-only, diagnostic only, full programme only
  (§5.1, p. 5; §7, Table 4).
- **Figure 1:** redrawn as a true **six**-stage architecture (Stages 1–6),
  text, figure, and caption now agree (§5, p. 5).
- **Appendix A:** calibration pseudocode is now complete, runnable Python
  (imports, `binom_cdf`, `calibrate`, `cluster_max_scores`, `cross_fit`,
  unit-test asserts) — extracted and executed successfully during verification
  (Appendix A, pp. 12–14).
- **Preregistration:** OSF named, with a public timestamp before any experiment
  and a 10-item checklist (Appendix D, p. 15; §8, p. 10).
- **Thesis structure:** chapter outline (§9, p. 12) + format note (confirm
  department rules with Dr. Tania Islam; none assumed) + 30-day execution table
  with daily targets, 7 Dec 2026 – 6 Jan 2027 (Table 7, p. 11). Six-month
  programme kept, clearly labelled as beyond thesis scope (Table 6, p. 11).
  Reduced 30-day design: E1 + pooled E2 + k/qualifier ablations + SciFact
  transfer. Group certification, MedHallu, HealthFC, retrieval diagnostic, and
  the 7B check are labelled future work (§8, p. 11).

### Review's "What to change before any experiment" (items 1–6)
1. Audit numbers first — Week-1 audit specified with exact counts to confirm
   (§3, §4.2). 2. Calibration redesigned around 81 questions (§6.3–6.4).
   3. Multi-source conflict added / D(E) demotion rule pre-committed (§5.2).
   4. Item set, window rule, prompt, lexicons, verdict mapping, comparator
   scores frozen and appended (§4.1, §5.1–5.2, Appendices B–C). 5. H1/H3
   confirmatory discipline + logistic baseline (§2, §5.2). 6. Licence verified
   this week, with dated decision point (§3).

### Review's "Questions to settle with your supervisor"
Answered in the proposal where a decision was required, and left open where
only the supervisor can decide: "finished in 30 days" = complete thesis
document on the reduced design (§8, Table 7); pooling groups is adopted as
the design (§6); α = 0.10 is a research budget justified by feasibility
(§6.2); the HealthContradict fallback + supervisor decision date are fixed
(§3). The supervisor still needs to approve: the chapter outline (§9) and
department formatting rules.

## What is still imperfect (honest notes)
- **Power for +5 pp is still marginal.** Cross-fitting raises effective test
  assignments from ≈ 24 to 81, but the design is powered for moderate
  effects; the H2 confirmatory bar is the CI rule, with a pre-registered
  dev power simulation and no post-hoc target change (§6.4). This is stated
  in the proposal, not hidden.
- **Licence confirmation is pending.** The repo has no licence file; written
  confirmation is requested, with a 14 Dec 2026 decision point. Until then,
  use is non-commercial academic research only, with no redistribution (§3).
- **Throughput is a planning assumption** (500 tokens/s/card), to be replaced
  by the N1 pilot measurement before N2 runs (§7). The cap (40 h) has
  ~2.3× headroom over the ≈ 17 h expected total.
- **No hyperlinks in the PDF.** The minimal TeX install lacks `hyperref`,
  so URLs are set in monospace type instead of clickable links. Content is
  unaffected; this can be fixed by installing `texlive-latex-recommended`
  and recompiling from the provided `.tex` source.
- **MedHallu / HealthFC / group certification / 7B check are not thesis
  results** by design — they are future work in the six-month programme.
