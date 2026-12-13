# MedRisk-Verify — Preregistration Amendment / Deviation Log

Per the OSF Preregistration Checklist (Appendix D of the locked proposal,
`proposal/MedRisk_Verify_Final_Proposal.tex`, revised proposal locked
**7 December 2026**): *"Any deviation is logged as a dated amendment."*
This file is that log. It records every deviation from the locked proposal
that occurred during execution (stages N0–N8, all experiments frozen
13 December 2026), with date, rationale, and the verification artifact in
this repo that evidences it.

Conventions:

- Dates are taken from `CHECKPOINT.md` run-log entries or manifest
  timestamps. Where a deviation has no directly timestamped artifact, it is
  dated by the completion date of the stage that implemented it, and this is
  stated explicitly.
- "Primary Thesis Scope" = E1 matched interventions, pooled E2 with
  3-fold cross-fitting, k/qualifier ablations, and SciFact transfer
  (hypotheses H1, H2, H3a). "Extended Diagnostic Evaluations" = diagnostic
  evaluations beyond the primary scope, completed within the approved
  compute budget; they are reported separately and do not form part of the
  confirmatory analysis.
- No result file (CSV/JSON/Parquet) was modified to produce this log.

---

## A1. Window cap per source: 6 → 16 (N2)

- **Date:** 8 December 2026 (N2-v3 frozen-config lock; manifest generated
  2026-12-08 08:30 UTC).
- **Proposal:** §5 / §7 — the top **6** BM25-ranked windows per source are
  scored ("max 6 windows/source").
- **Implemented:** BM25 top-**16** windows per source, kept in document
  order, after dropping fragment/title-only windows with fewer than 8 words.
  Even at 16/source, 91.28% of candidate windows are truncated away, so the
  cap remains a binding approximation, not a full-context read.
- **Rationale:** candidate volume per item is far larger than the proposal's
  planning estimate; a 6-window cap would have discarded an even larger
  share of each source. The 16-window cap was frozen before any CAL/TEST
  scoring and applied uniformly to every system and split. Because the
  profile aggregates window scores by maxima, the cap interacts with the
  window-count maxima effect; this was therefore audited directly rather
  than assumed away (see verification).
- **Verification artifacts:**
  - `manifests/n2_dev_frozen_config.json` — `max_windows_per_source: 16`,
    `window_selection: bm25_top16_document_order`, fragment filter
    `window_filter_min_words: 8`.
  - `manifests/n2_summary.json` — `window_truncation_rate_pct: 91.28`,
    28,626 scored windows over 1,106 items.
  - Sensitivity audit: `results/n8_truncation_sensitivity.csv` (N8
    Module C, 13 December 2026) re-scored TEST at W = 6, 16, 32
    (truncation 97.0815% / 92.2172% / 84.4595%; paired objective
    0.244227 / 0.200995 / 0.206499; Macro-F1 0.540441 / 0.574645 /
    0.584978; f1_C 0.266667 / 0.071429 / 0.074074; DUP_NEG→S 14/25 at
    every W). The W = 16 operating point is not an artifact of the cap:
    headline conclusions are stable across W, and neither the f1_C
    collapse nor DUP_NEG→S is caused by truncation.
  - Window-count-matched control: `results/n8_window_matched.csv` (N8
    Module A) truncates X/X2 window sets to the paired S count; TEST
    Macro-F1 falls 0.574645 → 0.382785 (balanced per-source), quantifying
    how much of the conflict signal is the maxima/window-count effect.

## A2. Scorer C with empty-context prior subtraction, locked from DEV-only ablation (N2a → N2-v3)

- **Date:** 8 December 2026 (lock recorded in the frozen-config manifest:
  "N2a DEV-only ablation … V9, 8 Dec 2026").
- **Proposal:** stance scoring by a frozen prompt (Appendix B) with the
  scorer to be selected on development data only; no CAL/TEST peeking.
- **Implemented:** Scorer **C** = Qwen2.5-1.5B-Instruct with
  empty-context prior subtraction,
  `corrected(y) = log P(y | q, u) − log P(y | q, empty)`, softmaxed over
  `' yes' / ' no' / ' unclear'`. Selected as the DEV-only ablation winner
  (Macro-F1 0.730; F1_x 0.774; vs. DeBERTa 0.661 and Qwen-7B 0.635) and
  frozen, together with the profile coefficients
  (β = 0, γ = 0.25, τ₀ = 0.4, τₓ = 0.7, η = 0, ζ = 1), before any
  CAL/TEST evaluation. CAL/TEST were not touched during selection
  (`cal_test_touched: false`).
- **Rationale:** without prior subtraction the raw Qwen stance scores were
  miscalibrated across conditions (support/opposition asymmetry); the
  DEV-only ablation compared candidate scorers under the frozen protocol
  and the winner was locked. This is a within-proposal selection step,
  logged here because the exact scorer/correction was not named in the
  locked proposal text.
- **Verification artifacts:**
  - `manifests/n2a_dev_scorer_ablation.json` — DEV-only ablation
    (200 items, 20 clusters; `cal_test_touched: false`).
  - `manifests/n2_dev_frozen_config.json` — scorer id/name/method,
    `locked_from` record, frozen coefficients, grid-search record
    (1,296 combinations, DEV only) and no-peeking statement.

## A3. N5 single-split guide design superseded as primary by proposal-aligned N7 (cross-fitting, logistic baseline, 3-contrast Holm)

- **Dates:** N5 executed 8 December 2026 (CHECKPOINT run log
  2026-12-08 12:16 UTC); superseding N7 alignment executed
  13 December 2026 (CPU, 0 GPU hours).
- **Proposal:** primary H2 evaluation is **3-fold cross-fitting** over the
  81 HealthContradict question-clusters (§6.4, Appendix A;
  α = 0.10, δ\* = 0.05, per-fold δ\* = 0.05/3); per-group thresholds are
  descriptive only (group-level α = 0.05 certification withdrawn as
  arithmetically infeasible); the fitted logistic baseline is comparator
  (d) (§5.2); Holm correction is applied across the **three** primary
  contrasts H1, H2, H3a.
- **What happened in N5:** the day-by-day execution guide was implemented
  as written, which made the single-split **guide_per_group** design
  (per-group α_Action = 0.05, α_General = 0.15, δ\* = 0.025) the primary
  E2 analysis, with pooled variants as labelled sensitivities, and applied
  Holm only across {H1, H2}. Cross-fitting was not run in N5. N5's own
  `design_note` records each of these divergences explicitly.
- **Correction in N7 (primary, proposal-aligned):**
  - 3-fold cross-fitting over all 81 clusters for five policies
    (`mrv`, `simple`, `logistic_foldfit`, `logistic_devfit81`,
    `continuous_s`), plus a strictly out-of-DEV 61-cluster variant.
  - Fitted logistic baseline (comparator d) evaluated in E1 and E2.
  - Holm correction across H1, H2, H3a (H1 p_holm = 0.812,
    H2 p_holm = 0.966, H3a p_holm = 0.006; only H3a survives).
  - Explicit prevalence audits for w < 1 and D > 0.1 (both PASS the
    20% rule; see `results/n7_proposal_alignment.json`).
- **Status of the N5 per-group table:** the `guide_per_group` rows in
  `results/e2_e5_final.csv` are **formally withdrawn as primary evidence**
  and retained in the repo as descriptive/sensitivity output only. The
  thesis Chapter 5 tables (`results/thesis_ch5_tables_master.tex`) use the
  N7 cross-fitted design as primary E2 and the native **pooled**
  (`proposal_pooled`) certification rows for SciFact/HealthFC; no
  guide_per_group number is presented as a confirmatory result.
- **Verification artifacts:**
  - `results/n5_summary.json` — `design_note` documenting the guide vs.
    proposal divergence; N5 Holm family {H1, H2}.
  - `results/e2_e5_final.csv` — design-labelled rows
    (`guide_per_group` / `pooled_marginal` / `proposal_pooled`).
  - `results/n7_crossfit_e2.csv`, `results/n7_logistic_e1.csv`,
    `results/n7_proposal_alignment.json` — proposal-aligned primary
    analysis (generated 2026-12-13 11:28 UTC; point estimates verified
    identical to N5 where they overlap).

## A4. Extended Diagnostic Evaluations completed within budget, separated from the Primary Thesis Scope

- **Dates:** HealthFC E3 within N3 (8 December 2026, CHECKPOINT
  2026-12-08 10:27 UTC); MedHallu E4 in N4 (8 December 2026,
  2026-12-08 11:06 UTC); 7B capacity check + retrieval diagnostic in N6
  (8 December 2026, 2026-12-08 13:38 UTC). Dated by stage completion in
  `CHECKPOINT.md`.
- **Proposal:** HealthFC transfer, MedHallu external evaluation (H3b),
  the retrieval diagnostic, and the 7B check are designated in the
  proposal as extended diagnostics beyond the Primary Thesis Scope, to be
  omitted first if the 40-quota-hour cap binds (paraphrased).
- **Implemented:** all four were completed within the approved compute
  budget. Total actual use is **~5.57 / 40.0 GPU quota-hours**
  (4.971 logged in `CHECKPOINT.md`, plus one repeated identical N8 run;
  see README GPU accounting). No Primary Thesis Scope analysis was
  displaced, and no confirmatory claim rests on these diagnostics:
  - HealthFC E3 native transfer (Macro-F1 MRV 0.605838 vs. DeBERTa
    0.505685 on TEST) — `results/e3_summary.csv`.
  - MedHallu E4 (1,000 `pqa_labeled` pairs; MRV paired accuracy 0.253
    with zero-tie fraction 0.658; tie-excluded paired accuracy 0.739766)
    — `results/e4_medhallu.csv`, `results/e4_tie_diagnostic.csv`.
    The ungated sentence-level s(E) AUPRC was never saved in the N4 cache
    and is recorded as NOT RECOVERABLE rather than reconstructed.
  - N6 7B check (TEST objective 0.187032 vs. 1.5B 0.200995) and
    retrieval diagnostic (s(E) min-sentence AUPRC 0.848 retrieval vs.
    0.634279 control) — `results/n6_stress.csv`,
    `results/n6_summary.json`. Note the N6 `design_note` also logs a
    sub-deviation: the 7B check ran on the held-out TEST split per the
    execution guide, whereas the proposal specified a development-only
    subset; and deterministic BM25 reranking was used instead of the
    MedCPT cross-encoder (extended diagnostic only).
- **Separation rule:** extended-diagnostic numbers appear in the thesis
  only in the clearly-labelled extended-diagnostics table (Table 5.7)
  and are never pooled with, or substituted for, H1/H2/H3a confirmatory
  contrasts.

## A5. HealthContradict licence checkpoint (14 December 2026)

- **Date:** licence decision point 14 December 2026 (proposal Appendix D,
  item 9; supervisor topic decision by 18 December 2026 if terms block
  use).
- **Status recorded at this checkpoint:** **non-commercial academic use
  only, zero data redistribution; awaiting/logging author confirmation &
  supervisor sign-off.**
- **Basis:** the public HealthContradict repo
  (`github.com/tinaboya/HealthContradict`, commit `97925bf`, checked
  7 December 2026) contains no LICENSE file, so the default is no
  redistribution. Accordingly this repo contains no HealthContradict raw
  or adapted data — only code, split IDs/hashes, aggregate metrics, and
  figures (`.gitignore` blocks `data/raw/` and cache/model files).
  HealthFC (CC BY-NC-ND 4.0) is under the same zero-redistribution rule.
- **Verification artifacts:** `README.md` (Data governance and licences
  section),
  `.gitignore`, and the absence of any data file in the repo tree.
  This entry will be updated when author confirmation and supervisor
  sign-off are logged; until then the conservative status above governs
  all use.

---

## Summary table

| ID | Deviation | Date | Primary verification artifact |
| :--- | :--- | :--- | :--- |
| A1 | Window cap 6 → 16 per source | 8 Dec 2026 | `manifests/n2_dev_frozen_config.json`; audit `results/n8_truncation_sensitivity.csv` |
| A2 | Scorer C prior subtraction locked from DEV ablation | 8 Dec 2026 | `manifests/n2a_dev_scorer_ablation.json` |
| A3 | N5 guide_per_group primary → N7 cross-fitting + logistic + 3-contrast Holm; per-group withdrawn/descriptive | 8 Dec 2026 (N5); 13 Dec 2026 (N7) | `results/n7_proposal_alignment.json`; `results/n5_summary.json` design_note |
| A4 | Extended Diagnostic Evaluations (HealthFC E3, MedHallu E4, 7B + retrieval N6) completed within budget, separated from Primary Thesis Scope | 8 Dec 2026 | `results/e3_summary.csv`, `results/e4_medhallu.csv`, `results/n6_stress.csv` |
| A5 | HealthContradict licence checkpoint status | 14 Dec 2026 | `README.md` licences; `.gitignore` |

*Log compiled 13 December 2026. Compilation involved no new experiments
and no modification of result files. Experiments N0–N8 are permanently
frozen; see `CHECKPOINT.md`.*
