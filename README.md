# MedRisk-Verify

**Counterfactual Evidence Verification with Qualifier-Aware Conflict Modeling
and Cluster-Level Conformal Risk Control for Medical LLMs**

| | |
| :--- | :--- |
| **Author** | Yeatasim Billah, Roll 22CSE052 |
| **Supervisor** | Dr. Tania Islam, Assistant Professor, Department of Computer Science and Engineering, University of Barishal |
| **Status** | Experiments Complete & Frozen — Manuscript Preparation |
| **Proposal** | Locked 7 December 2026 (`proposal/MedRisk_Verify_Final_Proposal.tex`) |
| **Submission due** | 6 January 2027 |

## Overview

This repository contains the complete, frozen experimental record for the
MedRisk-Verify thesis: the locked proposal, the preregistration amendment
log, the modular pipeline scripts (stages N0–N8), and every verified result
file underlying the thesis Chapter 5 tables
(`results/thesis_ch5_tables_master.tex`). All stages N0–N8 are complete and
permanently frozen (see `CHECKPOINT.md`, last updated 13 December 2026); no
further experiments will be run. The remaining work is manuscript
preparation from the verified result files.

**Proposal lock.** `proposal/MedRisk_Verify_Final_Proposal.tex` is the
revised proposal locked on 7 December 2026 (17 pp.). The compiled PDF
(`proposal/MedRisk_Verify_Revised_Proposal.pdf`) and `proposal/CHANGELOG.md`
(recording the changes relative to the original 10-page proposal) are kept
alongside it. Every deviation from the locked proposal is logged as a dated
amendment in `proposal/AMENDMENTS.md`, in accordance with the OSF
preregistration checklist (proposal Appendix D). The proposal text should
not be edited without a corresponding dated amendment.

## Scope and design

- **Data and compute constraints:** 100% public data, 0% new human
  annotation, Kaggle-only compute.
- **Primary Thesis Scope (E1–E3, E5):** E1 matched interventions; pooled
  E2 (cluster-level conformal risk control with order-statistic
  certification, primary evaluation by **3-fold cross-fitting** over the
  81 HealthContradict question-clusters); k/qualifier/persistence
  ablations; and SciFact native transfer. Confirmatory hypotheses H1, H2,
  and H3a are assessed with Holm correction across the three contrasts.
- **Extended Diagnostic Evaluations (E4 MedHallu, HealthFC Transfer, N6
  Retrieval & 7B Check):** completed within the approved compute budget and
  reported separately (thesis Table 5.7). These diagnostics do not form
  part of the confirmatory analysis and no confirmatory claim rests on
  them. See `proposal/AMENDMENTS.md` A4.
- **Pooled design:** the primary guarantee is a single pooled group at
  α = 0.10, δ\* = 0.05 (per-fold δ\* = 0.05/3 under cross-fitting);
  per-group thresholds are descriptive only. HealthContradict comprises
  920 instances over only **81 unique questions**, so at most 81
  question-clusters exist; group-level certification at α = 0.05 was
  arithmetically infeasible and is withdrawn. The single-split
  `guide_per_group` analysis conducted in stage N5 is likewise
  **withdrawn as primary evidence** (descriptive/sensitivity only),
  superseded by the proposal-aligned N7 cross-fitting — see
  `proposal/AMENDMENTS.md` A3.
- **Compute budget:** 40 GPU quota-hours cap (revised proposal §7),
  superseding the 80-hour figure in `MEDRISK_VERIFY_MASTER_PLAYBOOK.md`
  (§4, §5). **Actual use: 4.971 quota-hours logged in `CHECKPOINT.md`,
  ~5.57 including one repeated identical N8 run** (both runs counted in
  the actual figure). Kaggle free quota is approximately 30
  GPU-quota-hours per week (reset Sat 00:00 UTC), T4 x2 hardware,
  12 h maximum session.

## Data governance and licences

No dataset is redistributed through this repository.

- **HealthContradict:** the public repository
  (`github.com/tinaboya/HealthContradict`, commit `97925bf`, checked
  7 December 2026) contains **no LICENSE file**; the default position is
  therefore no redistribution. Licence checkpoint (14 December 2026)
  status: **non-commercial academic use only, zero data redistribution;
  awaiting/logging author confirmation & supervisor sign-off**
  (`proposal/AMENDMENTS.md` A5).
- **HealthFC:** **CC BY-NC-ND 4.0** (NoDerivs) — raw or transformed
  HealthFC data is never committed to this public repository.
- `.gitignore` excludes `data/raw/` and all large model/cache files. Only
  code, split IDs/hashes, aggregate CSV metrics, plots, and
  `CHECKPOINT.md` are committed.

## Reproducibility: pipeline status (N0–N8, frozen)

| Step | Script | Status | GPU hrs | Key artifact |
| :--- | :--- | :--- | ---: | :--- |
| Utils | `utils/automation.py` | DONE | 0.0 | GitHub push + Release + Telegram + CHECKPOINT helpers |
| N0 | `scripts/00_access_audit_splits_and_unit_tests.py` | DONE | 0.0 | `manifests/n0_manifest.json` — unit tests 13 PASS; MEI 81 questions / 810 canonical items, 920/920 matched; split overlap 0 |
| N1 | `scripts/01_pilot_100_clusters.py` | DONE | 0.0 | `manifests/n1_pilot.json` — Go/No-Go PASS (extrapolated 0.63 h) |
| N2 | `scripts/02_stance_and_profile_cache.py` (+ `02a_dev_scorer_ablation.py`) | DONE | 0.425 | `manifests/n2_dev_frozen_config.json` — Scorer C (Qwen2.5-1.5B + prior subtraction) frozen; 28,626 windows / 1,106 items; truncation 91.3% |
| N3 | `scripts/03_baselines_and_native_eval.py` | DONE | 1.357 | `results/e1_summary.csv`, `results/e3_summary.csv` — DEV strongest simple comparator = `simple`; gates 8/8 |
| N4 | `scripts/04_medhallu_external_eval.py` | DONE | 1.841 | `results/e4_medhallu.csv` — extended diagnostic (MedHallu 1,000 pairs) |
| N5 | `scripts/05_cluster_crc_cert_and_stats.py` | DONE | 0.000 | `results/e2_e5_final.csv` — certification/ablations; guide_per_group rows withdrawn as primary (A3) |
| N6 | `scripts/06_optional_retrieval_and_7b_check.py` | DONE | 0.800 | `results/n6_stress.csv` — extended diagnostic (7B check + retrieval) |
| N7 | `scripts/07_proposal_alignment_cpu.py` | DONE | 0.000 | `results/n7_proposal_alignment.json` — proposal-aligned primary: 3-fold cross-fitting, logistic baseline, Holm H1/H2/H3a, prevalence audits |
| N8 | `scripts/08_stress_controls_and_truncation.py` | DONE | 0.548 | `results/n8_summary.json` — window-matched control, distractor stress, truncation sensitivity |

**GPU accounting:** logged total **4.971 / 40.0** quota-hours
(0.425 + 1.357 + 1.841 + 0.800 + 0.548; N0/N1/N5/N7 CPU). Actual total
**~5.57 / 40.0** including the repeated identical N8 run noted above.
Per-stage figures are as recorded in `CHECKPOINT.md`.

## Verified headline results

All values below are copied from the cited result files (thesis Chapter 5
tables: `results/thesis_ch5_tables_master.tex`). Negative and null results
are reported as obtained.

| Result | Verified value | Source |
| :--- | :--- | :--- |
| **H1** conflict discrimination (X vs. S/C Macro-F1, MRV − DeBERTa, HC TEST) | +0.044129, 95% CI [−0.056196, 0.148305], p = 0.406, **p_holm = 0.812** — not established (success required ≥ +3 points, CI excluding 0) | `results/n7_proposal_alignment.json` |
| **H2** risk-controlled utility, primary 3-fold cross-fit (pooled U, MRV vs. simple) | U = 0.024691 both (4/162 retained), diff 0.000, CI [0.000, 0.111111], p = 0.966, **p_holm = 0.966**; nontrivial in 1/3 folds — success criteria **not met** (certification at k = 0 is the binding constraint) | `results/n7_crossfit_e2.csv` |
| **H3a** SciFact native transfer (3-way Macro-F1, MRV − DeBERTa, TEST) | +0.113803, CI [0.037148, 0.188947], p = 0.002, **p_holm = 0.006** — **passes Holm**; non-inferiority (lower bound > −2 points) met with superiority | `results/n7_proposal_alignment.json`, `results/e3_summary.csv` |
| Logistic baseline D-separation | Fitted comparator (d) separates completely on D (D > 0 iff condition X, canonical): β₄ = −310.776015 (MLE diverges); E1 objective DEV 0.074461 / CAL 0.090175 / TEST 0.107047, exceeding MRV out-of-sample; cross-fitted U = 0.061728 (10/162) | `results/n7_logistic_e1.csv`, `results/n7_crossfit_e2.csv` |
| Prevalence audits | w < 1: 6596/6872 DEV windows (0.959837), 160/160 canonical DEV items any-window; D > 0.1: 30/30 DEV X2 items — both PASS the 20% rule | `results/n7_proposal_alignment.json` |
| N8 window-count-matched control (TEST) | Macro-F1 0.574645 unmatched → 0.382785 balanced / 0.443171 top-overall; objective 0.200995 → 0.36729 / 0.31481 — much of the conflict signal is the window-count maxima effect | `results/n8_window_matched.csv` |
| N8 distractor stress (DEV) | k = 1: Δq = −0.031748 [−0.041199, −0.022973], flips 5.5%, non-S→S 1; k = 3: Δq = −0.044628 [−0.058754, −0.031345], flips 9.5%, non-S→S 2; Macro-F1 0.676113 → 0.670423 | `results/n8_distractor_stress.csv` |
| N8 truncation sensitivity (TEST) | W = 6/16/32: objective 0.244227 / 0.200995 / 0.206499, Macro-F1 0.540441 / 0.574645 / 0.584978, f1_C 0.266667 / 0.071429 / 0.074074, DUP_NEG→S 14/25 at every W — truncation caused neither f1_C collapse nor DUP_NEG→S | `results/n8_truncation_sensitivity.csv` |
| Extended: E4 MedHallu tie diagnostic | MRV paired accuracy 0.253, zero-tie fraction 0.658; excluding zero ties 0.739766 (342 pairs); AUPRC MRV 0.564583, MiniCheck 0.624328, Qwen-joint 0.571527 | `results/e4_medhallu.csv`, `results/e4_tie_diagnostic.csv` |
| Extended: N6 retrieval / 7B | 7B TEST objective 0.187032 vs. 1.5B 0.200995; retrieval s(E) min-sentence AUPRC 0.848 vs. 0.634279 control | `results/n6_stress.csv` |

## Repository structure

```text
medrisk-verify/
├── README.md
├── CHECKPOINT.md                       # execution checkpoint (frozen state)
├── MEDRISK_VERIFY_MASTER_PLAYBOOK.md   # execution playbook
├── DAY_*.md                            # stage execution guides
├── KAGGLE_SETUP.md                     # Kaggle setup notes (redacted)
├── .gitignore
├── proposal/
│   ├── MedRisk_Verify_Final_Proposal.tex   # revised proposal, locked 7 Dec 2026
│   ├── MedRisk_Verify_Revised_Proposal.pdf
│   ├── CHANGELOG.md
│   └── AMENDMENTS.md                   # dated deviation log (Appendix D)
├── utils/
│   └── automation.py                   # GitHub push + Release + Telegram + CHECKPOINT
├── scripts/                            # frozen pipeline N0–N8 (00–08, incl. 02a)
├── manifests/                          # frozen configs and stage manifests (JSON)
├── results/                            # verified CSV/JSON results and LaTeX tables
│   └── thesis_ch5_tables_master.tex    # Chapter 5 tables 5.1–5.7 (verbatim values)
└── figures/                            # 300-DPI plots
```

## Frozen state and reproducibility

The experiments are **frozen**: scripts 00–08 are retained for
reproducibility and audit, not for new runs. Result files are not to be
regenerated or adjusted; any correction requires a dated entry in
`proposal/AMENDMENTS.md`. Manuscript tables are copied from the verified
CSV/JSON outputs (see `results/thesis_ch5_tables_master.tex`), never
recomputed by hand.

## Reporting standards

1. No dataset, column, file path, quota figure, or metric is assumed to
   exist unless verified in `CHECKPOINT.md`, `manifests/*.json`, or logged
   run output.
2. No number, p-value, citation, URL, or model score is reported unless it
   appears in a logged output file; otherwise it is marked
   `[NOT RUN YET]`.
3. The locked proposal governs execution (100% public datasets, 0 new
   human annotations, Kaggle-only compute, ≤ 40 quota-hours, cluster-level
   CRC with order-statistic certification); every deviation is logged in
   `proposal/AMENDMENTS.md`.
4. `CHECKPOINT.md` is the authoritative record of stage status
   (`[DONE]` / `[RUNNING]` / `[NEXT]`) and is consulted before any
   subsequent work.

## Datasets

All datasets are public (see proposal §3, Table 2).

| Dataset | Size | Role |
| :--- | :--- | :--- |
| HealthContradict | 920 instances; 81 unique questions; 1,840 docs | Primary MEI intervention study (Primary Thesis Scope) |
| SciFact | 1,409 claims; 5,183-abstract corpus | Native transfer (Primary Thesis Scope, H3a) |
| HealthFC | 750 English questions | Native transfer (Extended Diagnostic Evaluation) |
| MedHallu | 10,000 total; **1,000 `pqa_labeled`** primary | External answers (Extended Diagnostic Evaluation, E4) |

## Citation and contact

Please cite the thesis and this repository:

> Yeatasim Billah. *MedRisk-Verify: Counterfactual Evidence Verification
> with Qualifier-Aware Conflict Modeling and Cluster-Level Conformal Risk
> Control for Medical LLMs.* B.Sc. thesis, Department of Computer Science
> and Engineering, University of Barishal. Supervisor: Dr. Tania Islam.
> Repository: https://github.com/yeatasim-cse9/medrisk-verify

Questions regarding this repository may be directed to the author through
the Department of Computer Science and Engineering, University of Barishal.

- Repository: https://github.com/yeatasim-cse9/medrisk-verify
- HealthContradict: https://github.com/tinaboya/HealthContradict
