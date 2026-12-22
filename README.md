# MedRisk-Verify

**MedRisk-Verify: Evidence Conflict Verification and Risk Control for Medical LLMs**

| | |
| :--- | :--- |
| **Author** | Yeatasim Billah, Roll 22CSE052 |
| **Supervisor** | Dr. Tania Islam, Assistant Professor, Department of Computer Science and Engineering, University of Barishal |
| **Status** | Experiments Complete and Frozen (Manuscript Preparation) |
| **Proposal** | `proposal/MedRisk_Verify_Final_Proposal.tex` (`proposal/MedRisk_Verify_Proposal.pdf`) |

## Overview

This repository holds the complete, frozen experimental record for the MedRisk-Verify B.Sc. thesis: the research proposal, preregistration amendment log, modular pipeline scripts (stages N0 to N8), and every verified result file underlying the thesis Chapter 5 tables (`results/thesis_ch5_tables_master.tex`). All experimental stages N0 to N8 are complete and frozen (`CHECKPOINT.md`). No further experimental runs will be executed.

Every deviation from the preregistered protocol is logged as a dated entry in `proposal/AMENDMENTS.md` in accordance with the OSF preregistration checklist (proposal Appendix D).

## Scope and Design

- **Data and compute constraints:** 100% public datasets, zero newly collected human annotations, and Kaggle-only compute (T4 x2, 40 GPU-quota-hour cap). Actual logged use is **4.971 quota-hours** in `CHECKPOINT.md` (~5.57 quota-hours including one identical N8 verification rerun).
- **Core thesis scope (E1 to E3, E5):** Matched evidence interventions (E1), pooled cluster-level conformal risk control with exact order-statistic certification under **3-fold cross-fitting** over the 81 HealthContradict question-clusters (E2), qualifier and conflict ablations plus window-count and distractor stress controls (E5), and native SciFact transfer (E3). Primary hypotheses H1, H2, and H3a are tested with Holm family-wise error correction.
- **Extended diagnostic evaluations (E4 MedHallu, HealthFC transfer, N6 retrieval and 7B check):** Completed within the compute cap and reported separately in thesis Table 5.7. These diagnostics are kept distinct from the confirmatory thesis contrasts (`proposal/AMENDMENTS.md`, A4).
- **Pooled risk budget:** The primary guarantee uses a single pooled group at $\alpha = 0.10$ and $\delta^* = 0.05$ per policy ($\delta^*_{\text{fold}} = 0.05/3$ under 3-fold cross-fitting, $\delta_{\text{total}} = 0.10$). Per-group thresholds are reported as descriptive metrics only, because HealthContradict contains 920 instances across 81 unique questions and per-group certification at $\alpha = 0.05$ is statistically infeasible (`proposal/AMENDMENTS.md`, A3).

## Data Governance and Licences

No raw or modified dataset is redistributed through this repository.

- **HealthContradict:** Obtained from `github.com/tinaboya/HealthContradict` (commit `97925bf`). Because the repository contains no separate `LICENSE` file, this project restricts use strictly to non-commercial academic research, redistributes zero data, and cites the original publication in all outputs (`proposal/AMENDMENTS.md`, A5).
- **HealthFC:** Used under **CC BY-NC-ND 4.0** (NoDerivs). Raw and transformed HealthFC files are excluded from this repository.
- `.gitignore` excludes `data/raw/` and all large model or cache files. Only code, split IDs and hashes, aggregate CSV/JSON metrics, figures, and `CHECKPOINT.md` are committed.

## Reproducibility: Pipeline Status (N0 to N8, Frozen)

| Stage | Script | Status | GPU hrs | Key Artifact |
| :--- | :--- | :--- | ---: | :--- |
| Utils | `utils/automation.py` | DONE | 0.000 | Execution checkpoint and logging helpers |
| N0 | `scripts/00_access_audit_splits_and_unit_tests.py` | DONE | 0.000 | `manifests/n0_manifest.json` (13 unit tests PASS, 81 clusters / 810 canonical items, 920/920 matched, 0 split overlap) |
| N1 | `scripts/01_pilot_100_clusters.py` | DONE | 0.000 | `manifests/n1_pilot.json` (Go/No-Go PASS, extrapolated 0.63 h) |
| N2 | `scripts/02_stance_and_profile_cache.py` (+ `02a_dev_scorer_ablation.py`) | DONE | 0.425 | `manifests/n2_dev_frozen_config.json` (Scorer C: Qwen2.5-1.5B + prior subtraction frozen, 28,626 windows / 1,106 items, truncation 91.3%) |
| N3 | `scripts/03_baselines_and_native_eval.py` | DONE | 1.357 | `results/e1_summary.csv`, `results/e3_summary.csv` (DEV strongest simple comparator = `simple`, 8/8 gates PASS) |
| N4 | `scripts/04_medhallu_external_eval.py` | DONE | 1.841 | `results/e4_medhallu.csv` (Extended diagnostic: MedHallu 1,000 `pqa_labeled` pairs) |
| N5 | `scripts/05_cluster_crc_cert_and_stats.py` | DONE | 0.000 | `results/e2_e5_final.csv` (Single-split sensitivity certification and ablations) |
| N6 | `scripts/06_optional_retrieval_and_7b_check.py` | DONE | 0.800 | `results/n6_stress.csv` (Extended diagnostic: 7B dev capacity check and retrieval) |
| N7 | `scripts/07_proposal_alignment_cpu.py` | DONE | 0.000 | `results/n7_proposal_alignment.json` (Primary 3-fold cross-fitting, logistic baseline, Holm H1/H2/H3a, prevalence audits) |
| N8 | `scripts/08_stress_controls_and_truncation.py` | DONE | 0.548 | `results/n8_summary.json` (Window-count-matched control, distractor stress, truncation sensitivity) |

**GPU accounting:** Logged total is **4.971 / 40.0** quota-hours (`0.425 + 1.357 + 1.841 + 0.800 + 0.548`, with N0, N1, N5, and N7 on CPU), or **~5.57 / 40.0** including the repeated identical N8 check.

## Verified Headline Results

All figures below match the logged result files and thesis Chapter 5 tables (`results/thesis_ch5_tables_master.tex`). Null and negative results are reported transparently.

| Result | Verified Value | Source |
| :--- | :--- | :--- |
| **H1** conflict discrimination (X vs. S/C Macro-F1, MRV - DeBERTa, HC TEST) | +0.044129, 95% CI [-0.056196, 0.148305], p = 0.406, **p_holm = 0.812** (not established, target >= +3 pp with CI > 0) | `results/n7_proposal_alignment.json` |
| **H2** risk-controlled utility, primary 3-fold cross-fit (pooled U, MRV vs. simple) | U = 0.024691 both (4/162 retained), diff 0.000, CI [0.000, 0.111111], p = 0.966, **p_holm = 0.966**, nontrivial in 1/3 folds (k = 0 certification binds) | `results/n7_crossfit_e2.csv` |
| **H3a** SciFact native transfer (3-way Macro-F1, MRV - DeBERTa, TEST) | +0.113803, CI [0.037148, 0.188947], p = 0.002, **p_holm = 0.006** (**passes Holm**, non-inferiority met with superiority) | `results/n7_proposal_alignment.json`, `results/e3_summary.csv` |
| Logistic baseline D-separation | Fitted comparator (d) separates completely on D (beta_4 = -310.776015): E1 objective DEV 0.074461 / CAL 0.090175 / TEST 0.107047, cross-fitted U = 0.061728 (10/162) | `results/n7_logistic_e1.csv`, `results/n7_crossfit_e2.csv` |
| Prevalence audits | w < 1 on 6,596/6,872 DEV windows (0.959837) and 160/160 canonical DEV items; D > 0.1 on 30/30 DEV X2 items (both PASS the 20% rule) | `results/n7_proposal_alignment.json` |
| N8 window-count-matched control (TEST) | Macro-F1 drops from 0.574645 unmatched to 0.382785 balanced / 0.443171 top-overall; objective shifts 0.200995 to 0.36729 / 0.31481 (quantifies window-count maxima bias) | `results/n8_window_matched.csv` |
| N8 distractor stress (DEV) | k = 1: Delta q = -0.031748 [-0.041199, -0.022973], flips 5.5%, non-S->S = 1; k = 3: Delta q = -0.044628 [-0.058754, -0.031345], flips 9.5%, non-S->S = 2; Macro-F1 0.676113 to 0.670423 | `results/n8_distractor_stress.csv` |
| N8 truncation sensitivity (TEST) | W = 6/16/32: objective 0.244227 / 0.200995 / 0.206499, Macro-F1 0.540441 / 0.574645 / 0.584978, f1_C 0.266667 / 0.071429 / 0.074074, DUP_NEG->S 14/25 at all W | `results/n8_truncation_sensitivity.csv` |
| Extended: E4 MedHallu tie diagnostic | MRV paired accuracy 0.253, zero-tie fraction 0.658, excluding zero ties 0.739766 (342 pairs); AUPRC MRV 0.564583, MiniCheck 0.624328, Qwen-joint 0.571527 | `results/e4_medhallu.csv`, `results/e4_tie_diagnostic.csv` |
| Extended: N6 retrieval and 7B check | 7B TEST objective 0.187032 vs. 1.5B 0.200995; retrieval s(E) min-sentence AUPRC 0.848 vs. 0.634279 control | `results/n6_stress.csv` |

## Repository Structure

```text
medrisk-verify/
├── README.md
├── CHECKPOINT.md                       # frozen stage execution log
├── KAGGLE_SETUP.md                     # Kaggle environment setup notes
├── .gitignore
├── proposal/
│   ├── MedRisk_Verify_Final_Proposal.tex
│   ├── MedRisk_Verify_Proposal.pdf
│   ├── medrisk_verify_architecture_v2.pdf
│   └── AMENDMENTS.md                   # dated preregistration deviation log
├── utils/
│   └── automation.py                   # checkpoint and logging helpers
├── scripts/                            # frozen pipeline N0 to N8 (00 to 08, incl. 02a)
├── manifests/                          # frozen configs and stage manifests (JSON)
├── results/                            # verified CSV/JSON outputs and LaTeX tables
│   └── thesis_ch5_tables_master.tex    # Chapter 5 tables 5.1 to 5.7
└── figures/                            # 300-DPI result plots
```

## Datasets

All datasets are publicly accessible (see proposal Section 3, Table 2).

| Dataset | Size | Role |
| :--- | :--- | :--- |
| HealthContradict | 920 instances, 81 unique questions, 1,840 docs | Core MEI intervention study |
| SciFact | 1,409 claims, 5,183-abstract corpus | Native transfer (Core thesis scope, H3a) |
| HealthFC | 750 English questions | Native transfer (Extended diagnostic) |
| MedHallu | 10,000 total, **1,000 `pqa_labeled`** primary | External answers (Extended diagnostic, E4) |

## Citation

> Yeatasim Billah. *MedRisk-Verify: Evidence Conflict Verification and Risk Control for Medical LLMs.* B.Sc. Thesis, Department of Computer Science and Engineering, University of Barishal. Supervisor: Dr. Tania Islam.
> Repository: https://github.com/yeatasim-cse9/medrisk-verify
