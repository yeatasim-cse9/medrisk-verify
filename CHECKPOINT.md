# MedRisk-Verify — Live Execution Checkpoint

- **Repo:** `https://github.com/yeatasim-cse9/medrisk-verify`
- **Proposal Lock:** `proposal/MedRisk_Verify_Final_Proposal.tex` (revised proposal, 7 Dec 2026)
- **Last Updated:** 2026-12-13 15:05 UTC
- **Total Kaggle GPU-Quota-Hours Used:** 4.971 / 40.0 hr
- **Current Stage:** ALL EXPERIMENTS FROZEN — READY FOR MANUSCRIPT
- **Next Action Required:** All experiments frozen (N0-N8) — write up results; no further experiments.

> **Budget note:** the revised proposal (7 Dec 2026, §7, Table 5) caps
> GPU use at **40 quota-hours**. This supersedes the 80-hour figure in
> `MEDRISK_VERIFY_MASTER_PLAYBOOK.md` §4/§5. Expected: ≈ 8 quota-hours
> for the thesis, ≈ 17 h for the full programme. Kaggle free quota is
> ≈ 30 GPU-quota-hours/week (reset Sat 00:00 UTC), T4 x2, 12 h max session.

## Pipeline Status

| Step | Script | Status | GPU Hrs | Release Asset / Artifact | Key Verified Metric |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Utils | `utils/automation.py` | [x] DONE | 0.0 | — | Automation helpers verified |
| N0 | `00_access_audit_splits_and_unit_tests.py` | [x] DONE | 0.0 | `manifests/n0_manifest.json` | Unit tests: 13 PASS / 0 FAIL / 0 SKIPPED; MEI 81 questions / 810 items, 920/920 matched; SciFact 572 components; HealthFC 750 English; overlap 0 |
| N1 | `01_pilot_100_clusters.py` | [x] DONE | 0.0 | manifests/n1_pilot.json | Extrapolated hrs: 0.63 (PASS); sec/item: 0.654; peak VRAM: 5.48 GB; truncation: 53.8% |
| N2 | `02_stance_and_profile_cache.py` | [x] DONE | 0.425 | manifests/n2_summary.json | N2-v3 scorer C (Qwen2.5-1.5B + prior subtraction): Qwen sec/item: 1.760; truncation: 91.3%; items: 1106; windows: 28626; extrapolated N2: 0.68h; GPU hours: 0.43 |
| N3 | `03_baselines_and_native_eval.py` | [x] DONE | 1.357 | results/e1_summary.csv, results/e3_summary.csv | N3 DONE winner(dev)=simple MRV-dev-obj=0.1517 E1=1106 items E3=1859 items GPU=1.36h gates=8/8 |
| N4 | `04_medhallu_external_eval.py` | [x] DONE | 1.841 | results/e4_medhallu.csv | N4 DONE: qwen_joint AUPRC=0.571527 AUROC=0.597853 paired_acc=0.6 | minicheck AUPRC=0.624328 AUROC=0.650698 paired_acc=0.659 | mrv AUPRC=0.564583 AUROC=0.576678 paired_acc=0.253 |
| N5 | `05_cluster_crc_cert_and_stats.py` | [x] DONE | 0.000 | results/e2_e5_final.csv, results/e4_tie_diagnostic.csv, results/latex_tables.tex, figures/ | N5 DONE: H2 U-diff=0.0 [-0.24, 0.24] p_holm=1.0; H1 F1-diff=0.044129 [-0.057301, 0.148312] p_holm=0.814; E4 zero-tie=0.658; gates 10/10 |
| N6 | `06_optional_retrieval_and_7b_check.py` | [x] DONE | 0.800 | results/n6_stress.csv | N6 DONE: 7B obj=0.187032 vs 1.5B obj=0.200995 (test) | s(E) AUPRC control=0.634279 retrieval=0.848 |
| N7 | `07_proposal_alignment_cpu.py` | [x] DONE | 0.000 | results/n7_proposal_alignment.json | N7 DONE (Sprint 1, CPU): 3-fold cross-fitted U MRV=simple=0.0247, nontrivial 1/3 folds; H2 p_holm=0.966, H3a p_holm=0.006; logistic D-separation |
| N8 | `08_stress_controls_and_truncation.py` | [x] DONE | 0.548 | results/n8_summary.json | N8 DONE (Sprint 2 final, GPU 0.548h): distractor k=3 mean_dq=-0.045 nonS->S=2; W32 f1_C=0.074 (W16 0.071) DUP_NEG->S W32=14/25 (W16 14/25); window-matched TEST macroF1 balanced=0.383 vs unmatched=0.575 |

## Verified Run Log
- 2026-12-07: Repo scaffolded locally and pushed to GitHub (15 files on main, verified via git tree). Next: create PAT / Telegram bot / Kaggle Secrets, then run Day 1 smoke test and N0.
- 2026-12-07 18:03 UTC: N0 (Kaggle Commit v2, 116.8s CPU) — unit tests 12 PASS / 0 FAIL / 1 SKIPPED; 81 components; overlap 0; MEI [NOT RUN YET]; SciFact/HealthFC records null.
- 2026-12-07 18:35 UTC: N0-Patch (Kaggle Commit v3, 116.8s CPU) — unit tests 13 PASS / 0 FAIL / 0 SKIPPED (Qwen2.5 single-token check PASS); MEI built 81 questions / 810 items, 920/920 matched; SciFact claims_train 809 / dev 300 / corpus 5,183, 572 components (58 Action / 514 General); HealthFC 750 English (labels 0:202, 1:423, 2:125); overlap 0; Telegram summary sent. HealthFC split/component counts still not recorded in the N0 manifest (column is `en_claim`).
- 2026-12-07 18:40 UTC: N1 v1 (Kaggle T4, 116s) FAILED — 0/100 clusters sampled (fresh notebook had no raw data), crash formatting extrapolated=None; no `n1_pilot.json`; models loaded fine.
- 2026-12-07 18:56 UTC: N1 pilot fixed and pushed — bootstraps its own raw data, fetches split IDs from GitHub, fixes HealthFC `en_claim` column, guards None extrapolation.
- 2026-12-08 00:58 +06: N1 v2 committed on Kaggle T4; still QUEUED at 02:10 +06 (1h 12m), no cell executed yet.
- 2026-12-08: NOTE — a local push at 2026-12-07 18:55 UTC overwrote this file with the scaffold copy (all PENDING). Restored here from the verified N0-Patch manifest (2026-12-07 18:35 UTC). Do not push a stale CHECKPOINT.md over the Kaggle-updated one again.
- *(Scripts automatically append verified logs, dataset checksums, and any gate failures here.)*
- 2026-12-07 20:18 UTC: [N1] N1 DONE: Extrapolated hrs: 0.63 (PASS); sec/item: 0.654; peak VRAM: 5.48 GB; truncation: 53.8%; Go/No-Go PASS; pruning: None required (extrapolated core hours within the 72.0 h cap).
- 2026-12-08 01:50 UTC: [N2] N2 DONE: Qwen sec/item: 1.948; truncation: 91.3%; items: 1106; windows: 28652; extrapolated N2: 0.75h; GPU hours: 0.41
- 2026-12-08 04:55 UTC: [N2] N2 DONE: Qwen sec/item: 1.545; truncation: 91.3%; items: 1106; windows: 28652; extrapolated N2: 0.59h; GPU hours: 0.39
- 2026-12-08 08:30 UTC: [N2] N2 DONE: N2-v3 scorer C (Qwen2.5-1.5B + prior subtraction): Qwen sec/item: 1.760; truncation: 91.3%; items: 1106; windows: 28626; extrapolated N2: 0.68h; GPU hours: 0.43
- 2026-12-08 10:27 UTC: [N3] N3 DONE: N3 DONE winner(dev)=simple MRV-dev-obj=0.1517 E1=1106 items E3=1859 items GPU=1.36h gates=8/8
- 2026-12-08 11:06 UTC: [N4] N4 DONE (recovered push): MedHallu 1000 pairs, 2000 items, GPU 1.84h; Kaggle git push rejected (fetch first) after N3 commits; results rebuilt from release parquet and pushed from local; stage READY FOR N5.
- 2026-12-08 12:16 UTC: [N5] N5 DONE: N5 DONE: H2 U-diff=0.0 [-0.24, 0.24] p_holm=1.0; H1 F1-diff=0.044129 [-0.057301, 0.148312] p_holm=0.814; E4 zero-tie=0.658; gates 10/10
- 2026-12-08 13:38 UTC: [N6] N6 DONE: N6 DONE: 7B obj=0.187032 vs 1.5B obj=0.200995 (test) | s(E) AUPRC control=0.634279 retrieval=0.848
- 2026-12-13 15:05 UTC: [N7] N7 DONE (Sprint 1, CPU, 0.000 GPU h): 3-fold cross-fitted U MRV=simple=0.0247 nontrivial 1/3 folds; H2 p_holm=0.966, H3a p_holm=0.006; logistic D-separation.
- 2026-12-13 15:05 UTC: [N8] N8 DONE (Sprint 2, final): N8 DONE (Sprint 2 final, GPU 0.548h): distractor k=3 mean_dq=-0.045 nonS->S=2; W32 f1_C=0.074 (W16 0.071) DUP_NEG->S W32=14/25 (W16 14/25); window-matched TEST macroF1 balanced=0.383 vs unmatched=0.575
