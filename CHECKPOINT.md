# MedRisk-Verify — Live Execution Checkpoint

- **Repo:** `https://github.com/yeatasim-cse9/medrisk-verify`
- **Proposal Lock:** `proposal/MedRisk_Verify_Final_Proposal.tex` (revised proposal, 7 Dec 2026)
- **Last Updated:** 2026-12-07 18:35 UTC
- **Total Kaggle GPU-Quota-Hours Used:** 0.0 / 40.0 hr
- **Current Stage:** READY FOR N1 (`01_pilot_100_clusters.py`)
- **Next Action Required:** Run N1 on Kaggle T4 (1x GPU) (`Save & Run All (Commit)`)

> **Budget note:** the revised proposal (7 Dec 2026, §7, Table 5) caps
> GPU use at **40 quota-hours**. This supersedes the 80-hour figure in
> `MEDRISK_VERIFY_MASTER_PLAYBOOK.md` §4/§5. Expected: ≈ 8 quota-hours
> for the thesis, ≈ 17 h for the full programme. Kaggle free quota is
> ≈ 30 GPU-quota-hours/week (reset Sat 00:00 UTC), T4 x2, 12 h max session.

## Pipeline Status

| Step | Script | Status | GPU Hrs | Release Asset / Artifact | Key Verified Metric |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Utils | `utils/automation.py` | [x] DONE | 0.0 | utils/automation.py | Automation helpers verified |
| N0 | `00_access_audit_splits_and_unit_tests.py` | [x] DONE | 0.0 | manifests/n0_manifest.json | Unit tests: PASS (13 PASS/0 FAIL/0 SKIPPED); components: 81; overlap: 0 |
| N1 | `01_pilot_100_clusters.py` | [ ] PENDING | 0.0 | `manifests/n1_pilot.json` | Extrapolated hrs: NOT RUN |
| N2 | `02_stance_and_profile_cache.py` | [ ] PENDING | 0.0 | Release `n2-profile-cache` | Dev paired loss: NOT RUN |
| N3 | `03_baselines_and_native_eval.py` | [ ] PENDING | 0.0 | `results/e1_e3_metrics.csv` | X vs S/C F1: NOT RUN |
| N4 | `04_medhallu_external_eval.py` | [ ] PENDING | 0.0 | `results/e4_medhallu.csv` | MedHallu AUPRC: NOT RUN |
| N5 | `05_cluster_crc_cert_and_stats.py` | [ ] PENDING | 0.0 | `results/e2_e5_final.csv` | Retention delta: NOT RUN |
| N6 | `06_optional_retrieval_and_7b_check.py` | [ ] PENDING | 0.0 | `results/n6_stress.csv` | 7B / Retrieval check: NOT RUN |

## Verified Run Log
- 2026-12-07: Repo scaffolded locally and pushed to GitHub (15 files on main, verified via git tree). Next: create PAT / Telegram bot / Kaggle Secrets, then run Day 1 smoke test and N0.
- *(Scripts automatically append verified logs, dataset checksums, and any gate failures here.)*
- 2026-12-07 18:35 UTC: [Utils] Utils DONE: Telegram/push/checkpoint helpers used by N0
- 2026-12-07 18:35 UTC: [N0] N0 PASS: Unit tests: PASS (13 PASS/0 FAIL/0 SKIPPED); components: 81; overlap: 0; HealthContradict licence: NO LICENSE file in public repo (commit 97925bf, checked 7 Dec 2026) — default: no redistribution; non-commercial academi
