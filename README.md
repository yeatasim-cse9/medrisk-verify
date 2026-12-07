# MedRisk-Verify

Counterfactual Evidence Verification with Qualifier-Aware Conflict Modeling
and Cluster-Level Conformal Risk Control for Medical LLMs.

Thesis project — CSE, University of Barishal. Supervisor: Dr. Tania Islam.
30-day thesis window: **7 December 2026 – 6 January 2027**.

## What this repo is

The execution repo for the MedRisk-Verify thesis. It contains the locked
proposal, the master execution playbook, and the modular pipeline scripts
(N0–N6) that produce every table, confidence interval, ablation, and figure
for the Results section — nothing else, no endless exploration.

**Proposal lock:** `proposal/MedRisk_Verify_Final_Proposal.tex` is the
**7 December 2026 revised proposal** (17 pp., honest re-rating 8/10),
copied from `MedRisk_Verify_Revised_Proposal.tex` and renamed to the
filename the playbook expects. The compiled PDF
(`proposal/MedRisk_Verify_Revised_Proposal.pdf`) and the full
`proposal/CHANGELOG.md` (what changed vs. the original 10-page proposal
and why) are kept alongside it. Do not edit the proposal without logging
a dated amendment (see OSF preregistration checklist, Appendix D).

## Scope — read this before running anything

- **100% public data, 0% new human annotation, Kaggle-only compute.**
- **30-day reduced thesis design:** E1 (matched interventions) + pooled
  E2 (cluster CRC + certification) + k/qualifier ablations + SciFact
  transfer. Group certification, MedHallu, HealthFC, the retrieval
  diagnostic, and the 7B check are **future work** in the six-month
  programme, not thesis results.
- **Pooled design (revised):** primary guarantee is a single pooled group
  at α = 0.10, δ\* = 0.05. Per-group thresholds are descriptive only.
  HealthContradict has 920 instances but only **81 unique questions**,
  so at most 81 question-clusters exist; group-level certification at
  α = 0.05 was arithmetically infeasible and is withdrawn.
- **GPU budget: 40 quota-hours cap** (revised proposal §7). This
  **supersedes the 80-hour figure** in `MEDRISK_VERIFY_MASTER_PLAYBOOK.md`
  (§4, §5 template). Expected: ≈ 8 quota-hours for the thesis,
  ≈ 17 h for the full programme. Kaggle free quota is ≈ 30 GPU-quota-hours
  / week (reset Sat 00:00 UTC), T4 x2 hardware, 12 h max session.
  Cut-first rule: retrieval diagnostic, secondary grids, 7B check.
- **Licences — do not redistribute data.**
  - HealthContradict: the public repo
    (`github.com/tinaboya/HealthContradict`, commit `97925bf`, checked
    7 Dec 2026) contains **no LICENSE file** — default is no
    redistribution. Non-commercial academic use only; written
    confirmation requested; **decision point 14 Dec 2026**; supervisor
    topic decision by **18 Dec 2026** if terms block use.
  - HealthFC: **CC BY-NC-ND 4.0** (NoDerivs) — never push raw or
    transformed HealthFC data to this public repo.
  - `.gitignore` blocks `data/raw/` and all large model/cache files.
    Only code, split IDs/hashes, aggregate CSV metrics, plots, and
    `CHECKPOINT.md` are ever pushed.

## Repo structure

```text
medrisk-verify/
├── README.md
├── MEDRISK_VERIFY_MASTER_PLAYBOOK.md   # single source of truth for execution
├── DAY_01_TO_03_EXECUTION_GUIDE.md    # Day 1–3 micro-guide (Stage N0)
├── CHECKPOINT.md                       # live execution checkpoint (auto-updated)
├── KAGGLE_SETUP.md                     # Day 1 setup, redacted (no personal email)
├── .gitignore
├── proposal/
│   ├── MedRisk_Verify_Final_Proposal.tex   # REVISED proposal, 7 Dec 2026
│   ├── MedRisk_Verify_Revised_Proposal.pdf
│   └── CHANGELOG.md
├── utils/
│   └── automation.py                   # GitHub push + Release + Telegram + CHECKPOINT
├── scripts/
│   └── 00_access_audit_splits_and_unit_tests.py   # N0 (Kaggle CPU, 0 GPU hrs)
├── manifests/                          # auto-saved JSON manifests
├── results/                            # auto-saved final CSV / LaTeX tables
└── figures/                            # auto-saved 300-DPI plots
```

## Pipeline (exactly 8 files for a 10/10 Results section)

| Step | Script | Notebook | GPU cap |
| :--- | :--- | :--- | :--- |
| Utils | `utils/automation.py` | shared | 0 h |
| N0 | `00_access_audit_splits_and_unit_tests.py` | N0 CPU | 0 h |
| N1 | `01_pilot_100_clusters.py` | N1 T4 | 8 h |
| N2 | `02_stance_and_profile_cache.py` | N2 T4 | 22 h |
| N3 | `03_baselines_and_native_eval.py` | N3 T4 | 20 h |
| N4 | `04_medhallu_external_eval.py` | N4 T4 | 12 h |
| N5 | `05_cluster_crc_cert_and_stats.py` | N5 CPU | 0 h |
| N6 | `06_optional_retrieval_and_7b_check.py` | N6 T4 | 18 h* |

\* N6 is full-programme only (includes 10 h reserve). Core thesis
budget is far below the 40-hour cap; see proposal Table 5.

**Current stage:** READY FOR N0 — see `CHECKPOINT.md`.

## How to run N0 (Day 3)

N0 is Kaggle CPU, 0 GPU hours. It audits dataset access/licences/schemas,
builds the deterministic MEI set and the 25/45/30 connected-component
splits (hash seed `20261207`), and runs all Appendix A unit tests — before
a single minute of GPU quota is spent.

In a Kaggle Notebook (Accelerator: **None / CPU**, Internet: **ON**,
Secrets: **ON** — `GITHUB_TOKEN`, `GITHUB_REPO`, `TG_BOT_TOKEN`,
`TG_CHAT_ID`):

```python
!rm -rf medrisk-verify
!git clone https://github.com/yeatasim-cse9/medrisk-verify.git
%cd medrisk-verify
!pip install -q datasets pandas scipy scikit-learn requests
!python scripts/00_access_audit_splits_and_unit_tests.py --out_dir /kaggle/working/n0_out --auto_push
```

Then **Save Version → Save & Run All (Commit)** and close the PC.
A Telegram summary arrives when it finishes; `CHECKPOINT.md` and
`manifests/n0_manifest.json` update automatically.

Local / offline check (no downloads, no push, no secrets needed):

```bash
python3 scripts/00_access_audit_splits_and_unit_tests.py --out_dir /tmp/n0_test --skip_downloads --dry_run
```

### Day 3 go / no-go gate (N0 must pass all four)

1. All Appendix A unit tests = `PASS` (Monte Carlo empirical risk ≤ α,
   certification exceedance ≤ δ\*).
2. Cross-split connected-component overlap = `0`.
3. Eligible calibration cluster counts recorded for Clinical-Action /
   General on HealthContradict MEI, SciFact, HealthFC (analytic minima:
   pooled CRC n ≥ 9; k = 0 certification at δ\* = 0.05 needs n ≥ 29).
4. HealthContradict licence status confirmed; zero raw HealthFC data
   pushed to GitHub.

## Zero-hallucination rules (project instructions)

1. Never assume a dataset, column name, file path, GPU quota, or metric
   exists unless verified in `CHECKPOINT.md`, `manifests/*.json`, or
   pasted terminal output.
2. Never invent numbers, p-values, citations, URLs, or model scores.
   If a value is not in a logged output file, write `[NOT RUN YET]`.
3. Follow the proposal exactly (100% public datasets, 0 new human
   annotations, Kaggle-only, ≤ 40 quota-hours, cluster-level CRC +
   order-statistic certification).
4. Checkpoint-first: before giving code or a next step, read
   `CHECKPOINT.md` to verify which scripts are `[DONE]`, `[RUNNING]`,
   or `[NEXT]`.

## Resume prompt (new chat / new device)

```text
Look at my GitHub repository: https://github.com/yeatasim-cse9/medrisk-verify
Read MEDRISK_VERIFY_MASTER_PLAYBOOK.md, CHECKPOINT.md, and proposal/MedRisk_Verify_Final_Proposal.tex.
Do not assume or invent anything not verified in CHECKPOINT.md or manifests/.
Tell me: (1) what is verified complete, (2) any failed gates or blockers, and (3) give me the exact next master script and Kaggle Commit command.
```

## Datasets (all public; see proposal §3, Table 2)

| Dataset | Size | Role |
| :--- | :--- | :--- |
| HealthContradict | 920 instances; 81 unique questions; 1,840 docs | Core MEI intervention study |
| SciFact | 1,409 claims; 5,183-abstract corpus | Native transfer (thesis) |
| HealthFC | 750 bilingual questions (English subset) | Transfer, full programme only |
| MedHallu | 10,000 total; **1,000 `pqa_labeled`** primary | External answers, full programme only |

## Links

- Repo: https://github.com/yeatasim-cse9/medrisk-verify
- HealthContradict: https://github.com/tinaboya/HealthContradict
- Thesis due: 6 January 2027
