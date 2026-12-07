# MedRisk-Verify — Master Execution Playbook, Zero-Hallucination Protocol & GitHub Checkpoint System

This master playbook is the single source of truth for executing **MedRisk-Verify** (`MedRisk_Verify_Final_Proposal.tex`) end-to-end on **Kaggle (free T4 GPU + CPU)** with **100% automated GitHub backup, live `CHECKPOINT.md` tracking, and Telegram alerts**. Drop this file into your GitHub repository root so any future chat or project can resume immediately with zero lost context.

## 1. AI Project Setup (Zero-Assumption & Zero-Hallucination Settings)

When creating your new Project (as shown in your screenshots):
1. **Project Name:** `MedRisk-Verify (Q1 Research Execution)`
2. **Memory Setting (Screenshot 3):** Select **`Project-only memory`** (never *Default memory*). This prevents unrelated chats from leaking assumptions into your research.
3. **Project Instructions (Copy-Paste Verbatim into Project Settings):**

```text
ROLE: Strict Research Engineer & Reproducibility Auditor for MedRisk-Verify.
HARD RULES (NON-NEGOTIABLE):
1. ZERO ASSUMPTIONS: Never assume a dataset, column name, file path, GPU quota, or metric exists unless explicitly verified in CHECKPOINT.md, audit_manifest.json, or pasted terminal output.
2. ZERO HALLUCINATIONS: Never invent numbers, p-values, citations, URLs, or model scores. If a value is not in a logged output file, write [NOT RUN YET].
3. STRICT PROPOSAL LOCK: Follow MedRisk_Verify_Final_Proposal.tex exactly (100% public datasets, 0 new human annotations, Kaggle-only execution, <= 80 GPU-device-hours, cluster-level CRC + order-statistic certification).
4. CHECKPOINT-FIRST WORKFLOW: Before giving any code or next step, read CHECKPOINT.md from the GitHub repo (or ask for its latest content) to verify which scripts are [DONE], [RUNNING], or [NEXT].
5. COMMAND-READY OUTPUT: Give exact copy-paste commands and modular Python scripts—do not repeat theoretical analysis already locked in the proposal.
6. AUTOMATIC CHECKPOINT UPDATE: Every master script must update CHECKPOINT.md, push code/results/plots to GitHub, upload large Parquet files (>50MB) to GitHub Releases, and send a Telegram summary.
```

## 2. One-Time Manual Setup Checklist (Do Once — 15 Minutes)

You do **not** need to manually download any datasets (HealthContradict, SciFact, HealthFC, and MedHallu all auto-download inside Kaggle via `00_access_audit_splits_and_unit_tests.py`). Complete only these 4 one-time setup tasks:

1. **Create Public GitHub Repository:**
   - Name: `medrisk-verify` (Public, initialize with `README.md` and Python `.gitignore`).
   - Upload `MedRisk_Verify_Final_Proposal.tex`, this `MEDRISK_VERIFY_MASTER_PLAYBOOK.md`, and the initial `CHECKPOINT.md` (Section 5 below).
2. **Create GitHub Personal Access Token (PAT):**
   - GitHub $\rightarrow$ Settings $\rightarrow$ Developer Settings $\rightarrow$ Personal access tokens $\rightarrow$ Fine-grained tokens $\rightarrow$ Select `medrisk-verify` repo $\rightarrow$ Grant Read & Write access to **Contents** (covers commits + Releases). Copy token.
3. **Create Free Telegram Alert Bot:**
   - Open Telegram $\rightarrow$ message `@BotFather` $\rightarrow$ `/newbot` $\rightarrow$ copy `TG_BOT_TOKEN`.
   - Message `@userinfobot` $\rightarrow$ copy your numeric `TG_CHAT_ID`.
4. **Save Secrets in Kaggle (Once per Account):**
   - Open any Kaggle Notebook $\rightarrow$ **Add-ons $\rightarrow$ Secrets** $\rightarrow$ add these 3 secrets and toggle them ON for every runner notebook:
     - `GITHUB_TOKEN`
     - `TG_BOT_TOKEN`
     - `TG_CHAT_ID`
   - Optional: add `GITHUB_REPO` = `<your-username>/medrisk-verify`.

**Data Redistribution Safety Rule:** HealthFC is licensed under **CC BY-NC-ND 4.0** (NoDerivs). Your `.gitignore` must strictly ignore `data/raw/` so raw or transformed dataset files are **never** pushed to public GitHub—only your code, split IDs/hashes, aggregate CSV metrics, plots, and `CHECKPOINT.md` are pushed.

## 3. GitHub Repository Structure

```text
medrisk-verify/
├── README.md
├── MEDRISK_VERIFY_MASTER_PLAYBOOK.md
├── CHECKPOINT.md                       # Auto-updated after every script run
├── .gitignore                          # Blocks data/raw/ and large local caches
├── proposal/
│   └── MedRisk_Verify_Final_Proposal.tex
├── utils/
│   └── automation.py                   # GitHub push + Release upload + Telegram + CHECKPOINT updater
├── scripts/
│   ├── 00_access_audit_splits_and_unit_tests.py
│   ├── 01_pilot_100_clusters.py
│   ├── 02_stance_and_profile_cache.py
│   ├── 03_baselines_and_native_eval.py
│   ├── 04_medhallu_external_eval.py
│   ├── 05_cluster_crc_cert_and_stats.py
│   └── 06_optional_retrieval_and_7b_check.py
├── manifests/                          # Auto-saved JSON manifests (licences, hashes, splits)
├── results/                            # Auto-saved final CSV tables & LaTeX tables
└── figures/                            # Auto-saved 300-DPI vector/PNG publication plots
```

## 4. Complete Master Code List (Exactly 8 Files for a 10/10 Results Section)

No endless exploration. Building and running these **8 exact files in order** produces every table, confidence interval, ablation, and figure required for a 10/10 Q1 Results section:

| # | Script File | Notebook | Hardware | GPU Cap | Inputs | Verified Outputs Produced |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| 0 | `utils/automation.py` | Shared | CPU | 0 hr | Kaggle Secrets | GitHub auto-push, GitHub Release Parquet backup, Telegram text/plot alerts, `CHECKPOINT.md` auto-updater |
| 1 | `00_access_audit_splits_and_unit_tests.py` | N0 | CPU | 0 hr | Public URLs / HF | Licence & schema manifest, 25/45/30 connected-component splits (seed `20261207`), MEI dataset build, all mathematical unit tests |
| 2 | `01_pilot_100_clusters.py` | N1 | T4 (1x) | 8 hr | N0 splits | 100-cluster latency/VRAM profile, truncation audit, exact device-hour extrapolation go/no-go gate |
| 3 | `02_stance_and_profile_cache.py` | N2 | T4 (1x/2x) | 22 hr | N0 splits | Qwen2.5-1.5B window stance scores, slot weights $w(u)$, $k(E)$, $D(E)$, dev grid search, frozen profile Parquet (checkpointed every 100 items) |
| 4 | `03_baselines_and_native_eval.py` | N3 | T4 (1x/2x) | 20 hr | N0 + N2 cache | Joint-context Qwen, DeBERTa-v3-base, MiniCheck-Flan-T5-Large on HealthContradict + native SciFact & HealthFC (**Tables E1 & E3**) |
| 5 | `04_medhallu_external_eval.py` | N4 | T4 (1x) | 12 hr | N0 + N2/N3 | MedHallu original pairs response-level AUPRC, AUROC, paired accuracy (**Table E4**) |
| 6 | `05_cluster_crc_cert_and_stats.py` | N5 | CPU | 0 hr | N2 + N3 + N4 | Cluster CRC $\lambda_{\text{CRC}}$, exact binomial $\lambda_{\text{cert}}$, $\lambda_{\text{final}}$, 2,000-resample cluster bootstrap, Holm CIs, 20-split sensitivity, full **E2 + E5 Ablation tables & publication plots** |
| 7 | `06_optional_retrieval_and_7b_check.py` | N6 | T4 (1x) | 18 hr* | N0 + N5 | Optional source-excluded PubMed/DailyMed diagnostic + Qwen2.5-7B-Instruct (4-bit) capacity sensitivity check (*includes 10 hr reserve) |

**Total Core Budget:** 62 GPU-device-hours (80 hr absolute cap including N6 + Reserve).

## 5. Initial `CHECKPOINT.md` Template (Save in GitHub Repo Root)

Every master script automatically overwrites the status table and appends a timestamped log entry to `CHECKPOINT.md` before pushing to GitHub:

```markdown
# MedRisk-Verify — Live Execution Checkpoint

- **Repo:** `https://github.com/<your-username>/medrisk-verify`
- **Proposal Lock:** `proposal/MedRisk_Verify_Final_Proposal.tex`
- **Last Updated:** YYYY-MM-DD HH:MM UTC
- **Total Kaggle GPU-Device-Hours Used:** 0.0 / 80.0 hr
- **Current Stage:** READY FOR N0 (`00_access_audit_splits_and_unit_tests.py`)
- **Next Action Required:** Run N0 on Kaggle CPU (`Save & Run All (Commit)`).

## Pipeline Status

| Step | Script | Status | GPU Hrs | Release Asset / Artifact | Key Verified Metric |
| :--- | :--- | :--- | :---: | :--- | :--- |
| Utils | `utils/automation.py` | [ ] PENDING | 0.0 | — | — |
| N0 | `00_access_audit_splits_and_unit_tests.py` | [ ] PENDING | 0.0 | `manifests/n0_manifest.json` | Unit tests: NOT RUN |
| N1 | `01_pilot_100_clusters.py` | [ ] PENDING | 0.0 | `manifests/n1_pilot.json` | Extrapolated hrs: NOT RUN |
| N2 | `02_stance_and_profile_cache.py` | [ ] PENDING | 0.0 | Release `n2-profile-cache` | Dev paired loss: NOT RUN |
| N3 | `03_baselines_and_native_eval.py` | [ ] PENDING | 0.0 | `results/e1_e3_metrics.csv` | X vs S/C F1: NOT RUN |
| N4 | `04_medhallu_external_eval.py` | [ ] PENDING | 0.0 | `results/e4_medhallu.csv` | MedHallu AUPRC: NOT RUN |
| N5 | `05_cluster_crc_cert_and_stats.py` | [ ] PENDING | 0.0 | `results/e2_e5_final.csv` | Retention delta: NOT RUN |
| N6 | `06_optional_retrieval_and_7b_check.py` | [ ] PENDING | 0.0 | `results/n6_stress.csv` | 7B / Retrieval check: NOT RUN |

## Verified Run Log
- *(Scripts automatically append verified logs, dataset checksums, and any gate failures here.)*
```

## 6. Kaggle Commit Runner Pattern (Never Keep PC Awake)

For every stage (`N0` through `N6`), open a Kaggle Notebook, enable **Internet** + required **Secrets** (`GITHUB_TOKEN`, `TG_BOT_TOKEN`, `TG_CHAT_ID`), paste this 4-line runner, and click **Save Version $\rightarrow$ Save & Run All (Commit)**, then close your PC:

```python
!git clone https://github.com/<your-username>/medrisk-verify.git
%cd medrisk-verify
!pip install -q datasets pandas scipy scikit-learn transformers accelerate bitsandbytes
!python scripts/00_access_audit_splits_and_unit_tests.py --out_dir /kaggle/working/out --auto_push
```

When the background Commit finishes, you will automatically receive a **Telegram message** with the verified metrics and a direct link to the updated `CHECKPOINT.md` on GitHub.

## 7. Disaster-Recovery / New-Project Resume Prompt

If you ever lose your chat, switch devices, or start a brand-new Project, simply paste this single prompt:

```text
Look at my GitHub repository: https://github.com/<your-username>/medrisk-verify
Read MEDRISK_VERIFY_MASTER_PLAYBOOK.md, CHECKPOINT.md, and proposal/MedRisk_Verify_Final_Proposal.tex.
Do not assume or invent anything not verified in CHECKPOINT.md or manifests/.
Tell me: (1) what is verified complete, (2) any failed gates or blockers, and (3) give me the exact next master script and Kaggle Commit command.
```
