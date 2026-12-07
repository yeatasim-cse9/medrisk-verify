# MedRisk-Verify — Day 1 to Day 3 Micro-Execution Guide (Stage N0: Setup, Audit, Splits & Unit Tests)

**Goal of Day 1–3:** Lock the zero-hallucination AI Project, set up automated GitHub + Telegram backup, and complete **Notebook N0 (0 GPU hours, Kaggle CPU)** so that all datasets, licences, connected-component 25/45/30 splits, and mathematical unit tests are verified before spending a single minute of Kaggle GPU quota.

## Day 1: AI Project Lock, GitHub Repo & Kaggle Secrets (~45 Minutes)

### Step 1.1 — Configure Your AI Project (Zero-Assumption Lock)
1. Create a New Project named `MedRisk-Verify (Q1 Research Execution)`.
2. Open **Project Settings $\rightarrow$ Memory** and select **`Project-only memory`**.
3. Upload these 3 files into the Project's Files section:
   - `MedRisk_Verify_Final_Proposal.tex`
   - `MEDRISK_VERIFY_MASTER_PLAYBOOK.md`
   - `DAY_01_TO_03_EXECUTION_GUIDE.md` (this file)
4. Paste the **Project Instructions** from Section 1 of `MEDRISK_VERIFY_MASTER_PLAYBOOK.md` into the Project's custom instructions box.

### Step 1.2 — Create Public GitHub Repository & Safety `.gitignore`
1. Create a public GitHub repo named `medrisk-verify` (initialized with `README.md`).
2. Add a `.gitignore` file with these exact lines (protects HealthFC CC BY-NC-ND 4.0 compliance and keeps large files out of Git history):
```gitignore
data/raw/
*.parquet
*.pt
*.bin
*.safetensors
__pycache__/
.ipynb_checkpoints/
```
3. Create folders/files: `proposal/MedRisk_Verify_Final_Proposal.tex`, `MEDRISK_VERIFY_MASTER_PLAYBOOK.md`, and `CHECKPOINT.md` (copy template from Section 5 of the Master Playbook).

### Step 1.3 — Create Tokens & Add Kaggle Secrets
1. **GitHub Token:** GitHub $\rightarrow$ Settings $\rightarrow$ Developer Settings $\rightarrow$ Fine-grained PAT $\rightarrow$ Select `medrisk-verify` $\rightarrow$ **Contents: Read and Write** $\rightarrow$ Copy token.
2. **Telegram Bot:** Message `@BotFather` $\rightarrow$ `/newbot` $\rightarrow$ Copy `TG_BOT_TOKEN`. Message `@userinfobot` $\rightarrow$ Copy numeric `TG_CHAT_ID`.
3. **Kaggle Secrets:** Open a new Kaggle Notebook (CPU, Internet ON) $\rightarrow$ **Add-ons $\rightarrow$ Secrets** $\rightarrow$ Add & enable:
   - `GITHUB_TOKEN`
   - `GITHUB_REPO` (format: `your-username/medrisk-verify`)
   - `TG_BOT_TOKEN`
   - `TG_CHAT_ID`

### Step 1.4 — Day 1 Smoke Test (Run in Kaggle CPU Cell)
Run this 8-line cell to verify your Telegram alert and GitHub token work before writing pipeline code:
```python
import os, requests
from kaggle_secrets import UserSecretsClient
s = UserSecretsClient()
r = requests.post(
    f"https://api.telegram.org/bot{s.get_secret('TG_BOT_TOKEN')}/sendMessage",
    json={"chat_id": s.get_secret("TG_CHAT_ID"), "text": "MedRisk-Verify Day 1 Smoke Test OK!"}
)
g = requests.get(
    f"https://api.github.com/repos/{s.get_secret('GITHUB_REPO')}",
    headers={"Authorization": f"Bearer {s.get_secret('GITHUB_TOKEN')}"}
)
print("Telegram:", r.status_code, "| GitHub:", g.status_code)
```
**Day 1 Pass Criterion:** Both print `200` and your phone receives the Telegram message.

## Day 2: Build `utils/automation.py` and `scripts/00_access_audit_splits_and_unit_tests.py` (~2 Hours)

Use your new AI Project to generate the first two master files cleanly—paste these exact prompts one by one into your Project:

### Step 2.1 — Generate `utils/automation.py` (Prompt for Your AI Project)
```text
Read MEDRISK_VERIFY_MASTER_PLAYBOOK.md and MedRisk_Verify_Final_Proposal.tex.
Write utils/automation.py with four clean, tested functions:
1. send_telegram(text, image_path=None): sends status/metrics or PNG plot via Kaggle Secrets (TG_BOT_TOKEN, TG_CHAT_ID).
2. update_checkpoint(step_id, status, gpu_hrs, artifact, metric_summary, log_line): updates CHECKPOINT.md status table and appends timestamped log.
3. git_push_outputs(commit_msg, paths): commits and pushes only allowed files (manifests/, results/, figures/, CHECKPOINT.md, scripts/, utils/) using GITHUB_TOKEN and GITHUB_REPO; strictly refuses to stage anything in data/raw/ or >50MB.
4. upload_release_asset(tag_name, file_path): uploads large .parquet/.zip cache files (>50MB, up to 2GB) to a GitHub Release via GitHub REST API.
No placeholders, no unverified assumptions.
```
Save the generated file to `utils/automation.py` in your GitHub repo.

### Step 2.2 — Generate `scripts/00_access_audit_splits_and_unit_tests.py` (Prompt for Your AI Project)
```text
Read MedRisk_Verify_Final_Proposal.tex (Sections 3, 4, 5.3, 6, Appendix A).
Write scripts/00_access_audit_splits_and_unit_tests.py for Kaggle CPU (0 GPU hours) that:
1. Downloads HealthContradict (tinaboya/HealthContradict), SciFact (official S3 data.tar.gz), HealthFC (jvladika/HealthFC Datensatz.csv), and MedHallu (UTAustin-AIHealth/MedHallu pqa_labeled) into local /kaggle/working/data/raw/ (never pushed to GitHub).
2. Logs exact commit/URL revision, SHA-256 checksum, licence status, columns, missingness, and unique IDs into manifests/n0_manifest.json.
3. Builds the deterministic within-question Matched Evidence Intervention (MEI) set from HealthContradict: S={d+}, C={d-}, X={d+,d-} (both document orders), I0=empty, symmetry (proposed answer=no with S/C swapped), and duplicate-same-stance controls ({d+,d+}, {d-,d-}). Never uses factual answer as an input feature.
4. Builds connected components over question IDs, source PMIDs/doc hashes, and exact/near-duplicate text (3-gram Jaccard >= 0.80); freezes a 25/45/30 dev/cal/test component split via hash seed 20261207 stratified by deterministic group R(G) in {Clinical-Action, General}. Asserts zero component overlap across splits.
5. Runs ALL mandatory unit tests from Appendix A: k(0,0)=0, k(1,1)<=1 when a+b=2, all scores in [0,1], L(G,1)=0, strict q>lambda tie rejection, n=0 reject-all, and Monte Carlo simulation (500 trials) verifying CRC and exact binomial order-statistic bounds under i.i.d. clusters with perfect within-cluster correlation.
6. Calls utils/automation.py to update CHECKPOINT.md, push manifests/n0_manifest.json + split ID manifests (no raw HealthFC text), and send a Telegram summary.
Use argparse with parse_known_args() so it works both via CLI and notebook cell.
```
Save the generated file to `scripts/00_access_audit_splits_and_unit_tests.py` in your GitHub repo.

## Day 3: Execute Notebook N0 on Kaggle CPU Commit & Check Go/No-Go Gate (~1 Hour)

### Step 3.1 — Run N0 via Kaggle Commit (Background Execution)
Open a Kaggle Notebook (Accelerator: **None / CPU**, Internet: **ON**, Secrets: **ON**), paste:
```python
!rm -rf medrisk-verify
!git clone https://github.com/<your-username>/medrisk-verify.git
%cd medrisk-verify
!pip install -q datasets pandas scipy scikit-learn requests
!python scripts/00_access_audit_splits_and_unit_tests.py --out_dir /kaggle/working/n0_out --auto_push
```
Click **Save Version $\rightarrow$ Save & Run All (Commit)**. You can close your PC immediately.

### Step 3.2 — Day 3 Go/No-Go Verification Gate
Wait for the Telegram notification (usually 5–10 minutes), then check `manifests/n0_manifest.json` on GitHub:
- **Gate 1 (Unit Tests):** All Appendix A unit tests = `PASS` (Monte Carlo empirical risk $\le \alpha_r$ and certification exceedance $\le \delta^*$).
- **Gate 2 (Zero Leakage):** Cross-split connected-component overlap = `0` on every dataset.
- **Gate 3 (Cluster Counts):** Record exact eligible calibration cluster counts $n_r$ in `Clinical-Action` (analytic min: `19` CRC / `72` cert) and `General` (analytic min: `6` CRC / `23` cert) on HealthContradict MEI, SciFact, and HealthFC.
- **Gate 4 (Licences):** Confirm HealthContradict repo licence status and confirm zero raw HealthFC data was pushed to GitHub.

## What to Send Me When Day 1–3 Is Done
Once N0 finishes, reply here with these 5 lines copied from your Telegram alert / `manifests/n0_manifest.json`, and I will give you **`DAY_04_TO_05_EXECUTION_GUIDE.md`** (Notebook N1: 100-Cluster GPU Pilot):
```text
Day 1-3 Done (N0):
1. Unit tests status: [PASS/FAIL]
2. HealthContradict licence found: [Yes/No + details]
3. Eligible calibration clusters (Clinical-Action / General):
   - HealthContradict MEI: [n_Action / n_General]
   - SciFact: [n_Action / n_General]
   - HealthFC: [n_Action / n_General]
4. Cross-split overlap: [0 or count]
5. Any warnings/errors: [None or paste]
```
