# MedRisk-Verify — Day 4 to Day 5 Micro-Execution Guide (N0-Patch + Stage N1: 100-Cluster GPU Pilot)

**Live Audit Summary from `manifests/n0_manifest.json`:**
Before spending GPU hours on N1, our live audit of your repo caught **4 real findings** that must be handled cleanly on Day 4:
1. **MEI is `[NOT RUN YET]`:** `doc-all-stance.csv` hit Python's default CSV field limit (`131072`) and 0 of 920 `dataset_ready.jsonl` rows matched the stance join key.
2. **SciFact & HealthFC are `null`:** Neither dataset was ingested in N0 yet (needed for well-powered native 3-way splits and `Clinical-Action` cluster counts).
3. **1 Unit Test `SKIPPED`:** `Qwen2.5 single-token check` was skipped because Hugging Face was unreachable during N0.
4. **HealthContradict Cluster Math Verified (81 unique `topic_id`s):** `dev=20` (5 Action / 15 General), `cal=36` (9 Action / 27 General), `test=25` (7 Action / 18 General). Under Section 6.3, `General` ($n=27 \ge 23$) passes both CRC and $k=0$ certification, while `Clinical-Action` ($n=9 < 19$) triggers our prespecified honest fallback (*report "no nontrivial certified policy" for Action on HealthContradict alone, plus pooled marginal $\alpha=0.10$ sensitivity at $n=36 \ge 19$*).

## Day 4 (Morning — 45 Mins, Kaggle CPU, Internet ON): Close the 3 N0 Blockers (`N0-Patch`)

### Step 4.1 — Prompt Your AI Project to Patch `00_access_audit_splits_and_unit_tests.py`
Paste this exact prompt into your AI Project:

```text
Read our live manifests/n0_manifest.json from https://github.com/yeatasim-cse9/medrisk-verify.
Patch scripts/00_access_audit_splits_and_unit_tests.py to fix 4 verified issues (do NOT change the frozen seed 20261207 or HealthContradict 81-component split):
1. Set csv.field_size_limit(10**7) before reading HealthContradict CSVs; inspect the exact shared keys between dataset_ready.jsonl, doc-contradict.csv, and doc-all-stance.csv so the MEI table (S={d+}, C={d-}, X={d+,d-} both orders, I0=empty, yes/no symmetry, duplicate-same-stance controls) actually builds with >0 matched items and logs exact exclusion counts.
2. Ingest SciFact (direct S3 https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz) and HealthFC (direct GitHub https://raw.githubusercontent.com/jvladika/HealthFC/main/Datensatz.csv) into local /kaggle/working/data/raw/ (never pushed to GitHub), build connected-component 25/45/30 splits (seed 20261207), and log their exact component & Clinical-Action/General counts into manifests/n0_manifest.json.
3. Run the previously SKIPPED Qwen2.5-1.5B-Instruct tokenizer check (' yes', ' no', ' unclear') with Kaggle Internet ON so unit tests reach 13/13 PASS (0 SKIPPED).
4. Fix CHECKPOINT.md auto-updater so Utils shows [x] DONE and Current Stage advances to READY FOR N1.
```

### Step 4.2 — Run `N0-Patch` on Kaggle CPU Commit
Open your N0 Kaggle Notebook, confirm **Accelerator: None (CPU)**, **Internet: ON**, **Secrets: ON**, and click **Save Version $\rightarrow$ Save & Run All (Commit)**.

**Day 4 Morning Go/No-Go Gate (Must PASS Before Starting GPU N1):**
- Unit tests = **`13 PASS / 0 FAIL / 0 SKIPPED`**
- HealthContradict MEI matched items **$> 0$** (S, C, X, I$_0$ all populated)
- SciFact & HealthFC component counts logged (no longer `null`)
- Cross-split overlap = **`0`** across all datasets

## Day 4 (Evening) – Day 5: Build & Run Notebook N1 (100-Cluster GPU Pilot, Cap $\le 8$ GPU-hrs)

### Step 5.1 — Prompt Your AI Project to Build `scripts/01_pilot_100_clusters.py`
Paste this exact prompt into your AI Project:

```text
Read MedRisk_Verify_Final_Proposal.tex (Sections 5, 6, 9) and our updated manifests/n0_manifest.json.
Write scripts/01_pilot_100_clusters.py for Kaggle T4 (1x GPU, FP16, <= 8 GPU-device-hours) that runs a 100-cluster development pilot (strictly DEV split only—never touch cal or test!):
1. Sample up to 100 representative DEV clusters: all 20 HealthContradict MEI dev clusters + 40 SciFact dev clusters + 40 HealthFC dev clusters.
2. Load core checkpoints in FP16: Qwen/Qwen2.5-1.5B-Instruct (QA stance scoring over ' yes'/' no'/' unclear' with identical prompt prefix), MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (declarative claims), and lytang/MiniCheck-Flan-T5-Large (binary support).
3. Apply 1-2 sentence overlapping windows (256-512 tokens, max 6 scored windows per source), deterministic qualifier slot weights w(u), bounded profile (a, b, h, k with factor 2), and source-deletion opposition persistence D(E).
4. Measure and log into manifests/n1_pilot.json:
   - Exact seconds/item and peak GPU VRAM (GB) for each model
   - Window truncation rate (% of source text truncated past 6 windows)
   - Exact extrapolated GPU-device-hours for full N2+N3+N4: (measured_sec_per_item * total_unique_items / 3600) * 1.25
   - Go/No-Go flag: PASS if extrapolated core hours <= 72.0, else OVER_CAP with exact pruning recommendation.
5. Checkpoint every 25 clusters to /kaggle/working/n1_pilot_cache.parquet, update CHECKPOINT.md (N1 [x] DONE, log exact GPU hours used), push manifests/n1_pilot.json to GitHub, and send Telegram summary.
Use argparse with parse_known_args().
```

### Step 5.2 — Run N1 on Kaggle T4 (1x GPU) Commit
Open a new Kaggle Notebook (**Accelerator: GPU T4 x2** — use 1 GPU `CUDA_VISIBLE_DEVICES=0` to avoid double quota burn, **Internet: ON**, **Secrets: ON**), paste:
```python
!rm -rf medrisk-verify
!git clone https://github.com/yeatasim-cse9/medrisk-verify.git
%cd medrisk-verify
!pip install -q datasets pandas scipy scikit-learn transformers accelerate sentencepiece requests
!CUDA_VISIBLE_DEVICES=0 python scripts/01_pilot_100_clusters.py --out_dir /kaggle/working/n1_out --auto_push
```
Click **Save Version $\rightarrow$ Save & Run All (Commit)** and close your PC.

## Day 5 Go/No-Go Gate & Update to Send Back
Once Telegram notifies you that N1 is done, just reply **"N1 done, check my repo"** (I will read `manifests/n0_manifest.json`, `manifests/n1_pilot.json`, and `CHECKPOINT.md` directly from your GitHub repo and immediately give you **`DAY_06_TO_10_EXECUTION_GUIDE.md`** for **N2 Full Stance & Profile Cache**!).
