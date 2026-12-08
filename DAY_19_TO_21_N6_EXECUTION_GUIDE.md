# MedRisk-Verify — Stage N6 Final Stress-Test Execution Guide (`scripts/06_optional_retrieval_and_7b_check.py`)

**Goal of N6 (Final Code Run of the Entire Project):**
Spend ~1–1.5 GPU hours (out of your 36.4 remaining free GPU hours) on Kaggle T4 to execute three targeted stress checks that close every remaining Q1 reviewer objection:
1. **7B Capacity Sensitivity Check:** `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) on the 25 held-out HealthContradict `test` clusters (250 items) using the exact frozen DEV config (`beta=0, gamma=0.25, tau_0=0.4, tau_x=0.7, eta=0, zeta=1`).
2. **Source-Excluded PubMed + DailyMed Open-Retrieval Diagnostic:** 100 stratified MedHallu `pqa_labeled` pairs (200 items) fetched via official NCBI E-utilities & DailyMed APIs with originating PubMedQA PMIDs masked prior to ranking.
3. **MedHallu Continuous `s(E)` Recovery:** Log both hard-gated `q(E)` and continuous ungated `s(E)` on those 100 MedHallu pairs (closing the single `NOT RECOVERABLE` footnote from N5's `e4_tie_diagnostic.csv`).

## Step 1: Prompt Your AI Project to Build `scripts/06_optional_retrieval_and_7b_check.py`

Paste this exact prompt into your AI Project:

```text
Read MedRisk_Verify_Final_Proposal.tex (Sections 5, 7, 9) and our live manifests/n2_dev_frozen_config.json and results/e4_tie_diagnostic.csv from https://github.com/yeatasim-cse9/medrisk-verify.
Write scripts/06_optional_retrieval_and_7b_check.py for Kaggle T4 (1x GPU, cap <= 8 GPU-device-hours, 50-item Parquet checkpointing) covering 3 clean stress modules:

MODULE 1 — Qwen2.5-7B-Instruct (4-bit NF4) Capacity Sensitivity on HealthContradict TEST Split ONLY (25 clusters / 250 canonical items):
- Load Qwen/Qwen2.5-7B-Instruct in 4-bit NF4 (bitsandbytes) and verify single-token IDs for ' yes', ' no', ' unclear'.
- Score the EXACT same BM25 top-16 windows (<8-word filter) as N2-v3 WITH empty-context prior subtraction.
- Apply our EXACT frozen DEV hyperparameters from manifests/n2_dev_frozen_config.json (beta=0, gamma=0.25, tau_0=0.4, tau_x=0.7, eta=0, zeta=1) — ZERO test tuning.
- Compare 7B vs cached 1.5B (from Release n3-baselines-cache) on: paired_objective, paired_sx_rejection_q_frac, macro_f1_x_vs_sc, f1_x, four_way_macro_f1, seconds/item, and peak VRAM.

MODULE 2 — Capped Source-Excluded PubMed + DailyMed Retrieval Diagnostic (100 Stratified MedHallu pqa_labeled Pairs = 200 Items):
- Deterministically sample 100 MedHallu pqa_labeled pairs (fixed seed 20261207, stratified by Clinical-Action vs General).
- Fetch top-5 candidate abstracts per question via NCBI E-utilities (esearch + efetch, sleep 0.35s to respect 3 req/s rate limit) and, for drug/Clinical-Action queries, query DailyMed REST API (/services/v2/spls.json) with graceful fallback.
- Explicitly exclude each item's known originating PubMedQA PMID prior to ranking (log exact count of excluded PMIDs and unknown origin IDs); freeze query string, snapshot date (YYYY-MM-DD), PMIDs/SetIDs, and SHA-256 hash into manifests/n6_retrieval_manifest.json.
- Rerank top-5 candidates with BM25 (or ncbi/MedCPT-Cross-Encoder if VRAM/time allows) and score all 200 items using frozen MRV (Qwen2.5-1.5B + prior subtraction) AND MiniCheck-Flan-T5-Large under:
  (a) Source-Excluded Open Retrieval, and
  (b) Original Released Knowledge Context (control).
- Clearly label this as a harder open-retrieval diagnostic (no formal risk transfer claimed).

MODULE 3 — MedHallu Continuous Ungated s(E) Recovery (Same 100 Pairs):
- Save and report BOTH hard-gated q(E) and continuous ungated s(E) (response-level and min-sentence) AUPRC, AUROC, paired accuracy, and zero-tie fraction so we close the NOT RECOVERABLE note in e4_tie_diagnostic.csv.

AUTOMATION & FINAL CHECKPOINT:
- Save all summary metrics to results/n6_stress.csv and manifests/n6_retrieval_manifest.json.
- Upload n6_scores.parquet to GitHub Release "n6-stress-cache".
- Update CHECKPOINT.md: mark N6 [x] DONE, update Total GPU Hours Used, set Current Stage: PIPELINE 100% COMPLETE — READY FOR MANUSCRIPT.
- Push results/n6_stress.csv, manifests/n6_retrieval_manifest.json, and CHECKPOINT.md to GitHub, and send Telegram completion alert.
Use argparse with parse_known_args().
```

Save the generated file to `scripts/06_optional_retrieval_and_7b_check.py` in your GitHub repo.

## Step 2: Run N6 on Kaggle T4 GPU (Background Commit)

Open a Kaggle Notebook (**Accelerator: GPU T4 x2**, run with `CUDA_VISIBLE_DEVICES=0`, **Internet: ON**, **Secrets: ON**), paste:

```python
!rm -rf medrisk-verify
!git clone https://github.com/yeatasim-cse9/medrisk-verify.git
%cd medrisk-verify
!pip install -q datasets pandas pyarrow scipy scikit-learn transformers accelerate bitsandbytes sentencepiece requests
!CUDA_VISIBLE_DEVICES=0 python scripts/06_optional_retrieval_and_7b_check.py --out_dir /kaggle/working/n6_out --auto_push
```

Click **Save Version $\rightarrow$ Save & Run All (Commit)** and close your PC. Expected runtime: **~45–90 minutes** (~1.0–1.5 GPU hours).

## Step 3: N6 Go/No-Go Verification Gate
Once Telegram notifies you that N6 is done, verify:
- **Gate 1 (7B Check):** `results/n6_stress.csv` reports 7B vs 1.5B on all 250 HealthContradict test items with zero OOM errors.
- **Gate 2 (Source-Excluded Retrieval):** `manifests/n6_retrieval_manifest.json` logs exact snapshot date, excluded PMIDs, and SHA-256 hashes for all 100 MedHallu pairs.
- **Gate 3 (Continuous `s(E)` Recovered):** `ungated_s_E` AUPRC and paired accuracy reported on the 100 MedHallu pairs.
- **Gate 4 (100% Pipeline Complete):** `CHECKPOINT.md` shows **Utils + N0 + N1 + N2 + N3 + N4 + N5 + N6 all `[x] DONE`**.

When finished, reply **"N6 done, check my repo"**—I will audit `results/n6_stress.csv` live and immediately draft your **10/10 Q1 Results & Discussion sections in LaTeX** directly from your verified numbers!
