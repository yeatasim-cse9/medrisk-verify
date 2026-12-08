# MedRisk-Verify — Day 11 to Day 15 Micro-Execution Guide (Stages N3 & N4: Baselines, Native SciFact/HealthFC & MedHallu External Eval)

**Milestone Reached (`N2-v3` Verified):**
- `mean_q(S) = 0.565` vs `mean_q(X) = 0.219` (90% of matched pairs satisfy `q(X) < q(S)`).
- Frozen paired objective = **`0.152`** (beating `joint_context = 0.494` and `simple a(1-b) = 0.232`).
- Frozen DEV config locked: `beta=0, gamma=0.25, tau_0=0.4, tau_x=0.7, eta=0, zeta=1` (both qualifier compatibility and opposition persistence $D(E)$ actively selected; `0.43` GPU hrs used).

## Day 11 (Morning — 5 Mins, CPU): Quick `X2` Count Check (134 vs 67)

Before launching N3, confirm in 1 cell on CPU why `n_x2 = 134` vs `67`:
- Check whether `134 = 67 × 2` comes from **two document orders `(d+, d-)` & `(d-, d+)`** or **`yes/no` symmetry** (both are expected by Section 4.1, as long as `item_id` has **0 duplicate IDs**).
- If `item_id` has duplicates, deduplicate cleanly before N3; if `134` is simply 2 orders/symmetries with 0 duplicate IDs, log that explanation in `manifests/n2_summary.json` and proceed immediately.

## Day 11 – Day 13: Stage N3 (`scripts/03_baselines_and_native_eval.py`, Kaggle T4, Cap $\le 20$ GPU-hrs)

### Step 11.1 — Prompt Your AI Project to Build `scripts/03_baselines_and_native_eval.py`
Paste this exact prompt into your AI Project:

```text
Read MedRisk_Verify_Final_Proposal.tex (Sections 5, 7, 9) and our frozen config manifests/n2_dev_frozen_config.json (beta=0, gamma=0.25, tau_0=0.4, tau_x=0.7, eta=0, zeta=1; scorer = Qwen2.5-1.5B-Instruct + empty-context prior subtraction + <8-word window filter + BM25 top-16).
Write scripts/03_baselines_and_native_eval.py for Kaggle T4 GPU (FP16, cap <= 20 GPU-device-hours, 100-item Parquet checkpointing) to execute E1 and E3:

PART A — E1 (HealthContradict MEI, ALL splits: dev/cal/test, identical BM25 top-16 windows & token budgets):
1. Load our cached N2-v3 primitives from GitHub Release "n2-profile-cache" (no need to re-run Qwen window scoring!).
2. Run the remaining comparators on the EXACT same items and frozen windows:
   - Joint-context Qwen2.5-1.5B (capped at 1,024 tokens, WITH empty-context prior subtraction + raw control)
   - Two-sided max DeBERTa-v3-base-mnli-fever-anli (QA -> affirmative hypothesis, same BM25 top-16 windows)
   - Simple a(1-b) and Hard two-sided gate (directly from N2-v3 cached primitives)
   - MedRisk-Verify Full Frozen Profile (from N2-v3 cached primitives)
3. Verify dev-only selection of the strongest simple comparator (do NOT peek at test!) and cache all item-level scores (split, cluster_id, group, condition, score_joint, score_deberta, score_simple, score_hard_gate, score_mrv, verdict_mrv) to e1_mei_scores.parquet.
4. Compute and save summary metrics (X vs S/C Macro-F1, paired S->X rejection rate, 4-way F1 incl. I0, symmetry 'no' diagnostic, duplicate-same-stance control) to results/e1_summary.csv.

PART B — E3 (Native 3-Way Verification on SciFact and HealthFC STRICTLY SEPARATELY, zero pooled calibration):
1. Load SciFact (572 components, native train/dev/cal/test splits, native corpus rationales/abstracts) and HealthFC (750 components, encoding="utf-8-sig", native top sentences/evidence, English).
2. Score every item with:
   - MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (1-2 sentence windows, max 16 windows/source, <8-word filter)
   - lytang/MiniCheck-Flan-T5-Large (binary support score only, as contracted)
   - Frozen MedRisk-Verify profile (exact frozen params beta=0, gamma=0.25, tau_0=0.4, tau_x=0.7, eta=0, zeta=1; map X -> NEI ONLY for the declared 3-way compatibility metric, and log X-rate separately).
3. Save item-level scores to e3_native_scores.parquet and dataset-separated metrics (Native 3-way Macro-F1, NEI Recall, Binary Support AUPRC) to results/e3_summary.csv.

PART C — AUTOMATION:
- Upload e1_mei_scores.parquet and e3_native_scores.parquet to GitHub Release "n3-baselines-cache".
- Push results/e1_summary.csv and results/e3_summary.csv to GitHub (never push raw HealthFC text!).
- Update CHECKPOINT.md (N3 [x] DONE, log exact GPU hours, set Current Stage: READY FOR N4) and send Telegram summary.
Use argparse with parse_known_args().
```

### Step 11.2 — Run N3 on Kaggle T4 (Background Commit)
Open a Kaggle Notebook (**Accelerator: GPU T4 x2**, run `CUDA_VISIBLE_DEVICES=0`, **Internet: ON**, **Secrets: ON**), paste:
```python
!rm -rf medrisk-verify
!git clone https://github.com/yeatasim-cse9/medrisk-verify.git
%cd medrisk-verify
!pip install -q datasets pandas pyarrow scipy scikit-learn transformers accelerate sentencepiece requests
!CUDA_VISIBLE_DEVICES=0 python scripts/03_baselines_and_native_eval.py --out_dir /kaggle/working/n3_out --auto_push
```
Click **Save Version $\rightarrow$ Save & Run All (Commit)** and close your PC.

## Day 14 – Day 15: Stage N4 (`scripts/04_medhallu_external_eval.py`, Kaggle T4, Cap $\le 12$ GPU-hrs)

### Step 14.1 — Prompt Your AI Project to Build `scripts/04_medhallu_external_eval.py`
Paste this exact prompt into your AI Project:

```text
Read MedRisk_Verify_Final_Proposal.tex (Section 7.2 & Table E4).
Write scripts/04_medhallu_external_eval.py for Kaggle T4 GPU (FP16, cap <= 12 GPU-device-hours, 100-item Parquet checkpointing) on MedHallu pqa_labeled ORIGINAL answer pairs ONLY (1,000 truthful + 1,000 hallucinated = 2,000 items; NEVER generate replacement answers or fabricate sentence-level labels):
1. Pair each item strictly by original source question ID and use MedHallu's released knowledge context.
2. Score all 2,000 items with:
   - Qwen2.5-1.5B joint judge (with empty-context prior subtraction, 1,024-token cap)
   - lytang/MiniCheck-Flan-T5-Large (response-level binary support)
   - Frozen MedRisk-Verify profile (both response-level grounding and secondary sentence-decomposition aggregation: min support across answer sentences, max opposition; empty decomposition -> abstain).
3. Compute Response AUPRC, AUROC, and Paired Accuracy (fraction of questions where score(Truthful) > score(Hallucinated)) with 2,000-resample paired cluster bootstrap 95% CIs grouped by source question.
4. Upload e4_medhallu_scores.parquet to GitHub Release "n4-medhallu-cache", push results/e4_medhallu.csv, update CHECKPOINT.md (N4 [x] DONE, Current Stage: READY FOR N5), and send Telegram summary.
Use argparse with parse_known_args().
```

### Step 14.2 — Run N4 on Kaggle T4 (Background Commit)
```python
!rm -rf medrisk-verify
!git clone https://github.com/yeatasim-cse9/medrisk-verify.git
%cd medrisk-verify
!pip install -q datasets pandas pyarrow scipy scikit-learn transformers accelerate sentencepiece requests
!CUDA_VISIBLE_DEVICES=0 python scripts/04_medhallu_external_eval.py --out_dir /kaggle/working/n4_out --auto_push
```
Click **Save Version $\rightarrow$ Save & Run All (Commit)**.

## Day 15 Go/No-Go Gate & Next Step
Once Telegram confirms **N3 and N4 are both DONE**, reply **"N3 and N4 done, check my repo"**—I will audit `results/e1_summary.csv`, `results/e3_summary.csv`, `results/e4_medhallu.csv`, and `CHECKPOINT.md` live and give you the **Final Guide (`DAY_16_TO_21_EXECUTION_GUIDE.md`)** for **N5 (Cluster CRC + Exact Order-Statistic Certification + 2,000 Bootstrap + All Publication Plots & LaTeX Results Tables — 0 GPU hours on CPU!)** + **N6 (Optional 7B Sensitivity Check)**.
