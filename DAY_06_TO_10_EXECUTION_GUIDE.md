# MedRisk-Verify — Day 6 to Day 10 Micro-Execution Guide (Stage N2: Full Stance Inference, Dev Grid Freeze & Profile Cache)

**Live Audit Findings from `manifests/n0_manifest.json` & `manifests/n1_pilot.json`:**
- **Passed:** N0 reached **13/13 PASS (0 SKIPPED)**, HealthContradict MEI matched **920/920** rows (`810` canonical + `162` duplicate controls), SciFact logged **572 components** (`cal: 26 Action / 231 General`, `0` overlap), and HealthFC logged **750 components** (`0` overlap).
- **Critical Silent Bug Caught in N1 (MUST FIX IN N2):** All **20 of 20** HealthContradict dev clusters had `n_sources = 0` (`qwen total_seconds = 0.0009s`), meaning **Qwen2.5-1.5B never actually scored real HealthContradict evidence text in N1**! Additionally, `max_windows = 6` caused **53.8% truncation**, and `w(u) < 1` triggered on **98.0%** of windows.

## Day 6: Build `scripts/02_stance_and_profile_cache.py` (Fixing All 3 N1 Catches)

Paste this exact prompt into your AI Project:

```text
Read MedRisk_Verify_Final_Proposal.tex (Sections 4, 5, 9) and our live manifests/n0_manifest.json and manifests/n1_pilot.json from https://github.com/yeatasim-cse9/medrisk-verify.
Write scripts/02_stance_and_profile_cache.py for Kaggle T4 GPU (FP16, cap <= 22 GPU-device-hours) with these MANDATORY fixes and contracts:

1. HARD EVIDENCE-JOIN ASSERTION (Fixes N1 Bug):
   - Fetch full HealthContradict passage texts from doc-all-stance.csv (via Git LFS batch API / tarball as in N0, with csv.field_size_limit(10**7)) and join on (topic_id, doc_id) to every MEI item (S={d+}, C={d-}, X={d+,d-} both orders, yes/no symmetry, duplicate-same-stance controls).
   - Add a HARD ASSERTION before GPU inference: 100% of S, C, and X items MUST have non-empty passage text (n_sources >= 1 for S/C; n_sources == 2 for X). Abort immediately if any non-I0 item has empty evidence.

2. FIX TRUNCATION & HEALTHFC BOM:
   - Raise max_windows_per_source from 6 to 16 (256-512 tokens, 1-2 sentence overlapping windows) to eliminate the 53.8% truncation loss; log the new truncation rate.
   - Read HealthFC Datensatz.csv with encoding="utf-8-sig" to strip the UTF-8 BOM and log exact HealthFC Clinical-Action vs. General component counts into manifests/n2_summary.json.

3. REAL QWEN2.5-1.5B TIMING CHECK (First 20 HC Items):
   - Score the first 20 real non-empty HealthContradict MEI items with Qwen/Qwen2.5-1.5B-Instruct (FP16, softmax of mean token log-likelihood over ' yes', ' no', ' unclear' with identical prompt prefix).
   - Print and log actual qwen_sec_per_item and extrapolated total N2 GPU-hours. If extrapolated N2 > 22.0 hr, automatically cap max_windows_per_source to 10 and log the adjustment.

4. FULL PRIMITIVE SCORE CACHING & CHECKPOINTING:
   - Score ALL HealthContradict MEI items (dev, cal, test) with Qwen2.5-1.5B-Instruct, caching raw window-level primitives (item_id, cluster_id, split, condition, source_id, window_idx, e_u, o_u, n_u, m_u, v_u) to /kaggle/working/n2_out/hc_window_scores.parquet.
   - Checkpoint every 100 items to Parquet and resume completed item_ids automatically on restart (survives Kaggle 9-12h session limits).

5. STRICT DEV-ONLY HYPERPARAMETER GRID & FREEZE:
   - Using ONLY the DEV split (never touch cal or test!), evaluate the fixed grid:
     beta, gamma in {0, 0.25, 0.5}; tau_0, tau_x in {0.25, 0.40, 0.55, 0.70}; eta, zeta in {0, 0.5, 1}.
   - Select winning (beta, gamma, tau_0, tau_x, eta, zeta) minimizing the paired dev objective (binary Brier S vs non-S + equal-weight hinge max(0, 0.20 - q(S) + q(X)) over matched S->X pairs, tie-break toward fewer nonzero coefficients).
   - Also compute and freeze the strongest dev-only simple comparator (among joint-context, simple a*(1-b), and hard two-sided gate) and save all frozen settings + dev metrics to manifests/n2_dev_frozen_config.json.

6. AUTOMATED BACKUP & CHECKPOINT UPDATE:
   - Upload hc_window_scores.parquet and hc_item_profiles.parquet to GitHub Release tag "n2-profile-cache" via utils/automation.py.
   - Push manifests/n2_dev_frozen_config.json and manifests/n2_summary.json to GitHub.
   - Fix CHECKPOINT.md header (update Total GPU Hours Used, mark N2 [x] DONE, set Current Stage: READY FOR N3) and send Telegram summary.
Use argparse with parse_known_args().
```

Save the generated script to `scripts/02_stance_and_profile_cache.py` in your GitHub repo.

## Day 7 – Day 9: Execute Notebook N2 on Kaggle T4 GPU (Background Commit)

Open a Kaggle Notebook (**Accelerator: GPU T4 x2** — run with `CUDA_VISIBLE_DEVICES=0` by default to conserve quota, **Internet: ON**, **Secrets: ON**), paste:

```python
!rm -rf medrisk-verify
!git clone https://github.com/yeatasim-cse9/medrisk-verify.git
%cd medrisk-verify
!pip install -q datasets pandas pyarrow scipy scikit-learn transformers accelerate sentencepiece requests
!CUDA_VISIBLE_DEVICES=0 python scripts/02_stance_and_profile_cache.py --out_dir /kaggle/working/n2_out --auto_push
```

Click **Save Version $\rightarrow$ Save & Run All (Commit)** and close your PC. *(If a 12-hour Commit stops mid-run, simply re-run the same Commit with the previous output mounted—the 100-item Parquet checkpointer will resume seamlessly.)*

## Day 10: N2 Go/No-Go Verification Gate

Wait for your Telegram completion alert, then verify these 5 criteria:
- **Gate 1 (No Empty Evidence):** `hc_empty_non_i0_count == 0` and real `qwen_sec_per_item > 0.01s`.
- **Gate 2 (Low Truncation):** `window_truncation_rate_pct` dropped substantially below N1's 53.8%.
- **Gate 3 (Frozen Dev Config):** `manifests/n2_dev_frozen_config.json` pushed to GitHub with zero cal/test peeking.
- **Gate 4 (Release Backup):** `hc_window_scores.parquet` & `hc_item_profiles.parquet` uploaded to GitHub Release `n2-profile-cache`.
- **Gate 5 (HealthFC Groups Logged):** HealthFC `Clinical-Action` vs. `General` counts recorded in `manifests/n2_summary.json`.

Once Telegram confirms N2 is done, reply **"N2 done, check my repo"**—I will audit `manifests/n2_dev_frozen_config.json`, `manifests/n2_summary.json`, and `CHECKPOINT.md` live and give you **`DAY_11_TO_15_EXECUTION_GUIDE.md`** (N3 Baselines + Native SciFact/HealthFC + N4 MedHallu).
