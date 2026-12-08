# MedRisk-Verify — Day 16 to Day 21 Final Execution Guide (Stage N5: Cluster CRC, Certification, Statistics, Figures & LaTeX Tables + Optional N6)

**Live Verified Status (N0–N4 Complete — Only `3.62 / 40.0` GPU Hours Used!):**
- **E1 (HealthContradict `test`):** `mrv` leads on `paired_objective` (**`0.201`** vs `simple 0.278`, `deberta 0.369`, `joint_prior 0.641`), `paired_sx_rejection_q` (**`84%`** vs `deberta 60%`), and `macro_f1_x_vs_sc` (**`0.575`** vs `deberta 0.531`).
- **E3 (Native 3-Way `test`):** `mrv` decisively beats all baselines on **both** datasets — SciFact **`0.648`** (+11.4 pts over DeBERTa, +19.3 pts over MiniCheck) and HealthFC **`0.606`** (+10.0 pts over DeBERTa, +10.4 pts over MiniCheck).
- **E4 (MedHallu):** `mean_score_truthful = 0.117 > mean_score_hallucinated = 0.049`, yet strict `paired_accuracy = 0.253` because hard-gated `q(E)` + `min`-sentence produces `0.0 == 0.0` ties on neutral/meta sentences. N5 diagnoses this transparently on CPU using the cached N4 Parquet!

## Day 16 – Day 18: Stage N5 (`scripts/05_cluster_crc_cert_and_stats.py` — 0 GPU Hours, Kaggle CPU!)

This single CPU script produces **every final table, certified threshold, 2,000-resample cluster bootstrap CI, Holm-corrected p-value, ablation, and 300-DPI publication figure** for your 10/10 Results section.

### Step 16.1 — Prompt Your AI Project to Build `scripts/05_cluster_crc_cert_and_stats.py`
Paste this exact prompt into your AI Project:

```text
Read MedRisk_Verify_Final_Proposal.tex (Sections 6, 7, 8, Appendix A) and our live results in https://github.com/yeatasim-cse9/medrisk-verify.
Write scripts/05_cluster_crc_cert_and_stats.py for Kaggle CPU (0 GPU hours) that downloads our frozen score Parquet files from GitHub Releases (n2-profile-cache, n3-baselines-cache, n4-medhallu-cache) and executes ALL final statistical analyses:

1. E2 — PRIMARY RISK-UTILITY EXPERIMENT (Cluster CRC + Exact Order-Statistic Certification):
   - Run strictly SEPARATELY on HealthContradict MEI, SciFact, and HealthFC (zero pooled calibration).
   - Implement Appendix A's exact deterministic calibration:
     Z(G) = max{q(x) : x in G, Y(x) != S}; strict acceptance q(x) > lambda_final;
     alpha_Action = 0.05, alpha_General = 0.15; J = 2 dev-selected policies (MedRisk-Verify vs strongest dev simple comparator), delta* = 0.10 / (2*J) = 0.025;
     lambda_final = max(lambda_crc, lambda_cert).
   - Explicitly report "no nontrivial certified policy" wherever n_r is below analytic minimum or lambda_final retains 0 supported items (e.g., HealthContradict Clinical-Action n=9), and run the prespecified pooled marginal alpha=0.10 sensitivity separately (clearly labeled marginal).
   - Compute primary utility U(G) = (# accepted S in G) / (# S in G), equally weighted across test clusters containing S, plus cluster any-error risk, all-item coverage, accepted-set unsupported fraction, per-item false acceptance, and size-stratified outcomes.

2. PAIRED CLUSTER BOOTSTRAP (2,000 Resamples) & HOLM MULTIPLICITY:
   - Resample entire connected components (2,000 resamples, fixed seed 20261207) for 95% CIs on:
     (a) Primary H2 paired U(G) difference (MedRisk-Verify minus strongest comparator) at matched (alpha_r, delta),
     (b) Primary H1 paired X-vs-S/C Macro-F1 difference on HealthContradict test,
     (c) Secondary E3 SciFact & HealthFC 3-way Macro-F1 differences.
   - Apply Holm correction strictly to primary H1 & H2 contrasts; report bootstrap power estimate from dev clusters for 3/5/10-point effects.
   - Run 20 prespecified repeated component splits as secondary sensitivity analysis (never for tuning) and log distribution of empirical risk & retention.

3. E5 — FULL ABLATION & STRESS SUITE + E4 MEDHALLU TIE DIAGNOSTIC:
   - Ablate from cached N2-v3/N3 primitives: (i) no qualifier w(u) (gamma=0), (ii) no k(E) (eta=0), (iii) no persistence D(E) (zeta=0), (iv) unpaired Brier vs paired objective, (v) hard gate vs continuous s(E), (vi) document-order reversal (d+,d-) vs (d-,d+), (vii) duplicate-same-stance S/C controls, (viii) yes/no symmetry diagnostic, (ix) group vs pooled calibration, (x) cluster vs naive item-level calibration.
   - On cached E4 MedHallu Parquet: report exact zero-tie fraction (q(T)==0 & q(H)==0), continuous ungated s(E) AUPRC/paired accuracy, and response-level vs min-sentence breakdown to explain the 0.253 paired-accuracy artifact transparently.

4. PUBLICATION-GRADE 300-DPI FIGURES & READY-TO-PASTE LATEX TABLES:
   - Save 4 clean 300-DPI figures to figures/:
     * fig1_risk_retention_curves.png (Cluster any-error risk vs U(G) across datasets)
     * fig2_e1_e3_macro_f1.png (E1 & E3 Macro-F1 with 95% cluster-bootstrap error bars)
     * fig3_e5_ablation_forest.png (Paired effect sizes with 95% CIs across E5 ablations & stress controls)
     * fig4_20split_sensitivity.png (20-split empirical cluster risk vs alpha_r & retention distributions)
   - Save results/e2_e5_final.csv, results/e4_tie_diagnostic.csv, and publication-ready booktabs tables in results/latex_tables.tex.
   - Update CHECKPOINT.md (N5 [x] DONE, Current Stage: READY FOR N6 / MANUSCRIPT), push results/ & figures/ to GitHub, and send Telegram summary + fig1_risk_retention_curves.png.
Use argparse with parse_known_args().
```

### Step 16.2 — Run N5 on Kaggle CPU Commit
Open a Kaggle Notebook (**Accelerator: None / CPU**, **Internet: ON**, **Secrets: ON**), paste:
```python
!rm -rf medrisk-verify
!git clone https://github.com/yeatasim-cse9/medrisk-verify.git
%cd medrisk-verify
!pip install -q pandas pyarrow scipy scikit-learn matplotlib seaborn requests
!python scripts/05_cluster_crc_cert_and_stats.py --out_dir /kaggle/working/n5_out --auto_push
```
Click **Save Version $\rightarrow$ Save & Run All (Commit)**. Finishes in ~10–15 minutes with **0 GPU hours**!

## Day 19 – Day 21 (Optional Polish): Stage N6 (`scripts/06_optional_retrieval_and_7b_check.py`, ~3–5 GPU-hrs)

Since you have **36+ GPU hours still unused**, running this short optional stress notebook makes your Results section **bulletproof against every top-venue reviewer question**:
1. **Qwen2.5-7B-Instruct (4-bit) Capacity Sensitivity Check:** Run `Qwen2.5-7B-Instruct` (4-bit + empty-context prior subtraction) on the **25 HealthContradict held-out `test` clusters** (250 items, ~25 mins on T4) to prove your results generalize beyond a 1.5B backbone.
2. **Capped Source-Excluded PubMed/DailyMed Retrieval Diagnostic:** Run source-excluded NCBI E-utilities + DailyMed retrieval on **100 stratified MedHallu `pqa_labeled` pairs** (logging exact query date, PMID/SetID hashes, and excluding originating PubMedQA PMIDs) to report the harder open-retrieval diagnostic transparently.
3. Push `results/n6_stress.csv`, update `CHECKPOINT.md` (**PIPELINE 100% COMPLETE**), and send Telegram completion alert.

## Final Handoff
Once **N5** (and optionally **N6**) finishes, reply **"N5 done, check my repo"**—I will audit every final CSV, CI, figure, and LaTeX table live from your GitHub repo and help you draft the **10/10 Q1 Results & Discussion sections** directly from your verified numbers!
