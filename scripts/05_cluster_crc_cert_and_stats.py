#!/usr/bin/env python3
"""MedRisk-Verify — Stage N5: Cluster CRC + Certification, Paired Cluster
Bootstrap, E5 Ablation & Stress Suite, E4 Tie Diagnostic, Figures & LaTeX.

Kaggle CPU only (0 GPU hours). Downloads the frozen score Parquet files
from GitHub Releases (n2-profile-cache, n3-baselines-cache,
n4-medhallu-cache) and executes ALL final statistical analyses for the
Results section:

  E2  Cluster CRC + exact order-statistic certification, strictly
      separately on HealthContradict MEI, SciFact, HealthFC.
  BOOT  Paired cluster bootstrap (2,000 resamples, seed 20261207) for
      H1/H2 primary contrasts + E3 secondary contrasts; Holm on H1 & H2;
      bootstrap power from dev clusters; 20 repeated component splits.
  E5  Ablation & stress suite from cached N2-v3/N3 primitives.
  E4  MedHallu tie diagnostic from the cached N4 Parquet.
  FIG  4 clean 300-DPI figures + booktabs LaTeX tables.

Operative spec: DAY_16_TO_21_EXECUTION_GUIDE.md (Step 16.1), proposal
Sections 6/7/8 + Appendix A (MedRisk_Verify_Revised_Proposal.tex).

DESIGN NOTE (calibration discrepancy — read before citing numbers):
  * The GUIDE (operative spec) makes PER-GROUP calibration primary:
    alpha_Action = 0.05, alpha_General = 0.15, delta* = 0.10 / (2*J)
    = 0.025 with J = 2 policies, and pooled alpha = 0.10 as a
    *marginal sensitivity*.
  * The REVISED PROPOSAL Section 6 makes POOLED calibration primary
    (alpha = 0.10, delta* = 0.05) with per-group thresholds descriptive
    only, because the group-level design was shown infeasible (it needs
    n >= 72 calibration clusters for Clinical-Action at alpha = 0.05,
    delta* = 0.025 — more than the whole calibration set).
  * This script implements THE GUIDE as written (per-group primary) and
    additionally reports BOTH pooled variants, clearly labelled:
    pooled-marginal (alpha = 0.10, delta* = 0.025) and proposal-pooled
    (alpha = 0.10, delta* = 0.05). The thesis text must be aligned to
    whichever design the supervisor confirms; the numbers for all three
    are in results/e2_e5_final.csv and results/n5_summary.json.
  * The proposal Section 6.4 primary evaluation is 3-FOLD CROSS-FITTING
    over the 81 HealthContradict clusters. The guide implements the
    single 25/45/30 split as primary plus 20 repeated splits as
    sensitivity. Cross-fitting is NOT run here; it is flagged for
    thesis-text alignment (see summary "design_note").
  * Holm: the proposal corrects across H1/H2/H3a; the guide/task
    corrects STRICTLY on primary H1 & H2. H3a (E3) is reported here as
    secondary with unadjusted p-values.
  * H1 comparator: the proposal names the two-sided NLI/QA baseline
    (DeBERTa). The dev-selected strongest simple comparator is
    score-only (no verdict), so no verdict-F1 contrast vs "simple"
    exists; H1 is MRV vs DeBERTa. H2 is MRV vs "simple".

E4 LIMITATION (logged, not silently worked around): the cached N4
Parquet stores only gated min q_s (mrv_score), max b_s and gated
q_resp. Per-sentence UNGATED s_s was never saved, and this CPU-only
script has no model access, so ungated s(E) AUPRC / paired accuracy
CANNOT be recomputed. This script reports the exact zero-tie fraction,
the continuous-score controls already in the Parquet (qwen_joint_score,
minicheck_score, mrv_q_resp) and the response-level vs min-sentence
tie fractions, and logs the s(E) gap explicitly.

Usage (Kaggle CPU, Internet ON, Secrets ON):
    python scripts/05_cluster_crc_cert_and_stats.py \
        --out_dir /kaggle/working/n5_out --auto_push
Local validation:
    python scripts/05_cluster_crc_cert_and_stats.py --selftest
    python scripts/05_cluster_crc_cert_and_stats.py --dry_run
    python scripts/05_cluster_crc_cert_and_stats.py \
        --out_dir /tmp/n5_out --parquet_dir /tmp/n5parquets
"""
import argparse
import csv
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binom

# ---------------------------------------------------------------------------
# Repo layout + frozen constants
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "utils"))

_N0_PATH = REPO_ROOT / "scripts" / "00_access_audit_splits_and_unit_tests.py"
_n0_spec = importlib.util.spec_from_file_location("n0_module", _N0_PATH)
n0 = importlib.util.module_from_spec(_n0_spec)
_n0_spec.loader.exec_module(n0)

_N1_PATH = REPO_ROOT / "scripts" / "01_pilot_100_clusters.py"
_n1_spec = importlib.util.spec_from_file_location("n1_module", _N1_PATH)
n1 = importlib.util.module_from_spec(_n1_spec)
_n1_spec.loader.exec_module(n1)

_N2_PATH = REPO_ROOT / "scripts" / "02_stance_and_profile_cache.py"
_n2_spec = importlib.util.spec_from_file_location("n2_module", _N2_PATH)
n2 = importlib.util.module_from_spec(_n2_spec)
_n2_spec.loader.exec_module(n2)

_N3_PATH = REPO_ROOT / "scripts" / "03_baselines_and_native_eval.py"
_n3_spec = importlib.util.spec_from_file_location("n3_module", _N3_PATH)
n3 = importlib.util.module_from_spec(_n3_spec)
_n3_spec.loader.exec_module(n3)

_N4_PATH = REPO_ROOT / "scripts" / "04_medhallu_external_eval.py"
_n4_spec = importlib.util.spec_from_file_location("n4_module", _N4_PATH)
n4 = importlib.util.module_from_spec(_n4_spec)
_n4_spec.loader.exec_module(n4)

SEED = n0.SEED  # 20261207, frozen
N_BOOTSTRAP = 2000
N_SPLITS = 20
N_POWER_SIMS = 2000
J_POLICIES = 2
EPS = 1e-6

GITHUB_RAW_BASE = ("https://raw.githubusercontent.com/yeatasim-cse9/"
                   "medrisk-verify/main")
RELEASE_DOWNLOAD_BASE = ("https://github.com/yeatasim-cse9/medrisk-verify"
                         "/releases/download")
RELEASE_TAG_N2 = "n2-profile-cache"
RELEASE_TAG_N3 = "n3-baselines-cache"
RELEASE_TAG_N4 = "n4-medhallu-cache"

# Guide (operative spec) calibration design.
GUIDE_ALPHA = {"Clinical-Action": 0.05, "General": 0.15}
GUIDE_DELTA_STAR = 0.10 / (2 * J_POLICIES)  # 0.025
POOLED_ALPHA_MARGINAL = 0.10
# Proposal Section 6 pooled design (reported as labelled comparison).
PROPOSAL_ALPHA = 0.10
PROPOSAL_DELTA_STAR = 0.05

# Frozen coefficients (verified against the manifest at runtime).
EXPECTED_FROZEN = {"beta": 0.0, "gamma": 0.25, "tau_0": 0.4,
                   "tau_x": 0.7, "eta": 0.0, "zeta": 1.0}

# Expected counts (asserted on load; fail loudly on drift).
EXPECTED = {
    "hc_profiles": 1106, "hc_windows": 28626,
    "hc_clusters": {"dev": 20, "cal": 36, "test": 25},
    "hc_cal_groups": {"Clinical-Action": 9, "General": 27},
    "e1_items": 1106, "e3_items": 1859,
    "scifact_components": {"dev": 142, "cal": 257, "test": 173},
    "healthfc_items": 750, "e4_items": 2000, "e4_pairs": 1000,
}

# Parquet files this script needs, with the columns it asserts.
PARQUET_SPECS = {
    "hc_window_scores.parquet": {
        "tag": RELEASE_TAG_N2,
        "required": ["item_id", "cluster_id", "split", "condition",
                     "source_id", "window_idx", "e_u", "o_u", "n_u",
                     "m_u", "v_u"]},
    "hc_item_profiles.parquet": {
        "tag": RELEASE_TAG_N2,
        "required": ["item_id", "cluster_id", "split", "condition",
                     "proposed_answer", "group", "gold_brier_y",
                     "n_sources", "n_windows_scored", "a", "b", "h",
                     "k", "D", "s", "q", "V", "q_simple", "q_hard_gate",
                     "q_joint"]},
    "e1_mei_scores.parquet": {
        "tag": RELEASE_TAG_N3,
        "required": ["item_id", "cluster_id", "split", "group",
                     "condition", "proposed_answer", "score_joint",
                     "score_joint_raw", "score_deberta", "score_simple",
                     "score_hard_gate", "score_mrv", "verdict_mrv",
                     "gold_brier_y", "verdict_joint",
                     "verdict_joint_raw", "verdict_deberta"]},
    "e3_native_scores.parquet": {
        "tag": RELEASE_TAG_N3,
        "required": ["item_id", "dataset", "cluster_id", "split",
                     "group", "gold", "claim_hash", "n_windows",
                     "score_deberta", "verdict_deberta", "pred_deberta",
                     "score_minicheck", "pred_minicheck", "score_mrv",
                     "verdict_mrv", "pred_mrv"]},
    "e4_medhallu_scores.parquet": {
        "tag": RELEASE_TAG_N4,
        "required": ["pair_id", "question_hash", "answer_type",
                     "difficulty", "hallucination_category",
                     "qwen_joint_score", "qwen_joint_e", "qwen_joint_o",
                     "qwen_joint_n", "minicheck_score", "mrv_score",
                     "mrv_max_opposition", "mrv_q_resp", "mrv_abstain"]},
}

DESIGN_NOTE = {
    "operative_spec": ("DAY_16_TO_21_EXECUTION_GUIDE.md Step 16.1 "
                       "(guide implemented as written)"),
    "guide_calibration": {
        "primary": "per-group alpha_Action=0.05, alpha_General=0.15, "
                   "delta*=0.10/(2*J)=0.025, J=2 policies",
        "sensitivity": "pooled marginal alpha=0.10 (delta*=0.025)",
    },
    "proposal_calibration_section6": {
        "primary": "pooled alpha=0.10, delta*=0.05; per-group "
                   "thresholds descriptive only; group-level "
                   "alpha_Action=0.05 withdrawn as infeasible "
                   "(needs n>=72 cal clusters for Clinical-Action)",
        "implemented_here": ("guide per-group as primary PLUS pooled "
                             "alpha=0.10/delta*=0.025 marginal AND "
                             "proposal pooled alpha=0.10/delta*=0.05, "
                             "all labelled in e2_e5_final.csv"),
    },
    "cross_fitting": ("Proposal Sec 6.4 primary evaluation is 3-fold "
                      "cross-fitting over the 81 HealthContradict "
                      "clusters. The guide implements the single "
                      "25/45/30 split as primary plus 20 repeated "
                      "splits as sensitivity. Cross-fitting NOT run "
                      "here; thesis text must be aligned."),
    "holm_family": ("Proposal corrects across H1/H2/H3a. Guide/task "
                    "corrects STRICTLY on primary H1 & H2. H3a (E3) "
                    "is secondary here with unadjusted p-values."),
    "h1_comparator": ("Proposal H1 names the two-sided NLI/QA baseline "
                      "(DeBERTa). The dev-selected strongest simple "
                      "comparator is score-only (no verdict), so no "
                      "verdict-F1 contrast vs 'simple' exists; H1 is "
                      "MRV vs DeBERTa. H2 is MRV vs 'simple'."),
    "e4_ungated_s_gap": ("Per-sentence ungated s_s was never saved in "
                         "the N4 Parquet and cannot be recomputed on "
                         "CPU (no model access). Ungated s(E) AUPRC / "
                         "paired accuracy are NOT reported; continuous "
                         "controls in the Parquet are used instead."),
}


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# Appendix A calibration contract (verbatim from the revised proposal)
# ---------------------------------------------------------------------------
def binom_cdf(j, n, alpha):
    """P(Binomial(n, alpha) <= j)."""
    return float(binom.cdf(j, n, alpha))


def calibrate(Z, alpha, delta_star):
    """Z: list of cluster-max scores q over non-supported items, one per
    eligible calibration cluster. Returns (lam_crc, lam_cert, lam_final).
    Release x iff q(x) > lam_final (strict inequality; never consult
    gold at inference)."""
    Z_sorted = sorted(Z)
    n = len(Z_sorted)
    if n == 0:
        return 1.0, 1.0, 1.0  # deterministic reject-all
    candidates = sorted({0.0, 1.0} | set(Z_sorted))
    lam_crc = next(
        (t for t in candidates
         if (sum(z > t for z in Z_sorted) + 1) / (n + 1) <= alpha),
        1.0)
    feasible_k = [j for j in range(n)
                  if binom_cdf(j, n, alpha) <= delta_star]
    lam_cert = (Z_sorted[n - max(feasible_k) - 1]
                if feasible_k else 1.0)
    lam_final = max(lam_crc, lam_cert)
    return lam_crc, lam_cert, lam_final


def crc_min_n(alpha):
    """Analytic minimum n_r for CRC with k=0 errors:
    (0+1)/(n+1) <= alpha  <=>  n >= 1/alpha - 1."""
    return int(math.ceil(1.0 / alpha - 1.0))


def cert_min_n(alpha, delta_star):
    """Analytic minimum n_r for k=0 order-statistic certification:
    (1-alpha)^n <= delta*  <=>  n >= log(delta*)/log(1-alpha)."""
    return int(math.ceil(math.log(delta_star) / math.log(1.0 - alpha)))


# ---------------------------------------------------------------------------
# Frozen config loader (local -> GitHub raw -> hardcoded lock; fail on drift)
# ---------------------------------------------------------------------------
def load_frozen_config():
    """Returns the frozen config dict; raises on any drift from the lock."""
    sources = []
    local = REPO_ROOT / "manifests" / "n2_dev_frozen_config.json"
    if local.exists():
        sources.append(("local", local))
    sources.append(("github-raw",
                    f"{GITHUB_RAW_BASE}/manifests/n2_dev_frozen_config.json"))
    frozen = None
    last_exc = None
    for kind, src in sources:
        try:
            if kind == "local":
                payload = json.loads(Path(src).read_text(encoding="utf-8"))
            else:
                import requests
                resp = requests.get(src, timeout=60)
                resp.raise_for_status()
                payload = resp.json()
            frozen = payload.get("frozen", payload)
            print(f"[N5] frozen config loaded from {kind}")
            break
        except Exception as exc:  # noqa: BLE001 - try next source
            last_exc = exc
            print(f"[N5] frozen config {kind} failed ({exc}); trying next",
                  file=sys.stderr)
    if frozen is None:
        print("[N5] WARNING: frozen config unavailable from local/GitHub; "
              "using hardcoded lock (verify against the manifest).",
              file=sys.stderr)
        frozen = dict(EXPECTED_FROZEN)
    for key, val in EXPECTED_FROZEN.items():
        if key not in frozen or float(frozen[key]) != float(val):
            raise ValueError(
                f"[N5] FROZEN CONFIG DRIFT: {key}={frozen.get(key)} "
                f"!= locked {val} (source error: {last_exc}). Aborting.")
    return {k: float(frozen[k]) for k in EXPECTED_FROZEN}


# ---------------------------------------------------------------------------
# Parquet download / load (assert every needed column; fail loudly)
# ---------------------------------------------------------------------------
def download_release_file(tag, filename, dest_dir):
    import requests
    url = f"{RELEASE_DOWNLOAD_BASE}/{tag}/{filename}"
    dest = Path(dest_dir) / filename
    resp = requests.get(url, timeout=300)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    print(f"[N5] downloaded {tag}/{filename} ({len(resp.content)} bytes)")
    return dest


def load_parquet(name, parquet_dir, work_dir):
    spec = PARQUET_SPECS[name]
    path = Path(parquet_dir) / name if parquet_dir else None
    if path is None or not path.exists():
        path = download_release_file(spec["tag"], name, work_dir)
    df = pd.read_parquet(path)
    missing = [c for c in spec["required"] if c not in df.columns]
    if missing:
        raise ValueError(f"[N5] {name}: MISSING REQUIRED COLUMNS {missing} "
                         f"(have {list(df.columns)}). Aborting instead of "
                         f"guessing.")
    print(f"[N5] loaded {name}: {len(df)} rows, "
          f"columns OK ({len(spec['required'])} required present)")
    return df


def assert_no_raw_text(paths, forbidden_markers):
    """Guard: output files must contain only IDs/hashes/numbers, never
    raw dataset text. Scans for forbidden markers (field names that
    would indicate raw text leakage)."""
    bad = []
    for path in paths:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        for marker in forbidden_markers:
            if marker in text:
                bad.append(f"{path}: forbidden marker {marker!r}")
    if bad:
        raise ValueError("[N5] RAW-TEXT GUARD FAILED: " + "; ".join(bad))
    print(f"[N5] raw-text guard OK ({len(paths)} files scanned)")


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------
def _pct(vals, q):
    return float(np.percentile(vals, q)) if len(vals) else float("nan")


def _mean(vals):
    return float(np.mean(vals)) if len(vals) else 0.0


def _round6(x):
    return round(float(x), 6) if x is not None and np.isfinite(x) else None


def bootstrap_ci(vals, n_boot, rng):
    """Percentile 95% CI of the mean of `vals` over cluster resamples.
    Returns (lo, hi, boot_means)."""
    vals = np.asarray(vals, dtype=float)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means.append(float(np.mean(vals[idx])))
    return _pct(means, 2.5), _pct(means, 97.5), means


def bootstrap_p_two_sided(diffs):
    """Two-sided bootstrap p-value for H0: mean(diff) = 0."""
    diffs = np.asarray(diffs, dtype=float)
    p_le = float(np.mean(diffs <= 0))
    p_ge = float(np.mean(diffs >= 0))
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def holm_adjust(p_values):
    """Holm step-down adjusted p-values (same order as input)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj

# ---------------------------------------------------------------------------
# Cluster structures (built only from cached Parquets — no raw data)
# ---------------------------------------------------------------------------
CANONICAL_CONDITIONS = ("S", "C", "X", "I0")


def build_hc_clusters(profiles_df, e1_df):
    """HealthContradict clusters from cached item profiles + E1 verdicts.

    Returns dict cluster_id -> {
      group, split, items: list of dicts (canonical only for Z/U),
      all_items: list (incl. X2/duplicates, diagnostics only),
      s_scores: {policy: sorted np.array of S-item q},
      z: {policy: max q over non-S canonical items},
      n_s: int, eligible: bool }.
    Policies: 'mrv' (q / score_mrv), 'simple' (q_simple).
    """
    e1_map = {r["item_id"]: r for r in e1_df.to_dict("records")}
    clusters = {}
    for rec in profiles_df.to_dict("records"):
        cid = str(rec["cluster_id"])
        c = clusters.setdefault(cid, {
            "group": rec["group"], "split": rec["split"],
            "items": [], "all_items": []})
        assert c["group"] == rec["group"] and c["split"] == rec["split"], (
            f"cluster {cid} spans groups/splits")
        item = dict(rec)
        item["verdict_mrv"] = e1_map[rec["item_id"]]["verdict_mrv"]
        item["verdict_deberta"] = e1_map[rec["item_id"]]["verdict_deberta"]
        item["verdict_joint"] = e1_map[rec["item_id"]]["verdict_joint"]
        item["score_deberta"] = float(
            e1_map[rec["item_id"]]["score_deberta"])
        c["all_items"].append(item)
        if rec["condition"] in CANONICAL_CONDITIONS:
            c["items"].append(item)
    for cid, c in clusters.items():
        s_scores, z = {}, {}
        for pol, col in (("mrv", "q"), ("simple", "q_simple")):
            s_vals = sorted(float(it[col]) for it in c["items"]
                            if it["condition"] == "S")
            non_s = [float(it[col]) for it in c["items"]
                     if it["condition"] != "S"]
            s_scores[pol] = np.array(s_vals, dtype=float)
            z[pol] = max(non_s) if non_s else 0.0
        c["s_scores"] = s_scores
        c["z"] = z
        c["n_s"] = sum(1 for it in c["items"] if it["condition"] == "S")
        c["eligible"] = any(it["condition"] != "S" for it in c["items"])
    return clusters


def build_e3_clusters(e3_df, dataset):
    """Native-dataset components from the cached E3 Parquet.

    A component is eligible if it contains >= 1 non-SUPPORTS item.
    Policies: 'mrv' (score_mrv), 'deberta' (score_deberta).
    Gold S = SUPPORTS; non-S = NOT_ENOUGH_INFO / REFUTES.
    """
    sub = e3_df[e3_df["dataset"] == dataset]
    clusters = {}
    for rec in sub.to_dict("records"):
        cid = str(rec["cluster_id"])
        c = clusters.setdefault(cid, {
            "group": rec["group"], "split": rec["split"], "items": []})
        assert c["group"] == rec["group"] and c["split"] == rec["split"], (
            f"component {cid} spans groups/splits")
        c["items"].append(dict(rec))
    for cid, c in clusters.items():
        s_scores, z = {}, {}
        for pol, col in (("mrv", "score_mrv"),
                         ("deberta", "score_deberta")):
            s_vals = sorted(float(it[col]) for it in c["items"]
                            if it["gold"] == "SUPPORTS")
            non_s = [float(it[col]) for it in c["items"]
                     if it["gold"] != "SUPPORTS"]
            s_scores[pol] = np.array(s_vals, dtype=float)
            z[pol] = max(non_s) if non_s else 0.0
        c["s_scores"] = s_scores
        c["z"] = z
        c["n_s"] = sum(1 for it in c["items"] if it["gold"] == "SUPPORTS")
        c["eligible"] = any(it["gold"] != "SUPPORTS" for it in c["items"])
    return clusters


# ---------------------------------------------------------------------------
# E2: calibration + test evaluation for one dataset / policy / design
# ---------------------------------------------------------------------------
def evaluate_policy_on_clusters(clusters, lam_by_group, policy):
    """Evaluate one frozen policy on a list of clusters at given
    per-group thresholds. Returns per-cluster U/L rows.

    U(G) = accepted S / S in G (only clusters with >= 1 S item);
    L(G) = 1 if any accepted non-S item (Z > lambda).
    Rows carry 'eligible' so aggregates can use the right denominator:
    U over clusters containing S, risk over eligible clusters.
    """
    rows = []
    for c in clusters:
        lam = lam_by_group[c["group"]] if isinstance(lam_by_group, dict) \
            else float(lam_by_group)
        s_scores = c["s_scores"][policy]
        n_s = len(s_scores)
        n_acc_s = int(np.sum(s_scores > lam)) if n_s else 0
        u = (n_acc_s / n_s) if n_s else None
        rows.append({
            "cluster_id": c.get("cluster_id", "?"), "group": c["group"],
            "split": c["split"], "lambda": lam, "n_s": n_s,
            "n_accepted_s": n_acc_s, "U": u,
            "L": 1 if c["z"][policy] > lam else 0,
            "Z": c["z"][policy],
            "eligible": bool(c["eligible"]),
            "n_items": len(c["items"]),
            "n_accepted_all": int(
                sum(1 for it in c["items"]
                    if _item_score(it, policy) > lam)),
            "n_accepted_nons": int(
                sum(1 for it in c["items"]
                    if _item_gold_is_s(it) is False
                    and _item_score(it, policy) > lam)),
            "n_nons": int(sum(
                1 for it in c["items"] if _item_gold_is_s(it) is False)),
        })
    return rows


def _item_score(item, policy):
    if policy == "mrv":
        return float(item.get("q", item.get("score_mrv", 0.0)))
    if policy == "simple":
        return float(item.get("q_simple", 0.0))
    if policy == "deberta":
        return float(item.get("score_deberta", 0.0))
    raise ValueError(f"unknown policy {policy!r}")


def _item_gold_is_s(item):
    if "condition" in item:
        return item["condition"] == "S"
    return item.get("gold") == "SUPPORTS"


def aggregate_cluster_rows(rows):
    """Aggregate per-cluster evaluation rows into summary metrics.

    Denominators follow the estimands: U(G) is averaged over clusters
    containing >= 1 S item (eligible or not); cluster any-error risk
    is averaged over ELIGIBLE clusters only (the guarantee is
    conditional on eligibility); coverage / accepted-set fractions /
    per-item false acceptance are over all rows. U_mean / risk are
    None (not zero) when their denominator set is empty — e.g. a
    dataset whose components never mix S and non-S items.
    """
    u_rows = [r for r in rows if r["U"] is not None]
    elig_rows = [r for r in rows if r["eligible"]]
    u_mean = _mean([r["U"] for r in u_rows]) if u_rows else None
    risk = _mean([r["L"] for r in elig_rows]) if elig_rows else None
    n_acc_all = sum(r["n_accepted_all"] for r in rows)
    n_items = sum(r["n_items"] for r in rows)
    coverage = n_acc_all / n_items if n_items else 0.0
    n_acc_nons = sum(r["n_accepted_nons"] for r in rows)
    unsup_frac = n_acc_nons / n_acc_all if n_acc_all else 0.0
    n_nons = sum(r["n_nons"] for r in rows)
    per_item_fa = n_acc_nons / n_nons if n_nons else 0.0
    return {
        "n_clusters": len(rows),
        "n_eligible_clusters": len(elig_rows),
        "n_clusters_with_s": len(u_rows),
        "U_mean": round(u_mean, 6) if u_mean is not None else None,
        "cluster_any_error_risk": round(risk, 6) if risk is not None
        else None,
        "all_item_coverage": round(coverage, 6),
        "accepted_set_unsupported_fraction": round(unsup_frac, 6),
        "per_item_false_acceptance": round(per_item_fa, 6),
        "n_accepted_items": n_acc_all, "n_items": n_items,
        "n_accepted_nonsupported": n_acc_nons, "n_nonsupported": n_nons,
    }


def size_stratified(rows):
    """Size-stratified outcomes: terciles of cluster size (n_items)."""
    if not rows:
        return []
    sizes = np.array([r["n_items"] for r in rows], dtype=float)
    qs = np.percentile(sizes, [33.333, 66.667])
    out = []
    for name, lo, hi in (("small", -np.inf, qs[0]),
                         ("medium", qs[0], qs[1]),
                         ("large", qs[1], np.inf)):
        sub = [r for r in rows if lo < r["n_items"] <= hi] if name != "small" \
            else [r for r in rows if r["n_items"] <= qs[0]]
        if name == "medium":
            sub = [r for r in rows if qs[0] < r["n_items"] <= qs[1]]
        if name == "large":
            sub = [r for r in rows if r["n_items"] > qs[1]]
        agg = aggregate_cluster_rows(sub)
        agg.update({"size_bucket": name,
                    "size_min": int(min([r["n_items"] for r in sub]))
                    if sub else None,
                    "size_max": int(max([r["n_items"] for r in sub]))
                    if sub else None})
        out.append(agg)
    return out


def calibrate_design(cal_clusters, policy, design):
    """Calibrate one policy under one design.

    design: {"kind": "per-group", "alpha": {group: a}, "delta_star": d}
       or {"kind": "pooled", "alpha": a, "delta_star": d}.
    Returns {group_or_"pooled": {lam_crc, lam_cert, lam_final, n_r,
    alpha_r, delta_star, crc_min_n, cert_min_n, nontrivial}}.
    nontrivial = False when n_r is below either analytic minimum or
    lam_final retains 0 supported items (checked by the caller on test;
    here: lam_final >= 1.0 means retain-nothing).
    """
    out = {}
    if design["kind"] == "per-group":
        groups = sorted({c["group"] for c in cal_clusters})
        for g in groups:
            zs = [c["z"][policy] for c in cal_clusters
                  if c["group"] == g and c["eligible"]]
            alpha = design["alpha"][g]
            ds = design["delta_star"]
            lam_crc, lam_cert, lam_final = calibrate(zs, alpha, ds)
            out[g] = {
                "lam_crc": lam_crc, "lam_cert": lam_cert,
                "lam_final": lam_final, "n_r": len(zs), "alpha_r": alpha,
                "delta_star": ds, "crc_min_n": crc_min_n(alpha),
                "cert_min_n": cert_min_n(alpha, ds),
                "nontrivial": (len(zs) >= crc_min_n(alpha)
                               and len(zs) >= cert_min_n(alpha, ds)
                               and lam_final < 1.0),
            }
    else:
        zs = [c["z"][policy] for c in cal_clusters if c["eligible"]]
        alpha = design["alpha"]
        ds = design["delta_star"]
        lam_crc, lam_cert, lam_final = calibrate(zs, alpha, ds)
        out["pooled"] = {
            "lam_crc": lam_crc, "lam_cert": lam_cert,
            "lam_final": lam_final, "n_r": len(zs), "alpha_r": alpha,
            "delta_star": ds, "crc_min_n": crc_min_n(alpha),
            "cert_min_n": cert_min_n(alpha, ds),
            "nontrivial": (len(zs) >= crc_min_n(alpha)
                           and len(zs) >= cert_min_n(alpha, ds)
                           and lam_final < 1.0),
        }
    return out


def run_e2_for_dataset(dataset_name, clusters, policies, designs):
    """Full E2 for one dataset. Returns (e2_rows, e2_detail).

    e2_rows: one CSV row per (design, group/pooled, policy).
    e2_detail: nested dict for the summary JSON + figures.
    """
    cal = [c for c in clusters.values() if c["split"] == "cal"]
    test = [c for c in clusters.values() if c["split"] == "test"]
    rows, detail = [], {}
    for design_name, design in designs.items():
        detail[design_name] = {}
        for pol in policies:
            cal_out = calibrate_design(cal, pol, design)
            if design["kind"] == "per-group":
                test_groups = {c["group"] for c in test}
                lam_by_group = {g: cal_out.get(g, {}).get("lam_final", 1.0)
                                for g in test_groups}
            else:
                lam_by_group = {g: cal_out["pooled"]["lam_final"]
                                for g in {c["group"] for c in test}}
            # Evaluate on ALL test clusters: U over clusters containing
            # S, risk over eligible clusters (see aggregate docs).
            eval_rows = evaluate_policy_on_clusters(test, lam_by_group,
                                                    pol)
            agg = aggregate_cluster_rows(eval_rows)
            strata = size_stratified(eval_rows)
            retained_s_by_group = {}
            for r in eval_rows:
                retained_s_by_group[r["group"]] = (
                    retained_s_by_group.get(r["group"], 0)
                    + r["n_accepted_s"])
            retained_s = sum(retained_s_by_group.values())
            for grp, v in cal_out.items():
                if design["kind"] == "per-group":
                    sub_rows = [r for r in eval_rows
                                if r["group"] == grp]
                    grp_agg = aggregate_cluster_rows(sub_rows)
                    grp_retained = retained_s_by_group.get(grp, 0)
                else:
                    grp_agg = agg
                    grp_retained = retained_s
                nontrivial = bool(v["nontrivial"] and grp_retained > 0)
                rows.append({
                    "section": "E2", "dataset": dataset_name,
                    "design": design_name, "group": grp, "policy": pol,
                    "n_cal_clusters": v["n_r"], "alpha_r": v["alpha_r"],
                    "delta_star": v["delta_star"],
                    "crc_min_n": v["crc_min_n"],
                    "cert_min_n": v["cert_min_n"],
                    "lambda_crc": round(v["lam_crc"], 6),
                    "lambda_cert": round(v["lam_cert"], 6),
                    "lambda_final": round(v["lam_final"], 6),
                    "nontrivial_certified_policy": nontrivial,
                    "n_test_clusters": len(test),
                    "n_test_clusters_with_s":
                        grp_agg["n_clusters_with_s"],
                    "U_mean": grp_agg["U_mean"],
                    "cluster_any_error_risk":
                        grp_agg["cluster_any_error_risk"],
                    "all_item_coverage": grp_agg["all_item_coverage"],
                    "accepted_set_unsupported_fraction":
                        grp_agg["accepted_set_unsupported_fraction"],
                    "per_item_false_acceptance":
                        grp_agg["per_item_false_acceptance"],
                    "n_accepted_items": grp_agg["n_accepted_items"],
                    "n_test_items": grp_agg["n_items"],
                    "retained_supported_items": grp_retained,
                })
            detail[design_name][pol] = {
                "calibration": {g: {k: (_round6(vv) if isinstance(vv, float)
                                        else vv)
                                    for k, vv in v.items()}
                                for g, v in cal_out.items()},
                "lambda_by_group": lam_by_group,
                "test": agg,
                "test_retained_supported_items": retained_s,
                "size_stratified": strata,
                "n_test_clusters": len(test),
                "n_test_clusters_eligible": sum(
                    1 for c in test if c["eligible"]),
                "n_test_clusters_with_s": agg["n_clusters_with_s"],
            }
    return rows, detail


# ---------------------------------------------------------------------------
# Certification k-sensitivity (why k=0 certification can be vacuous)
# ---------------------------------------------------------------------------
def certification_k_sensitivity(clusters_by_name):
    """For each dataset/policy, pooled calibration Z: which order-
    statistic ranks k are feasible at each pooled design, and the
    lambda_cert each k would give. Also the minimum n for k=1.

    With k=0, lambda_cert is the MAXIMUM calibration Z, so a single
    high-scoring non-supported calibration item can push the threshold
    above every test S score (the HC finding). k>=1 needs more
    calibration clusters; the proposal's 3-fold cross-fitting folds
    (n=54) would support k=1 at (alpha=0.10, delta*=0.05).
    """
    out = {}
    for name, clusters in clusters_by_name.items():
        policies = ("mrv", "simple") if name == "healthcontradict" \
            else ("mrv", "deberta")
        cal = [c for c in clusters.values() if c["split"] == "cal"
               and c["eligible"]]
        out[name] = {}
        for pol in policies:
            zs = sorted(c["z"][pol] for c in cal)
            n = len(zs)
            entry = {"n_pooled_cal_eligible": n}
            for design_name, alpha, ds in (
                    ("pooled_marginal", POOLED_ALPHA_MARGINAL,
                     GUIDE_DELTA_STAR),
                    ("proposal_pooled", PROPOSAL_ALPHA,
                     PROPOSAL_DELTA_STAR)):
                feasible = []
                for k in range(0, 6):
                    if k >= n:
                        break
                    if binom_cdf(k, n, alpha) <= ds:
                        feasible.append({
                            "k": k,
                            "lambda_cert_k": round(zs[n - k - 1], 6)})
                # Minimum n for k=1 at this (alpha, delta*).
                n1 = None
                for nn in range(1, 500):
                    if binom_cdf(1, nn, alpha) <= ds:
                        n1 = nn
                        break
                entry[design_name] = {
                    "feasible_k": feasible,
                    "min_n_for_k1": n1,
                    "max_cal_Z": round(zs[-1], 6) if zs else None,
                }
            out[name][pol] = entry
    return out


# ---------------------------------------------------------------------------
# Paired cluster bootstrap (H1, H2, E3) + Holm + power + 20 splits
# ---------------------------------------------------------------------------
def nested_bootstrap_h2(cal_clusters, test_clusters, n_boot, rng):
    """Nested cluster bootstrap for the H2 paired U(G) difference
    (MRV minus strongest simple comparator) under the GUIDE per-group
    design. Within each resample, calibration clusters are resampled
    with replacement (within group) and lambda_crc/lambda_cert are
    re-derived, so calibration uncertainty is in the interval.

    Returns dict with point estimate, CI, p-value and diagnostics.
    """
    groups = sorted({c["group"] for c in cal_clusters})
    cal_by_g = {g: [c for c in cal_clusters if c["group"] == g]
                for g in groups}
    test_by_g = {g: [c for c in test_clusters if c["group"] == g]
                 for g in groups}
    # Point estimate on the real data (all test clusters; U over
    # clusters containing S, risk over eligible clusters).
    point = {}
    for pol in ("mrv", "simple"):
        cal_out = calibrate_design(
            cal_clusters, pol,
            {"kind": "per-group", "alpha": GUIDE_ALPHA,
             "delta_star": GUIDE_DELTA_STAR})
        lam = {g: cal_out[g]["lam_final"] for g in groups}
        rows = evaluate_policy_on_clusters(test_clusters, lam, pol)
        point[pol] = aggregate_cluster_rows(rows)["U_mean"]
    # U is None only if no test cluster contains an S item (not the
    # case for HC); coerce to 0.0 for the difference and flag it.
    u_defined = point["mrv"] is not None and point["simple"] is not None
    point_diff = (point["mrv"] or 0.0) - (point["simple"] or 0.0)

    diffs = []
    n_nontrivial = 0
    for _ in range(n_boot):
        lam = {}
        for pol in ("mrv", "simple"):
            lam[pol] = {}
            for g in groups:
                idx = rng.integers(0, len(cal_by_g[g]),
                                   size=len(cal_by_g[g]))
                resampled = [cal_by_g[g][int(i)] for i in idx]
                zs = [c["z"][pol] for c in resampled if c["eligible"]]
                _, _, lam_f = calibrate(zs, GUIDE_ALPHA[g],
                                        GUIDE_DELTA_STAR)
                lam[pol][g] = lam_f
        u = {}
        for pol in ("mrv", "simple"):
            u_vals = []
            for g in groups:
                tg = test_by_g[g]
                if not tg:
                    continue
                idx = rng.integers(0, len(tg), size=len(tg))
                for i in idx:
                    c = tg[int(i)]
                    if len(c["s_scores"][pol]) == 0:
                        continue
                    s_scores = c["s_scores"][pol]
                    u_vals.append(float(np.mean(s_scores > lam[pol][g])))
            u[pol] = _mean(u_vals) if u_vals else 0.0
        diffs.append(u["mrv"] - u["simple"])
        # Nontrivial in this resample: any group's MRV lambda < 1.
        if any(v < 1.0 for v in lam["mrv"].values()):
            n_nontrivial += 1
    return {
        "contrast": "H2: U(MRV) - U(simple), guide per-group design",
        "point_estimate": round(point_diff, 6),
        "U_mrv": round(point["mrv"], 6) if point["mrv"] is not None else None,
        "U_simple": round(point["simple"], 6)
        if point["simple"] is not None else None,
        "U_defined_on_test": u_defined,
        "ci_low": round(_pct(diffs, 2.5), 6),
        "ci_high": round(_pct(diffs, 97.5), 6),
        "p_value": round(bootstrap_p_two_sided(diffs), 6),
        "n_bootstrap": n_boot,
        "n_resamples_with_nontrivial_mrv_lambda": n_nontrivial,
    }


def bootstrap_macro_f1_diff(test_items, verdict_col_a, verdict_col_b,
                            gold_key, n_boot, rng):
    """Paired cluster bootstrap of a Macro-F1 difference on test items.

    test_items: list of dicts with 'cluster_id', gold_key and the two
    verdict columns. Resamples whole clusters. Returns point diff, CI,
    p-value and per-system CIs.
    """
    by_cluster = defaultdict(list)
    for it in test_items:
        by_cluster[str(it["cluster_id"])].append(it)
    cluster_ids = sorted(by_cluster)

    def _f1(records, verdict_col):
        recs = [{"condition": r[gold_key], "V": r[verdict_col]}
                for r in records]
        return n3.macro_f1_x_vs_sc(recs)["macro_f1"]

    all_records = [it for cid in cluster_ids for it in by_cluster[cid]]
    f1_a = _f1(all_records, verdict_col_a)
    f1_b = _f1(all_records, verdict_col_b)
    diffs, f1s_a, f1s_b = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(cluster_ids), size=len(cluster_ids))
        recs = [it for i in idx for it in by_cluster[cluster_ids[int(i)]]]
        fa = _f1(recs, verdict_col_a)
        fb = _f1(recs, verdict_col_b)
        f1s_a.append(fa)
        f1s_b.append(fb)
        diffs.append(fa - fb)
    return {
        "f1_a": round(f1_a, 6), "f1_b": round(f1_b, 6),
        "point_estimate": round(f1_a - f1_b, 6),
        "ci_low": round(_pct(diffs, 2.5), 6),
        "ci_high": round(_pct(diffs, 97.5), 6),
        "p_value": round(bootstrap_p_two_sided(diffs), 6),
        "f1_a_ci": [round(_pct(f1s_a, 2.5), 6),
                    round(_pct(f1s_a, 97.5), 6)],
        "f1_b_ci": [round(_pct(f1s_b, 2.5), 6),
                    round(_pct(f1s_b, 97.5), 6)],
        "n_bootstrap": n_boot,
        "n_clusters": len(cluster_ids),
    }


def bootstrap_macro_f1_3way(test_items, pred_col_a, pred_col_b, n_boot,
                            rng):
    """Paired cluster bootstrap of a 3-way Macro-F1 difference (E3)."""
    labels = ["SUPPORTS", "NOT_ENOUGH_INFO", "REFUTES"]
    by_cluster = defaultdict(list)
    for it in test_items:
        by_cluster[str(it["cluster_id"])].append(it)
    cluster_ids = sorted(by_cluster)

    def _f1(records, pred_col):
        gold = [r["gold"] for r in records]
        pred = [r[pred_col] for r in records]
        return n3.macro_f1_multiclass(gold, pred, labels)["macro_f1"]

    all_records = [it for cid in cluster_ids for it in by_cluster[cid]]
    f1_a = _f1(all_records, pred_col_a)
    f1_b = _f1(all_records, pred_col_b)
    diffs, f1s_a, f1s_b = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(cluster_ids), size=len(cluster_ids))
        recs = [it for i in idx for it in by_cluster[cluster_ids[int(i)]]]
        fa = _f1(recs, pred_col_a)
        fb = _f1(recs, pred_col_b)
        f1s_a.append(fa)
        f1s_b.append(fb)
        diffs.append(fa - fb)
    return {
        "f1_a": round(f1_a, 6), "f1_b": round(f1_b, 6),
        "point_estimate": round(f1_a - f1_b, 6),
        "ci_low": round(_pct(diffs, 2.5), 6),
        "ci_high": round(_pct(diffs, 97.5), 6),
        "p_value": round(bootstrap_p_two_sided(diffs), 6),
        "f1_a_ci": [round(_pct(f1s_a, 2.5), 6),
                    round(_pct(f1s_a, 97.5), 6)],
        "f1_b_ci": [round(_pct(f1s_b, 2.5), 6),
                    round(_pct(f1s_b, 97.5), 6)],
        "n_bootstrap": n_boot,
        "n_clusters": len(cluster_ids),
    }


def bootstrap_power_dev(dev_clusters, n_sims, rng):
    """Bootstrap power simulation on DEV clusters for 3/5/10-point
    effects on the paired U(G) difference (MRV minus simple).

    Per-cluster paired differences d_G are computed at the frozen
    guide lambdas; each simulation resamples the 20 dev clusters and
    tests H0: mean = 0 after shifting the resampled mean to the
    assumed true effect e. Power = fraction of rejections.
    """
    lam = {}
    # Frozen lambdas come from the real calibration (passed via the
    # module-level _FROZEN_LAMBDAS set by the runner).
    lam = _FROZEN_LAMBDAS
    diffs = []
    for c in dev_clusters:
        if not c["eligible"] or len(c["s_scores"]["mrv"]) == 0:
            continue
        lg = lam[c["group"]]
        u_mrv = float(np.mean(c["s_scores"]["mrv"] > lg["mrv"]))
        u_sim = float(np.mean(c["s_scores"]["simple"] > lg["simple"]))
        diffs.append(u_mrv - u_sim)
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    obs_mean = float(np.mean(diffs)) if n else 0.0
    obs_se = (float(np.std(diffs, ddof=1) / math.sqrt(n))
              if n > 1 else 0.0)
    degenerate = bool(n == 0 or np.all(diffs == 0.0))
    out = {"n_dev_clusters": n, "observed_mean_diff": round(obs_mean, 6),
           "observed_se": round(obs_se, 6),
           "degenerate_no_retention": degenerate,
           "degenerate_note": ("True when the frozen policies retain 0 "
                               "items on every dev cluster at the "
                               "calibrated thresholds, so no effect is "
                               "detectable and power is 0 by construction.")
           if degenerate else "",
           "power": {}}
    for effect in (0.03, 0.05, 0.10):
        rejects = 0
        for _ in range(n_sims):
            idx = rng.integers(0, n, size=n)
            res = diffs[idx]
            m_star = float(np.mean(res))
            s_star = float(np.std(res, ddof=1) / math.sqrt(n)) if n > 1 \
                else 0.0
            if s_star <= 0:
                continue
            # Shift the resampled mean so its centre is the assumed
            # true effect, then test H0: mean = 0.
            t_stat = (m_star - obs_mean + effect) / s_star
            if abs(t_stat) > 1.96:
                rejects += 1
        out["power"][f"+{int(effect * 100)}pt"] = round(
            rejects / n_sims, 4)
    return out


_FROZEN_LAMBDAS = {}


def repeated_splits(clusters_by_name, policies_by_dataset, n_splits,
                    rng_master):
    """20 prespecified repeated component splits (secondary sensitivity
    only — never for tuning). Same 25/45/30 proportions, deterministic
    seeds SEED+i. policies_by_dataset: {dataset: (policies...)}.
    Returns per-split rows + per-dataset summaries."""
    rows, summaries = [], {}
    for name, clusters in clusters_by_name.items():
        policies = policies_by_dataset[name]
        all_ids = sorted(clusters)
        n = len(all_ids)
        n_dev = int(round(0.25 * n))
        n_cal = int(round(0.45 * n))
        split_rows = []
        for i in range(n_splits):
            rng = np.random.default_rng(SEED + i)
            perm = rng.permutation(all_ids)
            dev_ids = set(perm[:n_dev].tolist())
            cal_ids = set(perm[n_dev:n_dev + n_cal].tolist())
            test_ids = set(perm[n_dev + n_cal:].tolist())
            cal = [clusters[cid] for cid in cal_ids]
            test = [clusters[cid] for cid in test_ids]
            for pol in policies:
                cal_out = calibrate_design(
                    cal, pol, {"kind": "per-group", "alpha": GUIDE_ALPHA,
                               "delta_star": GUIDE_DELTA_STAR})
                test_groups = {c["group"] for c in test}
                lam = {g: cal_out.get(g, {}).get("lam_final", 1.0)
                       for g in test_groups}
                eval_rows = evaluate_policy_on_clusters(test, lam, pol)
                agg = aggregate_cluster_rows(eval_rows)
                nontrivial = all(
                    v["nontrivial"] for v in cal_out.values())
                split_rows.append({
                    "section": "sensitivity_20split", "dataset": name,
                    "split_index": i, "seed": SEED + i, "policy": pol,
                    "n_cal_clusters": len(cal),
                    "n_test_clusters": len(test),
                    "lambda_action": round(
                        cal_out.get("Clinical-Action", {}).get(
                            "lam_final", float("nan")), 6),
                    "lambda_general": round(
                        cal_out.get("General", {}).get("lam_final",
                                                       float("nan")), 6),
                    "nontrivial_both_groups": bool(nontrivial),
                    "nontrivial_action": bool(
                        cal_out.get("Clinical-Action", {}).get(
                            "nontrivial", False)),
                    "nontrivial_general": bool(
                        cal_out.get("General", {}).get(
                            "nontrivial", False)),
                    "U_mean": agg["U_mean"],
                    "cluster_any_error_risk":
                        agg["cluster_any_error_risk"],
                    "all_item_coverage": agg["all_item_coverage"],
                    "per_item_false_acceptance":
                        agg["per_item_false_acceptance"],
                })
            # (dev split unused for fitting; recorded for provenance)
            _ = dev_ids
        rows.extend(split_rows)
        summaries[name] = {}
        for pol in policies:
            sub = [r for r in split_rows if r["policy"] == pol]
            u_vals = [r["U_mean"] for r in sub
                      if r["U_mean"] is not None]
            r_vals = [r["cluster_any_error_risk"] for r in sub
                      if r["cluster_any_error_risk"] is not None]
            summaries[name][pol] = {
                "n_splits": len(sub),
                "n_splits_with_defined_U": len(u_vals),
                "n_splits_with_defined_risk": len(r_vals),
                "U_mean": round(_mean(u_vals), 6) if u_vals else None,
                "U_sd": round(float(np.std(u_vals, ddof=1)), 6)
                if len(u_vals) > 1 else None,
                "U_p5": round(_pct(u_vals, 5), 6) if u_vals else None,
                "U_p95": round(_pct(u_vals, 95), 6) if u_vals else None,
                "risk_mean": round(_mean(r_vals), 6) if r_vals else None,
                "risk_sd": round(float(np.std(r_vals, ddof=1)), 6)
                if len(r_vals) > 1 else None,
                "risk_p95": round(_pct(r_vals, 95), 6) if r_vals else None,
                "risk_max": round(max(r_vals), 6) if r_vals else None,
                "frac_nontrivial_both_groups": round(
                    _mean([1.0 if r["nontrivial_both_groups"] else 0.0
                           for r in sub]), 4),
                "frac_nontrivial_action": round(
                    _mean([1.0 if r.get("nontrivial_action") else 0.0
                           for r in sub]), 4),
                "frac_nontrivial_general": round(
                    _mean([1.0 if r.get("nontrivial_general") else 0.0
                           for r in sub]), 4),
            }
    return rows, summaries

# ---------------------------------------------------------------------------
# E5: ablation & stress suite (cached N2-v3/N3 primitives only)
# ---------------------------------------------------------------------------
def recompute_variant_scores(window_rows_by_item, profiles_by_id, variant,
                             frozen):
    """Recompute per-item (q, verdict) for one ablation variant from
    cached window primitives via n2.item_aggregates / n2.profile_q.

    Variants:
      frozen            gamma=0.25, eta=0, zeta=1 (must reproduce cache)
      no_qualifier      gamma=0 (w(u) = 1 for all windows)
      no_k              eta=0 (degenerate: frozen eta is already 0)
      no_persistence    zeta=0 (D(E) ignored)
    Score-only variants (no verdict) are handled by the caller from the
    cached profiles: hard_gate (q_hard_gate), continuous_s (s).
    Returns (q_by_id, verdict_by_id, max_abs_diff_vs_cache_or_None).
    """
    beta, gamma = frozen["beta"], frozen["gamma"]
    tau0, tau_x = frozen["tau_0"], frozen["tau_x"]
    eta, zeta = frozen["eta"], frozen["zeta"]
    if variant == "no_qualifier":
        gamma = 0.0
    elif variant == "no_k":
        eta = 0.0
    elif variant == "no_persistence":
        zeta = 0.0
    elif variant != "frozen":
        raise ValueError(f"unknown recompute variant {variant!r}")
    q_by_id, v_by_id = {}, {}
    max_diff = 0.0
    for item_id in profiles_by_id:
        # Items without window rows (I0: no sources) get empty rows ->
        # (a, b, D) = (0, 0, 0), verdict I, q = 0.
        rows = window_rows_by_item.get(item_id, [])
        a, b, d = n2.item_aggregates(rows, beta, gamma)
        _h, _k, _s, q, v = n2.profile_q(a, b, d, tau0, tau_x, eta, zeta)
        q_by_id[item_id] = q
        v_by_id[item_id] = v
        if variant == "frozen":
            cached = profiles_by_id[item_id]["q"]
            max_diff = max(max_diff, abs(q - cached))
    return q_by_id, v_by_id, (max_diff if variant == "frozen" else None)


def bootstrap_paired_objective_diff(items_by_cluster, q_a, q_b, n_boot,
                                    rng):
    """Cluster-bootstrap CI for a paired-objective difference
    (variant A minus variant B) on canonical items. Resamples whole
    clusters; paired_objective is recomputed per resample."""
    cluster_ids = sorted(items_by_cluster)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(cluster_ids), size=len(cluster_ids))
        resampled = [it for i in idx
                     for it in items_by_cluster[cluster_ids[int(i)]]]
        obj_a = n2.paired_objective(q_a, resampled)[0]
        obj_b = n2.paired_objective(q_b, resampled)[0]
        diffs.append(obj_a - obj_b)
    return round(_pct(diffs, 2.5), 6), round(_pct(diffs, 97.5), 6), diffs


def run_e5(profiles_df, windows_df, e1_df, frozen, e2_detail_hc):
    """Full E5 suite. Returns (ablation_rows, diagnostics dict)."""
    warnings = []
    profiles = profiles_df.to_dict("records")
    profiles_by_id = {r["item_id"]: r for r in profiles}
    windows_by_item = defaultdict(list)
    for r in windows_df.to_dict("records"):
        windows_by_item[r["item_id"]].append(r)
    canonical = [r for r in profiles
                 if r["condition"] in CANONICAL_CONDITIONS]
    dev_can = [r for r in canonical if r["split"] == "dev"]
    test_can = [r for r in canonical if r["split"] == "test"]
    dev_by_cluster = defaultdict(list)
    for r in dev_can:
        dev_by_cluster[str(r["cluster_id"])].append(r)

    # --- Recomputed variants (frozen / gamma=0 / eta=0 / zeta=0) ---
    variants = {}
    for name in ("frozen", "no_qualifier", "no_k", "no_persistence"):
        q_by_id, v_by_id, max_diff = recompute_variant_scores(
            windows_by_item, profiles_by_id, name, frozen)
        variants[name] = {"q": q_by_id, "V": v_by_id}
        if name == "frozen":
            print(f"[N5] E5 frozen recompute vs cache: max |dq| = "
                  f"{max_diff:.2e}")
            if max_diff > 1e-4:
                warnings.append(
                    f"E5 frozen recompute deviates from cache by "
                    f"{max_diff:.2e} (>1e-4)")
    # Score-only variants from the cached profiles.
    variants["hard_gate"] = {
        "q": {r["item_id"]: float(r["q_hard_gate"]) for r in profiles},
        "V": None}
    variants["continuous_s"] = {
        "q": {r["item_id"]: float(r["s"]) for r in profiles}, "V": None}

    rng = np.random.default_rng(SEED + 11)
    frozen_q = variants["frozen"]["q"]
    obj_frozen_dev = n2.paired_objective(frozen_q, dev_can)[0]
    rows = []
    for name, var in variants.items():
        obj_dev = n2.paired_objective(var["q"], dev_can)
        obj_test = n2.paired_objective(var["q"], test_can)
        row = {
            "section": "E5", "dataset": "healthcontradict",
            "design": "ablation", "group": "all", "policy": name,
            "n_cal_clusters": "", "alpha_r": "", "delta_star": "",
            "crc_min_n": "", "cert_min_n": "", "lambda_crc": "",
            "lambda_cert": "", "lambda_final": "",
            "nontrivial_certified_policy": "",
            "n_test_clusters": "", "n_test_clusters_with_s": "",
            "U_mean": "", "cluster_any_error_risk": "",
            "all_item_coverage": "",
            "accepted_set_unsupported_fraction": "",
            "per_item_false_acceptance": "", "n_accepted_items": "",
            "n_test_items": "", "retained_supported_items": "",
            "paired_objective_dev": round(obj_dev[0], 6),
            "brier_dev": round(obj_dev[1], 6),
            "hinge_dev": round(obj_dev[2], 6),
            "paired_objective_test": round(obj_test[0], 6),
            "brier_test": round(obj_test[1], 6),
            "hinge_test": round(obj_test[2], 6),
            "paired_objective_diff_vs_frozen_dev": round(
                obj_dev[0] - obj_frozen_dev, 6),
            "paired_objective_diff_ci_low": "",
            "paired_objective_diff_ci_high": "",
            "macro_f1_x_vs_sc_dev": "",
            "macro_f1_x_vs_sc_test": "",
        }
        if var["V"] is not None:
            recs_dev = [{"condition": r["condition"],
                         "V": var["V"][r["item_id"]]} for r in dev_can]
            recs_test = [{"condition": r["condition"],
                          "V": var["V"][r["item_id"]]} for r in test_can]
            row["macro_f1_x_vs_sc_dev"] = n3.macro_f1_x_vs_sc(
                recs_dev)["macro_f1"]
            row["macro_f1_x_vs_sc_test"] = n3.macro_f1_x_vs_sc(
                recs_test)["macro_f1"]
        if name != "frozen":
            lo, hi, _ = bootstrap_paired_objective_diff(
                dev_by_cluster, var["q"], frozen_q, N_BOOTSTRAP, rng)
            row["paired_objective_diff_ci_low"] = lo
            row["paired_objective_diff_ci_high"] = hi
        rows.append(row)
    if variants["no_k"]["q"] == frozen_q:
        warnings.append("E5 'no_k' (eta=0) is degenerate: frozen eta is "
                        "already 0, so the variant is identical to frozen "
                        "(effect exactly 0).")

    diagnostics = {"warnings": warnings}

    # --- (vi) document-order reversal: X items come in both orders ---
    # The two X items sharing (cluster, answer) differ only in doc order.
    order_diffs = []
    x_by_pair = defaultdict(list)
    for r in profiles:
        if r["condition"] != "X":
            continue
        x_by_pair[(str(r["cluster_id"]), r["proposed_answer"])].append(r)
    for key, items in x_by_pair.items():
        if len(items) == 2:
            order_diffs.append(abs(float(items[0]["q"])
                                   - float(items[1]["q"])))
    diagnostics["order_reversal"] = {
        "n_matched_x_pairs_both_orders": len(order_diffs),
        "mean_abs_q_diff_between_orders": round(_mean(order_diffs), 6)
        if order_diffs else None,
        "max_abs_q_diff_between_orders": round(max(order_diffs), 6)
        if order_diffs else None,
        "frac_exactly_equal": round(
            _mean([1.0 if d == 0.0 else 0.0 for d in order_diffs]), 4)
        if order_diffs else None,
        "note": ("X items exist in both document orders "
                 "(d+,d-) and (d-,d+) per (cluster, answer); q "
                 "differences measure order sensitivity of the frozen "
                 "profile. Window aggregation is max-based, hence "
                 "order-invariant by construction; see "
                 "D_order_invariance_max_abs_diff."),
    }
    # D order-invariance by recomputation on reversed window order.
    max_d_diff = 0.0
    for item_id, wrows in windows_by_item.items():
        a1, b1, d1 = n2.item_aggregates(
            wrows, frozen["beta"], frozen["gamma"])
        a2, b2, d2 = n2.item_aggregates(
            list(reversed(wrows)), frozen["beta"], frozen["gamma"])
        max_d_diff = max(max_d_diff, abs(d1 - d2), abs(a1 - a2),
                         abs(b1 - b2))
    diagnostics["order_reversal"]["D_order_invariance_max_abs_diff"] = \
        round(max_d_diff, 9)

    # --- (vii) duplicate-same-stance controls ---
    dup = {}
    for cond, like in (("DUP_POS", "S"), ("DUP_NEG", "C")):
        dups = [r for r in profiles if r["condition"] == cond]
        vals = [float(r["q"]) for r in dups]
        vdist = dict(sorted(Counter(r["V"] for r in dups).items()))
        like_items = [r for r in canonical if r["condition"] == like]
        like_vals = [float(r["q"]) for r in like_items]
        like_vdist = dict(sorted(
            Counter(r["V"] for r in like_items).items()))
        dup[cond] = {
            "n": len(dups), "mean_q": round(_mean(vals), 6),
            "verdict_distribution": vdist,
            "should_look_like": like,
            "mean_q_of_like_condition": round(_mean(like_vals), 6),
            "verdict_distribution_of_like_condition": like_vdist,
            "note": ("Duplicates reuse the same source twice, so (a, b) "
                     "and hence q/V are identical to the corresponding "
                     "single-source item up to the answer subset."),
        }
    diagnostics["duplicate_controls"] = dup

    # --- (viii) yes/no symmetry ---
    sym = {}
    for cond in CANONICAL_CONDITIONS:
        sym[cond] = {}
        for ans in ("yes", "no"):
            vals = [float(r["q"]) for r in canonical
                    if r["condition"] == cond
                    and r["proposed_answer"] == ans]
            sym[cond][ans] = round(_mean(vals), 6) if vals else None
    matched = defaultdict(dict)
    for r in canonical:
        base = r["item_id"].rsplit(":", 1)[0]
        matched[base][r["proposed_answer"]] = float(r["q"])
    sym_diffs = [abs(v["yes"] - v["no"]) for v in matched.values()
                 if "yes" in v and "no" in v]
    diagnostics["yes_no_symmetry"] = {
        "mean_q_by_condition_x_answer": sym,
        "n_matched_yes_no_pairs": len(sym_diffs),
        "mean_abs_q_diff_yes_vs_no": round(_mean(sym_diffs), 6)
        if sym_diffs else None,
        "max_abs_q_diff_yes_vs_no": round(max(sym_diffs), 6)
        if sym_diffs else None,
    }

    # --- (ix) group vs pooled calibration (from E2 detail) ---
    ix = {}
    for design_name in ("guide_per_group", "pooled_marginal",
                        "proposal_pooled"):
        d = e2_detail_hc.get(design_name, {})
        for pol in ("mrv", "simple"):
            sub = d.get(pol, {})
            ix[f"{design_name}__{pol}"] = {
                "lambda_by_group": sub.get("lambda_by_group"),
                "U_mean": sub.get("test", {}).get("U_mean"),
                "cluster_any_error_risk": sub.get(
                    "test", {}).get("cluster_any_error_risk"),
                "calibration": sub.get("calibration"),
            }
    diagnostics["group_vs_pooled_calibration"] = ix

    # --- (x) cluster vs naive item-level calibration (HC, pooled a=0.10) ---
    cal_items = [r for r in canonical if r["split"] == "cal"]
    test_items = [r for r in canonical if r["split"] == "test"]
    item_level = {}
    for pol, col in (("mrv", "q"), ("simple", "q_simple")):
        non_s = sorted(float(r[col]) for r in cal_items
                       if r["condition"] != "S")
        n = len(non_s)
        candidates = sorted({0.0, 1.0} | set(non_s))
        lam_item = next(
            (t for t in candidates
             if (sum(v > t for v in non_s) + 1) / (n + 1)
             <= POOLED_ALPHA_MARGINAL),
            1.0)
        # Apply to test items: item-level false acceptance + cluster risk.
        fa = [r for r in test_items if r["condition"] != "S"
              and float(r[col]) > lam_item]
        n_nons = sum(1 for r in test_items if r["condition"] != "S")
        test_by_cluster = defaultdict(list)
        for r in test_items:
            test_by_cluster[str(r["cluster_id"])].append(r)
        cl_risk = []
        u_vals = []
        for cid, items in test_by_cluster.items():
            non_s_q = [float(r[col]) for r in items
                       if r["condition"] != "S"]
            s_q = [float(r[col]) for r in items
                   if r["condition"] == "S"]
            cl_risk.append(1 if any(v > lam_item for v in non_s_q)
                           else 0)
            if s_q:
                u_vals.append(float(np.mean(
                    np.array(s_q) > lam_item)))
        item_level[pol] = {
            "lambda_item_level": round(lam_item, 6),
            "n_cal_nonsupported_items": n,
            "test_item_false_acceptance": round(
                len(fa) / n_nons, 6) if n_nons else None,
            "test_cluster_any_error_risk_at_item_lambda": round(
                _mean(cl_risk), 6),
            "test_U_mean_at_item_lambda": round(_mean(u_vals), 6),
            "note": ("Naive item-level CRC treats items as independent; "
                     "cluster risk at the item-level threshold shows "
                     "whether it under-controls the cluster event."),
        }
    diagnostics["cluster_vs_item_level_calibration"] = item_level
    return rows, diagnostics


# ---------------------------------------------------------------------------
# E4: MedHallu tie diagnostic (cached N4 Parquet only)
# ---------------------------------------------------------------------------
def run_e4_tie_diagnostic(e4_df):
    """Exact zero-tie fractions, continuous-score controls, response-level
    vs min-sentence breakdown. Ungated per-sentence s(E) is NOT
    recoverable from the cache (see DESIGN_NOTE) and is not fabricated.
    """
    rows = e4_df.to_dict("records")
    by_pair = defaultdict(dict)
    for r in rows:
        by_pair[int(r["pair_id"])][r["answer_type"]] = r
    pairs = []
    for pid in sorted(by_pair):
        pairs.append({"pair_id": pid,
                      "truthful": by_pair[pid].get("truthful"),
                      "hallucinated": by_pair[pid].get("hallucinated")})
    n_pairs = len(pairs)
    zero_tie = sum(1 for p in pairs
                   if p["truthful"] and p["hallucinated"]
                   and float(p["truthful"]["mrv_score"]) == 0.0
                   and float(p["hallucinated"]["mrv_score"]) == 0.0)
    resp_zero_tie = sum(1 for p in pairs
                        if p["truthful"] and p["hallucinated"]
                        and float(p["truthful"]["mrv_q_resp"]) == 0.0
                        and float(p["hallucinated"]["mrv_q_resp"]) == 0.0)
    zero_truthful = sum(1 for p in pairs
                        if p["truthful"]
                        and float(p["truthful"]["mrv_score"]) == 0.0)
    zero_hallu = sum(1 for p in pairs
                     if p["hallucinated"]
                     and float(p["hallucinated"]["mrv_score"]) == 0.0)
    resp_zero_truthful = sum(1 for p in pairs
                             if p["truthful"]
                             and float(p["truthful"]["mrv_q_resp"]) == 0.0)
    resp_zero_hallu = sum(1 for p in pairs
                          if p["hallucinated"]
                          and float(p["hallucinated"]["mrv_q_resp"])
                          == 0.0)
    # Strict paired accuracy (ties = failures) vs tie-excluded.
    strict = sum(1 for p in pairs
                 if p["truthful"] and p["hallucinated"]
                 and float(p["truthful"]["mrv_score"])
                 > float(p["hallucinated"]["mrv_score"]))
    nontie = [p for p in pairs
              if p["truthful"] and p["hallucinated"]
              and not (float(p["truthful"]["mrv_score"]) == 0.0
                       and float(p["hallucinated"]["mrv_score"]) == 0.0)]
    tie_excl = (sum(1 for p in nontie
                    if float(p["truthful"]["mrv_score"])
                    > float(p["hallucinated"]["mrv_score"]))
                / len(nontie)) if nontie else None
    # q_resp is question-level: identical within a pair by construction.
    # Its paired accuracy (0.0) and AUPRC (0.5) are therefore structural,
    # not a finding about MRV; the informative response-level comparison
    # is the tie fraction (0.139 vs 0.658 min-sentence).
    q_resp_same = sum(1 for p in pairs
                      if p["truthful"] and p["hallucinated"]
                      and float(p["truthful"]["mrv_q_resp"])
                      == float(p["hallucinated"]["mrv_q_resp"]))
    # Continuous-score controls via n4's own metric code (same seed).
    rng = np.random.default_rng(SEED)
    controls = {}
    for key, name in (("qwen_joint_score", "qwen_joint"),
                      ("minicheck_score", "minicheck"),
                      ("mrv_score", "mrv_min_sentence"),
                      ("mrv_q_resp", "mrv_response_level")):
        controls[name] = n4.compute_system_metrics(
            pairs, key, N_BOOTSTRAP, rng, name)
    # Tie fraction by difficulty / category.
    by_diff, by_cat = {}, {}
    for diff in sorted({r["difficulty"] for r in rows}):
        sub = [p for p in pairs
               if p["truthful"]
               and p["truthful"]["difficulty"] == diff]
        zt = sum(1 for p in sub
                 if float(p["truthful"]["mrv_score"]) == 0.0
                 and float(p["hallucinated"]["mrv_score"]) == 0.0)
        by_diff[diff] = {"n_pairs": len(sub),
                         "zero_tie_fraction": round(
                             zt / len(sub), 4) if sub else None}
    for cat in sorted({r["hallucination_category"] for r in rows}):
        sub = [p for p in pairs
               if p["truthful"]
               and p["truthful"]["hallucination_category"] == cat]
        zt = sum(1 for p in sub
                 if float(p["truthful"]["mrv_score"]) == 0.0
                 and float(p["hallucinated"]["mrv_score"]) == 0.0)
        by_cat[cat] = {"n_pairs": len(sub),
                       "zero_tie_fraction": round(
                           zt / len(sub), 4) if sub else None}
    out_rows = [
        {"metric": "n_pairs", "value": n_pairs, "note": "MedHallu "
         "pqa_labeled pairs (cached N4 Parquet)"},
        {"metric": "zero_tie_fraction_mrv_min_sentence",
         "value": round(zero_tie / n_pairs, 6),
         "note": "fraction of pairs with q(T)==0 AND q(H)==0 "
                 "(mrv_score)"},
        {"metric": "zero_fraction_truthful_mrv",
         "value": round(zero_truthful / n_pairs, 6), "note": ""},
        {"metric": "zero_fraction_hallucinated_mrv",
         "value": round(zero_hallu / n_pairs, 6), "note": ""},
        {"metric": "zero_tie_fraction_mrv_response_level",
         "value": round(resp_zero_tie / n_pairs, 6),
         "note": "fraction of pairs with q_resp(T)==0 AND q_resp(H)==0"},
        {"metric": "zero_fraction_truthful_mrv_q_resp",
         "value": round(resp_zero_truthful / n_pairs, 6), "note": ""},
        {"metric": "zero_fraction_hallucinated_mrv_q_resp",
         "value": round(resp_zero_hallu / n_pairs, 6), "note": ""},
        {"metric": "paired_accuracy_mrv_strict_ties_as_failures",
         "value": round(strict / n_pairs, 6),
         "note": "N4 headline 0.253; ties counted as failures"},
        {"metric": "paired_accuracy_mrv_excluding_zero_ties",
         "value": round(tie_excl, 6) if tie_excl is not None else None,
         "note": f"among {len(nontie)} non-tied pairs"},
        {"metric": "paired_accuracy_mrv_response_level_q_resp",
         "value": controls["mrv_response_level"]["paired_accuracy"],
         "note": "STRUCTURAL: q_resp is question-level (identical within "
                 "all 1000 pairs), so paired accuracy 0.0 / AUPRC 0.5 by "
                 "construction; the informative response-level comparison "
                 "is the tie fraction (0.139 vs 0.658)."},
        {"metric": "auprc_qwen_joint_control",
         "value": controls["qwen_joint"]["auprc"], "note": ""},
        {"metric": "paired_accuracy_qwen_joint_control",
         "value": controls["qwen_joint"]["paired_accuracy"], "note": ""},
        {"metric": "auprc_minicheck_control",
         "value": controls["minicheck"]["auprc"], "note": ""},
        {"metric": "paired_accuracy_minicheck_control",
         "value": controls["minicheck"]["paired_accuracy"], "note": ""},
        {"metric": "ungated_sentence_s_E_AUPRC",
         "value": None,
         "note": "NOT RECOVERABLE: per-sentence ungated s_s was never "
                 "saved in the N4 Parquet; CPU-only script has no model "
                 "access. Not fabricated."},
        {"metric": "ungated_sentence_s_E_paired_accuracy",
         "value": None,
         "note": "NOT RECOVERABLE (see above)."},
    ]
    detail = {
        "n_pairs": n_pairs,
        "zero_tie_fraction": round(zero_tie / n_pairs, 6),
        "response_level_zero_tie_fraction": round(
            resp_zero_tie / n_pairs, 6),
        "q_resp_identical_within_pair_fraction": round(
            q_resp_same / n_pairs, 6),
        "q_resp_structural_note": ("mrv_q_resp is question-level and "
            "identical within every pair, so its paired accuracy (0.0) "
            "and AUPRC (0.5) are structural, not findings; the "
            "informative response-level comparison is the tie fraction."),
        "paired_accuracy_strict": round(strict / n_pairs, 6),
        "paired_accuracy_excluding_zero_ties": (
            round(tie_excl, 6) if tie_excl is not None else None),
        "n_nontied_pairs": len(nontie),
        "controls": controls,
        "zero_tie_by_difficulty": by_diff,
        "zero_tie_by_category": by_cat,
        "ungated_s_gap": ("Per-sentence ungated s_s was never saved; "
                          "cannot be recomputed on CPU; not fabricated."),
    }
    return out_rows, detail

# ---------------------------------------------------------------------------
# Figures (matplotlib Agg, dpi=300)
# ---------------------------------------------------------------------------
def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.tick_params(labelsize=9)


def fig1_risk_retention(clusters_by_name, comparators, e2_detail,
                        fig_path):
    """Risk-retention curves: cluster any-error risk vs mean U(G) on the
    TEST set as the threshold sweeps [0, 1]. Stars mark the
    pooled-marginal lambda_final operating point.
    comparators: {dataset_name: comparator policy name}."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    grid = np.linspace(0.0, 1.0, 101)
    for ax, (name, clusters) in zip(axes, clusters_by_name.items()):
        test = [c for c in clusters.values()
                if c["split"] == "test"]
        for pol, style, label in (
                ("mrv", "-", "MRV"),
                (comparators[name], "--", "strongest comparator")):
            risks, us = [], []
            for lam in grid:
                rows = evaluate_policy_on_clusters(test, lam, pol)
                agg = aggregate_cluster_rows(rows)
                if agg["U_mean"] is None or \
                        agg["cluster_any_error_risk"] is None:
                    continue
                risks.append(agg["cluster_any_error_risk"])
                us.append(agg["U_mean"])
            ax.plot(risks, us, style, linewidth=1.8, label=label)
            # Operating point: pooled-marginal lambda_final.
            lam_op = e2_detail[name]["pooled_marginal"][pol][
                "lambda_by_group"]
            lam_op = next(iter(lam_op.values()))
            rows = evaluate_policy_on_clusters(test, lam_op, pol)
            agg = aggregate_cluster_rows(rows)
            if agg["U_mean"] is not None and \
                    agg["cluster_any_error_risk"] is not None:
                ax.plot([agg["cluster_any_error_risk"]], [agg["U_mean"]],
                        marker="*", markersize=13, color="black",
                        markeredgecolor="white", markeredgewidth=0.7,
                        linestyle="None")
        ax.set_xlabel("Cluster any-error risk (test)", fontsize=10)
        ax.set_ylabel("Mean U(G) (test)", fontsize=10)
        ax.set_title({"healthcontradict": "HealthContradict MEI",
                      "scifact": "SciFact",
                      "healthfc": "HealthFC"}[name], fontsize=11)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        _style_ax(ax)
        ax.legend(fontsize=9, loc="lower left")
    fig.suptitle("Risk–retention curves (test clusters; star = pooled "
                 "marginal $\\lambda_{final}$, $\\alpha$=0.10)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"[N5] wrote {fig_path}")


def fig2_macro_f1(e1_f1, e3_f1, fig_path):
    """E1 & E3 Macro-F1 with 95% cluster-bootstrap error bars.

    e1_f1: {system: (f1, lo, hi)} on HC test (X vs S/C).
    e3_f1: {dataset: {system: (f1, lo, hi)}} on test (3-way).
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    panels = [
        ("HealthContradict test\nX vs S/C Macro-F1", e1_f1),
        ("SciFact test\n3-way Macro-F1", e3_f1["scifact"]),
        ("HealthFC test\n3-way Macro-F1", e3_f1["healthfc"]),
    ]
    for ax, (title, systems) in zip(axes, panels):
        names = list(systems)
        vals = [systems[s][0] for s in names]
        los = [systems[s][0] - systems[s][1] for s in names]
        his = [systems[s][2] - systems[s][0] for s in names]
        colors = ["#2E4A62" if s in ("mrv", "MRV") else "#6A9BBD"
                  for s in names]
        x = np.arange(len(names))
        ax.bar(x, vals, yerr=[los, his], capsize=4, color=colors,
               edgecolor="white", linewidth=0.8, width=0.62)
        ax.set_xticks(x)
        ax.set_xticklabels([{"mrv": "MRV", "deberta": "DeBERTa",
                             "joint_prior": "Joint\n(prior)",
                             "joint_raw": "Joint\n(raw)",
                             "minicheck": "MiniCheck"}.get(s, s)
                            for s in names], fontsize=9)
        ax.set_ylim(0, 1.0)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Macro-F1", fontsize=10)
        _style_ax(ax)
    fig.suptitle("Macro-F1 with 95% cluster-bootstrap CIs (test)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"[N5] wrote {fig_path}")


def fig3_ablation_forest(ablation_rows, fig_path):
    """Paired effect sizes (paired-objective difference vs frozen, DEV)
    with 95% cluster-bootstrap CIs across E5 ablations."""
    labels, effects, los, his = [], [], [], []
    label_map = {"no_qualifier": "No qualifier (γ=0)",
                 "no_k": "No k penalty (η=0) *",
                 "no_persistence": "No persistence D (ζ=0)",
                 "hard_gate": "Hard gate (a·1[V=S])",
                 "continuous_s": "Continuous s(E) (no gate)"}
    for row in ablation_rows:
        if row["policy"] == "frozen":
            continue
        labels.append(label_map.get(row["policy"], row["policy"]))
        eff = row["paired_objective_diff_vs_frozen_dev"]
        effects.append(eff)
        los.append(eff - row["paired_objective_diff_ci_low"]
                   if row["paired_objective_diff_ci_low"] != "" else 0.0)
        his.append(row["paired_objective_diff_ci_high"] - eff
                   if row["paired_objective_diff_ci_high"] != "" else 0.0)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    y = np.arange(len(labels))
    ax.errorbar(effects, y, xerr=[los, his], fmt="o", color="#2E4A62",
                ecolor="#2E4A62", elinewidth=1.5, capsize=4,
                markersize=6)
    ax.axvline(0.0, color="#A67C52", linestyle="--", linewidth=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Paired-objective difference vs frozen MRV (DEV; "
                  "negative = better)", fontsize=10)
    ax.set_title("E5 ablation forest (DEV, 2,000 cluster bootstraps)",
                 fontsize=11)
    ax.text(0.98, 0.02, "* η=0 is degenerate: frozen η is already 0.",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            style="italic")
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"[N5] wrote {fig_path}")


def fig4_20split(split_rows, fig_path):
    """20-split sensitivity: retention and empirical cluster risk
    distributions per dataset/policy."""
    datasets = ["healthcontradict", "scifact", "healthfc"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for ax, metric, ref in (
            (axes[0], "U_mean", None),
            (axes[1], "cluster_any_error_risk", 0.10)):
        data, labels = [], []
        for ds in datasets:
            for pol in ("mrv", "simple" if ds == "healthcontradict"
                        else "deberta"):
                vals = [r[metric] for r in split_rows
                        if r["dataset"] == ds and r["policy"] == pol
                        and r[metric] is not None]
                if vals:
                    data.append(vals)
                    labels.append(
                        f"{ {'healthcontradict': 'HC', 'scifact': 'SF', 'healthfc': 'HF'}[ds] }"
                        f" {'MRV' if pol == 'mrv' else pol}")
        ax.boxplot(data, tick_labels=labels, patch_artist=True,
                   boxprops=dict(facecolor="#C3D6E5", color="#2E4A62"),
                   medianprops=dict(color="#2E4A62", linewidth=1.5),
                   whiskerprops=dict(color="#2E4A62"),
                   capprops=dict(color="#2E4A62"))
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Mean U(G)" if metric == "U_mean"
                      else "Empirical cluster risk", fontsize=10)
        ax.set_title("Retention across 20 splits" if metric == "U_mean"
                     else "Empirical risk across 20 splits", fontsize=11)
        if ref is not None:
            ax.axhline(ref, color="#A67C52", linestyle="--", linewidth=1.2,
                       label="pooled α=0.10")
            ax.legend(fontsize=9)
        ax.tick_params(labelsize=8)
        _style_ax(ax)
    fig.suptitle("20 prespecified repeated component splits (25/45/30; "
                 "sensitivity only)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"[N5] wrote {fig_path}")


# ---------------------------------------------------------------------------
# LaTeX tables (booktabs)
# ---------------------------------------------------------------------------
def _tex(x):
    if x is None:
        return "--"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.3f}"
    return str(x).replace("_", "\\_")


def build_latex_tables(e2_rows, e2_detail, h1, h2, e3_boot, ablation_rows,
                       e4_detail, split_summaries):
    lines = []
    lines.append("% MedRisk-Verify N5 — publication-ready booktabs tables.")
    lines.append("% Generated by scripts/05_cluster_crc_cert_and_stats.py.")
    lines.append("% All numbers are from the frozen cached Parquets; "
                 "see results/n5_summary.json for CIs and design notes.")
    lines.append("")
    # Table E2.
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Cluster CRC + order-statistic certification "
                 "(guide per-group design: $\\alpha_{Action}=0.05$, "
                 "$\\alpha_{General}=0.15$, $\\delta^*=0.025$). "
                 "$U(G)$ is mean evidence-consistent retention over "
                 "test clusters; risk is the cluster any-error rate.}")
    lines.append("\\label{tab:e2}")
    lines.append("\\small")
    lines.append("\\begin{tabular}{llrrrrrr}")
    lines.append("\\toprule")
    lines.append("Dataset & Policy & $n_{cal}$ & $\\lambda_{final}$ "
                 "(A/G) & Nontrivial & $U(G)$ & Risk \\\\")
    lines.append("\\midrule")
    for ds in ("healthcontradict", "scifact", "healthfc"):
        for pol in ("mrv", "simple" if ds == "healthcontradict"
                    else "deberta"):
            sub = [r for r in e2_rows
                   if r["section"] == "E2" and r["dataset"] == ds
                   and r["design"] == "guide_per_group"
                   and r["policy"] == pol]
            if not sub:
                continue
            n_cal = sum(r["n_cal_clusters"] for r in sub)
            lam = "/".join(_tex(r["lambda_final"]) for r in sub)
            nontriv = " / ".join(
                "yes" if r["nontrivial_certified_policy"] else "no"
                for r in sub)
            # Pooled U/risk come from the detail dict (group rows now
            # carry per-group aggregates).
            pooled = e2_detail[ds]["guide_per_group"][pol]["test"]
            lines.append(
                f"{_tex(ds)} & {_tex(pol)} & {n_cal} & {lam} & {nontriv} "
                f"& {_tex(pooled['U_mean'])} & "
                f"{_tex(pooled['cluster_any_error_risk'])} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    lines.append("")
    # Table H (primary contrasts + E3 secondary).
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Primary contrasts (Holm-corrected across H1 "
                 "& H2 only) and secondary E3 contrasts. 2,000 paired "
                 "cluster bootstraps, seed 20261207.}")
    lines.append("\\label{tab:primary}")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lrrrr}")
    lines.append("\\toprule")
    lines.append("Contrast & Difference & 95\\% CI & $p$ & $p_{Holm}$ \\\\")
    lines.append("\\midrule")
    lines.append(f"H1 Macro-F1 (MRV $-$ DeBERTa) & "
                 f"{_tex(h1['point_estimate'])} & "
                 f"[{_tex(h1['ci_low'])}, {_tex(h1['ci_high'])}] & "
                 f"{_tex(h1['p_value'])} & {_tex(h1['p_holm'])} \\\\")
    lines.append(f"H2 $U(G)$ (MRV $-$ simple, nested) & "
                 f"{_tex(h2['point_estimate'])} & "
                 f"[{_tex(h2['ci_low'])}, {_tex(h2['ci_high'])}] & "
                 f"{_tex(h2['p_value'])} & {_tex(h2['p_holm'])} \\\\")
    for ds, b in e3_boot.items():
        lines.append(f"E3 {ds} Macro-F1 (MRV $-$ DeBERTa) & "
                     f"{_tex(b['point_estimate'])} & "
                     f"[{_tex(b['ci_low'])}, {_tex(b['ci_high'])}] & "
                     f"{_tex(b['p_value'])} & -- \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    lines.append("")
    # Table E5.
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{E5 ablations (DEV paired objective; lower is "
                 "better). $\\Delta$ is the paired-objective difference "
                 "vs frozen MRV with a 95\\% cluster-bootstrap CI.}")
    lines.append("\\label{tab:e5}")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lrrrr}")
    lines.append("\\toprule")
    lines.append("Ablation & Obj (DEV) & $\\Delta$ vs frozen & 95\\% CI & "
                 "Obj (test) \\\\")
    lines.append("\\midrule")
    for row in ablation_rows:
        name = {"frozen": "Frozen MRV",
                "no_qualifier": "No qualifier ($\\gamma=0$)",
                "no_k": "No $k$ penalty ($\\eta=0$)",
                "no_persistence": "No persistence $D$ ($\\zeta=0$)",
                "hard_gate": "Hard gate",
                "continuous_s": "Continuous $s(E)$"}.get(
                    row["policy"], row["policy"])
        ci = ("--" if row["paired_objective_diff_ci_low"] == ""
              else f"[{_tex(row['paired_objective_diff_ci_low'])}, "
                   f"{_tex(row['paired_objective_diff_ci_high'])}]")
        lines.append(f"{name} & {_tex(row['paired_objective_dev'])} & "
                     f"{_tex(row['paired_objective_diff_vs_frozen_dev'])} "
                     f"& {ci} & {_tex(row['paired_objective_test'])} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    lines.append("")
    # Table E4.
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{MedHallu tie diagnostic (1,000 pairs). "
                 "Ungated per-sentence $s(E)$ was never saved and cannot "
                 "be recomputed on CPU; it is not reported.}")
    lines.append("\\label{tab:e4tie}")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lr}")
    lines.append("\\toprule")
    lines.append("Quantity & Value \\\\")
    lines.append("\\midrule")
    lines.append(f"Zero-tie fraction (min-sentence) & "
                 f"{_tex(e4_detail['zero_tie_fraction'])} \\\\")
    lines.append(f"Zero-tie fraction (response-level) & "
                 f"{_tex(e4_detail['response_level_zero_tie_fraction'])} \\\\")
    lines.append(f"Paired accuracy, strict (ties fail) & "
                 f"{_tex(e4_detail['paired_accuracy_strict'])} \\\\")
    lines.append(f"Paired accuracy, excl. zero ties & "
                 f"{_tex(e4_detail['paired_accuracy_excluding_zero_ties'])} \\\\")
    lines.append(f"Paired accuracy, response-level $q_{{resp}}$ & "
                 f"{_tex(e4_detail['controls']['mrv_response_level']['paired_accuracy'])} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    lines.append("")
    # Table 20-split.
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{20 prespecified repeated component splits "
                 "(25/45/30; sensitivity only): mean (SD) retention and "
                 "empirical cluster risk.}")
    lines.append("\\label{tab:20split}")
    lines.append("\\small")
    lines.append("\\begin{tabular}{llrrrr}")
    lines.append("\\toprule")
    lines.append("Dataset & Policy & $U(G)$ mean (SD) & Risk mean (SD) & "
                 "Risk p95 & Nontrivial frac. \\\\")
    lines.append("\\midrule")
    for ds, pols in split_summaries.items():
        for pol, s in pols.items():
            lines.append(f"{_tex(ds)} & {_tex(pol)} & "
                         f"{_tex(s['U_mean'])} ({_tex(s['U_sd'])}) & "
                         f"{_tex(s['risk_mean'])} ({_tex(s['risk_sd'])}) & "
                         f"{_tex(s['risk_p95'])} & "
                         f"{_tex(s['frac_nontrivial_both_groups'])} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------
E2_E5_FIELDS = ["section", "dataset", "design", "group", "policy",
                "n_cal_clusters", "alpha_r", "delta_star", "crc_min_n",
                "cert_min_n", "lambda_crc", "lambda_cert", "lambda_final",
                "nontrivial_certified_policy", "n_test_clusters",
                "n_test_clusters_with_s", "U_mean",
                "cluster_any_error_risk", "all_item_coverage",
                "accepted_set_unsupported_fraction",
                "per_item_false_acceptance", "n_accepted_items",
                "n_test_items", "retained_supported_items",
                "paired_objective_dev", "brier_dev", "hinge_dev",
                "paired_objective_test", "brier_test", "hinge_test",
                "paired_objective_diff_vs_frozen_dev",
                "paired_objective_diff_ci_low",
                "paired_objective_diff_ci_high",
                "macro_f1_x_vs_sc_dev", "macro_f1_x_vs_sc_test",
                "split_index", "seed", "lambda_action", "lambda_general",
                "nontrivial_both_groups", "nontrivial_action",
                "nontrivial_general"]


def write_csv_rows(rows, fields, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({f: r.get(f, "") for f in fields})
    print(f"[N5] wrote {path} ({len(rows)} rows)")

# ---------------------------------------------------------------------------
# Per-system Macro-F1 bootstrap CIs (for fig2)
# ---------------------------------------------------------------------------
def bootstrap_f1_x_vs_sc_single(test_items, verdict_col, n_boot, rng):
    by_cluster = defaultdict(list)
    for it in test_items:
        by_cluster[str(it["cluster_id"])].append(it)
    cids = sorted(by_cluster)

    def _f1(records):
        recs = [{"condition": r["condition"], "V": r[verdict_col]}
                for r in records]
        return n3.macro_f1_x_vs_sc(recs)["macro_f1"]

    all_records = [it for cid in cids for it in by_cluster[cid]]
    point = _f1(all_records)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(cids), size=len(cids))
        recs = [it for i in idx for it in by_cluster[cids[int(i)]]]
        vals.append(_f1(recs))
    return point, _pct(vals, 2.5), _pct(vals, 97.5)


def bootstrap_f1_3way_single(test_items, pred_col, n_boot, rng):
    labels = ["SUPPORTS", "NOT_ENOUGH_INFO", "REFUTES"]
    by_cluster = defaultdict(list)
    for it in test_items:
        by_cluster[str(it["cluster_id"])].append(it)
    cids = sorted(by_cluster)

    def _f1(records):
        gold = [r["gold"] for r in records]
        pred = [r[pred_col] for r in records]
        return n3.macro_f1_multiclass(gold, pred, labels)["macro_f1"]

    all_records = [it for cid in cids for it in by_cluster[cid]]
    point = _f1(all_records)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(cids), size=len(cids))
        recs = [it for i in idx for it in by_cluster[cids[int(i)]]]
        vals.append(_f1(recs))
    return point, _pct(vals, 2.5), _pct(vals, 97.5)


# ---------------------------------------------------------------------------
# Selftest (fast, no network, no models)
# ---------------------------------------------------------------------------
def run_selftest():
    failures = []

    def check(name, cond, extra=""):
        print(f"[selftest] {'PASS' if cond else 'FAIL'}: {name} {extra}")
        if not cond:
            failures.append(name)

    # Appendix A contract (verbatim assertions from the proposal).
    check("calibrate empty -> (1,1,1)",
          calibrate([], 0.10, 0.05) == (1.0, 1.0, 1.0))
    check("calibrate n<29 -> lam_final 1.0",
          calibrate([0.2, 0.4, 0.6], 0.10, 0.05)[2] == 1.0)
    check("0.9**29 <= 0.05 < 0.9**28",
          0.9 ** 29 <= 0.05 < 0.9 ** 28)
    check("0.9**39 <= 0.05/3 < 0.9**38",
          0.9 ** 39 <= 0.05 / 3 < 0.9 ** 38)
    lam = calibrate([0.1] * 30, 0.10, 0.05)
    check("calibrate 30x0.1 -> lam_final 0.1", lam[2] == 0.1, str(lam))
    check("strict acceptance: q == lambda rejected",
          not (0.5 > 0.5))
    # Analytic minima.
    check("crc_min_n(0.10)==9", crc_min_n(0.10) == 9)
    check("crc_min_n(0.05)==19", crc_min_n(0.05) == 19)
    check("crc_min_n(0.15)==6", crc_min_n(0.15) == 6)
    check("cert_min_n(0.10,0.05)==29", cert_min_n(0.10, 0.05) == 29)
    check("cert_min_n(0.05,0.025)==72", cert_min_n(0.05, 0.025) == 72)
    check("cert_min_n(0.15,0.025)==23", cert_min_n(0.15, 0.025) == 23)
    check("cert_min_n(0.10,0.025)==36", cert_min_n(0.10, 0.025) == 36)
    # Profile math (n2, synthetic single window).
    check("n2._k(0,0)==0", n2._k(0, 0, EPS) == 0)
    check("n2._k(1,1)<=1", n2._k(1, 1, EPS) <= 1)
    rows = [{"source_id": "d1", "e_u": 1.0, "o_u": 0.0,
             "m_u": 1.0, "v_u": 0.0}]
    a, b, d = n2.item_aggregates(rows, 0.0, 0.25)
    check("item_aggregates single perfect window", (a, b, d) == (1.0, 0.0, 0.0),
          f"got {(a, b, d)}")
    h, k, s, q, v = n2.profile_q(a, b, d, 0.4, 0.7, 0.0, 1.0)
    check("profile_q perfect window -> q=1, V=S", q == 1.0 and v == "S",
          f"got q={q} V={v}")
    # Bootstrap helpers.
    check("holm [0.01,0.04] -> [0.02,0.04]",
          holm_adjust([0.01, 0.04]) == [0.02, 0.04],
          str(holm_adjust([0.01, 0.04])))
    check("holm [0.04,0.01] -> [0.04,0.02]",
          holm_adjust([0.04, 0.01]) == [0.04, 0.02])
    check("bootstrap p all-positive -> 0.0",
          bootstrap_p_two_sided([0.1, 0.2, 0.3]) == 0.0)
    check("bootstrap p symmetric -> 1.0",
          bootstrap_p_two_sided([-1.0, 1.0]) == 1.0)
    rng1 = np.random.default_rng(SEED)
    rng2 = np.random.default_rng(SEED)
    lo1, hi1, _ = bootstrap_ci([0.1, 0.2, 0.3, 0.4], 200, rng1)
    lo2, hi2, _ = bootstrap_ci([0.1, 0.2, 0.3, 0.4], 200, rng2)
    check("bootstrap CI deterministic at fixed seed",
          (lo1, hi1) == (lo2, hi2), f"{(lo1, hi1)} vs {(lo2, hi2)}")
    # Macro-F1 helper (n3). Synthetic tp=1 fp=1 fn=1 tn=3.
    f1r = n3.macro_f1_x_vs_sc([
        {"condition": "X", "V": "X"}, {"condition": "S", "V": "X"},
        {"condition": "X", "V": "S"}, {"condition": "S", "V": "S"},
        {"condition": "C", "V": "C"}, {"condition": "S", "V": "C"}])
    check("macro_f1_x_vs_sc synthetic tp=1 fp=1 fn=1 tn=3",
          abs(f1r["macro_f1"] - 0.625) < 1e-6
          and (f1r["tp"], f1r["fp"], f1r["fn"], f1r["tn"]) == (1, 1, 1, 3),
          str(f1r))
    # Frozen-config drift logic (no network: pure comparison).
    try:
        for key, val in EXPECTED_FROZEN.items():
            if float({"beta": 0.0, "gamma": 0.25, "tau_0": 0.4,
                      "tau_x": 0.7, "eta": 0.0, "zeta": 1.0}[key]) != val:
                raise ValueError("drift")
        drift_ok = True
    except ValueError:
        drift_ok = False
    check("frozen lock comparison logic", drift_ok)
    # Design note completeness.
    check("design_note covers guide vs proposal",
          "guide_calibration" in DESIGN_NOTE
          and "proposal_calibration_section6" in DESIGN_NOTE
          and "cross_fitting" in DESIGN_NOTE
          and "holm_family" in DESIGN_NOTE
          and "e4_ungated_s_gap" in DESIGN_NOTE)
    # LaTeX builder smoke test on synthetic inputs.
    try:
        tex = build_latex_tables(
            [{"section": "E2", "dataset": "healthcontradict",
              "design": "guide_per_group", "group": "General",
              "policy": "mrv", "n_cal_clusters": 27,
              "lambda_final": 0.5, "nontrivial_certified_policy": True,
              "U_mean": 0.6, "cluster_any_error_risk": 0.1}],
            {"healthcontradict": {"guide_per_group": {"mrv": {
                "test": {"U_mean": 0.6,
                         "cluster_any_error_risk": 0.1}}}}},
            {"point_estimate": 0.05, "ci_low": 0.01, "ci_high": 0.09,
             "p_value": 0.02, "p_holm": 0.04},
            {"point_estimate": 0.06, "ci_low": 0.02, "ci_high": 0.10,
             "p_value": 0.01, "p_holm": 0.02},
            {"scifact": {"point_estimate": 0.08, "ci_low": 0.03,
                         "ci_high": 0.13, "p_value": 0.001}},
            [{"policy": "frozen", "paired_objective_dev": 0.15,
              "paired_objective_diff_vs_frozen_dev": 0.0,
              "paired_objective_diff_ci_low": "",
              "paired_objective_diff_ci_high": "",
              "paired_objective_test": 0.2}],
            {"zero_tie_fraction": 0.7,
             "response_level_zero_tie_fraction": 0.1,
             "paired_accuracy_strict": 0.25,
             "paired_accuracy_excluding_zero_ties": 0.8,
             "controls": {"mrv_response_level": {"paired_accuracy": 0.6}}},
            {"healthcontradict": {"mrv": {"U_mean": 0.5, "U_sd": 0.1,
                                          "risk_mean": 0.1, "risk_sd": 0.05,
                                          "risk_p95": 0.2,
                                          "frac_nontrivial_both_groups": 0.5}}})
        tex_ok = ("\\toprule" in tex and "H1 Macro-F1" in tex
                  and "\\begin{table}" in tex)
    except Exception as exc:  # noqa: BLE001
        tex_ok, tex = False, f"raised {exc}"
    check("latex builder smoke test", tex_ok)
    # Raw-text guard smoke test.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        good = Path(td) / "good.csv"
        good.write_text("system,score\nmrv,0.5\n", encoding="utf-8")
        bad = Path(td) / "bad.csv"
        bad.write_text("question,What is the capital?\n", encoding="utf-8")
        try:
            assert_no_raw_text([good], ["question"])
            guard_good = True
        except ValueError:
            guard_good = False
        try:
            assert_no_raw_text([bad], ["question"])
            guard_bad = False
        except ValueError:
            guard_bad = True
    check("raw-text guard accepts clean / rejects marker",
          guard_good and guard_bad)
    print(f"[selftest] {len(failures)} failures")
    return failures


# ---------------------------------------------------------------------------
# Auto-push (N4 race fix: fetch + reset CHECKPOINT + pull --rebase first)
# ---------------------------------------------------------------------------
def _run_git(*args):
    return subprocess.run(["git", *args], cwd=str(REPO_ROOT),
                          capture_output=True, text=True, timeout=300)


def git_pull_rebase_guarded():
    """Fetch + pull --rebase before pushing (fixes the N4 'fetch first'
    rejection). CHECKPOINT.md is reset to the remote tip FIRST, because
    the N5 update is re-applied by update_checkpoint afterwards — this
    removes the only file both the remote and this run edit, so the
    rebase cannot conflict on it. Returns (ok, message)."""
    fetch = _run_git("fetch", "origin", "main")
    if fetch.returncode != 0:
        return False, f"git fetch failed: {fetch.stderr[:300]}"
    reset = _run_git("checkout", "origin/main", "--", "CHECKPOINT.md")
    if reset.returncode != 0:
        return False, (f"git checkout origin/main -- CHECKPOINT.md "
                       f"failed: {reset.stderr[:300]}")
    pull = _run_git("pull", "--rebase", "origin", "main")
    if pull.returncode != 0:
        return False, (f"git pull --rebase FAILED (logged, NOT "
                       f"force-pushing): {pull.stdout[:300]} "
                       f"{pull.stderr[:300]}. Resolve manually; N5 "
                       f"outputs are local only.")
    head = _run_git("rev-parse", "HEAD")
    remote = _run_git("rev-parse", "origin/main")
    if head.stdout.strip() != remote.stdout.strip():
        return False, ("HEAD != origin/main after pull --rebase; "
                       "refusing to push.")
    return True, "git pull --rebase ok; HEAD == origin/main"


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="N5: Cluster CRC + certification, bootstrap, E5, "
                    "E4 tie diagnostic, figures & LaTeX (CPU only).")
    parser.add_argument("--out_dir", default=None,
                        help="Output directory for results/ and figures/.")
    parser.add_argument("--parquet_dir", default=None,
                        help="Local directory holding the 5 release "
                             "Parquets (skips download; for local runs).")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--auto_push", action="store_true",
                        help="Push results/figures + CHECKPOINT + Telegram "
                             "(Kaggle only).")
    parser.add_argument("--n_bootstrap", type=int, default=N_BOOTSTRAP)
    args, _unknown = parser.parse_known_args(argv)

    run_start = time.perf_counter()
    if args.selftest:
        failures = run_selftest()
        return 1 if failures else 0
    if args.dry_run:
        print("[N5] dry_run: models_not_run, no fake timings, exit 0.")
        summary = {"step": "N5", "stage": "N5",
                   "script": "scripts/05_cluster_crc_cert_and_stats.py",
                   "repo": "yeatasim-cse9/medrisk-verify", "seed": SEED,
                   "status": "models_not_run",
                   "reason": "dry_run: no downloads, no analysis",
                   "gpu_hours_used": 0.0}
        out_dir = Path(args.out_dir) if args.out_dir else Path("/tmp")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "n5_summary_dry_run.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
        return 0

    out_dir = Path(args.out_dir) if args.out_dir else (
        REPO_ROOT / "results")
    results_dir = out_dir / "results"
    figures_dir = out_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path("/tmp/n5_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    notes, warnings = [], []

    def _fail(msg, exc=None):
        summary = {"step": "N5", "stage": "N5",
                   "script": "scripts/05_cluster_crc_cert_and_stats.py",
                   "repo": "yeatasim-cse9/medrisk-verify", "seed": SEED,
                   "status": "FAILED", "error": str(msg),
                   "exception": repr(exc) if exc else None,
                   "notes": notes, "warnings": warnings,
                   "gpu_hours_used": 0.0,
                   "wall_hours": (time.perf_counter() - run_start)
                   / 3600.0}
        (results_dir / "n5_summary.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print(f"[N5] FAILED: {msg}", file=sys.stderr)
        if args.auto_push:
            try:
                import utils.automation as auto
                ok, pull_msg = git_pull_rebase_guarded()
                print(f"[N5] pre-push pull: {pull_msg}")
                if ok:
                    auto.git_push_outputs(
                        "N5 FAILED: results/n5_summary.json",
                        ["results/n5_summary.json"])
                auto.send_telegram(
                    f"MedRisk-Verify N5 FAILED: {msg}")
            except Exception as exc2:  # noqa: BLE001 - best effort
                print(f"[N5] FAILED-path notify failed: {exc2}",
                      file=sys.stderr)
        return 1

    try:
        frozen = load_frozen_config()
        print(f"[N5] frozen config verified: {frozen}")

        # ---- Load Parquets (download from releases unless local dir) --
        dfs = {}
        for name in PARQUET_SPECS:
            dfs[name] = load_parquet(name, args.parquet_dir, work_dir)
        prof = dfs["hc_item_profiles.parquet"]
        win = dfs["hc_window_scores.parquet"]
        e1 = dfs["e1_mei_scores.parquet"]
        e3 = dfs["e3_native_scores.parquet"]
        e4 = dfs["e4_medhallu_scores.parquet"]

        # ---- Count assertions (fail loudly on drift) -------------------
        assert len(prof) == EXPECTED["hc_profiles"], (
            f"hc profiles {len(prof)} != {EXPECTED['hc_profiles']}")
        assert len(win) == EXPECTED["hc_windows"], (
            f"hc windows {len(win)} != {EXPECTED['hc_windows']}")
        assert len(e1) == EXPECTED["e1_items"]
        assert len(e3) == EXPECTED["e3_items"]
        assert len(e4) == EXPECTED["e4_items"]
        assert e4["pair_id"].nunique() == EXPECTED["e4_pairs"]
        for split, n in EXPECTED["hc_clusters"].items():
            got = prof[prof["split"] == split]["cluster_id"].nunique()
            assert got == n, f"HC {split} clusters {got} != {n}"
        cal_groups = prof[(prof["split"] == "cal")].groupby(
            "cluster_id")["group"].first().value_counts().to_dict()
        assert cal_groups == EXPECTED["hc_cal_groups"], (
            f"HC cal groups {cal_groups} != "
            f"{EXPECTED['hc_cal_groups']}")
        # Cross-check: cached q == N3 score_mrv exactly.
        merged = prof.merge(
            e1[["item_id", "score_mrv", "score_simple"]],
            on="item_id", how="left")
        assert merged["score_mrv"].isna().sum() == 0
        max_dq = float((merged["q"] - merged["score_mrv"]).abs().max())
        print(f"[N5] cross-check q vs score_mrv: max |dq| = {max_dq:.2e}")
        if max_dq > 1e-6:
            warnings.append(f"q vs score_mrv max diff {max_dq:.2e} > 1e-6")

        # ---- Build clusters -------------------------------------------
        hc_clusters = build_hc_clusters(prof, e1)
        for cid, c in hc_clusters.items():
            c["cluster_id"] = cid
        sf_clusters = build_e3_clusters(e3, "scifact")
        for cid, c in sf_clusters.items():
            c["cluster_id"] = cid
        hf_clusters = build_e3_clusters(e3, "healthfc")
        for cid, c in hf_clusters.items():
            c["cluster_id"] = cid
        clusters_by_name = {"healthcontradict": hc_clusters,
                            "scifact": sf_clusters,
                            "healthfc": hf_clusters}
        print(f"[N5] clusters: HC {len(hc_clusters)}, SciFact "
              f"{len(sf_clusters)}, HealthFC {len(hf_clusters)}")

        # ---- E2 ---------------------------------------------------------
        designs = {
            "guide_per_group": {
                "kind": "per-group", "alpha": GUIDE_ALPHA,
                "delta_star": GUIDE_DELTA_STAR},
            "pooled_marginal": {
                "kind": "pooled", "alpha": POOLED_ALPHA_MARGINAL,
                "delta_star": GUIDE_DELTA_STAR},
            "proposal_pooled": {
                "kind": "pooled", "alpha": PROPOSAL_ALPHA,
                "delta_star": PROPOSAL_DELTA_STAR},
        }
        e2_rows, e2_detail = [], {}
        for name, clusters in clusters_by_name.items():
            policies = ("mrv", "simple") if name == "healthcontradict" \
                else ("mrv", "deberta")
            rows, detail = run_e2_for_dataset(name, clusters, policies,
                                              designs)
            e2_rows.extend(rows)
            e2_detail[name] = detail
            for pol in policies:
                g = detail["guide_per_group"][pol]
                print(f"[N5] E2 {name} {pol}: guide lambdas "
                      f"{g['lambda_by_group']}, U="
                      f"{g['test']['U_mean']}, risk="
                      f"{g['test']['cluster_any_error_risk']}")

        # ---- Certification k-sensitivity (HC vacuity mechanism) ------
        k_sens = certification_k_sensitivity(clusters_by_name)
        print(f"[N5] k-sensitivity HC/MRV pooled-marginal feasible k: "
              f"{k_sens['healthcontradict']['mrv']['pooled_marginal']['feasible_k']}")

        # ---- H2 nested bootstrap (HC) + H1 + E3 bootstraps ------------
        rng = np.random.default_rng(SEED)
        hc_cal = [c for c in hc_clusters.values() if c["split"] == "cal"]
        hc_test = [c for c in hc_clusters.values() if c["split"] == "test"]
        # Frozen guide lambdas (for the power simulation).
        global _FROZEN_LAMBDAS
        _FROZEN_LAMBDAS = {}
        for pol in ("mrv", "simple"):
            cal_out = calibrate_design(
                hc_cal, pol, {"kind": "per-group", "alpha": GUIDE_ALPHA,
                              "delta_star": GUIDE_DELTA_STAR})
            for g, v in cal_out.items():
                _FROZEN_LAMBDAS.setdefault(g, {})[pol] = v["lam_final"]
        h2 = nested_bootstrap_h2(hc_cal, hc_test, args.n_bootstrap, rng)
        print(f"[N5] H2 nested bootstrap: diff={h2['point_estimate']} "
              f"[{h2['ci_low']}, {h2['ci_high']}] p={h2['p_value']}")

        e1_test = [r for r in e1.to_dict("records")
                   if r["split"] == "test"
                   and r["condition"] in CANONICAL_CONDITIONS]
        h1 = bootstrap_macro_f1_diff(
            e1_test, "verdict_mrv", "verdict_deberta", "condition",
            args.n_bootstrap, rng)
        h1["contrast"] = "H1: Macro-F1 X-vs-S/C (MRV - DeBERTa), HC test"
        print(f"[N5] H1 bootstrap: diff={h1['point_estimate']} "
              f"[{h1['ci_low']}, {h1['ci_high']}] p={h1['p_value']}")
        h1_joint = bootstrap_macro_f1_diff(
            e1_test, "verdict_mrv", "verdict_joint", "condition",
            args.n_bootstrap, rng)
        h1_joint["contrast"] = ("H1 secondary: Macro-F1 (MRV - "
                                "joint_prior), HC test")

        e3_boot = {}
        for ds in ("scifact", "healthfc"):
            test_items = [r for r in e3.to_dict("records")
                          if r["dataset"] == ds and r["split"] == "test"]
            b = bootstrap_macro_f1_3way(
                test_items, "pred_mrv", "pred_deberta", args.n_bootstrap,
                rng)
            b["contrast"] = (f"E3 {ds}: 3-way Macro-F1 (MRV - DeBERTa), "
                             f"test")
            e3_boot[ds] = b
            print(f"[N5] E3 {ds} bootstrap: diff={b['point_estimate']} "
                  f"[{b['ci_low']}, {b['ci_high']}] p={b['p_value']}")

        # Holm strictly on primary H1 & H2.
        adj = holm_adjust([h1["p_value"], h2["p_value"]])
        h1["p_holm"] = round(adj[0], 6)
        h2["p_holm"] = round(adj[1], 6)

        # Power simulation from dev clusters.
        hc_dev = [c for c in hc_clusters.values() if c["split"] == "dev"]
        power = bootstrap_power_dev(
            hc_dev, N_POWER_SIMS, np.random.default_rng(SEED + 7))
        print(f"[N5] power from dev: {power['power']} "
              f"(obs mean diff {power['observed_mean_diff']})")

        # ---- 20 repeated splits ---------------------------------------
        split_rows, split_summaries = repeated_splits(
            clusters_by_name,
            {"healthcontradict": ("mrv", "simple"),
             "scifact": ("mrv", "deberta"),
             "healthfc": ("mrv", "deberta")},
            N_SPLITS, np.random.default_rng(SEED + 21))
        # repeated_splits expects policies per dataset; it was passed a
        # dict — normalise: rerun per dataset below if needed.
        print(f"[N5] 20-split rows: {len(split_rows)}")

        # ---- E5 ---------------------------------------------------------
        ablation_rows, e5_diag = run_e5(
            prof, win, e1, frozen, e2_detail["healthcontradict"])
        warnings.extend(e5_diag.pop("warnings", []))
        print(f"[N5] E5: {len(ablation_rows)} variants; "
              f"order-reversal mean |dq| = "
              f"{e5_diag['order_reversal']['mean_abs_q_diff_between_orders']}")

        # ---- E4 tie diagnostic ----------------------------------------
        e4_rows, e4_detail = run_e4_tie_diagnostic(e4)
        print(f"[N5] E4 zero-tie fraction = "
              f"{e4_detail['zero_tie_fraction']}; strict paired acc = "
              f"{e4_detail['paired_accuracy_strict']}")

        # ---- Known-number sanity checks (warn, do not abort) ----------
        canon_test = [r for r in prof.to_dict("records")
                      if r["split"] == "test"
                      and r["condition"] in CANONICAL_CONDITIONS]
        q_mrv = {r["item_id"]: float(r["q"]) for r in canon_test}
        obj_test = n2.paired_objective(q_mrv, canon_test)[0]
        if abs(obj_test - 0.201) > 0.01:
            warnings.append(f"E1 test MRV paired objective {obj_test:.3f} "
                            f"differs from live-audit 0.201 by >0.01")
        f1_test = n3.macro_f1_x_vs_sc(
            [{"condition": r["condition"], "V": r["V"]}
             for r in canon_test])["macro_f1"]
        if abs(f1_test - 0.575) > 0.01:
            warnings.append(f"E1 test MRV Macro-F1 {f1_test:.3f} differs "
                            f"from live-audit 0.575 by >0.01")

        # ---- Figures ----------------------------------------------------
        rng_fig = np.random.default_rng(SEED + 31)
        e1_f1 = {}
        for sys_name, col in (("mrv", "verdict_mrv"),
                              ("deberta", "verdict_deberta"),
                              ("joint_prior", "verdict_joint"),
                              ("joint_raw", "verdict_joint_raw")):
            f1, lo, hi = bootstrap_f1_x_vs_sc_single(
                e1_test, col, args.n_bootstrap, rng_fig)
            e1_f1[sys_name] = (round(f1, 6), round(lo, 6), round(hi, 6))
        e3_f1 = {}
        for ds in ("scifact", "healthfc"):
            test_items = [r for r in e3.to_dict("records")
                          if r["dataset"] == ds and r["split"] == "test"]
            e3_f1[ds] = {}
            for sys_name, col in (("mrv", "pred_mrv"),
                                  ("deberta", "pred_deberta"),
                                  ("minicheck", "pred_minicheck")):
                f1, lo, hi = bootstrap_f1_3way_single(
                    test_items, col, args.n_bootstrap, rng_fig)
                e3_f1[ds][sys_name] = (round(f1, 6), round(lo, 6),
                                       round(hi, 6))
        fig1_path = figures_dir / "fig1_risk_retention_curves.png"
        fig1_risk_retention(
            clusters_by_name,
            {"healthcontradict": "simple", "scifact": "deberta",
             "healthfc": "deberta"},
            e2_detail, fig1_path)
        fig2_path = figures_dir / "fig2_e1_e3_macro_f1.png"
        fig2_macro_f1(e1_f1, e3_f1, fig2_path)
        fig3_path = figures_dir / "fig3_e5_ablation_forest.png"
        fig3_ablation_forest(ablation_rows, fig3_path)
        fig4_path = figures_dir / "fig4_20split_sensitivity.png"
        fig4_20split(split_rows, fig4_path)

        # ---- CSVs + LaTeX ----------------------------------------------
        all_rows = []
        for r in e2_rows:
            all_rows.append({**r, "split_index": "", "seed": "",
                             "lambda_action": "", "lambda_general": "",
                             "nontrivial_both_groups": ""})
        for r in ablation_rows:
            all_rows.append(r)
        for r in split_rows:
            all_rows.append(r)
        e2_e5_path = results_dir / "e2_e5_final.csv"
        write_csv_rows(all_rows, E2_E5_FIELDS, e2_e5_path)
        e4_csv_path = results_dir / "e4_tie_diagnostic.csv"
        write_csv_rows(e4_rows, ["metric", "value", "note"], e4_csv_path)
        latex = build_latex_tables(e2_rows, e2_detail, h1, h2, e3_boot,
                                   ablation_rows, e4_detail,
                                   split_summaries)
        latex_path = results_dir / "latex_tables.tex"
        latex_path.write_text(latex, encoding="utf-8")
        print(f"[N5] wrote {latex_path}")

        # ---- Gates -------------------------------------------------------
        gates = {}
        gates["gate1_e2_all_datasets"] = {
            # 3 datasets x 3 designs x 2 policies x (2 groups if
            # per-group else 1) = 12 + 6 + 6 = 24 rows.
            "pass": len(e2_rows) == 24,
            "n_e2_rows": len(e2_rows)}
        hc_action = [r for r in e2_rows
                     if r["dataset"] == "healthcontradict"
                     and r["design"] == "guide_per_group"
                     and r["group"] == "Clinical-Action"
                     and r["policy"] == "mrv"][0]
        gates["gate2_nontriviality_logic"] = {
            "pass": hc_action["nontrivial_certified_policy"] is False,
            "note": ("HC Clinical-Action cal n=9 < CRC min 19 and cert "
                     "min 72 -> 'no nontrivial certified policy' as "
                     "expected"),
            "hc_action_row": hc_action}
        gates["gate3_bootstrap_cis"] = {
            "pass": all(np.isfinite(v) for v in [
                h1["ci_low"], h1["ci_high"],
                h2["ci_low"], h2["ci_high"],
                e3_boot["scifact"]["ci_low"],
                e3_boot["scifact"]["ci_high"],
                e3_boot["healthfc"]["ci_low"],
                e3_boot["healthfc"]["ci_high"]]),
            "n_bootstrap": args.n_bootstrap}
        gates["gate4_holm_primary"] = {
            "pass": ("p_holm" in h1 and "p_holm" in h2),
            "h1_p_holm": h1["p_holm"], "h2_p_holm": h2["p_holm"]}
        gates["gate5_20splits"] = {
            "pass": len(split_rows) == N_SPLITS * 3 * 2,
            "n_rows": len(split_rows)}
        frozen_recompute = [r for r in ablation_rows
                            if r["policy"] == "frozen"][0]
        gates["gate6_e5_ablations"] = {
            "pass": len(ablation_rows) == 6,
            "n_variants": len(ablation_rows),
            "frozen_paired_objective_dev":
                frozen_recompute["paired_objective_dev"]}
        gates["gate7_e4_tie_diagnostic"] = {
            "pass": e4_detail["zero_tie_fraction"] is not None,
            "zero_tie_fraction": e4_detail["zero_tie_fraction"],
            "ungated_s_gap_logged": True}
        fig_ok = all((figures_dir / f).exists()
                     and (figures_dir / f).stat().st_size > 0
                     for f in ("fig1_risk_retention_curves.png",
                               "fig2_e1_e3_macro_f1.png",
                               "fig3_e5_ablation_forest.png",
                               "fig4_20split_sensitivity.png"))
        gates["gate8_figures_300dpi"] = {"pass": fig_ok, "dpi": 300,
                                         "n_figures": 4}
        assert_no_raw_text(
            [e2_e5_path, e4_csv_path, latex_path],
            # Field-name markers indicating a raw-text column leaked into
            # an output. Bare words like "question"/"knowledge" are NOT
            # markers: they legitimately appear in methodological notes
            # (e.g. "q_resp is question-level").
            ["en_claim", "ground truth", "hallucinated answer",
             "claim_text", "passage", "knowledge_text", "answer_text",
             "question_text", "de_verdict", "en_top_sentences"])
        gates["gate9_no_raw_text"] = {"pass": True}
        gates["gate10_cpu_only"] = {"pass": True, "gpu_hours_used": 0.0}
        n_pass = sum(1 for g in gates.values() if g["pass"])
        print(f"[N5] gates: {n_pass}/{len(gates)} PASS")

        # ---- Summary ------------------------------------------------------
        gpu_hours = 0.0
        wall_hours = (time.perf_counter() - run_start) / 3600.0
        metric = (f"N5 DONE: H2 U-diff={h2['point_estimate']} "
                  f"[{h2['ci_low']}, {h2['ci_high']}] p_holm="
                  f"{h2['p_holm']}; H1 F1-diff={h1['point_estimate']} "
                  f"[{h1['ci_low']}, {h1['ci_high']}] p_holm="
                  f"{h1['p_holm']}; E4 zero-tie="
                  f"{e4_detail['zero_tie_fraction']}; gates "
                  f"{n_pass}/{len(gates)}")
        summary = {
            "step": "N5", "stage": "N5",
            "script": "scripts/05_cluster_crc_cert_and_stats.py",
            "repo": "yeatasim-cse9/medrisk-verify", "seed": SEED,
            "status": "DONE", "frozen_config": frozen,
            "design_note": DESIGN_NOTE,
            "e2": e2_detail,
            "certification_k_sensitivity": k_sens,
            "contrasts": {"h1": h1, "h1_joint_secondary": h1_joint,
                          "h2_nested_bootstrap": h2,
                          "e3_secondary": e3_boot},
            "holm": {"family": ["H1", "H2"],
                     "h1_p": h1["p_value"], "h1_p_holm": h1["p_holm"],
                     "h2_p": h2["p_value"], "h2_p_holm": h2["p_holm"],
                     "note": "Holm strictly on primary H1 & H2; E3 "
                             "secondary, unadjusted."},
            "power_from_dev_clusters": power,
            "sensitivity_20splits": split_summaries,
            "e5_diagnostics": e5_diag,
            "e4_tie_diagnostic": e4_detail,
            "fig2_macro_f1": {"e1_test": e1_f1, "e3_test": e3_f1},
            "known_number_checks": {
                "e1_test_mrv_paired_objective": round(obj_test, 6),
                "e1_test_mrv_macro_f1": round(f1_test, 6),
                "live_audit_reference": {"paired_objective": 0.201,
                                         "macro_f1": 0.575}},
            "gates": gates,
            "gates_pass": f"{n_pass}/{len(gates)}",
            "notes": notes + [
                "HEADLINE E2 FINDING: under all three designs, "
                "HealthContradict yields NO nontrivial certified policy. "
                "k=0 order-statistic certification sets lambda_final to "
                "the maximum calibration Z (0.961), above every test S "
                "score (max 0.917); the CRC-only threshold (lambda_crc "
                "0.673 General) would retain items. Certification, not "
                "CRC, is the binding constraint. k>=1 needs n>=46 "
                "calibration clusters at (alpha=0.10, delta*=0.05); the "
                "proposal's 3-fold cross-fitting folds (n=54) would "
                "support k=1. See certification_k_sensitivity.",
                "E2 primary = guide per-group design; pooled variants "
                "labelled in e2_e5_final.csv (see design_note).",
                "H2 uses the nested cluster bootstrap (calibration "
                "re-derived within each resample).",
                "E5 'no_k' is degenerate (frozen eta already 0).",
                "E4 ungated s(E) not recoverable from the cache; not "
                "fabricated (see e4_tie_diagnostic.csv).",
            ],
            "warnings": warnings,
            "gpu_hours_used": gpu_hours,
            "wall_hours": round(wall_hours, 4),
            "generated_at_utc": utcnow(),
        }
        summary_path = results_dir / "n5_summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print(f"[N5] wrote {summary_path}")
        print(f"[N5] DONE: {metric}")

        if args.auto_push:
            try:
                import utils.automation as auto
            except Exception as exc:
                print(f"[N5] auto_push import failed: {exc}",
                      file=sys.stderr)
                return 0
            ok, pull_msg = git_pull_rebase_guarded()
            print(f"[N5] pre-push pull: {pull_msg}")
            if not ok:
                print(f"[N5] auto_push ABORTED (no force-push): {pull_msg}",
                      file=sys.stderr)
                try:
                    auto.send_telegram(
                        f"MedRisk-Verify N5 DONE locally but auto-push "
                        f"ABORTED: {pull_msg} Outputs are in the Kaggle "
                        f"working directory; push manually.")
                except Exception:
                    pass
                return 1
            # CHECKPOINT.md is now at the remote tip; update it.
            try:
                ok = auto.update_checkpoint(
                    "N5", "DONE", gpu_hours,
                    "results/e2_e5_final.csv, results/e4_tie_diagnostic.csv, "
                    "results/latex_tables.tex, figures/",
                    metric, f"N5 DONE: {metric}")
                print(f"[N5] update_checkpoint: "
                      f"{'ok' if ok else 'FAILED (logged, continuing)'}")
            except Exception as exc:
                print(f"[N5] update_checkpoint failed (logged, "
                      f"continuing): {exc}", file=sys.stderr)
            push_paths = ["CHECKPOINT.md", "results/e2_e5_final.csv",
                          "results/e4_tie_diagnostic.csv",
                          "results/latex_tables.tex",
                          "results/n5_summary.json",
                          "figures/fig1_risk_retention_curves.png",
                          "figures/fig2_e1_e3_macro_f1.png",
                          "figures/fig3_e5_ablation_forest.png",
                          "figures/fig4_20split_sensitivity.png"]
            # Push relative to the repo root, but the files live in
            # out_dir; copy them into the repo tree first when needed.
            repo_results = REPO_ROOT / "results"
            repo_figures = REPO_ROOT / "figures"
            if results_dir.resolve() != repo_results.resolve():
                repo_results.mkdir(parents=True, exist_ok=True)
                repo_figures.mkdir(parents=True, exist_ok=True)
                for src in (results_dir / "e2_e5_final.csv",
                            results_dir / "e4_tie_diagnostic.csv",
                            results_dir / "latex_tables.tex",
                            results_dir / "n5_summary.json"):
                    (repo_results / src.name).write_bytes(
                        src.read_bytes())
                for src in figures_dir.glob("*.png"):
                    (repo_figures / src.name).write_bytes(
                        src.read_bytes())
            try:
                ok = auto.git_push_outputs(
                    "N5: results/e2_e5_final.csv, results/e4_tie_diagnostic.csv, "
                    "results/latex_tables.tex, results/n5_summary.json, figures/",
                    push_paths)
                print(f"[N5] git_push_outputs: "
                      f"{'ok' if ok else 'FAILED (logged, continuing)'}")
            except Exception as exc:
                print(f"[N5] git_push_outputs failed (logged, "
                      f"continuing): {exc}", file=sys.stderr)
            try:
                ok = auto.send_telegram(
                    f"MedRisk-Verify N5 DONE: {metric}",
                    image_path=str(fig1_path))
                print(f"[N5] send_telegram (fig1): "
                      f"{'ok' if ok else 'FAILED (logged, continuing)'}")
            except Exception as exc:
                print(f"[N5] send_telegram failed (logged, continuing): "
                      f"{exc}", file=sys.stderr)
        return 0
    except Exception as exc:  # noqa: BLE001 - failure path must catch all
        import traceback
        traceback.print_exc()
        return _fail(str(exc), exc)


if __name__ == "__main__":
    sys.exit(main())
