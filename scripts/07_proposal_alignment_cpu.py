#!/usr/bin/env python3
"""N7 Sprint 1 -- Proposal Alignment (CPU ONLY, 0 GPU hours).

Closes the four CPU-only gaps between the locked proposal
(proposal/MedRisk_Verify_Final_Proposal.tex, 7 Dec 2026) and the current
result tables, using ONLY the frozen cached Parquets from GitHub Releases
(n2-profile-cache, n3-baselines-cache). No GPU inference, no new model
scores, no historical file is modified.

Gaps addressed:
  1. Primary H2 as specified in Proposal S6.4 / Appendix A: 3-fold
     cross-fitting over the 81 HealthContradict question-clusters
     (n_cal = 54 per fold, alpha = 0.10, delta_star_fold = 0.05 / 3,
     seed 20261207), replacing the single split / withdrawn
     guide_per_group table as the primary E2 design.
  2. Fitted logistic regression baseline (comparator d, Proposal S5.2):
     q(E) = sigmoid(b0 + b1*a + b2*b + b3*k + b4*D), unregularized MLE
     fitted strictly on DEV canonical items (S vs non-S). Reported in E1
     and E2 with leakage-free variants (fold-internal DEV fit;
     out-of-DEV 61-cluster design).
  3. Holm-Bonferroni correction across all three primary contrasts
     (H1, H2, H3a-SciFact) per Proposal S2 / S6.4.
  4. Pre-committed prevalence audits (Proposal S5.1-S5.2) reported
     explicitly at window level and item level, plus the dev X2
     D(E) > 0.1 fraction, each with PASS/FAIL vs the 20% threshold.

Outputs (new files only; nothing historical is overwritten):
  results/n7_crossfit_e2.csv
  results/n7_logistic_e1.csv
  results/n7_proposal_alignment.json
  results/latex_tables_proposal_aligned.tex

Conventions reused verbatim where pinned:
  - calibrate() / binom_cdf() / mandatory unit tests: Proposal Appendix A.
  - bootstrap_p_two_sided(), holm_adjust(), _pct(),
    bootstrap_macro_f1_diff(), bootstrap_macro_f1_3way(),
    CANONICAL_CONDITIONS: scripts/05_cluster_crc_cert_and_stats.py (N5).
  - macro_f1_x_vs_sc(), macro_f1_multiclass():
    scripts/03_baselines_and_native_eval.py (N3).
  - paired_objective(): scripts/02_stance_and_profile_cache.py (N2).
  - Frozen config beta=0, gamma=0.25, tau_0=0.4, tau_x=0.7, eta=0,
    zeta=1: manifests/n2_dev_frozen_config.json (asserted at runtime).

STOP RULE: if a required column is absent from the cached Parquets it is
logged as MISSING_IN_CACHE with the exact schema and the rest continues;
nothing is approximated or fabricated. If the recomputed DEV objectives
for MRV / simple disagree with the frozen manifest by > 1e-4 the script
stops before writing any output.
"""

import argparse
import csv
import functools
import json
import math
import os
import sys
import time
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

SEED = 20261207
ALPHA = 0.10
DELTA_STAR = 0.05
DELTA_FOLD = DELTA_STAR / 3.0
N_BOOTSTRAP = 2000
CANONICAL_CONDITIONS = ("S", "C", "X", "I0")
HINGE_MARGIN = 0.20

# Frozen coefficients (manifests/n2_dev_frozen_config.json; asserted).
EXPECTED_FROZEN = {"beta": 0.0, "gamma": 0.25, "tau_0": 0.4,
                   "tau_x": 0.7, "eta": 0.0, "zeta": 1.0}
# Frozen DEV objectives from the same manifest (consistency anchors).
MANIFEST_DEV_OBJECTIVE = {"mrv": 0.15168033270991763,
                          "simple": 0.23164526505762853}
# N5 reference point estimates (results/n5_summary.json).
N5_REFERENCE = {
    "h1_point_estimate": 0.044129,
    "h1_ci": [-0.057301, 0.148312],
    "h1_p_value": 0.407,
    "h3a_scifact_point_estimate": 0.113803,
    "h3a_scifact_ci": [0.040782, 0.187562],
    "h3a_scifact_p_value": 0.002,
}

RELEASE_DOWNLOAD_BASE = ("https://github.com/yeatasim-cse9/medrisk-verify"
                         "/releases/download")
PARQUETS = {
    "hc_item_profiles": "n2-profile-cache",
    "hc_window_scores": "n2-profile-cache",
    "e1_mei_scores": "n3-baselines-cache",
    "e3_native_scores": "n3-baselines-cache",
}
REQUIRED_COLUMNS = {
    "hc_item_profiles": ["item_id", "cluster_id", "split", "condition",
                         "proposed_answer", "group", "a", "b", "k", "D",
                         "s", "q", "q_simple"],
    "hc_window_scores": ["item_id", "cluster_id", "split", "condition",
                         "source_id", "window_idx", "e_u", "o_u", "n_u",
                         "m_u", "v_u"],
    "e1_mei_scores": ["item_id", "cluster_id", "split", "condition",
                      "score_mrv", "score_simple", "score_deberta",
                      "verdict_mrv", "verdict_deberta"],
    "e3_native_scores": ["item_id", "dataset", "cluster_id", "split",
                         "gold", "pred_mrv", "pred_deberta"],
}


# ---------------------------------------------------------------------------
# Proposal Appendix A -- verbatim
# ---------------------------------------------------------------------------
# Memoized: binom_cdf is a pure function of (j, n, alpha) and the
# nested bootstrap calls calibrate() ~48k times; caching returns
# bit-identical values and keeps calibrate() itself verbatim.
@functools.lru_cache(maxsize=None)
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


def max_feasible_k(n, alpha, delta_star):
    """Largest k with P(Binomial(n, alpha) <= k) <= delta_star, else -1."""
    feasible = [j for j in range(n)
                if binom_cdf(j, n, alpha) <= delta_star]
    return max(feasible) if feasible else -1


# ---------------------------------------------------------------------------
# N5 conventions -- verbatim (scripts/05_cluster_crc_cert_and_stats.py)
# ---------------------------------------------------------------------------
def _pct(vals, q):
    return float(np.percentile(vals, q)) if len(vals) else float("nan")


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
# N3 metric helpers -- verbatim logic (scripts/03_..._eval.py)
# ---------------------------------------------------------------------------
def _f1(tp, fp, fn):
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0


def macro_f1_multiclass(gold, pred, labels):
    """Macro-F1 + per-class F1 over `labels`."""
    per_class = {}
    for lab in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(gold, pred) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(gold, pred) if g == lab and p != lab)
        per_class[lab] = round(_f1(tp, fp, fn), 6)
    macro = round(sum(per_class.values()) / len(labels), 6) if labels else 0.0
    return {"macro_f1": macro, "per_class": per_class,
            "n_items": len(gold)}


def macro_f1_x_vs_sc(records):
    """X vs (S or C) Macro-F1; records have 'condition' and 'V'."""
    tp = fp = fn = tn = 0
    n_gold_x = 0
    for r in records:
        if r["condition"] not in ("S", "C", "X"):
            continue
        gold_x = r["condition"] == "X"
        pred_x = r["V"] == "X"
        n_gold_x += 1 if gold_x else 0
        if gold_x and pred_x:
            tp += 1
        elif pred_x:
            fp += 1
        elif gold_x:
            fn += 1
        else:
            tn += 1
    f1_x = _f1(tp, fp, fn)
    f1_not = _f1(tn, fn, fp)
    return {"macro_f1": round((f1_x + f1_not) / 2, 6),
            "f1_x": round(f1_x, 6), "f1_not_x": round(f1_not, 6),
            "n_items": tp + fp + fn + tn, "n_gold_x": n_gold_x,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def bootstrap_macro_f1_diff(test_items, verdict_col_a, verdict_col_b,
                            gold_key, n_boot, rng):
    """Paired cluster bootstrap of a Macro-F1 difference (N5 verbatim)."""
    by_cluster = defaultdict(list)
    for it in test_items:
        by_cluster[str(it["cluster_id"])].append(it)
    cluster_ids = sorted(by_cluster)

    def _f1_of(records, verdict_col):
        recs = [{"condition": r[gold_key], "V": r[verdict_col]}
                for r in records]
        return macro_f1_x_vs_sc(recs)["macro_f1"]

    all_records = [it for cid in cluster_ids for it in by_cluster[cid]]
    f1_a = _f1_of(all_records, verdict_col_a)
    f1_b = _f1_of(all_records, verdict_col_b)
    diffs, f1s_a, f1s_b = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(cluster_ids), size=len(cluster_ids))
        recs = [it for i in idx for it in by_cluster[cluster_ids[int(i)]]]
        fa = _f1_of(recs, verdict_col_a)
        fb = _f1_of(recs, verdict_col_b)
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
    """Paired cluster bootstrap of a 3-way Macro-F1 difference (N5)."""
    labels = ["SUPPORTS", "NOT_ENOUGH_INFO", "REFUTES"]
    by_cluster = defaultdict(list)
    for it in test_items:
        by_cluster[str(it["cluster_id"])].append(it)
    cluster_ids = sorted(by_cluster)

    def _f1_of(records, pred_col):
        gold = [r["gold"] for r in records]
        pred = [r[pred_col] for r in records]
        return macro_f1_multiclass(gold, pred, labels)["macro_f1"]

    all_records = [it for cid in cluster_ids for it in by_cluster[cid]]
    f1_a = _f1_of(all_records, pred_col_a)
    f1_b = _f1_of(all_records, pred_col_b)
    diffs, f1s_a, f1s_b = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(cluster_ids), size=len(cluster_ids))
        recs = [it for i in idx for it in by_cluster[cluster_ids[int(i)]]]
        fa = _f1_of(recs, pred_col_a)
        fb = _f1_of(recs, pred_col_b)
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


# ---------------------------------------------------------------------------
# N2 paired objective -- identical semantics (scripts/02_..._cache.py)
# ---------------------------------------------------------------------------
def paired_objective(q_by_id, items):
    """Binary Brier (S vs non-S) + hinge max(0, 0.20 - q(S) + q(X)) over
    matched S->X pairs (same cluster_id + proposed_answer; the two X
    evidence orders share identical a/b/k/D, asserted at runtime, so the
    dict-overwrite pairing of N2 is exact). Canonical items only.
    Returns (objective, brier, hinge, n_items, n_pairs)."""
    sq_err = 0.0
    n_items = 0
    by_key = {}
    for it in items:
        if it["condition"] not in CANONICAL_CONDITIONS:
            continue
        q = q_by_id.get(it["item_id"], 0.0)
        y = 1 if it["condition"] == "S" else 0
        sq_err += (q - y) ** 2
        n_items += 1
        by_key.setdefault((str(it["cluster_id"]),
                           it["proposed_answer"]), {})[
            it["condition"]] = q
    brier = sq_err / n_items if n_items else 1.0
    hinge_sum = 0.0
    n_pairs = 0
    for key, conds in by_key.items():
        if "S" in conds and "X" in conds:
            hinge_sum += max(0.0, HINGE_MARGIN - conds["S"] + conds["X"])
            n_pairs += 1
    hinge = hinge_sum / n_pairs if n_pairs else 0.0
    return brier + hinge, brier, hinge, n_items, n_pairs


def e1_metrics(q_by_id, items):
    """E1 metrics for one score map over canonical items."""
    objective, brier, hinge, n_items, n_pairs = paired_objective(
        q_by_id, items)
    by_key = {}
    for it in items:
        if it["condition"] in ("S", "X"):
            by_key.setdefault((str(it["cluster_id"]),
                               it["proposed_answer"]), {})[
                it["condition"]] = q_by_id.get(it["item_id"], 0.0)
    drops = [c["S"] - c["X"] for c in by_key.values()
             if "S" in c and "X" in c]
    rejection = (sum(1 for d in drops if d > 0) / len(drops)
                 if drops else 0.0)
    mean_q = {}
    for cond in CANONICAL_CONDITIONS:
        vals = [q_by_id.get(it["item_id"], 0.0) for it in items
                if it["condition"] == cond]
        mean_q[cond] = float(np.mean(vals)) if vals else 0.0
    return {
        "paired_objective": objective, "brier": brier, "hinge": hinge,
        "paired_sx_rejection_q_frac": rejection,
        "n_items": n_items, "n_pairs": n_pairs,
        "mean_q_by_condition": mean_q,
    }


# ---------------------------------------------------------------------------
# Logistic baseline (Proposal S5.2 comparator d): unregularized MLE
# ---------------------------------------------------------------------------
def sigmoid(eta):
    eta = np.asarray(eta, dtype=float)
    out = np.empty_like(eta)
    pos = eta >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-eta[pos]))
    exp_eta = np.exp(eta[~pos])
    out[~pos] = exp_eta / (1.0 + exp_eta)
    return out


def _loglik(X, y, beta):
    eta = X @ beta
    # stable: y*eta - log(1 + exp(eta))
    return float(np.sum(y * eta - np.logaddexp(0.0, eta)))


def fit_logistic(X, y, max_iter=200, grad_tol=1e-10):
    """Unregularized logistic MLE by Newton/IRLS with step-halving.

    Stopping rule: max |gradient| < grad_tol (the score equations), or
    max_iter. Under complete separation (here: D > 0 iff condition X on
    canonical items, so b4 -> -inf) the finite MLE does not exist; the
    gradient still -> 0 and fitted probabilities saturate, so scores are
    stable while the separating coefficient's magnitude depends on the
    stopping point. This is reported, not hidden.
    Returns (beta, info dict)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    beta = np.zeros(X.shape[1])
    ll = _loglik(X, y, beta)
    grad_norm = float("inf")
    iterations = 0
    used_pinv = False
    for iterations in range(1, max_iter + 1):
        p = sigmoid(X @ beta)
        grad = X.T @ (y - p)
        grad_norm = float(np.max(np.abs(grad)))
        if grad_norm < grad_tol:
            iterations -= 1
            break
        W = p * (1.0 - p)
        hess = X.T @ (X * W[:, None])
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(hess) @ grad
            used_pinv = True
        # Step-halving: guarantee log-likelihood does not decrease.
        scale = 1.0
        for _ in range(60):
            cand = beta + scale * step
            cand_ll = _loglik(X, y, cand)
            if cand_ll >= ll - 1e-12:
                break
            scale *= 0.5
        beta, ll = cand, cand_ll
    p = sigmoid(X @ beta)
    grad_norm = float(np.max(np.abs(X.T @ (y - p))))
    info = {
        "iterations": int(iterations),
        "final_gradient_max_abs": grad_norm,
        "log_likelihood": ll,
        "n_fit_items": int(len(y)),
        "n_positive": int(np.sum(y)),
        "used_pinv_fallback": used_pinv,
        "converged_by_gradient": bool(grad_norm < grad_tol),
    }
    return beta, info


def logistic_features(items):
    """Design matrix [1, a, b, k, D] and labels y = 1 iff condition S."""
    X = np.array([[1.0, it["a"], it["b"], it["k"], it["D"]]
                  for it in items], dtype=float)
    y = np.array([1.0 if it["condition"] == "S" else 0.0
                  for it in items], dtype=float)
    return X, y


# ---------------------------------------------------------------------------
# Cache loading + schema check (STOP RULE: MISSING_IN_CACHE, never invent)
# ---------------------------------------------------------------------------
def load_parquets(cache_dir):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = {}
    for name, tag in PARQUETS.items():
        path = cache_dir / f"{name}.parquet"
        if not path.exists():
            url = f"{RELEASE_DOWNLOAD_BASE}/{tag}/{name}.parquet"
            print(f"[N7] downloading {url}")
            urllib.request.urlretrieve(url, path)
        frames[name] = pd.read_parquet(path)
    return frames


def schema_check(frames):
    """Exact schema record + required-column presence + MISSING log."""
    report = {}
    missing = []
    for name, df in frames.items():
        cols = [str(c) for c in df.columns]
        required = REQUIRED_COLUMNS[name]
        presence = {c: bool(c in cols) for c in required}
        for c, ok in presence.items():
            if not ok:
                missing.append({
                    "status": "MISSING_IN_CACHE",
                    "parquet": name, "column": c,
                    "exact_schema": cols,
                })
        report[name] = {
            "n_rows": int(len(df)),
            "columns": cols,
            "required_columns_present": presence,
            "all_required_present": all(presence.values()),
        }
    # Window-level availability verdict for a CPU window-count-matched
    # control (Sprint 2): needs per-window e_u/o_u/m_u/v_u + source_id.
    win = frames["hc_window_scores"]
    win_cols = set(str(c) for c in win.columns)
    needed = {"item_id", "cluster_id", "condition", "source_id",
              "window_idx", "e_u", "o_u", "m_u", "v_u"}
    by_condition = {}
    if "condition" in win_cols:
        by_condition = {str(k): int(v) for k, v in
                        win["condition"].value_counts().items()}
    items_with_windows = (int(win["item_id"].nunique())
                          if "item_id" in win_cols else 0)
    report["window_level_scores"] = {
        "exist": bool(needed.issubset(win_cols)),
        "n_window_rows": int(len(win)),
        "n_items_with_windows": items_with_windows,
        "window_rows_by_condition": by_condition,
        "columns_needed_for_window_count_matched_control":
            sorted(needed),
        "verdict": (
            "Window-level scores EXIST in n2-profile-cache "
            "(e_u, o_u, m_u, v_u, source_id, window_idx for every "
            "non-I0 item incl. X2). A window-count-matched control "
            "(truncate X/X2 windows to the matched S count and "
            "recompute a/b/k/D/s/q with the frozen beta/gamma) is "
            "therefore feasible on CPU in Sprint 2; GPU would only be "
            "needed for distractor + truncation sensitivity with new "
            "evidence text."
            if needed.issubset(win_cols) else
            "Window-level scores MISSING_IN_CACHE; Sprint 2 window-"
            "count-matched control would need GPU re-scoring."),
    }
    return report, missing


# ---------------------------------------------------------------------------
# Cluster structures
# ---------------------------------------------------------------------------
def build_clusters(profiles_df, logistic_beta):
    """81 HealthContradict clusters from cached item profiles.

    Each cluster: cluster_id (str), int_id, split, group, items
    (canonical only), s_scores / nons_scores / z per fixed-score policy
    key (mrv, simple, continuous_s, logistic_devfit)."""
    clusters = {}
    for rec in profiles_df.to_dict("records"):
        cid = str(rec["cluster_id"])
        c = clusters.setdefault(cid, {
            "cluster_id": cid, "int_id": int(cid),
            "split": rec["split"], "group": rec["group"],
            "items": [], "all_items": []})
        assert c["split"] == rec["split"] and c["group"] == rec["group"]
        item = {
            "item_id": rec["item_id"], "cluster_id": cid,
            "split": rec["split"], "condition": rec["condition"],
            "proposed_answer": rec["proposed_answer"],
            "a": float(rec["a"]), "b": float(rec["b"]),
            "k": float(rec["k"]), "D": float(rec["D"]),
            "s": float(rec["s"]), "q": float(rec["q"]),
            "q_simple": float(rec["q_simple"]),
        }
        c["all_items"].append(item)
        if rec["condition"] in CANONICAL_CONDITIONS:
            c["items"].append(item)
    for c in clusters.values():
        X, _ = logistic_features(c["items"])
        logi_q = sigmoid(X @ logistic_beta)
        score_of = {
            "mrv": [it["q"] for it in c["items"]],
            "simple": [it["q_simple"] for it in c["items"]],
            "continuous_s": [it["s"] for it in c["items"]],
            "logistic_devfit": [float(v) for v in logi_q],
        }
        c["s_scores"], c["nons_scores"], c["z"] = {}, {}, {}
        for key, scores in score_of.items():
            s_vals = [q for it, q in zip(c["items"], scores)
                      if it["condition"] == "S"]
            nons = [q for it, q in zip(c["items"], scores)
                    if it["condition"] != "S"]
            c["s_scores"][key] = s_vals
            c["nons_scores"][key] = nons
            c["z"][key] = max(nons) if nons else 0.0
        c["n_s"] = sum(1 for it in c["items"]
                       if it["condition"] == "S")
    return clusters


# ---------------------------------------------------------------------------
# 3-fold cross-fitting engine (Proposal S6.4 / Appendix A)
# ---------------------------------------------------------------------------
def fold_positions(n_clusters):
    """Appendix A fold protocol: permutation + array_split into 3."""
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(n_clusters)
    return [np.asarray(f, dtype=int) for f in np.array_split(idx, 3)]


def _logistic_scores_for_cluster(cluster, beta):
    X, _ = logistic_features(cluster["items"])
    scores = sigmoid(X @ beta)
    s_vals = [float(q) for it, q in zip(cluster["items"], scores)
              if it["condition"] == "S"]
    nons = [float(q) for it, q in zip(cluster["items"], scores)
            if it["condition"] != "S"]
    return s_vals, nons


def cross_fit(clusters_at_positions, folds, policy):
    """One 3-fold cross-fit of one policy.

    clusters_at_positions: list of cluster dicts (length N; duplicates
    allowed -- bootstrap resamples). folds: 3 arrays of test positions;
    calibration positions are the complement (fold positions fixed).
    policy: {"name", "kind": "fixed"|"logistic_foldfit", "key"}.

    logistic_foldfit per fold: fit on canonical items of calibration
    clusters in the original DEV split; calibrate lambda on calibration
    clusters NOT in DEV; score the test fold. Zero DEV leakage into
    test folds and zero fit/calibration overlap.

    Returns {"folds": [per-fold dicts], "pooled": {...}}."""
    n = len(clusters_at_positions)
    fold_rows = []
    tot_retained = tot_accepted = tot_s = tot_test = tot_any = 0
    nontrivial_folds = 0
    for fi, test_pos in enumerate(folds):
        test_set = set(int(p) for p in test_pos)
        cal_clusters = [clusters_at_positions[i] for i in range(n)
                        if i not in test_set]
        test_clusters = [clusters_at_positions[int(p)]
                         for p in test_pos]
        n_fit_clusters = 0
        if policy["kind"] == "fixed":
            key = policy["key"]
            cal_z = [c["z"][key] for c in cal_clusters]
            n_cal = len(cal_clusters)
            test_scores = [(c["s_scores"][key], c["nons_scores"][key])
                           for c in test_clusters]
        elif policy["kind"] == "logistic_foldfit":
            fit_clusters = [c for c in cal_clusters
                            if c["split"] == "dev"]
            cal_used = [c for c in cal_clusters
                        if c["split"] != "dev"]
            fit_items = [it for c in fit_clusters for it in c["items"]]
            X, y = logistic_features(fit_items)
            beta, _info = fit_logistic(X, y)
            cal_z = []
            for c in cal_used:
                _s, nons = _logistic_scores_for_cluster(c, beta)
                cal_z.append(max(nons) if nons else 0.0)
            n_fit_clusters = len(fit_clusters)
            n_cal = len(cal_used)
            test_scores = [_logistic_scores_for_cluster(c, beta)
                           for c in test_clusters]
        else:
            raise ValueError(f"unknown policy kind {policy['kind']}")
        lam_crc, lam_cert, lam_final = calibrate(
            cal_z, ALPHA, DELTA_FOLD)
        retained = sum(1 for s_vals, _ in test_scores
                       for q in s_vals if q > lam_final)
        accepted = sum(1 for _, nons in test_scores
                       for q in nons if q > lam_final)
        any_err = sum(1 for _, nons in test_scores
                      if any(q > lam_final for q in nons))
        total_s = sum(len(s_vals) for s_vals, _ in test_scores)
        nontrivial = retained > 0
        nontrivial_folds += int(nontrivial)
        fold_rows.append({
            "fold": fi,
            "n_cal_clusters": int(n_cal),
            "n_fit_clusters": int(n_fit_clusters),
            "n_test_clusters": int(len(test_clusters)),
            "lambda_crc": lam_crc,
            "lambda_cert": lam_cert,
            "lambda_final": lam_final,
            "max_feasible_k": int(max_feasible_k(
                n_cal, ALPHA, DELTA_FOLD)),
            "nontrivial": bool(nontrivial),
            "U_fold": retained / total_s if total_s else 0.0,
            "cluster_any_error_risk": (any_err / len(test_clusters)
                                       if test_clusters else 0.0),
            "retained_supported": int(retained),
            "accepted_nonsupported": int(accepted),
            "total_supported": int(total_s),
            "any_error_clusters": int(any_err),
        })
        tot_retained += retained
        tot_accepted += accepted
        tot_s += total_s
        tot_test += len(test_clusters)
        tot_any += any_err
    pooled = {
        "U_pooled": tot_retained / tot_s if tot_s else 0.0,
        "cluster_any_error_risk_pooled": (tot_any / tot_test
                                          if tot_test else 0.0),
        "nontrivial_all_folds": bool(nontrivial_folds == len(folds)),
        "nontrivial_folds_count": int(nontrivial_folds),
        "retained_supported": int(tot_retained),
        "accepted_nonsupported": int(tot_accepted),
        "total_supported": int(tot_s),
        "total_test_clusters": int(tot_test),
        "any_error_clusters": int(tot_any),
    }
    return {"folds": fold_rows, "pooled": pooled}


def bootstrap_crossfit(clusters, folds, policies, n_boot, rng):
    """Nested cluster bootstrap: resample cluster indices with
    replacement (fold positions fixed), redo the full cross-fit per
    policy each resample (logistic_foldfit refit per fold).
    Returns {policy_name: np.array of pooled U}."""
    n = len(clusters)
    u_samples = {p["name"]: [] for p in policies}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample = [clusters[int(i)] for i in idx]
        for policy in policies:
            res = cross_fit(sample, folds, policy)
            u_samples[policy["name"]].append(res["pooled"]["U_pooled"])
    return {name: np.asarray(vals, dtype=float)
            for name, vals in u_samples.items()}


def contrast_summary(point_a, point_b, samples_a, samples_b):
    diffs = samples_a - samples_b
    return {
        "point_estimate": round(float(point_a - point_b), 6),
        "ci_low": round(_pct(diffs, 2.5), 6),
        "ci_high": round(_pct(diffs, 97.5), 6),
        "p_value": round(bootstrap_p_two_sided(diffs), 6),
        "bootstrap_mean_diff": round(float(np.mean(diffs)), 6),
        "n_bootstrap": int(len(diffs)),
    }


# ---------------------------------------------------------------------------
# Prevalence audits (Proposal S5.1-S5.2)
# ---------------------------------------------------------------------------
def prevalence_audits(profiles_df, windows_df, beta_coef, gamma_coef):
    """w(u) = clip(1 - beta*v(u) - gamma*(1 - m(u)), 0, 1) with frozen
    beta=0, gamma=0.25, so w(u) < 1 iff m(u) < 1."""
    win = windows_df.copy()
    win["w"] = np.clip(
        1.0 - beta_coef * win["v_u"].astype(float)
        - gamma_coef * (1.0 - win["m_u"].astype(float)), 0.0, 1.0)
    dev_win = win[win["split"] == "dev"]
    n_dev_windows = int(len(dev_win))
    n_w_lt_1 = int((dev_win["w"] < 1.0).sum())
    window_frac = n_w_lt_1 / n_dev_windows if n_dev_windows else 0.0

    def item_level(item_ids):
        sub = dev_win[dev_win["item_id"].isin(item_ids)]
        per_item = sub.groupby("item_id")["w"].agg(
            ["count", lambda s: float((s < 1.0).mean())])
        per_item.columns = ["n_windows", "frac_w_lt_1"]
        n_items = int(len(per_item))
        any_frac = (float((per_item["frac_w_lt_1"] > 0).mean())
                    if n_items else 0.0)
        all_frac = (float((per_item["frac_w_lt_1"] == 1.0).mean())
                    if n_items else 0.0)
        mean_frac = (float(per_item["frac_w_lt_1"].mean())
                     if n_items else 0.0)
        return {
            "n_items_with_windows": n_items,
            "n_items_any_window_w_lt_1": int(
                (per_item["frac_w_lt_1"] > 0).sum()),
            "frac_items_any_window_w_lt_1": any_frac,
            "n_items_all_windows_w_lt_1": int(
                (per_item["frac_w_lt_1"] == 1.0).sum()),
            "frac_items_all_windows_w_lt_1": all_frac,
            "mean_per_item_frac_windows_w_lt_1": mean_frac,
        }

    dev_profiles = profiles_df[profiles_df["split"] == "dev"]
    dev_canonical_ids = set(dev_profiles[
        dev_profiles["condition"].isin(CANONICAL_CONDITIONS)
    ]["item_id"])
    dev_all_ids = set(dev_profiles["item_id"])
    canonical_item = item_level(dev_canonical_ids)
    all_item = item_level(dev_all_ids)

    dev_x2 = dev_profiles[dev_profiles["condition"] == "X2"]
    n_x2 = int(len(dev_x2))
    n_x2_d = int((dev_x2["D"].astype(float) > 0.1).sum())
    x2_frac = n_x2_d / n_x2 if n_x2 else 0.0

    def verdict(frac):
        return "PASS" if frac >= 0.20 else "FAIL"

    return {
        "threshold": 0.20,
        "frozen_beta": beta_coef, "frozen_gamma": gamma_coef,
        "w_formula": "w(u) = clip(1 - beta*v(u) - gamma*(1-m(u)), 0, 1); "
                     "with beta=0, gamma=0.25: w(u) < 1 iff m(u) < 1",
        "qualifier_w": {
            "window_level_dev": {
                "n_dev_windows": n_dev_windows,
                "n_windows_w_lt_1": n_w_lt_1,
                "frac_windows_w_lt_1": window_frac,
                "status_vs_20pct": verdict(window_frac),
            },
            "item_level_dev_canonical_with_windows": {
                **canonical_item,
                "status_any_vs_20pct": verdict(
                    canonical_item["frac_items_any_window_w_lt_1"]),
                "status_all_vs_20pct": verdict(
                    canonical_item["frac_items_all_windows_w_lt_1"]),
            },
            "item_level_all_dev_with_windows": {
                **all_item,
                "status_any_vs_20pct": verdict(
                    all_item["frac_items_any_window_w_lt_1"]),
                "status_all_vs_20pct": verdict(
                    all_item["frac_items_all_windows_w_lt_1"]),
            },
            "proposal_wording": "fraction of dev items with w < 1 "
                                "(S5.1); item-level 'any window w<1' "
                                "is the literal reading",
            "manifest_key_note": (
                "manifests/n2_dev_frozen_config.json key "
                "'fraction_dev_items_w_lt_1' = 0.959837 is in fact the "
                "WINDOW-level fraction (6596/6872 dev windows), not an "
                "item-level fraction. The true item-level fractions "
                "are reported above; the >= 20% conclusion is "
                "unchanged under every reading."),
        },
        "persistence_D": {
            "n_dev_x2_items": n_x2,
            "n_dev_x2_D_gt_0.1": n_x2_d,
            "frac_dev_x2_D_gt_0.1": x2_frac,
            "status_vs_20pct": verdict(x2_frac),
            "proposal_wording": "fraction of dev X2 items with "
                                "D(E) > 0.1 (S5.2)",
        },
    }


# ---------------------------------------------------------------------------
# LaTeX tables (booktabs, 3 decimals, honest captions)
# ---------------------------------------------------------------------------
def _fmt(x, nd=3):
    return f"{float(x):.{nd}f}"


def _fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def _tex_policy(name):
    return {
        "mrv": "MedRisk-Verify",
        "simple": "Simple $a(1-b)$",
        "logistic_foldfit": "Logistic (fold-fit)",
        "logistic_devfit81": "Logistic (dev-fit, 81)",
        "continuous_s": "Continuous $s(E)$ (diagnostic)",
        "mrv61": "MedRisk-Verify",
        "simple61": "Simple $a(1-b)$",
        "logistic_outofdev61": "Logistic (dev-fit)",
    }.get(name, name.replace("_", "\\_"))


def build_latex(crossfit, contrasts, logistic_e1_rows, holm_rows,
                prevalence, design_info):
    lines = []
    lines.append("% N7 Sprint 1 -- proposal-aligned tables "
                 "(scripts/07_proposal_alignment_cpu.py).")
    lines.append("% Primary E2 design: pooled 3-fold cross-fitting "
                 "(Proposal S6.4 / Appendix A).")
    lines.append("")

    def e2_table(design_key, label, caption, policy_order):
        rows = []
        for name in policy_order:
            entry = crossfit[design_key][name]
            pooled = entry["pooled"]
            ci = entry["U_bootstrap_ci"]
            lams = " / ".join(_fmt(f["lambda_final"])
                              for f in entry["folds"])
            ks = "/".join(str(f["max_feasible_k"])
                          for f in entry["folds"])
            rows.append(
                f"{_tex_policy(name)} & {_fmt(pooled['U_pooled'])} & "
                f"[{_fmt(ci[0])}, {_fmt(ci[1])}] & "
                f"{_fmt(pooled['cluster_any_error_risk_pooled'])} & "
                f"{pooled['retained_supported']}/"
                f"{pooled['total_supported']} & "
                f"{pooled['accepted_nonsupported']} & "
                f"{pooled['nontrivial_folds_count']}/3 & {lams} & "
                f"{ks} \\\\")
        return [
            "\\begin{table}[t]",
            "\\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            "\\begin{tabular}{lcccccccc}",
            "\\toprule",
            "Policy & $U$ (pooled) & 95\\% CI & Any-error risk & "
            "Retained & Accepted & Nontrivial & "
            "$\\lambda_{\\mathrm{final}}$ (folds) & $k_{\\max}$ \\\\",
            " & & & & (S items) & (non-S) & folds & & \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]

    def cert_sentence(design_key):
        pairs = sorted({(f["n_cal_clusters"], f["max_feasible_k"])
                        for e in crossfit[design_key].values()
                        for f in e["folds"]})
        parts = []
        for n_cal, k in pairs:
            if k >= 0:
                parts.append(f"$n_{{\\mathrm{{cal}}}}={n_cal}$ admits "
                             f"$k={k}$ only")
            else:
                parts.append(
                    f"$n_{{\\mathrm{{cal}}}}={n_cal}$ admits no "
                    f"feasible $k$ (certification infeasible at "
                    f"$\\delta^*_{{\\mathrm{{fold}}}}=0.05/3$, "
                    f"$\\lambda_{{\\mathrm{{cert}}}}=1$, reject-all)")
        return ("Certification feasibility: " + "; ".join(parts)
                + ", so where feasible "
                  "$\\lambda_{\\mathrm{cert}}$ is the maximum "
                  "calibration cluster-max score; nontriviality is "
                  "as computed in the table.")

    lines += e2_table(
        "crossfit81", "tab:n7-e2-crossfit81",
        "Primary E2 (Proposal \\S6.4): pooled 3-fold cross-fitting "
        "over the 81 HealthContradict question-clusters "
        "($n_{\\mathrm{cal}}=54$, $n_{\\mathrm{test}}=27$ per fold; "
        "$\\alpha=0.10$, $\\delta^*_{\\mathrm{fold}}=0.05/3$, strict "
        "$q>\\lambda_{\\mathrm{final}}$; seed 20261207). $U$ is pooled "
        "evidence-consistent retention over all 81 test-fold "
        "assignments (162 supported items); CIs are nested cluster "
        "bootstrap (2,000 resamples, fold positions fixed). "
        + cert_sentence("crossfit81") +
        " Logistic (fold-fit) is fitted per fold on calibration-fold "
        "DEV clusters and calibrated on non-DEV calibration clusters "
        "(zero leakage; its fold-0 calibration set shrinks to "
        "$n_{\\mathrm{cal}}=37<39$, below the certification floor); "
        "Logistic (dev-fit, 81) is fitted once on all "
        "DEV and is in-sample for DEV test clusters (flagged, "
        "secondary). Continuous $s(E)$ is diagnostic only.",
        ["mrv", "simple", "logistic_foldfit", "logistic_devfit81",
         "continuous_s"])

    lines += e2_table(
        "crossfit61_outofdev", "tab:n7-e2-crossfit61",
        "Secondary E2: strictly out-of-DEV 3-fold cross-fitting over "
        "the 61 non-DEV HealthContradict clusters (same protocol; "
        "logistic fitted on DEV only, so no test cluster was seen in "
        "fitting). " + cert_sentence("crossfit61_outofdev"),
        ["mrv61", "simple61", "logistic_outofdev61"])

    # Logistic E1 table.
    lines += [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{E1 fitted logistic baseline (comparator d, "
        "Proposal \\S5.2): $q(E)=\\sigma(\\beta_0+\\beta_1 a+\\beta_2 b"
        "+\\beta_3 k+\\beta_4 D)$, unregularized MLE fitted on the 200 "
        "DEV canonical items (S vs.\\ non-S), evaluated on canonical "
        "items per split. Paired objective = Brier + hinge "
        "$\\max(0,0.20-q(S)+q(X))$ over matched S$\\rightarrow$X "
        "pairs. DEV row is in-sample.}",
        "\\label{tab:n7-logistic-e1}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Split & Objective & Brier & Hinge & "
        "$q(X)<q(S)$ frac. & Items & Pairs \\\\",
        "\\midrule",
    ]
    for row in logistic_e1_rows:
        lines.append(
            f"{row['split']} & {_fmt(row['paired_objective'])} & "
            f"{_fmt(row['brier'])} & {_fmt(row['hinge'])} & "
            f"{_fmt(row['paired_sx_rejection_q_frac'])} & "
            f"{row['n_items']} & {row['n_pairs']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    # Holm table.
    lines += [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Primary contrasts with Holm-Bonferroni correction "
        "across H1/H2/H3a (Proposal \\S2, \\S6.4). H1: X vs.\\ S/C "
        "Macro-F1, MRV vs.\\ DeBERTa, HC test. H2: pooled cross-fitted "
        "$U$, MRV vs.\\ simple (81 clusters). H3a: SciFact 3-way "
        "Macro-F1, MRV vs.\\ DeBERTa, test. CIs/p: paired/nested "
        "cluster bootstrap, 2,000 resamples.}",
        "\\label{tab:n7-holm}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Contrast & Estimand & Estimate & 95\\% CI & $p$ & "
        "$p_{\\mathrm{Holm}}$ \\\\",
        "\\midrule",
    ]
    for row in holm_rows:
        lines.append(
            f"{row['contrast']} & {row['estimand']} & "
            f"{_fmt(row['point_estimate'])} & "
            f"[{_fmt(row['ci_low'])}, {_fmt(row['ci_high'])}] & "
            f"{_fmt_p(row['p_value'])} & "
            f"{_fmt_p(row['p_holm'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    # Prevalence audit table.
    w = prevalence["qualifier_w"]
    d = prevalence["persistence_D"]
    win = w["window_level_dev"]
    can = w["item_level_dev_canonical_with_windows"]
    allit = w["item_level_all_dev_with_windows"]
    lines += [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Pre-committed prevalence audits (Proposal "
        "\\S5.1--\\S5.2), frozen $\\beta=0$, $\\gamma=0.25$ so "
        "$w(u)<1$ iff $m(u)<1$. Threshold 20\\% for retaining each "
        "component as a contribution claim. The N2 manifest key "
        "\\texttt{fraction\\_dev\\_items\\_w\\_lt\\_1} is the "
        "window-level fraction; item-level readings are given "
        "explicitly.}",
        "\\label{tab:n7-prevalence}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Audit & Count & Fraction & Status ($\\geq$20\\%) \\\\",
        "\\midrule",
        f"$w(u)<1$, dev windows & {win['n_windows_w_lt_1']}/"
        f"{win['n_dev_windows']} & {_fmt(win['frac_windows_w_lt_1'])} "
        f"& {win['status_vs_20pct']} \\\\",
        f"$w(u)<1$ any window, dev canonical items & "
        f"{can['n_items_any_window_w_lt_1']}/"
        f"{can['n_items_with_windows']} & "
        f"{_fmt(can['frac_items_any_window_w_lt_1'])} & "
        f"{can['status_any_vs_20pct']} \\\\",
        f"$w(u)<1$ all windows, dev canonical items & "
        f"{can['n_items_all_windows_w_lt_1']}/"
        f"{can['n_items_with_windows']} & "
        f"{_fmt(can['frac_items_all_windows_w_lt_1'])} & "
        f"{can['status_all_vs_20pct']} \\\\",
        f"$w(u)<1$ any window, all dev items & "
        f"{allit['n_items_any_window_w_lt_1']}/"
        f"{allit['n_items_with_windows']} & "
        f"{_fmt(allit['frac_items_any_window_w_lt_1'])} & "
        f"{allit['status_any_vs_20pct']} \\\\",
        f"$D(E)>0.1$, dev X$_2$ items & {d['n_dev_x2_D_gt_0.1']}/"
        f"{d['n_dev_x2_items']} & {_fmt(d['frac_dev_x2_D_gt_0.1'])} "
        f"& {d['status_vs_20pct']} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Selftest (Appendix A mandatory tests + helper checks; no cache needed)
# ---------------------------------------------------------------------------
def run_selftest():
    failures = []

    def check(name, cond, detail=""):
        status = "PASS" if cond else "FAIL"
        print(f"[N7 selftest] {status}: {name} {detail}")
        if not cond:
            failures.append(name)

    # --- Proposal Appendix A mandatory unit tests (verbatim asserts) ---
    def _k(a, b, eps=1e-6):
        return 2 * a * b / (a + b + eps)

    check("k(0,0)==0", _k(0, 0) == 0)
    check("k(1,1)<=1", _k(1, 1) <= 1)
    check("calibrate([])==(1,1,1)",
          calibrate([], 0.10, 0.05) == (1.0, 1.0, 1.0))
    check("calibrate([0.2,0.4,0.6])[2]==1.0",
          calibrate([0.2, 0.4, 0.6], 0.10, 0.05)[2] == 1.0)
    check("0.9**29<=0.05<0.9**28", 0.9 ** 29 <= 0.05 < 0.9 ** 28)
    check("0.9**39<=0.05/3<0.9**38",
          0.9 ** 39 <= 0.05 / 3 < 0.9 ** 38)
    # Feasibility at the cross-fit calibration sizes (computed).
    check("max_feasible_k(54,0.10,0.05/3)==0",
          max_feasible_k(54, 0.10, 0.05 / 3) == 0,
          f"P(Bin(54,.1)<=1)={binom_cdf(1, 54, 0.10):.6f} > "
          f"{0.05 / 3:.6f}")
    check("max_feasible_k(39,0.10,0.05/3)==0",
          max_feasible_k(39, 0.10, 0.05 / 3) == 0)
    check("max_feasible_k(38,0.10,0.05/3)==-1",
          max_feasible_k(38, 0.10, 0.05 / 3) == -1)
    # calibrate: k=0 => lambda_cert = max Z; strict inequality.
    z = [0.0] * 53 + [0.7]
    lam_crc, lam_cert, lam_final = calibrate(z, 0.10, 0.05 / 3)
    check("k=0 lambda_cert == max Z", lam_cert == 0.7)
    check("lambda_final == max(crc, cert)",
          lam_final == max(lam_crc, lam_cert))
    # CRC: (#{z>t}+1)/55 <= 0.10 needs #{z>t} <= 4.
    z2 = [0.9] * 5 + [0.0] * 49
    check("lambda_crc jumps over 5 exceedances",
          calibrate(z2, 0.10, 0.05 / 3)[0] == 0.9)
    z3 = [0.9] * 4 + [0.0] * 50
    check("lambda_crc == 0 with 4 exceedances",
          calibrate(z3, 0.10, 0.05 / 3)[0] == 0.0)

    # --- N5 helper conventions ---
    check("holm [0.01,0.04] -> [0.02,0.04]",
          holm_adjust([0.01, 0.04]) == [0.02, 0.04])
    check("holm 3-contrast monotone",
          holm_adjust([0.002, 0.407, 1.0]) == [0.006, 0.814, 1.0])
    check("bootstrap p all-positive -> 0",
          bootstrap_p_two_sided([0.1, 0.2]) == 0.0)
    check("bootstrap p symmetric -> 1",
          bootstrap_p_two_sided([-1.0, 1.0]) == 1.0)

    # --- Fold protocol determinism ---
    f1 = fold_positions(81)
    f2 = fold_positions(81)
    check("fold sizes 27/27/27", [len(f) for f in f1] == [27, 27, 27])
    check("fold protocol deterministic",
          all(np.array_equal(a, b) for a, b in zip(f1, f2)))
    check("folds partition 81",
          sorted(np.concatenate(f1).tolist()) == list(range(81)))
    check("61-fold sizes 21/20/20",
          [len(f) for f in fold_positions(61)] == [21, 20, 20])

    # --- Logistic IRLS on a non-separated synthetic problem ---
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(400), rng.normal(size=(400, 4))])
    true_beta = np.array([-0.5, 1.0, -2.0, 0.5, 0.0])
    y = (rng.random(400) < sigmoid(X @ true_beta)).astype(float)
    beta, info = fit_logistic(X, y)
    check("logistic gradient < 1e-8",
          info["final_gradient_max_abs"] < 1e-8,
          f"grad={info['final_gradient_max_abs']:.2e} "
          f"iters={info['iterations']}")
    check("logistic recovers signs",
          beta[1] > 0 and beta[2] < 0 and beta[3] > 0)
    check("sigmoid stable at extremes",
          sigmoid(np.array([-1000.0, 0.0, 1000.0])).tolist()
          == [0.0, 0.5, 1.0])

    # --- Paired objective synthetic ---
    items = [
        {"item_id": "s1", "cluster_id": "1", "condition": "S",
         "proposed_answer": "yes"},
        {"item_id": "x1", "cluster_id": "1", "condition": "X",
         "proposed_answer": "yes"},
        {"item_id": "c1", "cluster_id": "1", "condition": "C",
         "proposed_answer": "yes"},
        {"item_id": "i1", "cluster_id": "1", "condition": "I0",
         "proposed_answer": "yes"},
    ]
    q = {"s1": 0.8, "x1": 0.1, "c1": 0.0, "i1": 0.0}
    obj, brier, hinge, n_items, n_pairs = paired_objective(q, items)
    check("paired_objective synthetic",
          abs(brier - (0.04 + 0.01) / 4) < 1e-12
          and hinge == 0.0 and n_items == 4 and n_pairs == 1,
          f"obj={obj:.6f}")

    print(f"[N7 selftest] {len(failures)} failure(s)")
    return 1 if failures else 0


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def _round6(x):
    return round(float(x), 6)


def _round_float(x):
    """Round to 6dp, but never round a nonzero tiny value to 0.0
    (gradient norms / deltas stay honest in scientific notation)."""
    x = float(x)
    if x == 0.0 or abs(x) >= 1e-4:
        return round(x, 6)
    return float(f"{x:.6g}")


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return _round_float(obj)
    if isinstance(obj, float):
        return _round_float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="N7 Sprint 1 proposal alignment (CPU only).")
    parser.add_argument("--cache_dir", default="cache",
                        help="Parquet cache dir (downloaded from GitHub "
                             "Releases if absent).")
    parser.add_argument("--out_dir", default="results",
                        help="Output directory for the 4 new files.")
    parser.add_argument("--n_bootstrap", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--selftest", action="store_true",
                        help="Run Appendix A unit tests and exit.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Load cache, schema + consistency checks, "
                             "write nothing.")
    args = parser.parse_args(argv)

    if args.selftest:
        return run_selftest()

    t0 = time.time()
    frames = load_parquets(args.cache_dir)
    profiles = frames["hc_item_profiles"]
    windows = frames["hc_window_scores"]
    e1 = frames["e1_mei_scores"]
    e3 = frames["e3_native_scores"]

    schema, missing = schema_check(frames)
    for name in PARQUETS:
        print(f"[N7] {name}: {schema[name]['n_rows']} rows, "
              f"required columns present: "
              f"{schema[name]['all_required_present']}")
    if missing:
        for m in missing:
            print(f"[N7] MISSING_IN_CACHE: {m['parquet']}.{m['column']} "
                  f"schema={m['exact_schema']}")
    print(f"[N7] window-level scores exist: "
          f"{schema['window_level_scores']['exist']} "
          f"({schema['window_level_scores']['n_window_rows']} rows)")

    # Frozen config: assert against the manifest when available.
    repo_root = Path(__file__).resolve().parent.parent
    manifest_path = repo_root / "manifests" / "n2_dev_frozen_config.json"
    frozen = dict(EXPECTED_FROZEN)
    manifest_found = manifest_path.exists()
    if manifest_found:
        manifest = json.loads(manifest_path.read_text())
        for key, val in EXPECTED_FROZEN.items():
            got = float(manifest["frozen"][key])
            assert got == val, f"frozen drift {key}: {got} != {val}"
        frozen = {k: float(manifest["frozen"][k])
                  for k in EXPECTED_FROZEN}
    print(f"[N7] frozen config asserted (manifest found: "
          f"{manifest_found}): {frozen}")

    # Canonical items + consistency anchors (STOP RULE on mismatch).
    canon_records = [r for r in profiles.to_dict("records")
                     if r["condition"] in CANONICAL_CONDITIONS]
    canon_items = [{
        "item_id": r["item_id"], "cluster_id": str(r["cluster_id"]),
        "split": r["split"], "condition": r["condition"],
        "proposed_answer": r["proposed_answer"],
        "a": float(r["a"]), "b": float(r["b"]), "k": float(r["k"]),
        "D": float(r["D"]), "s": float(r["s"]), "q": float(r["q"]),
        "q_simple": float(r["q_simple"]),
    } for r in canon_records]
    dev_items = [it for it in canon_items if it["split"] == "dev"]
    assert len(dev_items) == 200, len(dev_items)

    # X-order feature equality (validates N2 pairing overwrite).
    by_key = defaultdict(list)
    for it in canon_items:
        if it["condition"] == "X":
            by_key[(it["cluster_id"], it["proposed_answer"])].append(it)
    x_order_equal = all(
        len(v) == 2
        and all(v[0][f] == v[1][f] for f in ("a", "b", "k", "D", "q",
                                             "q_simple", "s"))
        for v in by_key.values())

    consistency = {}
    for policy_name, col in (("mrv", "q"), ("simple", "q_simple")):
        q_by_id = {it["item_id"]: it[col] for it in canon_items}
        obj, brier, hinge, n_items, n_pairs = paired_objective(
            q_by_id, dev_items)
        expected = MANIFEST_DEV_OBJECTIVE[policy_name]
        delta = abs(obj - expected)
        consistency[f"dev_objective_{policy_name}"] = {
            "recomputed": obj, "manifest": expected, "abs_delta": delta,
            "brier": brier, "hinge": hinge,
            "n_items": n_items, "n_pairs": n_pairs,
            "within_1e-4": bool(delta <= 1e-4),
        }
        print(f"[N7] DEV objective {policy_name}: recomputed "
              f"{obj:.6f} vs manifest {expected:.6f} "
              f"(delta {delta:.2e})")
        if delta > 1e-4:
            print(f"[N7] STOP: DEV objective mismatch for "
                  f"{policy_name} exceeds 1e-4; not proceeding.",
                  file=sys.stderr)
            return 2
    consistency["x_order_features_identical"] = bool(x_order_equal)

    if args.dry_run:
        print("[N7] dry run: schema + consistency checks done, "
              "nothing written.")
        return 0

    # ---- Logistic baseline: fit on 200 DEV canonical items -----------
    X_dev, y_dev = logistic_features(dev_items)
    beta, fit_info = fit_logistic(X_dev, y_dev)
    # Separation diagnostic: D > 0 exactly on X canonical items.
    d_pos = [it for it in canon_items if it["D"] > 0]
    separation = {
        "d_gt_0_only_on_X_canonical": bool(
            all(it["condition"] == "X" for it in d_pos)),
        "all_X_canonical_d_gt_0": bool(all(
            it["D"] > 0 for it in canon_items
            if it["condition"] == "X")),
        "n_canonical_d_gt_0": len(d_pos),
        "note": ("Complete separation on D: D > 0 iff condition X "
                 "(canonical), so the unregularized MLE has "
                 "b4 -> -inf. Newton stopped on the gradient "
                 "criterion; fitted scores for D > 0 items are "
                 "saturated near 0, so E1/E2 numbers are insensitive "
                 "to the stopping point. b4 magnitude is reported "
                 "as computed, not as a finite MLE."),
    }
    X_all, _ = logistic_features(canon_items)
    logi_scores_all = sigmoid(X_all @ beta)
    max_score_d_pos = max(
        (float(q) for it, q in zip(canon_items, logi_scores_all)
         if it["D"] > 0), default=0.0)
    separation["max_fitted_score_among_D_gt_0_items"] = max_score_d_pos
    print(f"[N7] logistic beta={np.round(beta, 6).tolist()} "
          f"iters={fit_info['iterations']} "
          f"grad={fit_info['final_gradient_max_abs']:.2e} "
          f"max score D>0: {max_score_d_pos:.2e}")

    logi_q_by_id = {it["item_id"]: float(q)
                    for it, q in zip(canon_items, logi_scores_all)}
    logistic_e1 = {}
    logistic_e1_rows = []
    for split_name, items in (
            ("DEV", dev_items),
            ("CAL", [it for it in canon_items if it["split"] == "cal"]),
            ("TEST", [it for it in canon_items
                      if it["split"] == "test"]),
            ("ALL", canon_items)):
        m = e1_metrics(logi_q_by_id, items)
        logistic_e1[split_name] = m
        logistic_e1_rows.append({"split": split_name, **m})
        print(f"[N7] logistic E1 {split_name}: objective "
              f"{m['paired_objective']:.6f} brier {m['brier']:.6f} "
              f"hinge {m['hinge']:.6f} rejection "
              f"{m['paired_sx_rejection_q_frac']:.6f}")
    # Reference E1 objectives for mrv/simple per split (context).
    e1_reference = {}
    for policy_name, col in (("mrv", "q"), ("simple", "q_simple")):
        q_by_id = {it["item_id"]: it[col] for it in canon_items}
        e1_reference[policy_name] = {}
        for split_name, items in (
                ("DEV", dev_items),
                ("CAL", [it for it in canon_items
                         if it["split"] == "cal"]),
                ("TEST", [it for it in canon_items
                          if it["split"] == "test"]),
                ("ALL", canon_items)):
            e1_reference[policy_name][split_name] = e1_metrics(
                q_by_id, items)

    # ---- Clusters + cross-fitting designs ----------------------------
    clusters_by_id = build_clusters(profiles, beta)
    assert len(clusters_by_id) == 81, len(clusters_by_id)
    assert all(c["n_s"] == 2 for c in clusters_by_id.values())
    split_counts = defaultdict(int)
    for c in clusters_by_id.values():
        split_counts[c["split"]] += 1
    assert dict(split_counts) == {"dev": 20, "cal": 36, "test": 25}, \
        dict(split_counts)

    clusters81 = sorted(clusters_by_id.values(),
                        key=lambda c: c["int_id"])
    clusters61 = [c for c in clusters81 if c["split"] != "dev"]
    assert len(clusters61) == 61
    folds81 = fold_positions(81)
    folds61 = fold_positions(61)

    policies81 = [
        {"name": "mrv", "kind": "fixed", "key": "mrv"},
        {"name": "simple", "kind": "fixed", "key": "simple"},
        {"name": "logistic_foldfit", "kind": "logistic_foldfit",
         "key": None},
        {"name": "logistic_devfit81", "kind": "fixed",
         "key": "logistic_devfit"},
        {"name": "continuous_s", "kind": "fixed", "key": "continuous_s"},
    ]
    policies61 = [
        {"name": "mrv61", "kind": "fixed", "key": "mrv"},
        {"name": "simple61", "kind": "fixed", "key": "simple"},
        {"name": "logistic_outofdev61", "kind": "fixed",
         "key": "logistic_devfit"},
    ]
    designs = {
        "crossfit81": (clusters81, folds81, policies81),
        "crossfit61_outofdev": (clusters61, folds61, policies61),
    }

    crossfit = {}
    bootstrap_samples = {}
    for design_name, (clusters, folds, policies) in designs.items():
        crossfit[design_name] = {}
        for policy in policies:
            res = cross_fit(clusters, folds, policy)
            crossfit[design_name][policy["name"]] = res
            p = res["pooled"]
            print(f"[N7] {design_name} {policy['name']}: pooled U "
                  f"{p['U_pooled']:.6f} risk "
                  f"{p['cluster_any_error_risk_pooled']:.6f} "
                  f"retained {p['retained_supported']}/"
                  f"{p['total_supported']} accepted "
                  f"{p['accepted_nonsupported']} nontrivial folds "
                  f"{p['nontrivial_folds_count']}/3 lambdas "
                  f"{[round(f['lambda_final'], 6) for f in res['folds']]}")
        rng = np.random.default_rng(SEED)
        samples = bootstrap_crossfit(clusters, folds, policies,
                                     args.n_bootstrap, rng)
        bootstrap_samples[design_name] = samples
        for policy in policies:
            s = samples[policy["name"]]
            entry = crossfit[design_name][policy["name"]]
            entry["U_bootstrap_ci"] = [_pct(s, 2.5), _pct(s, 97.5)]
            entry["U_bootstrap_mean"] = float(np.mean(s))
            entry["frac_resamples_pooled_U_gt_0"] = float(
                np.mean(s > 0))

    # ---- Contrasts ----------------------------------------------------
    def pooled_u(design, name):
        return crossfit[design][name]["pooled"]["U_pooled"]

    contrasts = {
        "H2_mrv_vs_simple_81": contrast_summary(
            pooled_u("crossfit81", "mrv"),
            pooled_u("crossfit81", "simple"),
            bootstrap_samples["crossfit81"]["mrv"],
            bootstrap_samples["crossfit81"]["simple"]),
        "mrv_vs_logistic_foldfit_81": contrast_summary(
            pooled_u("crossfit81", "mrv"),
            pooled_u("crossfit81", "logistic_foldfit"),
            bootstrap_samples["crossfit81"]["mrv"],
            bootstrap_samples["crossfit81"]["logistic_foldfit"]),
        "mrv61_vs_logistic_outofdev61": contrast_summary(
            pooled_u("crossfit61_outofdev", "mrv61"),
            pooled_u("crossfit61_outofdev", "logistic_outofdev61"),
            bootstrap_samples["crossfit61_outofdev"]["mrv61"],
            bootstrap_samples["crossfit61_outofdev"]
            ["logistic_outofdev61"]),
    }
    for name, c in contrasts.items():
        print(f"[N7] contrast {name}: {c['point_estimate']:.6f} "
              f"[{c['ci_low']:.6f}, {c['ci_high']:.6f}] "
              f"p={c['p_value']:.6f}")

    # ---- H1 / H3a recomputed exactly as N5 (fresh rng per contrast;
    # N5 shared one rng stream across H2->H1->E3, so CIs/p may differ
    # in the last digits; point estimates must match). -----------------
    e1_test = [r for r in e1.to_dict("records")
               if r["split"] == "test"
               and r["condition"] in CANONICAL_CONDITIONS]
    h1 = bootstrap_macro_f1_diff(
        e1_test, "verdict_mrv", "verdict_deberta", "condition",
        args.n_bootstrap, np.random.default_rng(SEED))
    h1["contrast"] = "H1: Macro-F1 X-vs-S/C (MRV - DeBERTa), HC test"
    e3_scifact_test = [r for r in e3.to_dict("records")
                       if r["dataset"] == "scifact"
                       and r["split"] == "test"]
    h3a = bootstrap_macro_f1_3way(
        e3_scifact_test, "pred_mrv", "pred_deberta",
        args.n_bootstrap, np.random.default_rng(SEED))
    h3a["contrast"] = ("H3a: SciFact 3-way Macro-F1 (MRV - DeBERTa), "
                       "test")
    h1_delta = abs(h1["point_estimate"]
                   - N5_REFERENCE["h1_point_estimate"])
    h3a_delta = abs(h3a["point_estimate"]
                    - N5_REFERENCE["h3a_scifact_point_estimate"])
    consistency["h1_point_vs_n5"] = {
        "recomputed": h1["point_estimate"],
        "n5": N5_REFERENCE["h1_point_estimate"],
        "abs_delta": h1_delta, "within_0.001": bool(h1_delta <= 0.001)}
    consistency["h3a_point_vs_n5"] = {
        "recomputed": h3a["point_estimate"],
        "n5": N5_REFERENCE["h3a_scifact_point_estimate"],
        "abs_delta": h3a_delta,
        "within_0.001": bool(h3a_delta <= 0.001)}
    if h1_delta > 0.001 or h3a_delta > 0.001:
        print("[N7] WARNING: H1/H3a point estimate mismatch vs N5 "
              f"(H1 delta {h1_delta:.6f}, H3a delta {h3a_delta:.6f})",
              file=sys.stderr)
    print(f"[N7] H1: {h1['point_estimate']:.6f} "
          f"[{h1['ci_low']:.6f}, {h1['ci_high']:.6f}] "
          f"p={h1['p_value']:.6f}")
    print(f"[N7] H3a: {h3a['point_estimate']:.6f} "
          f"[{h3a['ci_low']:.6f}, {h3a['ci_high']:.6f}] "
          f"p={h3a['p_value']:.6f}")

    # ---- Holm across H1 / H2 / H3a ------------------------------------
    h2 = contrasts["H2_mrv_vs_simple_81"]
    adj = holm_adjust([h1["p_value"], h2["p_value"], h3a["p_value"]])
    h1["p_holm"] = round(adj[0], 6)
    h2["p_holm"] = round(adj[1], 6)
    h3a["p_holm"] = round(adj[2], 6)
    holm_rows = [
        {"contrast": "H1", "estimand": "X vs.\\ S/C Macro-F1 diff.",
         **{k: h1[k] for k in ("point_estimate", "ci_low", "ci_high",
                               "p_value", "p_holm")}},
        {"contrast": "H2", "estimand": "Cross-fitted $U$ diff.",
         **{k: h2[k] for k in ("point_estimate", "ci_low", "ci_high",
                               "p_value", "p_holm")}},
        {"contrast": "H3a", "estimand": "SciFact 3-way Macro-F1 diff.",
         **{k: h3a[k] for k in ("point_estimate", "ci_low", "ci_high",
                                "p_value", "p_holm")}},
    ]
    print(f"[N7] Holm p: H1 {h1['p_holm']} H2 {h2['p_holm']} "
          f"H3a {h3a['p_holm']}")

    # ---- Prevalence audits --------------------------------------------
    prevalence = prevalence_audits(profiles, windows, frozen["beta"],
                                   frozen["gamma"])
    w_win = prevalence["qualifier_w"]["window_level_dev"]
    w_can = prevalence["qualifier_w"][
        "item_level_dev_canonical_with_windows"]
    d_audit = prevalence["persistence_D"]
    print(f"[N7] prevalence w window-level "
          f"{w_win['n_windows_w_lt_1']}/{w_win['n_dev_windows']} = "
          f"{w_win['frac_windows_w_lt_1']:.6f} "
          f"{w_win['status_vs_20pct']}; item-level any "
          f"{w_can['frac_items_any_window_w_lt_1']:.6f}; D X2 "
          f"{d_audit['n_dev_x2_D_gt_0.1']}/{d_audit['n_dev_x2_items']} "
          f"= {d_audit['frac_dev_x2_D_gt_0.1']:.6f} "
          f"{d_audit['status_vs_20pct']}")

    # ---- Certification feasibility note (computed, not assumed) -------
    feas54 = max_feasible_k(54, ALPHA, DELTA_FOLD)
    cert_note = (
        f"At $n_{{\\mathrm{{cal}}}}=54$, $\\delta^*_{{\\mathrm{{fold}}}}"
        f"=0.05/3$, the largest feasible certification order is "
        f"$k={feas54}$ ($P(\\mathrm{{Bin}}(54,0.10)\\leq1)="
        f"{binom_cdf(1, 54, ALPHA):.4f}>0.0167$), so "
        f"$\\lambda_{{\\mathrm{{cert}}}}$ is the maximum calibration "
        f"cluster-max score in every fold; nontriviality is as "
        f"computed in the table.")
    design_info = {
        "alpha": ALPHA, "delta_star": DELTA_STAR,
        "delta_star_fold": DELTA_FOLD, "seed": SEED,
        "n_bootstrap": args.n_bootstrap,
        "acceptance_rule": "strict q > lambda_final",
        "canonical_conditions_for_Z_U": list(CANONICAL_CONDITIONS),
        "Z_definition": "max q over non-S canonical items per cluster",
        "U_definition": ("accepted S items / total S items, pooled "
                         "over test-fold assignments; every cluster "
                         "has exactly 2 S items, so item-pooled U "
                         "equals mean cluster U(G)"),
        "fold_protocol": ("clusters sorted by integer cluster_id; "
                          "folds = np.array_split(np.random."
                          "default_rng(20261207).permutation(N), 3) "
                          "(Appendix A verbatim)"),
        "bootstrap_protocol": ("2000 resamples; fresh "
                               "default_rng(20261207) per design; "
                               "cluster indices resampled with "
                               "replacement, fold positions fixed, "
                               "full cross-fit redone per policy "
                               "(logistic_foldfit refit per fold); "
                               "percentile 95% CI; two-sided p by "
                               "N5 convention"),
        "max_feasible_k_at_n_cal_54": feas54,
        "binom_cdf_1_54_alpha": binom_cdf(1, 54, ALPHA),
        "certification_note": cert_note,
        "fold_assignments": {
            "crossfit81": {
                "cluster_order_int_ids": [c["int_id"]
                                          for c in clusters81],
                "test_fold_cluster_ids": [
                    [clusters81[int(p)]["cluster_id"] for p in fold]
                    for fold in folds81],
                "test_fold_positions": [
                    [int(p) for p in fold] for fold in folds81],
            },
            "crossfit61_outofdev": {
                "cluster_order_int_ids": [c["int_id"]
                                          for c in clusters61],
                "test_fold_cluster_ids": [
                    [clusters61[int(p)]["cluster_id"] for p in fold]
                    for fold in folds61],
                "test_fold_positions": [
                    [int(p) for p in fold] for fold in folds61],
            },
        },
        "leakage_notes": {
            "logistic_foldfit": ("Per fold: fit on canonical items "
                                 "of calibration-fold clusters in "
                                 "the original DEV split; lambda "
                                 "calibrated on calibration-fold "
                                 "clusters NOT in DEV; test fold "
                                 "scored. No DEV item is in any "
                                 "test-fold fit set for its own "
                                 "fold, and fit/calibration sets "
                                 "are disjoint."),
            "logistic_devfit81": ("Fitted once on all 200 DEV "
                                  "canonical items, then cross-fit "
                                  "over all 81 clusters. DEV "
                                  "clusters appearing in test folds "
                                  "are IN-SAMPLE for the fitted "
                                  "coefficients (lambda calibration "
                                  "remains out-of-fold). Flagged "
                                  "secondary; use foldfit / "
                                  "out-of-DEV for leakage-free "
                                  "claims."),
            "logistic_outofdev61": ("DEV-fitted coefficients; "
                                    "cross-fit over the 61 non-DEV "
                                    "clusters only. Strictly "
                                    "out-of-DEV."),
            "mrv_simple_continuous": ("Frozen DEV-selected profile; "
                                      "no refitting anywhere."),
        },
    }

    # ---- Assemble outputs ----------------------------------------------
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # CSV 1: crossfit E2 (fold + pooled + contrast rows, tidy).
    csv_rows = []
    for design_name, (clusters, folds, policies) in designs.items():
        for policy in policies:
            entry = crossfit[design_name][policy["name"]]
            for fr in entry["folds"]:
                csv_rows.append({
                    "design": design_name, "policy": policy["name"],
                    "row_type": "fold", "fold": fr["fold"],
                    "n_cal_clusters": fr["n_cal_clusters"],
                    "n_fit_clusters": fr["n_fit_clusters"],
                    "n_test_clusters": fr["n_test_clusters"],
                    "lambda_crc": _round6(fr["lambda_crc"]),
                    "lambda_cert": _round6(fr["lambda_cert"]),
                    "lambda_final": _round6(fr["lambda_final"]),
                    "max_feasible_k": fr["max_feasible_k"],
                    "nontrivial": int(fr["nontrivial"]),
                    "nontrivial_folds_count": -1,
                    "U": _round6(fr["U_fold"]),
                    "U_ci_low": -1.0, "U_ci_high": -1.0,
                    "cluster_any_error_risk": _round6(
                        fr["cluster_any_error_risk"]),
                    "retained_supported": fr["retained_supported"],
                    "accepted_nonsupported":
                        fr["accepted_nonsupported"],
                    "total_supported": fr["total_supported"],
                    "contrast": "none", "point_estimate": -1.0,
                    "ci_low": -1.0, "ci_high": -1.0,
                    "p_value": -1.0, "p_holm": -1.0,
                })
            pooled = entry["pooled"]
            csv_rows.append({
                "design": design_name, "policy": policy["name"],
                "row_type": "pooled", "fold": -1,
                "n_cal_clusters": sum(f["n_cal_clusters"]
                                      for f in entry["folds"]),
                "n_fit_clusters": sum(f["n_fit_clusters"]
                                      for f in entry["folds"]),
                "n_test_clusters": pooled["total_test_clusters"],
                "lambda_crc": -1.0, "lambda_cert": -1.0,
                "lambda_final": -1.0,
                "max_feasible_k": min(f["max_feasible_k"]
                                      for f in entry["folds"]),
                "nontrivial": int(pooled["nontrivial_all_folds"]),
                "nontrivial_folds_count":
                    pooled["nontrivial_folds_count"],
                "U": _round6(pooled["U_pooled"]),
                "U_ci_low": _round6(entry["U_bootstrap_ci"][0]),
                "U_ci_high": _round6(entry["U_bootstrap_ci"][1]),
                "cluster_any_error_risk": _round6(
                    pooled["cluster_any_error_risk_pooled"]),
                "retained_supported": pooled["retained_supported"],
                "accepted_nonsupported":
                    pooled["accepted_nonsupported"],
                "total_supported": pooled["total_supported"],
                "contrast": "none", "point_estimate": -1.0,
                "ci_low": -1.0, "ci_high": -1.0,
                "p_value": -1.0, "p_holm": -1.0,
            })
    contrast_csv = [
        ("crossfit81", "mrv_vs_simple", "H2_mrv_vs_simple_81",
         h2.get("p_holm", -1.0)),
        ("crossfit81", "mrv_vs_logistic_foldfit",
         "mrv_vs_logistic_foldfit_81", -1.0),
        ("crossfit61_outofdev", "mrv61_vs_logistic_outofdev61",
         "mrv61_vs_logistic_outofdev61", -1.0),
    ]
    for design_name, policy_name, key, p_holm in contrast_csv:
        c = contrasts[key]
        csv_rows.append({
            "design": design_name, "policy": policy_name,
            "row_type": "contrast", "fold": -1,
            "n_cal_clusters": -1, "n_fit_clusters": -1,
            "n_test_clusters": -1,
            "lambda_crc": -1.0, "lambda_cert": -1.0,
            "lambda_final": -1.0, "max_feasible_k": -1,
            "nontrivial": -1, "nontrivial_folds_count": -1,
            "U": -1.0, "U_ci_low": -1.0, "U_ci_high": -1.0,
            "cluster_any_error_risk": -1.0,
            "retained_supported": -1, "accepted_nonsupported": -1,
            "total_supported": -1,
            "contrast": key,
            "point_estimate": c["point_estimate"],
            "ci_low": c["ci_low"], "ci_high": c["ci_high"],
            "p_value": c["p_value"], "p_holm": p_holm,
        })
    # Zero-NaN / finite assert over every numeric cell.
    for row in csv_rows:
        for k, v in row.items():
            if isinstance(v, float):
                assert math.isfinite(v), (k, v, row)
    crossfit_csv = out_dir / "n7_crossfit_e2.csv"
    with open(crossfit_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # CSV 2: logistic E1.
    e1_rows = []
    for row in logistic_e1_rows:
        e1_rows.append({
            "split": row["split"],
            "n_items": row["n_items"], "n_pairs": row["n_pairs"],
            "paired_objective": _round6(row["paired_objective"]),
            "brier": _round6(row["brier"]),
            "hinge": _round6(row["hinge"]),
            "paired_sx_rejection_q_frac": _round6(
                row["paired_sx_rejection_q_frac"]),
            "mean_q_S": _round6(row["mean_q_by_condition"]["S"]),
            "mean_q_C": _round6(row["mean_q_by_condition"]["C"]),
            "mean_q_X": _round6(row["mean_q_by_condition"]["X"]),
            "mean_q_I0": _round6(row["mean_q_by_condition"]["I0"]),
            "b0": _round6(beta[0]), "b1": _round6(beta[1]),
            "b2": _round6(beta[2]), "b3": _round6(beta[3]),
            "b4": _round6(beta[4]),
        })
    for row in e1_rows:
        for k, v in row.items():
            if isinstance(v, float):
                assert math.isfinite(v), (k, v)
    logistic_csv = out_dir / "n7_logistic_e1.csv"
    with open(logistic_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(e1_rows[0].keys()))
        writer.writeheader()
        writer.writerows(e1_rows)

    # LaTeX.
    tex = build_latex(crossfit, contrasts, logistic_e1_rows, holm_rows,
                      prevalence, design_info)
    assert "nan" not in tex.lower()
    tex_path = out_dir / "latex_tables_proposal_aligned.tex"
    tex_path.write_text(tex)

    # JSON summary.
    summary = {
        "step": "N7 Sprint 1 (Proposal Alignment, CPU only)",
        "script": "scripts/07_proposal_alignment_cpu.py",
        "repo": "yeatasim-cse9/medrisk-verify",
        "seed": SEED,
        "gpu_hours_used": 0.0,
        "design": design_info,
        "frozen_config": frozen,
        "schema_check": schema,
        "missing_in_cache": missing,
        "consistency_checks": consistency,
        "crossfit": crossfit,
        "contrasts": contrasts,
        "h1": h1,
        "h3a_scifact": h3a,
        "holm": {
            "family": ["H1", "H2", "H3a"],
            "note": ("Holm-Bonferroni across the three primary "
                     "contrasts (Proposal S2/S6.4), superseding the "
                     "N5 guide family {H1, H2}. H1/H3a recomputed "
                     "exactly as N5 (same items, code, 2000 paired "
                     "cluster bootstrap) with a fresh "
                     "default_rng(20261207) per contrast; N5 shared "
                     "one rng stream across H2->H1->E3, so CI/p may "
                     "differ in trailing digits. Point estimates "
                     "must and do match N5 (see consistency_checks)."),
            "rows": holm_rows,
        },
        "logistic_baseline": {
            "spec": ("q(E) = sigmoid(b0 + b1*a + b2*b + b3*k + b4*D), "
                     "unregularized MLE (Newton/IRLS), fitted on 200 "
                     "DEV canonical items, y = 1 iff condition S "
                     "(I0 y = 0)"),
            "coefficients": {f"b{i}": float(beta[i]) for i in range(5)},
            "fit_info": fit_info,
            "separation": separation,
            "e1": logistic_e1,
            "e1_reference_mrv_simple": e1_reference,
        },
        "prevalence_audits": prevalence,
        "csv_conventions": (
            "n7_crossfit_e2.csv: row_type in {fold, pooled, "
            "contrast}; sentinel -1 / -1.0 marks not-applicable "
            "numeric cells (e.g. pooled lambdas, contrast-row "
            "counts); contrast column is 'none' outside contrast "
            "rows; pooled nontrivial = nontrivial in ALL folds, "
            "with nontrivial_folds_count alongside; pooled "
            "n_cal_clusters sums the three calibration folds; "
            "p_holm filled only for the H2 contrast row."),
        "runtime_seconds": time.time() - t0,
        "generated_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"),
    }
    json_path = out_dir / "n7_proposal_alignment.json"
    with open(json_path, "w") as fh:
        json.dump(_jsonable(summary), fh, indent=1, allow_nan=False)
        fh.write("\n")

    for path in (crossfit_csv, logistic_csv, json_path, tex_path):
        print(f"[N7] wrote {path} ({path.stat().st_size} bytes)")
    print(f"[N7] DONE in {time.time() - t0:.1f}s, 0 GPU hours.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
