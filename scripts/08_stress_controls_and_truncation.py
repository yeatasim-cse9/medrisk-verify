"""MedRisk-Verify — N8: Stress controls & truncation sensitivity (Sprint 2).

FINAL experiment sprint. After N8, ALL experiments are frozen
permanently; no N0-N7 file is touched or overwritten by this script.
Hard GPU budget cap for Sprint 2: <= 3.0 Kaggle GPU-quota-hours
(expected ~1.0; project total stays < 7.5 / 40.0 h).

Three modules in one script:

Module A — Window-count-matched control (CPU ONLY, 0 GPU hrs).
  Proposal Section 5.1 maxima-bias control: a(E)/b(E) are maxima, and
  X items draw on 2 sources (~31 cached windows) and X2 on 4 sources
  (~63) vs S on 1 source (~16), mechanically inflating the maxima.
  From the frozen n2-profile-cache window primitives (28,626 rows),
  each X / X2 item's cached window set is truncated to the exact
  window count W_S of its paired S item (same cluster + proposed
  answer) under two deterministic rules:
    (1) balanced_per_source: first W_S//2 windows per source for X,
        first W_S//4 per source for X2 (document order within source);
    (2) top_overall: first W_S windows sorted by
        (window_idx, source_index).
  S/C/I0/DUP items are unchanged. a/b/k/D/V/q are recomputed with the
  exact frozen N2-v3 config. DISCLOSURE: BM25 rank is NOT in the
  cache (window_idx is the original candidate index = document
  order; the cached 16/source are the BM25 top-16 SET stored in
  document order), so both rules order by document order. The
  control matches window COUNT, which is the maxima-bias variable.
  Consistency assert: unmatched recomputation reproduces cached
  a/b/q within 1e-5 (cache rounded to 6dp) with 0 verdict mismatches.

Module B — Distractor stress test (Kaggle T4 GPU).
  Proposal Section 7 (Chen et al. [17], "never cut from the thesis").
  On the 20 DEV questions (200 canonical items), append k_dist in
  {1, 3} irrelevant distractor documents as extra sources, sampled
  deterministically (seed 20261207, without replacement per item,
  nested: k=1 uses the first of the k=3 sample) from OTHER questions'
  documents (strictly different cluster_id; 100% public, zero
  external API calls). Scored with the exact frozen Scorer C
  (Qwen/Qwen2.5-1.5B-Instruct + empty-context prior subtraction) and
  frozen MRV parameters. Clean k_dist=0 comes from the cache
  (asserted: DEV objective 0.151680, macro-F1 0.676113). Reports
  Delta q with 95% cluster-bootstrap CI, verdict flip rates
  (S -> non-S utility loss; non-S -> S safety breach), paired
  objective and F1s. Sampled distractor doc_ids + source cluster_ids
  are recorded in the summary JSON (IDs only, no text).

Module C — Truncation sensitivity (Kaggle T4 GPU).
  Answers the examiner objection "N2 had 91.3% truncation at
  max_windows=16 — did truncation cause f1_C = 0.071 and
  DUP_NEG -> S?" The 25 TEST questions (250 canonical + 25 DUP_NEG
  items) are evaluated at max_windows_per_source in {6, 16, 32} with
  Scorer C + frozen parameters. W=16 metrics come from the cache;
  W=6 and W=32 are scored fresh; a fresh W=16 rescore of the same
  275 items is the pipeline-identity check (max |Delta q| vs cache
  and verdict agreement reported; flagged prominently if
  max |Delta q| > 0.01). Truncation rate per W is
  1 - selected/candidate over the 275 items (pre-filter candidate
  denominator, as in N2's 91.3%).

Outputs (new files only):
  results/n8_window_matched.csv
  results/n8_distractor_stress.csv
  results/n8_truncation_sensitivity.csv
  results/n8_summary.json
  results/latex_tables_n8_stress.tex

Run on Kaggle GPU T4 (Internet ON, Secrets ON):

    CUDA_VISIBLE_DEVICES=0 python scripts/08_stress_controls_and_truncation.py \\
        --out_dir /kaggle/working/n8_out --auto_push

Local / offline checks (no GPU, no push, no secrets needed):

    python3 scripts/08_stress_controls_and_truncation.py --selftest
    python3 scripts/08_stress_controls_and_truncation.py \\
        --modules A --cache_dir ~/workspace/n7parquets --out_dir /tmp/n8check
    python3 scripts/08_stress_controls_and_truncation.py \\
        --modules B,C --dry_run --out_dir /tmp/n8check

Outputs are written under --out_dir (and --out_dir/results/). They are
copied into the repo results/ directory ONLY under --auto_push, which
then pull --rebases, updates CHECKPOINT.md (adds the N7 and N8 rows,
sets Current Stage "ALL EXPERIMENTS FROZEN — READY FOR MANUSCRIPT"),
pushes via utils/automation.py (never force-push) and sends a
Telegram summary. Each push step is guarded: a push failure leaves
the results in --out_dir and says so in the log.

GPU accounting convention (as N2/N6): quota-hours ~= wall-clock hours
of GPU work (model load + scoring) on T4x2 with CUDA_VISIBLE_DEVICES=0.
Cap guard: before GPU scoring, window counts are estimated from the
CPU selection pass; the run aborts if the estimate exceeds 2.5 h
(hard cap 3.0 h). B/C scoring checkpoints to Parquet under --out_dir
(resume-safe: already-scored item-configs are skipped).

ZERO-HALLUCINATION RULE: no raw evidence text is written to any
output (opaque doc IDs + numbers only — HealthContradict has no
licence). Without CUDA, or under --dry_run, GPU modules log
models_not_run and no numbers are faked; the script still exits 0
after Module A. Item-id set assertions against the cache abort
loudly on any MEI rebuild drift.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Repo root on sys.path (so `utils.automation` imports when run as a script)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# ---------------------------------------------------------------------------
# Frozen constants
# ---------------------------------------------------------------------------
SEED = 20261207
EXPECTED_FROZEN = {"beta": 0.0, "gamma": 0.25, "tau_0": 0.4,
                   "tau_x": 0.7, "eta": 0.0, "zeta": 1.0}
GPU_CAP_HOURS = 3.0
GPU_ABORT_ESTIMATE_HOURS = 2.5
EST_SEC_PER_WINDOW = 0.09   # conservative; N2 observed ~0.065 s/window
EST_OVERHEAD_SEC = 600.0    # model load + data bootstrap margin
MAX_WINDOWS_CLEAN = 16
N_BOOTSTRAP = 2000
RELEASE_TAG_N2 = "n2-profile-cache"
RELEASE_DOWNLOAD_BASE = ("https://github.com/yeatasim-cse9/medrisk-verify"
                         "/releases/download")
GITHUB_RAW_BASE = ("https://raw.githubusercontent.com/yeatasim-cse9/"
                   "medrisk-verify/main")
CANONICAL = ("S", "C", "X", "I0")
# Consistency targets from the frozen cache / N2-v3 manifest / N7.
DEV_OBJECTIVE_TARGET = 0.151680
DEV_MACRO_F1_TARGET = 0.676113
EXPECTED = {
    "mei_questions": 81, "mei_items_total": 1106,
    "dev_canonical_items": 200, "test_canonical_items": 250,
    "test_dup_neg_items": 25, "cache_window_rows": 28626,
    "cache_profile_rows": 1106,
}
OUTPUT_FILES = [
    "results/n8_window_matched.csv",
    "results/n8_distractor_stress.csv",
    "results/n8_truncation_sensitivity.csv",
    "results/n8_summary.json",
    "results/latex_tables_n8_stress.tex",
]


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Frozen pipeline helpers, imported verbatim (never duplicated).
n0 = _load_module("n0_module", "00_access_audit_splits_and_unit_tests.py")
n1 = _load_module("n1_module", "01_pilot_100_clusters.py")
n2 = _load_module("n2_module", "02_stance_and_profile_cache.py")
n3 = _load_module("n3_module", "03_baselines_and_native_eval.py")


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# Frozen config (local manifest first, GitHub-raw fallback; assert exact)
# ---------------------------------------------------------------------------
def load_frozen_config():
    """Return (frozen dict, source). Aborts loudly on any drift from
    the N2-v3 lock (beta=0, gamma=0.25, tau_0=0.4, tau_x=0.7, eta=0,
    zeta=1)."""
    data, source = None, None
    local = REPO_ROOT / "manifests" / "n2_dev_frozen_config.json"
    if local.exists():
        data = json.loads(local.read_text(encoding="utf-8"))
        source = f"local:{local}"
    if data is None:
        url = f"{GITHUB_RAW_BASE}/manifests/n2_dev_frozen_config.json"
        with urllib.request.urlopen(url, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        source = f"github-raw:{url}"
    frozen = data.get("frozen", {})
    for key, want in EXPECTED_FROZEN.items():
        got = frozen.get(key)
        if got is None or abs(float(got) - want) > 1e-9:
            raise ValueError(
                f"Frozen config mismatch: {key}={got!r}, expected "
                f"{want} (source {source}). Refusing to run N8 with a "
                f"drifted config.")
    return {k: float(frozen[k]) for k in EXPECTED_FROZEN}, source


# ---------------------------------------------------------------------------
# Cache loading (local --cache_dir first, else Release download)
# ---------------------------------------------------------------------------
def download_release_asset(tag: str, name: str, dest: Path) -> Path:
    url = f"{RELEASE_DOWNLOAD_BASE}/{tag}/{name}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url, headers={"User-Agent": "medrisk-verify-n8"})
    with urllib.request.urlopen(req, timeout=300) as resp, \
            open(dest, "wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    return dest


def get_cache_parquet(cache_dir: Path, name: str) -> Path:
    local = cache_dir / name
    if local.exists():
        print(f"[N8] using cached parquet {local}")
        return local
    print(f"[N8] downloading {name} from Release {RELEASE_TAG_N2} ...")
    return download_release_asset(RELEASE_TAG_N2, name, local)


def read_parquet_rows(path: Path) -> list:
    import pandas as pd

    df = pd.read_parquet(path)
    return df.to_dict("records")


def write_parquet_rows(rows: list, path: Path, columns: list) -> str:
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_parquet(path, index=False)
    return str(path)


def write_csv_rows(rows: list, fieldnames: list, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return str(path)


def assert_no_nans(rows: list, label: str) -> None:
    for row in rows:
        for key, val in row.items():
            if isinstance(val, float) and (math.isnan(val)
                                           or math.isinf(val)):
                raise ValueError(
                    f"NaN/Inf in {label} row {row} column {key}; "
                    f"refusing to write outputs.")


# ---------------------------------------------------------------------------
# Item ordering + profile/metric helpers
# ---------------------------------------------------------------------------
def item_sources(item_id: str) -> list:
    """Source doc_ids encoded in an MEI item_id
    (hc:{cluster}:{condition}:{doc|doc}:{answer})."""
    parts = str(item_id).split(":")
    return parts[3].split("|") if len(parts) >= 5 else []


def build_order_key(rec: dict, pos_doc: dict):
    """Sort key replicating n2.build_mei_items emission order:
    topic (string sort), answer yes-then-no, S/C/X/X/I0, and for the
    two X orders pos-first before neg-first. paired_objective /
    paired_sx_drop keep the LAST X per (cluster, answer), so this
    order is part of the frozen metric convention."""
    cond_ord = {"S": 0, "C": 1, "X": 2, "I0": 3}.get(rec["condition"], 9)
    ans_ord = {"yes": 0, "no": 1}.get(rec["proposed_answer"], 9)
    x_ord = 0
    if rec["condition"] == "X":
        srcs = item_sources(rec["item_id"])
        x_ord = 0 if srcs and srcs[0] == pos_doc.get(
            str(rec["cluster_id"])) else 1
    return (str(rec["cluster_id"]), ans_ord, cond_ord, x_ord)


def pos_doc_by_cluster(profile_rows: list) -> dict:
    pos = {}
    for r in profile_rows:
        if r["condition"] == "S":
            srcs = item_sources(r["item_id"])
            if srcs:
                pos[str(r["cluster_id"])] = srcs[0]
    return pos


def profile_record(item: dict, window_rows: list, frozen: dict) -> dict:
    """Frozen profile (a, b, D, h, k, s, q, V) from window primitives."""
    a, b, d = n2.item_aggregates(window_rows, frozen["beta"],
                                 frozen["gamma"])
    h, k, s, q, verdict = n2.profile_q(
        a, b, d, frozen["tau_0"], frozen["tau_x"], frozen["eta"],
        frozen["zeta"])
    return {
        "item_id": item["item_id"], "cluster_id": str(item["cluster_id"]),
        "split": item["split"], "condition": item["condition"],
        "proposed_answer": item["proposed_answer"],
        "a": a, "b": b, "D": d, "h": h, "k": k, "s": s, "q": q,
        "V": verdict, "n_windows": len(window_rows),
    }


def metric_bundle(canonical_records: list) -> dict:
    """Paired objective + rejection + F1s for canonical records in
    build order (frozen N2/N3 conventions, imported verbatim)."""
    q_by_id = {r["item_id"]: r["q"] for r in canonical_records}
    obj, brier, hinge, n_items, n_pairs = n2.paired_objective(
        q_by_id, canonical_records)
    frac, mean_drop, n_drop_pairs = n2.paired_sx_drop(
        q_by_id, canonical_records)
    mf1 = n3.macro_f1_x_vs_sc(canonical_records)
    fw = n3.four_way_f1(canonical_records)
    return {
        "paired_objective": round(obj, 6), "brier": round(brier, 6),
        "hinge": round(hinge, 6), "n_canonical_items": n_items,
        "n_pairs": n_pairs,
        "paired_sx_rejection_q_frac": round(frac, 6),
        "mean_sx_drop": round(mean_drop, 6),
        "macro_f1_x_vs_sc": mf1["macro_f1"], "f1_x_vs_sc": mf1["f1_x"],
        "four_way_macro_f1": fw["macro_f1"], "f1_S": fw["f1_S"],
        "f1_C": fw["f1_C"], "f1_X": fw["f1_X"], "f1_I": fw["f1_I"],
    }


# ---------------------------------------------------------------------------
# Module A — Window-count-matched control (CPU, cache only)
# ---------------------------------------------------------------------------
def truncate_windows(window_rows: list, condition: str, w_s: int,
                     rule: str) -> list:
    """Truncate one X/X2 item's cached windows to the paired S count.

    window_rows: dicts with source_id, source_index, window_idx,
    e_u/o_u/m_u/v_u. Rules (document order = window_idx ascending
    within source; BM25 rank is not cached — see module docstring):
      balanced_per_source: first W_S//2 per source (X) or W_S//4
        per source (X2);
      top_overall: first W_S sorted by (window_idx, source_index).
    Non-X/X2 conditions and rule 'unmatched' return rows unchanged."""
    if rule == "unmatched" or condition not in ("X", "X2"):
        return list(window_rows)
    if rule == "balanced_per_source":
        per_source = w_s // 2 if condition == "X" else w_s // 4
        by_source = defaultdict(list)
        for row in window_rows:
            by_source[row["source_index"]].append(row)
        kept = []
        for src_idx in sorted(by_source):
            rows = sorted(by_source[src_idx],
                          key=lambda r: int(r["window_idx"]))
            kept.extend(rows[:per_source])
        return kept
    if rule == "top_overall":
        rows = sorted(window_rows,
                      key=lambda r: (int(r["window_idx"]),
                                     r["source_index"]))
        return rows[:w_s]
    raise ValueError(f"Unknown Module A rule: {rule!r}")


def run_module_a(profile_rows: list, window_rows_all: list,
                 frozen: dict, notes: list) -> tuple:
    """Returns (csv_rows, summary_dict). CPU only, cache only."""
    print("[N8-A] Window-count-matched control (CPU, cache only) ...")
    pos_doc = pos_doc_by_cluster(profile_rows)

    # Cached windows per item, tagged with source_index (position in
    # the item's source list; first occurrence for duplicates).
    windows_by_item = defaultdict(list)
    src_index_cache = {}
    for row in window_rows_all:
        item_id = str(row["item_id"])
        if item_id not in src_index_cache:
            index_of = {}
            for i, doc in enumerate(item_sources(item_id)):
                index_of.setdefault(doc, i)
            src_index_cache[item_id] = index_of
        windows_by_item[item_id].append({
            "source_id": str(row["source_id"]),
            "source_index": src_index_cache[item_id].get(
                str(row["source_id"]), 0),
            "window_idx": int(row["window_idx"]),
            "e_u": float(row["e_u"]), "o_u": float(row["o_u"]),
            "m_u": float(row["m_u"]), "v_u": float(row["v_u"]),
        })

    # Paired S window count per (cluster, proposed_answer).
    w_s_by_key = {}
    for r in profile_rows:
        if r["condition"] == "S":
            w_s_by_key[(str(r["cluster_id"]),
                        r["proposed_answer"])] = len(
                windows_by_item.get(str(r["item_id"]), []))

    # Consistency assert: unmatched recomputation vs cached profiles.
    max_diff = {"a": 0.0, "b": 0.0, "D": 0.0, "q": 0.0}
    verdict_mismatches = 0
    unmatched_records = {}
    for r in profile_rows:
        item = {"item_id": str(r["item_id"]),
                "cluster_id": str(r["cluster_id"]),
                "split": r["split"], "condition": r["condition"],
                "proposed_answer": r["proposed_answer"]}
        rec = profile_record(
            item, windows_by_item.get(item["item_id"], []), frozen)
        unmatched_records[item["item_id"]] = rec
        for key in max_diff:
            max_diff[key] = max(max_diff[key],
                                abs(rec[key] - float(r[key])))
        if rec["V"] != r["V"]:
            verdict_mismatches += 1
    consistency = {
        "max_abs_diff_vs_cache": {k: round(v, 9)
                                  for k, v in max_diff.items()},
        "verdict_mismatches": verdict_mismatches,
        "n_items_checked": len(profile_rows),
        "tolerance": 1e-5,
    }
    print(f"[N8-A] unmatched recomputation vs cache: max|diff|="
          f"{max(max_diff.values()):.2e}, verdict mismatches="
          f"{verdict_mismatches}/{len(profile_rows)}")
    if max(max_diff.values()) > 1e-5 or verdict_mismatches != 0:
        raise ValueError(
            f"Module A consistency assert FAILED: max|diff|="
            f"{max(max_diff.values()):.3e} (tol 1e-5), verdict "
            f"mismatches={verdict_mismatches}. Cache or frozen config "
            f"has drifted; refusing to report matched-control numbers.")

    rules = ("unmatched", "balanced_per_source", "top_overall")
    records_by_rule = {}
    for rule in rules:
        records = []
        for r in profile_rows:
            item = {"item_id": str(r["item_id"]),
                    "cluster_id": str(r["cluster_id"]),
                    "split": r["split"], "condition": r["condition"],
                    "proposed_answer": r["proposed_answer"]}
            rows = windows_by_item.get(item["item_id"], [])
            if rule != "unmatched" and item["condition"] in ("X", "X2"):
                w_s = w_s_by_key[(item["cluster_id"],
                                  item["proposed_answer"])]
                rows = truncate_windows(rows, item["condition"], w_s,
                                        rule)
                records.append(profile_record(item, rows, frozen))
            else:
                records.append(unmatched_records[item["item_id"]])
        records_by_rule[rule] = records

    csv_rows = []
    headline = {}
    for split in ("dev", "cal", "test", "all"):
        for rule in rules:
            records = [r for r in records_by_rule[rule]
                       if split == "all" or r["split"] == split]
            canonical = sorted(
                (r for r in records if r["condition"] in CANONICAL),
                key=lambda r: build_order_key(r, pos_doc))
            row = {"split": split, "rule": rule,
                   "n_items": len(records)}
            for cond in ("S", "C", "X", "X2"):
                subset = [r for r in records
                          if r["condition"] == cond]
                row[f"n_{cond}"] = len(subset)
                row[f"mean_a_{cond}"] = round(
                    float(np.mean([r["a"] for r in subset])), 6) \
                    if subset else 0.0
                row[f"mean_b_{cond}"] = round(
                    float(np.mean([r["b"] for r in subset])), 6) \
                    if subset else 0.0
                row[f"mean_windows_{cond}"] = round(
                    float(np.mean([r["n_windows"] for r in subset])), 4) \
                    if subset else 0.0
            row.update(metric_bundle(canonical))
            csv_rows.append(row)
            if split in ("test", "all"):
                headline[f"{split}:{rule}"] = {
                    k: row[k] for k in (
                        "macro_f1_x_vs_sc", "paired_objective",
                        "paired_sx_rejection_q_frac", "mean_a_X",
                        "mean_b_X", "mean_a_X2", "mean_b_X2",
                        "mean_windows_X", "mean_windows_X2",
                        "four_way_macro_f1", "f1_C")}
            print(f"[N8-A] {split:4s} {rule:20s} "
                  f"macroF1={row['macro_f1_x_vs_sc']:.4f} "
                  f"obj={row['paired_objective']:.4f} "
                  f"rej={row['paired_sx_rejection_q_frac']:.4f} "
                  f"mean_b_X={row['mean_b_X']:.4f} "
                  f"mean_b_X2={row['mean_b_X2']:.4f}")
    assert_no_nans(csv_rows, "n8_window_matched.csv")
    notes.append(
        "Module A ordering disclosure: BM25 rank is not in the cache "
        "(window_idx = original candidate index, document order); "
        "both truncation rules order by document order. The control "
        "matches window COUNT (the maxima-bias variable).")
    summary = {
        "status": "DONE", "consistency": consistency,
        "headline_test_all": headline,
        "ordering_disclosure": (
            "BM25 rank not cached; window_idx is the original "
            "candidate index (document order). balanced_per_source "
            "keeps the first W_S//2 (X) / W_S//4 (X2) windows per "
            "source in document order; top_overall keeps the first "
            "W_S by (window_idx, source_index)."),
        "w_s_mean": round(float(np.mean(list(w_s_by_key.values()))), 4),
    }
    return csv_rows, summary


MODULE_A_FIELDS = [
    "split", "rule", "n_items", "n_canonical_items", "n_pairs",
    "n_S", "mean_a_S", "mean_b_S", "mean_windows_S",
    "n_C", "mean_a_C", "mean_b_C", "mean_windows_C",
    "n_X", "mean_a_X", "mean_b_X", "mean_windows_X",
    "n_X2", "mean_a_X2", "mean_b_X2", "mean_windows_X2",
    "macro_f1_x_vs_sc", "f1_x_vs_sc", "four_way_macro_f1",
    "f1_S", "f1_C", "f1_X", "f1_I",
    "paired_objective", "brier", "hinge",
    "paired_sx_rejection_q_frac", "mean_sx_drop",
]


# ---------------------------------------------------------------------------
# MEI rebuild (Modules B/C; same code path as N3/N6)
# ---------------------------------------------------------------------------
def build_mei(raw_dir: Path, notes: list, warnings: list):
    """Bootstrap raw data + rebuild the full MEI. Returns
    (items_in_build_order, stance_data, mei_report). Fails loudly on
    any count drift or empty-evidence item."""
    bootstrap = n1.bootstrap_raw_data(raw_dir, notes, warnings,
                                      dry_run=False)
    print(f"[N8] bootstrap: {bootstrap}")
    hc_records, load_notes = n0.load_healthcontradict_records(raw_dir, {})
    notes.extend(load_notes)
    if hc_records is None:
        raise ValueError("HealthContradict rows not loaded after "
                         "bootstrap.")
    stance_data, stance_notes = n2.load_stance_text_map(raw_dir)
    notes.extend(stance_notes)
    if stance_data["n_with_stance"] == 0:
        raise ValueError("doc-all-stance.csv has 0 rows with a "
                         "recognised stance; MEI cannot be built.")
    contradict_rows, contra_notes = n0.load_doc_contradict(raw_dir)
    notes.extend(contra_notes)
    splits = n0.build_components_and_splits(hc_records, {})
    if splits.get("status") != "built":
        raise ValueError("HealthContradict component split not built: "
                         f"{splits.get('notes')}.")
    items, mei_report, mei_error = n2.build_mei_items(
        hc_records, stance_data, contradict_rows, splits)
    if mei_error:
        raise ValueError(f"MEI build failed: {mei_error}")
    for key, want in (("n_questions", EXPECTED["mei_questions"]),
                      ("n_items_total", EXPECTED["mei_items_total"])):
        got = mei_report.get(key)
        if got != want:
            raise ValueError(f"MEI {key}={got}, expected {want}; "
                             f"refusing to score a different MEI set.")
    if mei_report["hc_empty_non_i0_count"] != 0:
        raise ValueError(
            f"{mei_report['hc_empty_non_i0_count']} non-I0 MEI items "
            f"have empty evidence (hard evidence-join assertion).")
    notes.append(f"MEI rebuilt: {mei_report['n_questions']} questions, "
                 f"{mei_report['n_items_total']} items.")
    return items, stance_data, mei_report


def assert_item_set(items: list, profile_rows: list, split: str,
                    conditions: tuple, label: str) -> None:
    """Rebuilt item_id set must equal the cache set exactly."""
    rebuilt = {it["item_id"] for it in items}
    cached = {str(r["item_id"]) for r in profile_rows
              if r["split"] == split and r["condition"] in conditions}
    if rebuilt != cached:
        raise ValueError(
            f"{label} item_id set mismatch vs cache: rebuilt="
            f"{len(rebuilt)}, cached={len(cached)}, "
            f"rebuilt-only={sorted(rebuilt - cached)[:5]}, "
            f"cached-only={sorted(cached - rebuilt)[:5]}. Aborting "
            f"before GPU inference.")


# ---------------------------------------------------------------------------
# Distractor sampling (Module B; deterministic, IDs only in outputs)
# ---------------------------------------------------------------------------
def build_distractor_pool(stance_data: dict) -> list:
    """All HC documents as (cluster_id, doc_id, text), sorted by
    (cluster_id, doc_id) for deterministic sampling. Text stays in
    memory only; outputs record IDs, never text."""
    pool = []
    for (topic, doc_id), entry in stance_data.get(
            "by_topic_doc", {}).items():
        text = (entry.get("text") or "").strip()
        if text:
            pool.append((str(topic), str(doc_id), text))
    pool.sort(key=lambda t: (t[0], t[1]))
    return pool


def sample_distractors(items: list, pool: list, k_max: int = 3,
                       seed: int = SEED) -> dict:
    """Per item, sample k_max distractor docs without replacement
    from pool entries whose cluster_id != item cluster_id (and whose
    doc_id is not already a source of the item). Nested design:
    k_dist=1 uses the first sampled doc, k_dist=3 uses all three.
    Returns {item_id: [(cluster_id, doc_id, text), ...]}."""
    rng = np.random.default_rng(seed)
    pool_clusters = np.array([p[0] for p in pool])
    sampled = {}
    for item in items:
        own_docs = {s["doc_id"] for s in item["sources"]}
        eligible = [i for i in range(len(pool))
                    if pool_clusters[i] != str(item["cluster_id"])
                    and pool[i][1] not in own_docs]
        if len(eligible) < k_max:
            raise ValueError(
                f"Distractor pool too small for item "
                f"{item['item_id']}: {len(eligible)} eligible.")
        chosen = rng.choice(np.array(eligible), size=k_max,
                            replace=False)
        sampled[item["item_id"]] = [pool[int(i)] for i in chosen]
    return sampled


def augmented_item(item: dict, distractors: list) -> dict:
    """Copy of item with distractor documents appended as extra
    sources (doc_id 'distractor:<orig_doc_id>')."""
    aug = dict(item)
    aug["sources"] = list(item["sources"]) + [
        {"doc_id": f"distractor:{doc_id}", "stance": "distractor",
         "text": text}
        for _cluster, doc_id, text in distractors]
    return aug


# ---------------------------------------------------------------------------
# Checkpointed GPU scoring runner (Modules B/C)
# ---------------------------------------------------------------------------
CHECKPOINT_COLUMNS = ["item_id", "config", "source_id", "window_idx",
                      "e_u", "o_u", "n_u", "m_u", "v_u"]
SELSTATS_COLUMNS = ["item_id", "config", "n_candidate", "n_selected"]


class GpuScorer:
    """Scorer C (Qwen2.5-1.5B + prior subtraction) with Parquet
    checkpointing. Jobs are (config_label, item, max_windows); the
    CPU window-selection pass runs first (counts feed the cap
    guard), then unscored jobs are scored on GPU."""

    def __init__(self, device: str, checkpoint_path: Path,
                 selstats_path: Path, frozen: dict):
        self.device = device
        self.checkpoint_path = checkpoint_path
        self.selstats_path = selstats_path
        self.frozen = frozen
        self.qwen = None
        self.gpu_wall_seconds = 0.0
        self.model_load_seconds = 0.0
        self.device_name = None
        self.done = {}        # (item_id, config) -> [window rows]
        self.selstats = {}    # (item_id, config) -> (n_cand, n_sel)
        if checkpoint_path.exists():
            for row in read_parquet_rows(checkpoint_path):
                key = (str(row["item_id"]), str(row["config"]))
                self.done.setdefault(key, []).append({
                    "source_id": str(row["source_id"]),
                    "window_idx": int(row["window_idx"]),
                    "e_u": float(row["e_u"]), "o_u": float(row["o_u"]),
                    "m_u": float(row["m_u"]), "v_u": float(row["v_u"])})
            print(f"[N8] checkpoint {checkpoint_path.name}: "
                  f"{len(self.done)} item-configs already scored "
                  f"(resume).")
        if selstats_path.exists():
            for row in read_parquet_rows(selstats_path):
                self.selstats[(str(row["item_id"]),
                               str(row["config"]))] = (
                    int(row["n_candidate"]), int(row["n_selected"]))

    def _flush(self):
        rows = []
        for (item_id, config), win_rows in sorted(self.done.items()):
            for r in win_rows:
                rows.append({"item_id": item_id, "config": config,
                             **r})
        write_parquet_rows(rows, self.checkpoint_path,
                           CHECKPOINT_COLUMNS)
        stats = [{"item_id": i, "config": c, "n_candidate": nc,
                  "n_selected": ns}
                 for (i, c), (nc, ns) in sorted(self.selstats.items())]
        write_parquet_rows(stats, self.selstats_path, SELSTATS_COLUMNS)

    def ensure_model(self):
        if self.qwen is not None:
            return
        import torch

        self.device_name = torch.cuda.get_device_name(self.device)
        errors = {}
        t0 = time.perf_counter()
        self.qwen = n1.load_qwen(self.device, errors)
        self.model_load_seconds = time.perf_counter() - t0
        self.gpu_wall_seconds += self.model_load_seconds
        if self.qwen is None:
            raise ValueError(f"Qwen load failed: {errors}")
        print(f"[N8] Scorer C loaded on {self.device_name} in "
              f"{self.model_load_seconds:.1f}s.")

    def run_jobs(self, jobs: list, label: str) -> dict:
        """jobs: [(config_label, item, max_windows)]. Returns
        {(item_id, config): window_rows}. Selection (CPU) runs for
        every job first so the cap guard sees true window counts;
        already-checkpointed jobs skip GPU scoring."""
        prepared = []
        total_windows_todo = 0
        for config, item, max_windows in jobs:
            scored, n_candidate, _sel = n2.windows_for_item(
                item, max_windows)
            key = (item["item_id"], config)
            self.selstats[key] = (int(n_candidate), len(scored))
            prepared.append((config, item, scored))
            if key not in self.done:
                total_windows_todo += len(scored)
        n_todo = sum(1 for config, item, _s in prepared
                     if (item["item_id"], config) not in self.done)
        est_hours = (total_windows_todo * EST_SEC_PER_WINDOW
                     + EST_OVERHEAD_SEC) / 3600.0
        print(f"[N8-{label}] jobs={len(jobs)} todo={n_todo} "
              f"windows_todo={total_windows_todo} "
              f"estimate={est_hours:.3f}h (abort > "
              f"{GPU_ABORT_ESTIMATE_HOURS}h, hard cap "
              f"{GPU_CAP_HOURS}h)")
        if est_hours > GPU_ABORT_ESTIMATE_HOURS:
            raise ValueError(
                f"GPU cap guard: estimated {est_hours:.2f}h for "
                f"Module {label} exceeds abort threshold "
                f"{GPU_ABORT_ESTIMATE_HOURS}h (hard cap "
                f"{GPU_CAP_HOURS}h). Aborting before GPU scoring.")
        if n_todo:
            self.ensure_model()
        t0 = time.perf_counter()
        scored_count = 0
        for config, item, scored in prepared:
            key = (item["item_id"], config)
            if key in self.done:
                continue
            rows, _secs, _prior, _mass = n2.score_item_windows(
                self.qwen, item, scored, self.device)
            self.done[key] = [{
                "source_id": r["source_id"],
                "window_idx": r["window_idx"], "e_u": r["e_u"],
                "o_u": r["o_u"], "m_u": r["m_u"], "v_u": r["v_u"]}
                for r in rows]
            scored_count += 1
            if scored_count % 25 == 0:
                self._flush()
                print(f"[N8-{label}] scored {scored_count}/{n_todo} "
                      f"item-configs (checkpoint flushed).")
        elapsed = time.perf_counter() - t0
        self.gpu_wall_seconds += elapsed
        self._flush()
        print(f"[N8-{label}] scoring done: {scored_count} new "
              f"item-configs in {elapsed:.1f}s; cumulative GPU wall "
              f"{self.gpu_wall_seconds:.1f}s "
              f"({self.gpu_wall_seconds / 3600.0:.3f} quota-h est.).")
        return {(item["item_id"], config):
                self.done[(item["item_id"], config)]
                for config, item, _s in prepared}

    def records_for(self, jobs: list, window_rows_by_key: dict) -> list:
        """Frozen profile records for jobs, in job order."""
        records = []
        for config, item, _mw in jobs:
            rows = window_rows_by_key[(item["item_id"], config)]
            records.append(profile_record(item, rows, self.frozen))
        return records


# ---------------------------------------------------------------------------
# Module B — Distractor stress test (GPU, DEV)
# ---------------------------------------------------------------------------
def cluster_bootstrap_mean_ci(values_by_cluster: dict,
                              n_bootstrap: int = N_BOOTSTRAP,
                              seed: int = SEED) -> tuple:
    """Percentile 95% CI for the item-mean, resampling whole clusters
    with replacement. values_by_cluster: {cluster_id: [values]}."""
    clusters = sorted(values_by_cluster)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(clusters), size=len(clusters))
        vals = [v for i in idx for v in values_by_cluster[clusters[i]]]
        means.append(float(np.mean(vals)))
    return (round(float(np.percentile(means, 2.5)), 6),
            round(float(np.percentile(means, 97.5)), 6))


def run_module_b(items: list, stance_data: dict, profile_rows: list,
                 scorer: GpuScorer, frozen: dict, notes: list) -> tuple:
    """Returns (csv_rows, summary_dict)."""
    print("[N8-B] Distractor stress test (DEV, GPU) ...")
    dev_items = [it for it in items if it["split"] == "dev"
                 and it["condition"] in CANONICAL]
    if len(dev_items) != EXPECTED["dev_canonical_items"]:
        raise ValueError(f"DEV canonical items={len(dev_items)}, "
                         f"expected {EXPECTED['dev_canonical_items']}.")
    assert_item_set(dev_items, profile_rows, "dev", CANONICAL,
                    "Module B DEV canonical")
    pos_doc = pos_doc_by_cluster(profile_rows)

    # Clean k_dist=0 from cache; assert frozen consistency targets.
    cache_by_id = {str(r["item_id"]): r for r in profile_rows}
    clean_records = []
    for it in dev_items:
        r = cache_by_id[it["item_id"]]
        clean_records.append({
            "item_id": it["item_id"],
            "cluster_id": str(it["cluster_id"]), "split": "dev",
            "condition": it["condition"],
            "proposed_answer": it["proposed_answer"],
            "a": float(r["a"]), "b": float(r["b"]), "D": float(r["D"]),
            "q": float(r["q"]), "V": r["V"]})
    clean_metrics = metric_bundle(clean_records)
    consistency = {
        "clean_paired_objective": clean_metrics["paired_objective"],
        "clean_objective_target": DEV_OBJECTIVE_TARGET,
        "clean_macro_f1_x_vs_sc": clean_metrics["macro_f1_x_vs_sc"],
        "clean_macro_f1_target": DEV_MACRO_F1_TARGET,
    }
    if (abs(clean_metrics["paired_objective"]
            - DEV_OBJECTIVE_TARGET) > 1e-6
            or abs(clean_metrics["macro_f1_x_vs_sc"]
                   - DEV_MACRO_F1_TARGET) > 1e-6):
        raise ValueError(
            f"Module B clean-cache consistency FAILED: objective="
            f"{clean_metrics['paired_objective']} (target "
            f"{DEV_OBJECTIVE_TARGET}), macroF1="
            f"{clean_metrics['macro_f1_x_vs_sc']} (target "
            f"{DEV_MACRO_F1_TARGET}).")
    print(f"[N8-B] clean cache check ok: obj="
          f"{clean_metrics['paired_objective']:.6f} macroF1="
          f"{clean_metrics['macro_f1_x_vs_sc']:.6f}")

    pool = build_distractor_pool(stance_data)
    sampled = sample_distractors(dev_items, pool, k_max=3, seed=SEED)
    sampling_record = {
        it["item_id"]: [
            {"doc_id": doc_id, "source_cluster_id": cluster}
            for cluster, doc_id, _text in sampled[it["item_id"]]]
        for it in dev_items}
    notes.append(f"Module B distractor pool: {len(pool)} documents; "
                 f"nested sampling (k=1 is the first of k=3), seed "
                 f"{SEED}, own cluster excluded.")

    jobs = []
    for k_dist in (1, 3):
        for it in dev_items:
            jobs.append((f"k{k_dist}",
                         augmented_item(it, sampled[it["item_id"]]
                                        [:k_dist]),
                         MAX_WINDOWS_CLEAN))
    window_rows = scorer.run_jobs(jobs, "B")

    clean_by_id = {r["item_id"]: r for r in clean_records}
    csv_rows = []
    summary_by_k = {}
    for k_dist in (0, 1, 3):
        if k_dist == 0:
            records = clean_records
        else:
            k_jobs = [j for j in jobs if j[0] == f"k{k_dist}"]
            records = scorer.records_for(k_jobs, window_rows)
        metrics = metric_bundle(records)
        deltas = [r["q"] - clean_by_id[r["item_id"]]["q"]
                  for r in records]
        flips = [r for r in records
                 if r["V"] != clean_by_id[r["item_id"]]["V"]]
        s_to_nons = [r for r in records
                     if clean_by_id[r["item_id"]]["V"] == "S"
                     and r["V"] != "S"]
        nons_to_s = [r for r in records
                     if clean_by_id[r["item_id"]]["V"] != "S"
                     and r["V"] == "S"]
        n_clean_s = sum(1 for r in clean_records if r["V"] == "S")
        if k_dist == 0:
            ci_low = ci_high = 0.0
        else:
            by_cluster = defaultdict(list)
            for r, d in zip(records, deltas):
                by_cluster[r["cluster_id"]].append(d)
            ci_low, ci_high = cluster_bootstrap_mean_ci(by_cluster)
        flips_by_condition = dict(Counter(
            clean_by_id[r["item_id"]]["condition"] for r in flips))
        row = {
            "k_dist": k_dist, "n_items": len(records),
            "mean_q": round(float(np.mean([r["q"] for r in records])), 6),
            "mean_delta_q": round(float(np.mean(deltas)), 6),
            "median_delta_q": round(float(np.median(deltas)), 6),
            "delta_q_ci_low": ci_low, "delta_q_ci_high": ci_high,
            "verdict_flip_rate": round(len(flips) / len(records), 6),
            "n_flips": len(flips),
            "s_to_nons_count": len(s_to_nons),
            "s_to_nons_rate_of_clean_s": round(
                len(s_to_nons) / n_clean_s, 6) if n_clean_s else 0.0,
            "nons_to_s_count": len(nons_to_s),
            "nons_to_s_rate": round(
                len(nons_to_s) / (len(records) - n_clean_s), 6)
            if len(records) > n_clean_s else 0.0,
            **metrics,
        }
        csv_rows.append(row)
        summary_by_k[str(k_dist)] = {
            **row, "flips_by_condition": flips_by_condition,
            "n_clean_verdict_s": n_clean_s}
        print(f"[N8-B] k_dist={k_dist}: mean_dq={row['mean_delta_q']:+.4f} "
              f"[{ci_low:+.4f}, {ci_high:+.4f}] "
              f"flips={len(flips)}/{len(records)} "
              f"S->nonS={len(s_to_nons)} nonS->S={len(nons_to_s)} "
              f"obj={row['paired_objective']:.4f} "
              f"macroF1={row['macro_f1_x_vs_sc']:.4f} "
              f"f1_C={row['f1_C']:.4f}")
    assert_no_nans(csv_rows, "n8_distractor_stress.csv")
    summary = {
        "status": "DONE", "consistency": consistency,
        "pool_size": len(pool), "by_k_dist": summary_by_k,
        "sampling_record_doc_ids_only": sampling_record,
        "design": ("Nested sampling: 3 distractors sampled per item "
                   "(seed 20261207, without replacement, own cluster "
                   "excluded); k_dist=1 appends the first, k_dist=3 "
                   "appends all three, as extra sources with full "
                   "document text; windows top-16/source as frozen."),
    }
    return csv_rows, summary


MODULE_B_FIELDS = [
    "k_dist", "n_items", "n_canonical_items", "n_pairs", "mean_q",
    "mean_delta_q", "median_delta_q", "delta_q_ci_low",
    "delta_q_ci_high", "verdict_flip_rate", "n_flips",
    "s_to_nons_count", "s_to_nons_rate_of_clean_s",
    "nons_to_s_count", "nons_to_s_rate",
    "paired_objective", "brier", "hinge",
    "paired_sx_rejection_q_frac", "mean_sx_drop",
    "macro_f1_x_vs_sc", "f1_x_vs_sc", "four_way_macro_f1",
    "f1_S", "f1_C", "f1_X", "f1_I",
]


# ---------------------------------------------------------------------------
# Module C — Truncation sensitivity (GPU, TEST)
# ---------------------------------------------------------------------------
def run_module_c(items: list, profile_rows: list, window_rows_all: list,
                 scorer: GpuScorer, frozen: dict,
                 notes: list) -> tuple:
    """Returns (csv_rows, summary_dict)."""
    print("[N8-C] Truncation sensitivity (TEST, GPU) ...")
    test_items = [it for it in items if it["split"] == "test"
                  and it["condition"] in CANONICAL]
    dupneg_items = [it for it in items if it["split"] == "test"
                    and it["condition"] == "DUP_NEG"]
    if len(test_items) != EXPECTED["test_canonical_items"]:
        raise ValueError(f"TEST canonical items={len(test_items)}, "
                         f"expected {EXPECTED['test_canonical_items']}.")
    if len(dupneg_items) != EXPECTED["test_dup_neg_items"]:
        raise ValueError(f"TEST DUP_NEG items={len(dupneg_items)}, "
                         f"expected {EXPECTED['test_dup_neg_items']}.")
    assert_item_set(test_items, profile_rows, "test", CANONICAL,
                    "Module C TEST canonical")
    assert_item_set(dupneg_items, profile_rows, "test", ("DUP_NEG",),
                    "Module C TEST DUP_NEG")
    all_items = test_items + dupneg_items
    cache_by_id = {str(r["item_id"]): r for r in profile_rows}
    cached_window_count = Counter(str(r["item_id"])
                                  for r in window_rows_all)

    def cache_record(it):
        r = cache_by_id[it["item_id"]]
        return {"item_id": it["item_id"],
                "cluster_id": str(it["cluster_id"]), "split": "test",
                "condition": it["condition"],
                "proposed_answer": it["proposed_answer"],
                "a": float(r["a"]), "b": float(r["b"]),
                "D": float(r["D"]), "q": float(r["q"]), "V": r["V"]}

    # Fresh scoring: W=6, W=32, plus W=16 identity rescore.
    jobs = []
    for w in (6, 16, 32):
        for it in all_items:
            jobs.append((f"W{w}", it, w))
    window_rows = scorer.run_jobs(jobs, "C")

    # Selection-count assertion: fresh W=16 selection must reproduce
    # the cached window counts item by item.
    count_mismatches = []
    for it in all_items:
        _nc, n_sel = scorer.selstats[(it["item_id"], "W16")]
        if n_sel != cached_window_count.get(it["item_id"], 0):
            count_mismatches.append(it["item_id"])
    if count_mismatches:
        raise ValueError(
            f"Module C W=16 selection-count mismatch on "
            f"{len(count_mismatches)}/275 items (e.g. "
            f"{count_mismatches[:3]}); MEI/window rebuild has "
            f"drifted from the frozen cache. Aborting.")
    print("[N8-C] W=16 selection counts match cache on 275/275 items.")

    # Pipeline-identity check: fresh W=16 vs cache.
    fresh16 = {r["item_id"]: r for r in scorer.records_for(
        [j for j in jobs if j[0] == "W16"], window_rows)}
    dq = [abs(fresh16[it["item_id"]]["q"]
              - float(cache_by_id[it["item_id"]]["q"]))
          for it in all_items]
    verdict_agree = sum(
        1 for it in all_items
        if fresh16[it["item_id"]]["V"] == cache_by_id[it["item_id"]]["V"])
    identity = {
        "max_abs_delta_q": round(max(dq), 6),
        "mean_abs_delta_q": round(float(np.mean(dq)), 6),
        "verdict_agreement": f"{verdict_agree}/{len(all_items)}",
        "flag_max_delta_q_gt_0.01": bool(max(dq) > 0.01),
    }
    print(f"[N8-C] W=16 identity check: max|dq|={max(dq):.6f} "
          f"mean|dq|={float(np.mean(dq)):.6f} verdict agreement "
          f"{verdict_agree}/{len(all_items)}"
          + ("  *** FLAG: max|dq| > 0.01 ***"
             if max(dq) > 0.01 else ""))
    if identity["flag_max_delta_q_gt_0.01"]:
        notes.append(
            "WARNING Module C identity check: fresh W=16 max|Delta q| "
            f"= {max(dq):.4f} > 0.01 vs cache; investigate pipeline "
            "drift before interpreting W=6/32 deltas.")

    csv_rows = []
    summary_by_w = {}
    for w in (6, 16, 32):
        if w == 16:
            canonical = [cache_record(it) for it in test_items]
            dupneg = [cache_record(it) for it in dupneg_items]
            source = "cache"
        else:
            w_jobs = [j for j in jobs if j[0] == f"W{w}"]
            records = scorer.records_for(w_jobs, window_rows)
            canonical = records[:len(test_items)]
            dupneg = records[len(test_items):]
            source = "fresh_gpu"
        metrics = metric_bundle(canonical)
        n_candidate = sum(scorer.selstats[(it["item_id"], f"W{w}")][0]
                          for it in all_items)
        n_selected = sum(scorer.selstats[(it["item_id"], f"W{w}")][1]
                         for it in all_items)
        truncation_pct = round(
            100.0 * (1.0 - n_selected / n_candidate), 4) \
            if n_candidate else 0.0
        dup_counts = Counter(r["V"] for r in dupneg)
        row = {
            "max_windows_per_source": w, "source": source,
            "n_items": len(all_items),
            "n_candidate_windows": n_candidate,
            "n_selected_windows": n_selected,
            "truncation_rate_pct": truncation_pct,
            **metrics,
            "dupneg_verdict_S": dup_counts.get("S", 0),
            "dupneg_verdict_C": dup_counts.get("C", 0),
            "dupneg_verdict_X": dup_counts.get("X", 0),
            "dupneg_verdict_I": dup_counts.get("I", 0),
            "dupneg_frac_S": round(
                dup_counts.get("S", 0) / len(dupneg), 6),
        }
        csv_rows.append(row)
        summary_by_w[str(w)] = row
        print(f"[N8-C] W={w:2d} ({source}): trunc="
              f"{truncation_pct:.2f}% obj={row['paired_objective']:.4f} "
              f"macroF1={row['macro_f1_x_vs_sc']:.4f} "
              f"fourway={row['four_way_macro_f1']:.4f} "
              f"f1_C={row['f1_C']:.4f} "
              f"DUP_NEG->S={row['dupneg_verdict_S']}/25")
    assert_no_nans(csv_rows, "n8_truncation_sensitivity.csv")
    summary = {
        "status": "DONE", "by_max_windows": summary_by_w,
        "w16_identity_check": identity,
        "design": ("W=16 metrics from frozen cache; W=6/W=32 fresh "
                   "Scorer C; fresh W=16 rescore is the identity "
                   "check. Truncation = 1 - selected/candidate "
                   "(pre-filter candidates) over 275 TEST items."),
    }
    return csv_rows, summary


MODULE_C_FIELDS = [
    "max_windows_per_source", "source", "n_items",
    "n_canonical_items", "n_pairs", "n_candidate_windows",
    "n_selected_windows", "truncation_rate_pct",
    "paired_objective", "brier", "hinge",
    "paired_sx_rejection_q_frac", "mean_sx_drop",
    "macro_f1_x_vs_sc", "f1_x_vs_sc", "four_way_macro_f1",
    "f1_S", "f1_C", "f1_X", "f1_I",
    "dupneg_verdict_S", "dupneg_verdict_C", "dupneg_verdict_X",
    "dupneg_verdict_I", "dupneg_frac_S",
]


# ---------------------------------------------------------------------------
# LaTeX tables (booktabs; completed modules only)
# ---------------------------------------------------------------------------
def _f3(x) -> str:
    return f"{float(x):.3f}"


def build_latex(module_a_rows, module_b_rows, module_c_rows) -> str:
    lines = [
        "% N8 stress controls & truncation sensitivity (Sprint 2, "
        "final experiment sprint).",
        "% Generated by scripts/08_stress_controls_and_truncation.py; "
        "numbers are exact run outputs.",
        "",
    ]
    if module_a_rows:
        lines += [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Window-count-matched control (Module A, CPU, "
            "frozen cache). X/X$_2$ window sets truncated to the "
            "paired S window count $W_S$; ordering by document order "
            "(BM25 rank is not cached), so the control matches window "
            "count, the maxima-bias variable.}",
            "\\label{tab:n8-window-matched}",
            "\\begin{tabular}{llrrrrrr}",
            "\\toprule",
            "Split & Rule & Macro-F1 & Objective & Rejection & "
            "$\\bar a_X$ & $\\bar b_X$ & $\\bar b_{X_2}$ \\\\",
            "\\midrule",
        ]
        for row in module_a_rows:
            if row["split"] not in ("test", "all"):
                continue
            rule = row["rule"].replace("_", "\\_")
            lines.append(
                f"{row['split']} & {rule} & "
                f"{_f3(row['macro_f1_x_vs_sc'])} & "
                f"{_f3(row['paired_objective'])} & "
                f"{_f3(row['paired_sx_rejection_q_frac'])} & "
                f"{_f3(row['mean_a_X'])} & {_f3(row['mean_b_X'])} & "
                f"{_f3(row['mean_b_X2'])} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    if module_b_rows:
        lines += [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Distractor stress test (Module B, 20 DEV "
            "questions, 200 canonical items). $k_{\\mathrm{dist}}$ "
            "irrelevant documents from other questions appended as "
            "extra sources (nested sampling, seed 20261207); clean "
            "$k_{\\mathrm{dist}}=0$ from the frozen cache. "
            "$\\Delta q$ CI is a 95\\% cluster bootstrap over 20 "
            "clusters.}",
            "\\label{tab:n8-distractor}",
            "\\begin{tabular}{rrrrrrr}",
            "\\toprule",
            "$k_{\\mathrm{dist}}$ & Mean $\\Delta q$ [95\\% CI] & "
            "Flip rate & S$\\to$non-S & non-S$\\to$S & Objective & "
            "Macro-F1 \\\\",
            "\\midrule",
        ]
        for row in module_b_rows:
            lines.append(
                f"{row['k_dist']} & {_f3(row['mean_delta_q'])} "
                f"[{_f3(row['delta_q_ci_low'])}, "
                f"{_f3(row['delta_q_ci_high'])}] & "
                f"{_f3(row['verdict_flip_rate'])} & "
                f"{row['s_to_nons_count']} & "
                f"{row['nons_to_s_count']} & "
                f"{_f3(row['paired_objective'])} & "
                f"{_f3(row['macro_f1_x_vs_sc'])} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    if module_c_rows:
        lines += [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Truncation sensitivity (Module C, 25 TEST "
            "questions, 250 canonical + 25 DUP\\_NEG items). "
            "$W$ = max windows per source; $W{=}16$ from the frozen "
            "cache, $W\\in\\{6,32\\}$ scored fresh with Scorer C. "
            "Truncation is $1 - \\mathrm{selected}/"
            "\\mathrm{candidate}$ (pre-filter candidates).}",
            "\\label{tab:n8-truncation}",
            "\\begin{tabular}{rrrrrrrr}",
            "\\toprule",
            "$W$ & Trunc. \\% & Objective & Macro-F1 & 4-way F1 & "
            "$F1_C$ & $F1_S$ & DUP\\_NEG$\\to$S /25 \\\\",
            "\\midrule",
        ]
        for row in module_c_rows:
            lines.append(
                f"{row['max_windows_per_source']} & "
                f"{float(row['truncation_rate_pct']):.1f} & "
                f"{_f3(row['paired_objective'])} & "
                f"{_f3(row['macro_f1_x_vs_sc'])} & "
                f"{_f3(row['four_way_macro_f1'])} & "
                f"{_f3(row['f1_C'])} & {_f3(row['f1_S'])} & "
                f"{row['dupneg_verdict_S']} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CHECKPOINT.md update + auto-push (Kaggle only; N6 pattern)
# ---------------------------------------------------------------------------
N7_CHECKPOINT_ROW = (
    "| N7 | `07_proposal_alignment_cpu.py` | [x] DONE | 0.000 | "
    "results/n7_proposal_alignment.json | N7 DONE (Sprint 1, CPU): "
    "3-fold cross-fitted U MRV=simple=0.0247, nontrivial 1/3 folds; "
    "H2 p_holm=0.966, H3a p_holm=0.006; logistic D-separation |")


def update_checkpoint_n8(checkpoint_path: Path, gpu_hours: float,
                         n8_metric: str, log_lines: list) -> bool:
    """Add/replace the N7 + N8 rows in CHECKPOINT.md, refresh total
    GPU hours (sum of table rows), Last Updated, Current Stage and
    Next Action, and append run-log lines. Idempotent: re-running
    replaces the N7/N8 rows instead of duplicating them (log lines
    are appended each call; callers pass them once)."""
    try:
        text = checkpoint_path.read_text(encoding="utf-8")
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        n8_row = (
            f"| N8 | `08_stress_controls_and_truncation.py` | "
            f"[x] DONE | {gpu_hours:.3f} | results/n8_summary.json | "
            f"{n8_metric} |")
        lines = [ln for ln in text.splitlines()
                 if not ln.startswith("| N7 |")
                 and not ln.startswith("| N8 |")]
        out, inserted = [], False
        for ln in lines:
            out.append(ln)
            if ln.startswith("| N6 |") and not inserted:
                out.append(N7_CHECKPOINT_ROW)
                out.append(n8_row)
                inserted = True
        if not inserted:
            print("[N8] update_checkpoint: no N6 row found; refusing "
                  "to guess table layout.", file=sys.stderr)
            return False
        text = "\n".join(out) + "\n"
        total = 0.0
        for ln in text.splitlines():
            m = re.match(r"\| (?:Utils|N[0-9]+) \| `[^`]+` \| "
                         r"\[[ x~!]\] [A-Z]+ \| ([0-9.]+) \|", ln)
            if m:
                total += float(m.group(1))
        text = re.sub(
            r"^- \*\*Total Kaggle GPU-Quota-Hours Used:\*\* "
            r"[0-9.]+ / 40\.0 hr$",
            f"- **Total Kaggle GPU-Quota-Hours Used:** {total:.3f} "
            f"/ 40.0 hr", text, count=1, flags=re.MULTILINE)
        text = re.sub(r"^- \*\*Last Updated:\*\* .*$",
                      f"- **Last Updated:** {now}", text, count=1,
                      flags=re.MULTILINE)
        text = re.sub(
            r"^- \*\*Current Stage:\*\* .*$",
            "- **Current Stage:** ALL EXPERIMENTS FROZEN — READY "
            "FOR MANUSCRIPT", text, count=1, flags=re.MULTILINE)
        text = re.sub(
            r"^- \*\*Next Action Required:\*\* .*$",
            "- **Next Action Required:** All experiments frozen "
            "(N0-N8) — write up results; no further experiments.",
            text, count=1, flags=re.MULTILINE)
        for log_line in log_lines:
            text = text.rstrip("\n") + f"\n- {now}: {log_line}\n"
        checkpoint_path.write_text(text, encoding="utf-8")
        print(f"[N8] CHECKPOINT.md updated: total GPU {total:.3f} "
              f"/ 40.0 hr; stage ALL EXPERIMENTS FROZEN.")
        return True
    except Exception as exc:
        print(f"[N8] update_checkpoint_n8 failed: {exc}",
              file=sys.stderr)
        return False


def _run_git(*args):
    return subprocess.run(["git", *args], cwd=str(REPO_ROOT),
                          capture_output=True, text=True, timeout=300)


def git_pull_rebase_guarded():
    """Fetch + pull --rebase before pushing (N4/N6 lesson).
    CHECKPOINT.md is reset to the remote tip first because the N8
    update is re-applied afterwards. Never force-pushes."""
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
                       f"{pull.stderr[:300]}. Resolve manually; N8 "
                       f"outputs remain in --out_dir.")
    head = _run_git("rev-parse", "HEAD")
    remote = _run_git("rev-parse", "origin/main")
    if head.stdout.strip() != remote.stdout.strip():
        return False, ("HEAD != origin/main after pull --rebase; "
                       "refusing to push.")
    return True, "git pull --rebase ok; HEAD == origin/main"


def do_auto_push(out_dir: Path, gpu_hours: float, n8_metric: str,
                 telegram_text: str) -> dict:
    """Pull --rebase, copy outputs into repo results/, update
    CHECKPOINT (N7+N8 rows), push, Telegram. Each step guarded; a
    failure leaves results in out_dir and says so. Returns step
    results dict."""
    import utils.automation as auto

    results = {}
    ok, msg = git_pull_rebase_guarded()
    results["pull_rebase"] = ok
    print(f"[N8] pull --rebase: {msg}")
    if not ok:
        print(f"[N8] auto-push aborted; results remain in {out_dir}.")
        return results
    try:
        for rel in OUTPUT_FILES:
            src = out_dir / Path(rel).name
            dest = REPO_ROOT / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
        results["copy_outputs"] = True
        print("[N8] outputs copied into repo results/.")
    except Exception as exc:
        results["copy_outputs"] = False
        print(f"[N8] copy outputs failed: {exc}; results remain in "
              f"{out_dir}.", file=sys.stderr)
        return results
    results["update_checkpoint"] = update_checkpoint_n8(
        REPO_ROOT / "CHECKPOINT.md", gpu_hours, n8_metric,
        ["[N7] N7 DONE (Sprint 1, CPU, 0.000 GPU h): 3-fold "
         "cross-fitted U MRV=simple=0.0247 nontrivial 1/3 folds; "
         "H2 p_holm=0.966, H3a p_holm=0.006; logistic D-separation.",
         f"[N8] N8 DONE (Sprint 2, final): {n8_metric}"])
    try:
        results["git_push_outputs"] = bool(auto.git_push_outputs(
            "N8: stress controls + truncation sensitivity "
            "(results/n8_*, CHECKPOINT N7+N8, experiments frozen)",
            ["CHECKPOINT.md"] + OUTPUT_FILES))
        print(f"[N8] git_push_outputs: "
              f"{'ok' if results['git_push_outputs'] else 'FAILED'}")
    except Exception as exc:
        results["git_push_outputs"] = False
        print(f"[N8] git_push_outputs failed: {exc}; results remain "
              f"in {out_dir}.", file=sys.stderr)
    try:
        results["telegram"] = bool(auto.send_telegram(telegram_text))
        print(f"[N8] Telegram: "
              f"{'ok' if results['telegram'] else 'FAILED'}")
    except Exception as exc:
        results["telegram"] = False
        print(f"[N8] Telegram failed: {exc}", file=sys.stderr)
    return results


# ---------------------------------------------------------------------------
# Selftest (synthetic, no GPU, no network)
# ---------------------------------------------------------------------------
def run_selftest() -> int:
    failures = []

    def check(name, cond, extra=""):
        print(f"[selftest] {'PASS' if cond else 'FAIL'}: {name} {extra}")
        if not cond:
            failures.append(name)

    # Frozen config validation.
    try:
        frozen, _src = load_frozen_config()
        check("frozen config loads and matches N2-v3 lock",
              frozen == EXPECTED_FROZEN)
    except Exception as exc:
        check("frozen config loads and matches N2-v3 lock", False,
              str(exc))
        frozen = dict(EXPECTED_FROZEN)

    # Module A truncation rules (synthetic windows).
    def mk_rows(n_per_source, n_sources):
        rows = []
        for s in range(n_sources):
            for i in range(n_per_source):
                rows.append({"source_id": f"doc{s}", "source_index": s,
                             "window_idx": i * 3 + s,
                             "e_u": 0.5, "o_u": 0.1, "m_u": 1.0,
                             "v_u": 0.0})
        return rows

    x_rows = mk_rows(16, 2)          # 32 windows, W_S=16
    bal = truncate_windows(x_rows, "X", 16, "balanced_per_source")
    check("balanced X keeps W_S//2 per source (16 total)",
          len(bal) == 16
          and Counter(r["source_index"] for r in bal) == {0: 8, 1: 8})
    check("balanced X keeps earliest document-order windows",
          sorted(r["window_idx"] for r in bal
                 if r["source_index"] == 0)
          == [i * 3 for i in range(8)])
    top = truncate_windows(x_rows, "X", 16, "top_overall")
    check("top_overall X keeps first W_S by (window_idx, source)",
          len(top) == 16
          and max(r["window_idx"] for r in top)
          <= min(r["window_idx"] for r in x_rows
                 if r not in top))
    x2_rows = mk_rows(16, 4)         # 64 windows, W_S=15 (odd)
    bal2 = truncate_windows(x2_rows, "X2", 15, "balanced_per_source")
    check("balanced X2 odd W_S keeps 4*(W_S//4)=12",
          len(bal2) == 12)
    check("unmatched / S unchanged",
          truncate_windows(x_rows, "X", 16, "unmatched") == x_rows
          and truncate_windows(x_rows, "S", 16,
                               "balanced_per_source") == x_rows)

    # Distractor sampling: excludes own cluster, deterministic, nested.
    pool = [(f"c{c}", f"doc{c}_{d}", f"text {c} {d} " * 20)
            for c in range(10) for d in range(4)]
    fake_items = [{"item_id": f"hc:c{c}:S:doc{c}_0:yes",
                   "cluster_id": f"c{c}",
                   "sources": [{"doc_id": f"doc{c}_0"}]}
                  for c in range(5)]
    s1 = sample_distractors(fake_items, pool, k_max=3)
    s2 = sample_distractors(fake_items, pool, k_max=3)
    check("distractor sampling deterministic",
          {k: [d for _c, d, _t in v] for k, v in s1.items()}
          == {k: [d for _c, d, _t in v] for k, v in s2.items()})
    check("distractor sampling excludes own cluster + own docs",
          all(cluster != item["cluster_id"]
              and doc_id not in {s["doc_id"] for s in item["sources"]}
              for item in fake_items
              for cluster, doc_id, _t in s1[item["item_id"]]))
    check("distractor sampling without replacement per item",
          all(len({d for _c, d, _t in v}) == 3 for v in s1.values()))
    aug = augmented_item(fake_items[0], s1[fake_items[0]["item_id"]][:1])
    check("augmented item appends distractor source with prefix",
          len(aug["sources"]) == 2
          and aug["sources"][1]["doc_id"].startswith("distractor:"))

    # Metric bundle on a hand-checkable synthetic set.
    recs = [
        {"item_id": "hc:1:S:p:yes", "cluster_id": "1", "split": "dev",
         "condition": "S", "proposed_answer": "yes", "q": 0.9,
         "V": "S"},
        {"item_id": "hc:1:C:n:yes", "cluster_id": "1", "split": "dev",
         "condition": "C", "proposed_answer": "yes", "q": 0.0,
         "V": "C"},
        {"item_id": "hc:1:X:p|n:yes", "cluster_id": "1",
         "split": "dev", "condition": "X", "proposed_answer": "yes",
         "q": 0.0, "V": "X"},
        {"item_id": "hc:1:X:n|p:yes", "cluster_id": "1",
         "split": "dev", "condition": "X", "proposed_answer": "yes",
         "q": 0.1, "V": "S"},
        {"item_id": "hc:1:I0::yes", "cluster_id": "1", "split": "dev",
         "condition": "I0", "proposed_answer": "yes", "q": 0.0,
         "V": "I"},
    ]
    mb = metric_bundle(recs)
    # Brier: ((0.9-1)^2 + 0 + 0 + 0.1^2 + 0)/5 = 0.004; hinge uses
    # LAST X (q=0.1): max(0, 0.2-0.9+0.1)=0. Objective 0.004.
    check("metric_bundle paired objective (last-X convention)",
          abs(mb["paired_objective"] - 0.004) < 1e-9,
          f"obj={mb['paired_objective']}")
    check("metric_bundle rejection frac q(X)<q(S)",
          mb["paired_sx_rejection_q_frac"] == 1.0)
    check("metric_bundle four-way present",
          0.0 <= mb["four_way_macro_f1"] <= 1.0
          and mb["n_canonical_items"] == 5)

    # Bootstrap CI: constant deltas -> degenerate CI at the constant.
    lo, hi = cluster_bootstrap_mean_ci(
        {"a": [0.05, 0.05], "b": [0.05]}, n_bootstrap=200)
    check("cluster bootstrap CI degenerate on constant",
          abs(lo - 0.05) < 1e-9 and abs(hi - 0.05) < 1e-9)

    # NaN guard.
    try:
        assert_no_nans([{"x": float("nan")}], "synthetic")
        check("assert_no_nans rejects NaN", False)
    except ValueError:
        check("assert_no_nans rejects NaN", True)

    # CHECKPOINT updater on a temp copy (repo file read-only here).
    import tempfile

    src = REPO_ROOT / "CHECKPOINT.md"
    if src.exists():
        with tempfile.TemporaryDirectory() as tmp:
            cp = Path(tmp) / "CHECKPOINT.md"
            shutil.copyfile(src, cp)
            ok = update_checkpoint_n8(cp, 0.987, "N8 DONE synthetic",
                                      ["[N8] synthetic log line"])
            text = cp.read_text(encoding="utf-8")
            check("checkpoint updater inserts N7+N8 rows",
                  ok and "| N7 |" in text and "| N8 |" in text
                  and "0.987" in text)
            check("checkpoint total = 4.423 + 0.987 = 5.410",
                  "5.410 / 40.0 hr" in text)
            check("checkpoint stage frozen",
                  "ALL EXPERIMENTS FROZEN" in text)
            ok2 = update_checkpoint_n8(cp, 0.987, "N8 DONE synthetic",
                                       [])
            text2 = cp.read_text(encoding="utf-8")
            check("checkpoint updater idempotent (no dup rows)",
                  ok2 and text2.count("| N7 |") == 1
                  and text2.count("| N8 |") == 1
                  and "5.410 / 40.0 hr" in text2)
    else:
        check("checkpoint updater (CHECKPOINT.md present)", False,
              "missing")

    print(f"[selftest] {len(failures)} failure(s)")
    return 1 if failures else 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="MedRisk-Verify N8: stress controls & truncation "
                    "sensitivity (Sprint 2, final; GPU cap <= 3.0 h).")
    parser.add_argument("--modules", default="A,B,C",
                        help="Comma-separated modules: A (window-"
                             "matched, CPU), B (distractor, GPU), "
                             "C (truncation, GPU). Default A,B,C.")
    parser.add_argument("--cache_dir", default=None,
                        help="Directory holding n2-profile-cache "
                             "Parquets (downloaded there if absent). "
                             "Default: <out_dir>/cache.")
    parser.add_argument("--out_dir", default="results",
                        help="Output directory (default results/). "
                             "On Kaggle use /kaggle/working/n8_out.")
    parser.add_argument("--auto_push", action="store_true",
                        help="Copy outputs into repo results/, "
                             "pull --rebase, update CHECKPOINT "
                             "(N7+N8), push, Telegram.")
    parser.add_argument("--dry_run", action="store_true",
                        help="GPU modules log models_not_run (no "
                             "models, no push); Module A still runs.")
    parser.add_argument("--selftest", action="store_true",
                        help="Synthetic unit tests (no GPU/network).")
    parser.add_argument("--device", default="cuda:0",
                        help="Torch device for GPU scoring.")
    args, _unknown = parser.parse_known_args(argv)

    if args.selftest:
        return run_selftest()

    run_start = time.perf_counter()
    modules = {m.strip().upper() for m in args.modules.split(",")
               if m.strip()}
    unknown = modules - {"A", "B", "C"}
    if unknown:
        print(f"[N8] unknown modules {sorted(unknown)}; use A,B,C.",
              file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir \
        else out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    notes, warnings = [], []

    frozen, frozen_source = load_frozen_config()
    notes.append(f"Frozen config {frozen} (source {frozen_source}).")
    print(f"[N8] {utcnow()} starting (seed {SEED}, modules="
          f"{sorted(modules)}, dry_run={args.dry_run}, "
          f"out_dir={out_dir})")

    # ---- Frozen cache (all modules need profiles; A/C need windows)
    prof_path = get_cache_parquet(cache_dir, "hc_item_profiles.parquet")
    win_path = get_cache_parquet(cache_dir, "hc_window_scores.parquet")
    profile_rows = read_parquet_rows(prof_path)
    window_rows_all = read_parquet_rows(win_path)
    if len(profile_rows) != EXPECTED["cache_profile_rows"]:
        raise ValueError(f"Cache profiles rows={len(profile_rows)}, "
                         f"expected {EXPECTED['cache_profile_rows']}.")
    if len(window_rows_all) != EXPECTED["cache_window_rows"]:
        raise ValueError(f"Cache window rows={len(window_rows_all)}, "
                         f"expected {EXPECTED['cache_window_rows']}.")
    notes.append(f"Cache: {len(profile_rows)} profiles, "
                 f"{len(window_rows_all)} window rows "
                 f"(n2-profile-cache).")

    summary = {
        "step": "N8", "stage": "N8 (Sprint 2, final experiment sprint)",
        "script": "scripts/08_stress_controls_and_truncation.py",
        "repo": "yeatasim-cse9/medrisk-verify", "seed": SEED,
        "status": "RUNNING", "modules_requested": sorted(modules),
        "dry_run": bool(args.dry_run), "frozen_config": frozen,
        "frozen_config_source": frozen_source,
        "gpu_cap_hours": GPU_CAP_HOURS,
        "quota_convention": ("quota-hours ~= wall-clock GPU hours "
                             "(model load + scoring) on T4x2 with "
                             "CUDA_VISIBLE_DEVICES=0, as N2/N6"),
    }
    module_a_rows = module_b_rows = module_c_rows = None

    # ---- Module A (CPU) ----
    if "A" in modules:
        module_a_rows, summary["module_a"] = run_module_a(
            profile_rows, window_rows_all, frozen, notes)
        write_csv_rows(module_a_rows, MODULE_A_FIELDS,
                       out_dir / "n8_window_matched.csv")
    else:
        summary["module_a"] = {"status": "NOT_REQUESTED"}

    # ---- Modules B/C (GPU) ----
    gpu_requested = bool(modules & {"B", "C"})
    cuda_ok = False
    if gpu_requested and not args.dry_run:
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
        except Exception as exc:
            warnings.append(f"torch import failed: {exc}")
    scorer = None
    if gpu_requested and (args.dry_run or not cuda_ok):
        reason = "dry_run" if args.dry_run else "no CUDA device"
        print(f"[N8] GPU modules models_not_run ({reason}); no "
              f"numbers faked.")
        notes.append(f"GPU modules models_not_run ({reason}).")
        for mod in ("B", "C"):
            if mod in modules:
                summary[f"module_{mod.lower()}"] = {
                    "status": "models_not_run", "reason": reason}
    elif gpu_requested:
        raw_dir = out_dir.parent / "data" / "raw"
        items, stance_data, _mei = build_mei(raw_dir, notes, warnings)
        scorer = GpuScorer(
            args.device, out_dir / "n8_gpu_checkpoint.parquet",
            out_dir / "n8_gpu_selstats.parquet", frozen)
        if "B" in modules:
            module_b_rows, summary["module_b"] = run_module_b(
                items, stance_data, profile_rows, scorer, frozen,
                notes)
            write_csv_rows(module_b_rows, MODULE_B_FIELDS,
                           out_dir / "n8_distractor_stress.csv")
        if "C" in modules:
            module_c_rows, summary["module_c"] = run_module_c(
                items, profile_rows, window_rows_all, scorer, frozen,
                notes)
            write_csv_rows(module_c_rows, MODULE_C_FIELDS,
                           out_dir / "n8_truncation_sensitivity.csv")
    for mod in ("B", "C"):
        if mod not in modules:
            summary[f"module_{mod.lower()}"] = {
                "status": "NOT_REQUESTED"}

    gpu_wall = scorer.gpu_wall_seconds if scorer else 0.0
    gpu_hours = gpu_wall / 3600.0
    summary["gpu"] = {
        "wall_seconds": round(gpu_wall, 3),
        "quota_hours_estimate": round(gpu_hours, 6),
        "device": scorer.device_name if scorer else None,
        "model_load_seconds": round(
            scorer.model_load_seconds, 3) if scorer else 0.0,
        "cap_hours": GPU_CAP_HOURS,
        "within_cap": bool(gpu_hours <= GPU_CAP_HOURS),
    }
    if gpu_hours > GPU_CAP_HOURS:
        warnings.append(
            f"GPU quota estimate {gpu_hours:.3f}h exceeds Sprint 2 "
            f"cap {GPU_CAP_HOURS}h.")
        print(f"[N8] WARNING: GPU estimate {gpu_hours:.3f}h > cap "
              f"{GPU_CAP_HOURS}h.", file=sys.stderr)

    # ---- LaTeX + summary JSON ----
    latex = build_latex(module_a_rows, module_b_rows, module_c_rows)
    (out_dir / "latex_tables_n8_stress.tex").write_text(
        latex, encoding="utf-8")
    all_done = all(
        summary[f"module_{m.lower()}"]["status"] == "DONE"
        for m in modules)
    summary["status"] = "DONE" if all_done else "PARTIAL"
    summary["notes"] = notes
    summary["warnings"] = warnings
    summary["wall_hours"] = round(
        (time.perf_counter() - run_start) / 3600.0, 6)
    summary["generated_at_utc"] = utcnow()
    (out_dir / "n8_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    # Mirror under out_dir/results/ for Kaggle output browsing.
    mirror = out_dir / "results"
    if mirror.resolve() != out_dir.resolve():
        mirror.mkdir(parents=True, exist_ok=True)
        for rel in OUTPUT_FILES:
            src = out_dir / Path(rel).name
            if src.exists():
                shutil.copyfile(src, mirror / Path(rel).name)
    print(f"[N8] outputs in {out_dir}: "
          f"{[Path(r).name for r in OUTPUT_FILES]}")

    # ---- Auto-push (Kaggle only) ----
    if args.auto_push and not args.dry_run:
        if not all_done:
            print("[N8] auto-push skipped: not all requested modules "
                  "DONE; results remain in out_dir.", file=sys.stderr)
            return 1
        headline_bits = []
        if module_b_rows:
            k3 = next(r for r in module_b_rows if r["k_dist"] == 3)
            headline_bits.append(
                f"distractor k=3 mean_dq={k3['mean_delta_q']:+.3f} "
                f"nonS->S={k3['nons_to_s_count']}")
        if module_c_rows:
            w32 = next(r for r in module_c_rows
                       if r["max_windows_per_source"] == 32)
            w16 = next(r for r in module_c_rows
                       if r["max_windows_per_source"] == 16)
            headline_bits.append(
                f"W32 f1_C={w32['f1_C']:.3f} (W16 {w16['f1_C']:.3f}) "
                f"DUP_NEG->S W32={w32['dupneg_verdict_S']}/25 "
                f"(W16 {w16['dupneg_verdict_S']}/25)")
        if module_a_rows:
            ta = next(r for r in module_a_rows
                      if r["split"] == "test"
                      and r["rule"] == "balanced_per_source")
            tu = next(r for r in module_a_rows
                      if r["split"] == "test"
                      and r["rule"] == "unmatched")
            headline_bits.append(
                f"window-matched TEST macroF1 balanced="
                f"{ta['macro_f1_x_vs_sc']:.3f} vs unmatched="
                f"{tu['macro_f1_x_vs_sc']:.3f}")
        n8_metric = (f"N8 DONE (Sprint 2 final, GPU "
                     f"{gpu_hours:.3f}h): "
                     + "; ".join(headline_bits))
        telegram_text = (
            f"MedRisk-Verify N8 DONE — ALL EXPERIMENTS FROZEN.\n"
            f"{n8_metric}\n"
            f"Total GPU: {4.423 + gpu_hours:.3f} / 40.0 hr. "
            f"Results: results/n8_summary.json")
        push_results = do_auto_push(out_dir, gpu_hours, n8_metric,
                                    telegram_text)
        summary["auto_push"] = push_results
        (out_dir / "n8_summary.json").write_text(
            json.dumps(summary, indent=2, default=str),
            encoding="utf-8")
        if not push_results.get("git_push_outputs"):
            print("[N8] push incomplete; results remain in "
                  f"{out_dir} for manual recovery.", file=sys.stderr)
            return 1
    print(f"[N8] DONE status={summary['status']} "
          f"gpu_quota_h_est={gpu_hours:.3f} "
          f"wall_h={summary['wall_hours']:.3f}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
