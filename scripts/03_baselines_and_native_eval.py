"""MedRisk-Verify N3: baselines + native evaluation (E1 + E3).

Stage N3 (Day 11-13) of the Day 11-15 guide. Runs on Kaggle T4 (FP16,
cap <= 20 GPU-device-hours, 100-item Parquet checkpointing + resume).

Frozen inputs (locked in N2-v3, manifests/n2_dev_frozen_config.json):
beta=0.0, gamma=0.25, tau_0=0.4, tau_x=0.7, eta=0.0, zeta=1.0,
seed 20261207, max 16 windows/source, scorer C = Qwen2.5-1.5B-Instruct
+ empty-context prior subtraction, <8-word window filter, BM25 top-16
in document order. The frozen config is read at runtime (local
manifest first, GitHub-raw fallback) and the six coefficients are
verified against the expected values -- a mismatch aborts loudly.

PART A -- E1 (HealthContradict MEI, ALL splits dev/cal/test):
The N2-v3 cached window primitives (GitHub Release "n2-profile-cache")
are downloaded, NOT re-scored: MRV q is recomputed from the cached
(e/o/n, m/v) rows via the frozen item_aggregates/profile_q and
cross-checked against the cached hc_item_profiles.parquet q (max abs
diff must be ~0). The frozen windows are REBUILT on CPU via
n2.windows_for_item (same BM25 top-16 + <8-word filter) so the joint
and DeBERTa scorers see the exact frozen window texts. Per item:
  (a) score_joint_prior -- joint evidence (selected windows, document
      order, truncated to 1024 TOKENS) with empty-context prior
      subtraction; q = corrected P('yes') gated by V_joint == S.
  (b) score_joint_raw -- same joint text, plain 3-way softmax, no
      prior subtraction (raw control).
  (c) score_deberta -- per-window DeBERTa e/o/n with hypothesis =
      question_to_hypothesis(question); frozen aggregation -> q + V.
  (d) score_simple = a(1-b), score_hard_gate = a if V == S else 0,
      score_mrv = frozen-profile q from the cached rows.
DEV-ONLY strongest-simple-comparator selection (cal/test never enter
the selection input -- asserted). Outputs: e1_mei_scores.parquet +
results/e1_summary.csv.

PART B -- E3 (SciFact and HealthFC STRICTLY SEPARATELY, zero pooled
calibration): native 3-way verification. SciFact gold is derived from
evidence labels (SUPPORT -> SUPPORTS, CONTRADICT -> REFUTES, else
NOT_ENOUGH_INFO); HealthFC gold maps label 0 -> SUPPORTS,
1 -> NOT_ENOUGH_INFO, 2 -> REFUTES. Every item is scored with
DeBERTa, MiniCheck (max binary support) and the frozen MRV profile
(X maps to NEI ONLY for the declared 3-way metric; X-rate logged
separately). Outputs: e3_native_scores.parquet (hashes only -- NO raw
claim/question text for either dataset) + results/e3_summary.csv.

PART C -- AUTOMATION (only --auto_push): upload both parquets to
GitHub Release "n3-baselines-cache", push the two summary CSVs +
results/n3_summary.json (push allow-list already blocks data/raw/ --
raw data is never pushed), update CHECKPOINT.md (N3 DONE, READY FOR
N4), send a Telegram summary. On failure: write a FAILED manifest,
attempt push + Telegram, exit non-zero.

DOCUMENTED DEVIATIONS from the revised proposal (all logged in the
manifest):
  1. Joint-context evidence is truncated to 1024 TOKENS, not the
     proposal's 512 -- the Day 11-15 guide specifies 1024.
  2. e1_mei_scores.parquet carries three EXTRA verdict columns
     (verdict_joint, verdict_joint_raw, verdict_deberta) beyond the
     guide's column list. They are needed so the verdict-based F1
     metrics can be reproduced from the parquet alone and so a
     resumed run does not lose verdicts; the guide's columns are all
     present, in order, first.
  3. MiniCheck is a binary support scorer only: its native 3-way
     prediction is SUPPORTS iff max support >= 0.5 else
     NOT_ENOUGH_INFO (it never predicts REFUTES). Its strength is
     measured by binary support AUPRC, not by 3-way F1.
  4. X2 count: the MEI builder counts 134 X2 items = 67 qualifying
     questions x 2 proposed answers (yes/no symmetry, proposal
     Section 4.1), in a SINGLE fixed 4-doc order
     [d+1, d+2, d-1, d-2]. N0's build_mei counts X2 per qualifying
     question (67). Verified 2026-12-08 from the n2-profile-cache
     hc_item_profiles.parquet: 1,106 rows / 1,106 unique item_ids
     (0 duplicates). Not a duplicate bug; no dedup needed.

CPU --selftest runs synthetic tests only (no GPU, no network).
--dry_run writes models_not_run, exit 0, no fake timings.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
import traceback
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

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

_N2A_PATH = REPO_ROOT / "scripts" / "02a_dev_scorer_ablation.py"
_n2a_spec = importlib.util.spec_from_file_location("n2a_module", _N2A_PATH)
n2a = importlib.util.module_from_spec(_n2a_spec)
_n2a_spec.loader.exec_module(n2a)

SEED = n0.SEED  # 20261207, frozen
MAX_WINDOWS_PER_SOURCE = 16
MIN_WORDS_PER_WINDOW = 8  # fragment/title-only filter (N2-v3 rule)
JOINT_TOKEN_CAP = 1024  # guide deviation: proposal says 512 (see docstring)
N3_GPU_HOUR_CAP = 20.0
CHECKPOINT_EVERY = 100
TIMING_CHECK_ITEMS = 20
EXTRAPOLATION_FACTOR = 1.25  # as in N2
EPS = 1e-6

MODEL_QWEN = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_DEBERTA = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
MODEL_MINICHECK = "lytang/MiniCheck-Flan-T5-Large"
RELEASE_TAG_N2 = "n2-profile-cache"
RELEASE_TAG_N3 = "n3-baselines-cache"
GITHUB_RAW_BASE = ("https://raw.githubusercontent.com/yeatasim-cse9/"
                   "medrisk-verify/main")
RELEASE_DOWNLOAD_BASE = ("https://github.com/yeatasim-cse9/medrisk-verify"
                         "/releases/download")

# Frozen coefficients (verified against the manifest at runtime).
EXPECTED_FROZEN = {"beta": 0.0, "gamma": 0.25, "tau_0": 0.4,
                   "tau_x": 0.7, "eta": 0.0, "zeta": 1.0}

# Expected MEI counts from the N2-v3 rebuild (same builder reused here).
E1_EXPECTED = {"n_questions": 81, "n_canonical_items": 810,
               "n_x2_items": 134, "n_duplicate_items": 162,
               "n_items_total": 1106}
# X2 = 67 qualifying questions x 2 proposed answers (yes/no symmetry).
X2_QUALIFYING_QUESTIONS = 67

# SciFact gold counts, verified from the real claims files.
SCIFACT_EXPECTED_GOLD = {
    "train": {"SUPPORTS": 332, "NOT_ENOUGH_INFO": 304, "REFUTES": 173},
    "dev": {"SUPPORTS": 124, "NOT_ENOUGH_INFO": 112, "REFUTES": 64}}
SCIFACT_EXPECTED_COMPONENTS = {"total": 572, "dev": 142,
                               "cal": 257, "test": 173}
SCIFACT_EXPECTED_COUNTS = {"claims_train": 809, "claims_dev": 300,
                           "corpus": 5183}
HEALTHFC_EXPECTED_LABELS = {"0": 202, "1": 423, "2": 125}
HEALTHFC_EXPECTED_TOTAL = 750

E1_COLUMNS = ["item_id", "cluster_id", "split", "group", "condition",
              "proposed_answer", "score_joint", "score_joint_raw",
              "score_deberta", "score_simple", "score_hard_gate",
              "score_mrv", "verdict_mrv", "gold_brier_y",
              # Documented extras (see docstring deviation 2): verdicts
              # for the joint/DeBERTa systems, needed to reproduce the
              # verdict F1 metrics from the parquet alone and to resume.
              "verdict_joint", "verdict_joint_raw", "verdict_deberta"]
E3_COLUMNS = ["item_id", "dataset", "cluster_id", "split", "group",
              "gold", "claim_hash", "n_windows", "score_deberta",
              "verdict_deberta", "pred_deberta", "score_minicheck",
              "pred_minicheck", "score_mrv", "verdict_mrv", "pred_mrv"]
# Column names that must never appear in a persisted output row
# (they would carry raw text).
FORBIDDEN_OUTPUT_COLUMNS = {"question", "claim", "en_claim",
                            "en_top_sentences", "en_explanation",
                            "de_claim", "text", "passage",
                            "evidence_text", "abstract"}

NATIVE_LABELS = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")
MINICHECK_SUPPORT_THRESHOLD = 0.5  # documented contract (docstring 3)


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# Frozen config (local manifest first, GitHub-raw fallback)
# ---------------------------------------------------------------------------
def load_frozen_config():
    """Return (frozen dict, source string, full manifest). Aborts loudly
    if any of the six frozen coefficients differs from expectation."""
    data = None
    source = None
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
            raise ValueError(f"Frozen config mismatch: {key}={got!r}, "
                             f"expected {want} (source {source}).")
    return dict(frozen), source, data


# ---------------------------------------------------------------------------
# Release download + Parquet/CSV helpers (same pattern as N2)
# ---------------------------------------------------------------------------
def download_release_asset(tag: str, name: str, dest: Path) -> Path:
    """Download one GitHub Release asset (follows the S3 redirect).
    Returns dest. Raises on failure (caller decides whether fatal)."""
    url = f"{RELEASE_DOWNLOAD_BASE}/{tag}/{name}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "medrisk-verify-n3"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    return dest


def write_rows_parquet(rows: list, path: Path, columns: list) -> str:
    """Write rows to Parquet (JSONL fallback). Returns the path written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pandas as pd

        pd.DataFrame(rows, columns=columns).to_parquet(path, index=False)
        return str(path)
    except Exception as exc:
        fallback = path.with_suffix(".jsonl")
        with open(fallback, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps({c: row.get(c) for c in columns},
                                    default=str) + "\n")
        print(f"[N3] parquet write failed ({exc}); wrote JSONL fallback "
              f"to {fallback}", file=sys.stderr)
        return str(fallback)


def read_rows_parquet(path: Path):
    """Load rows from a Parquet checkpoint (or its JSONL fallback).
    Returns (rows, {item_id})."""
    if path.exists():
        try:
            import pandas as pd

            df = pd.read_parquet(path)
            rows = df.to_dict("records")
            return rows, {str(r["item_id"]) for r in rows}
        except Exception as exc:
            print(f"[N3] parquet read failed ({exc}); trying JSONL.",
                  file=sys.stderr)
    fallback = path.with_suffix(".jsonl")
    if fallback.exists():
        rows = [json.loads(line) for line in
                fallback.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        return rows, {str(r["item_id"]) for r in rows}
    return [], set()


def write_csv_rows(rows: list, fieldnames: list, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return str(path)


# ---------------------------------------------------------------------------
# Metric helpers (pure, CPU, no models)
# ---------------------------------------------------------------------------
def _f1(tp: int, fp: int, fn: int) -> float:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0


def macro_f1_multiclass(gold: list, pred: list, labels) -> dict:
    """Macro-F1 + per-class F1 over `labels`. Returns
    {macro_f1, per_class: {label: f1}, n_items}."""
    per_class = {}
    for lab in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(gold, pred) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(gold, pred) if g == lab and p != lab)
        per_class[lab] = round(_f1(tp, fp, fn), 6)
    macro = round(sum(per_class.values()) / len(labels), 6) if labels else 0.0
    return {"macro_f1": macro, "per_class": per_class,
            "n_items": len(gold)}


def macro_f1_x_vs_sc(records: list) -> dict:
    """X vs (S or C) Macro-F1 for verdict records: each record has
    'condition' (S/C/X, I0 excluded) and 'V' (verdict). Same formula
    as n2.dev_macro_f1_x_vs_sc, generalised to any split."""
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


def four_way_f1(records: list) -> dict:
    """4-way Macro-F1 over S/C/X/I. Gold: condition S->S, C->C, X->X,
    I0->I (X2/duplicates excluded). Pred: verdict V."""
    gold, pred = [], []
    for r in records:
        if r["condition"] not in ("S", "C", "X", "I0"):
            continue
        gold.append({"S": "S", "C": "C", "X": "X", "I0": "I"}[r["condition"]])
        pred.append(r["V"])
    out = macro_f1_multiclass(gold, pred, ("S", "C", "X", "I"))
    return {"macro_f1": out["macro_f1"],
            "f1_S": out["per_class"]["S"], "f1_C": out["per_class"]["C"],
            "f1_X": out["per_class"]["X"], "f1_I": out["per_class"]["I"],
            "n_items": out["n_items"]}


def paired_rejection_verdict(records: list) -> dict:
    """Fraction of X items whose verdict is NOT S. records have
    'condition' and 'V'."""
    xs = [r for r in records if r["condition"] == "X"]
    if not xs:
        return {"fraction_x_verdict_ne_S": None, "n_x": 0}
    frac = sum(1 for r in xs if r["V"] != "S") / len(xs)
    return {"fraction_x_verdict_ne_S": round(frac, 6), "n_x": len(xs)}


def average_precision(y_true: list, scores: list):
    """Binary average precision (SUPPORTS vs rest), manual -- no
    sklearn dependency. Returns None when there is no positive."""
    pairs = sorted(zip(scores, y_true), key=lambda t: -t[0])
    n_pos = sum(1 for y in y_true if y)
    if n_pos == 0:
        return None
    tp = fp = 0
    ap = 0.0
    prev_recall = 0.0
    for _s, y in pairs:
        if y:
            tp += 1
            recall = tp / n_pos
            prec = tp / (tp + fp)
            ap += (recall - prev_recall) * prec
            prev_recall = recall
        else:
            fp += 1
    return round(ap, 6)


def assert_no_raw_text(rows: list, forbidden_texts, label: str):
    """No-raw-text rule: no stored row may contain any forbidden text
    (a claim/question/passage), and no forbidden column name may be
    present. Raises ValueError on the first violation."""
    if rows:
        bad_cols = FORBIDDEN_OUTPUT_COLUMNS & set(rows[0].keys())
        if bad_cols:
            raise ValueError(f"Raw-text column in {label} output: "
                             f"{sorted(bad_cols)}")
    dump = json.dumps(rows, ensure_ascii=False, default=str)
    for text in forbidden_texts:
        t = (text or "").strip()
        if len(t) >= 20 and t in dump:
            raise ValueError(f"Raw text leak in {label} output: forbidden "
                             f"text found: {t[:80]!r}...")


# ---------------------------------------------------------------------------
# Gold derivation (verified against the real files)
# ---------------------------------------------------------------------------
def scifact_gold(claim: dict) -> str:
    """Native SciFact gold. Claims have NO top-level label; evidence
    entries use labels 'SUPPORT' / 'CONTRADICT'. SUPPORTS if ANY
    evidence entry is SUPPORT, else REFUTES if ANY is CONTRADICT,
    else NOT_ENOUGH_INFO. Accepts both the dict form
    {doc_id: [{label, ...}]} and a flat list form."""
    labels = set()
    ev = claim.get("evidence") or {}
    entries = []
    if isinstance(ev, dict):
        for v in ev.values():
            entries.extend(v if isinstance(v, list) else [v])
    elif isinstance(ev, list):
        entries = ev
    for e in entries:
        if isinstance(e, dict):
            lab = str(e.get("label") or "").strip().upper()
            if lab:
                labels.add(lab)
    if labels & {"SUPPORT", "SUPPORTS"}:
        return "SUPPORTS"
    if labels & {"CONTRADICT", "CONTRADICTS", "REFUTES", "REFUTE"}:
        return "REFUTES"
    return "NOT_ENOUGH_INFO"


HEALTHFC_GOLD = {"0": "SUPPORTS", "1": "NOT_ENOUGH_INFO", "2": "REFUTES"}


def healthfc_gold(label) -> str:
    """HealthFC gold mapping, verified from the de_verdict cross-tab
    on the real file: 0 -> SUPPORTS (all ja-family verdicts),
    1 -> NOT_ENOUGH_INFO (all 'evidence lacking / contradictory'
    verdicts), 2 -> REFUTES (all nein-family verdicts)."""
    key = str(label).strip()
    if key not in HEALTHFC_GOLD:
        raise ValueError(f"HealthFC label {label!r} has no gold mapping "
                         f"(expected 0/1/2).")
    return HEALTHFC_GOLD[key]


def verdict_to_native_3way(verdict: str) -> str:
    """MRV/DeBERTa verdict -> native 3-way label. X maps to NEI ONLY
    for the declared 3-way compatibility metric (X-rate is logged
    separately, never hidden)."""
    return {"S": "SUPPORTS", "C": "REFUTES", "X": "NOT_ENOUGH_INFO",
            "I": "NOT_ENOUGH_INFO"}[verdict]


def minicheck_pred_3way(max_support: float) -> str:
    """MiniCheck is binary-support only (documented contract): it
    never predicts REFUTES. SUPPORTS iff max support >= 0.5, else
    NOT_ENOUGH_INFO."""
    return ("SUPPORTS" if max_support >= MINICHECK_SUPPORT_THRESHOLD
            else "NOT_ENOUGH_INFO")


# ---------------------------------------------------------------------------
# Joint-context scorers (1024-token cap -- guide deviation, see docstring)
# ---------------------------------------------------------------------------
def truncate_tokens(tok, text: str, max_tokens: int) -> str:
    """Encode, cut to max_tokens, decode. The joint evidence is the
    selected windows joined in document order, then truncated."""
    ids = tok.encode(text or "", add_special_tokens=False)
    if len(ids) > max_tokens:
        ids = ids[:max_tokens]
    return tok.decode(ids)


def _softmax3(vals):
    mx = max(vals)
    exps = [math.exp(v - mx) for v in vals]
    tot = sum(exps)
    return tuple(e / tot for e in exps)


def _verdict_from_probs(probs: dict) -> str:
    """3-way argmax -> S/C/I. An exact tie abstains as I (same rule as
    N2's joint comparator). With prior subtraction, empty evidence
    gives corrected [0, 0, 0] -> uniform -> tie -> I, q = 0."""
    best = max(probs.values())
    winners = [k for k, v in probs.items() if v == best]
    if len(winners) != 1:
        return "I"
    return {"yes": "S", "no": "C", "unclear": "I"}[winners[0]]


def score_joint_prior(qwen, question: str, evidence_text: str,
                      device: str, token_cap: int = JOINT_TOKEN_CAP):
    """Joint-context Qwen WITH empty-context prior subtraction.

    evidence = selected windows in document order, truncated to
    token_cap tokens. corrected(y) = log P(y | q, E) - log P(y | q,
    empty); (e, o, n) = softmax of the 3 corrected values.
    Returns (q, verdict, e, o, n) with q = e iff verdict == 'S'."""
    model, tok, cand = qwen
    evidence = truncate_tokens(tok, evidence_text, token_cap)
    empty_prompt = n2.JOINT_PROMPT.format(evidence="", question=question)
    prior, _mass = n2._qwen_label_logprobs(model, tok, cand,
                                           empty_prompt, device)
    prompt = n2.JOINT_PROMPT.format(evidence=evidence, question=question)
    lp, _mass2 = n2._qwen_label_logprobs(model, tok, cand, prompt, device)
    corr = [lp[k] - prior[k] for k in n2._LABEL_KEYS]
    e, o, n_ = _softmax3(corr)
    probs = {"yes": e, "no": o, "unclear": n_}
    verdict = _verdict_from_probs(probs)
    return (e if verdict == "S" else 0.0), verdict, e, o, n_


def score_joint_raw(qwen, question: str, evidence_text: str,
                    device: str, token_cap: int = JOINT_TOKEN_CAP):
    """Joint-context Qwen, plain 3-way softmax WITHOUT prior
    subtraction (raw control). Same prompt, same truncation, same
    tie rule. Returns (q, verdict, e, o, n)."""
    model, tok, cand = qwen
    evidence = truncate_tokens(tok, evidence_text, token_cap)
    prompt = n2.JOINT_PROMPT.format(evidence=evidence, question=question)
    lp, _mass = n2._qwen_label_logprobs(model, tok, cand, prompt, device)
    e, o, n_ = _softmax3([lp["yes"], lp["no"], lp["unclear"]])
    probs = {"yes": e, "no": o, "unclear": n_}
    verdict = _verdict_from_probs(probs)
    return (e if verdict == "S" else 0.0), verdict, e, o, n_


def _window_rows_for_profile(scored_windows, e_o_n):
    """Window-primitive rows (N2 shape) from scored windows +
    one scorer's (e, o, n) list, for item_aggregates/profile_q."""
    rows = []
    for (src_id, _win, m, v, _idx), (e, o, n_) in zip(scored_windows,
                                                      e_o_n):
        rows.append({"source_id": src_id, "e_u": float(e),
                     "o_u": float(o), "n_u": float(n_),
                     "m_u": float(m), "v_u": float(v)})
    return rows


def profile_from_windows(scored_windows, e_o_n, frozen: dict):
    """(q, verdict, a, b, d) for one scorer's window scores, frozen
    beta/gamma for aggregation and frozen tau/eta/zeta for the
    profile."""
    rows = _window_rows_for_profile(scored_windows, e_o_n)
    a, b, d = n2.item_aggregates(rows, frozen["beta"], frozen["gamma"])
    _h, _k, _s, q, verdict = n2.profile_q(
        a, b, d, frozen["tau_0"], frozen["tau_x"], frozen["eta"],
        frozen["zeta"])
    return q, verdict, a, b, d


# ---------------------------------------------------------------------------
# Dataset builders (CPU only; raw text stays in memory, never persisted)
# ---------------------------------------------------------------------------
def build_scifact_items(raw_dir: Path, notes: list, warnings: list):
    """SciFact native items. Returns (items, info). items carry the
    claim text ONLY in memory (key 'question'); persisted rows use
    hashes only. Asserts the verified gold counts, the 572-component
    split and overlap 0, or fails loudly."""
    data_dir = n1._find_scifact_dir(raw_dir) or n1._extract_scifact_tar(raw_dir)
    if data_dir is None:
        raise RuntimeError("SciFact claims_dev.jsonl not found under "
                           "data/raw/ and no data.tar.gz to extract.")
    def _read_jsonl(path):
        return [json.loads(line) for line in
                path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    train_path = data_dir / "claims_train.jsonl"
    dev_path = data_dir / "claims_dev.jsonl"
    corpus_path = data_dir / "corpus.jsonl"
    for p in (train_path, dev_path, corpus_path):
        if not p.exists():
            raise RuntimeError(f"SciFact file missing: {p}")
    train = _read_jsonl(train_path)
    dev = _read_jsonl(dev_path)
    corpus = {}
    for rec in _read_jsonl(corpus_path):
        abstract = rec.get("abstract") or []
        corpus[str(rec.get("doc_id"))] = " ".join(
            abstract if isinstance(abstract, list) else [str(abstract)])
    info = {"n_claims_train": len(train), "n_claims_dev": len(dev),
            "n_corpus": len(corpus)}
    for name, want in (("claims_train", SCIFACT_EXPECTED_COUNTS["claims_train"]),
                       ("claims_dev", SCIFACT_EXPECTED_COUNTS["claims_dev"]),
                       ("corpus", SCIFACT_EXPECTED_COUNTS["corpus"])):
        got = info[f"n_{name}"] if name != "corpus" else info["n_corpus"]
        if got != want:
            raise RuntimeError(f"SciFact count mismatch: {name}={got}, "
                               f"expected {want}.")
    all_claims = train + dev
    gold_counts = {}
    for name, claims in (("train", train), ("dev", dev)):
        counts = Counter(scifact_gold(c) for c in claims)
        gold_counts[name] = {k: counts.get(k, 0) for k in NATIVE_LABELS}
        if gold_counts[name] != SCIFACT_EXPECTED_GOLD[name]:
            raise RuntimeError(
                f"SciFact gold counts mismatch ({name}): "
                f"{gold_counts[name]}, expected "
                f"{SCIFACT_EXPECTED_GOLD[name]}.")
    info["gold_counts"] = gold_counts
    # Connected components over claims sharing a cited_doc_id.
    by_id = {}
    for c in all_claims:
        cid = str(c.get("id") if c.get("id") is not None
                  else n0.sha256_text(str(c.get("claim") or ""))[:16])
        by_id[cid] = c
    uf = n0.UnionFind(list(by_id))
    doc_to_claims = defaultdict(list)
    for cid, c in by_id.items():
        for d in (c.get("cited_doc_ids") or []):
            doc_to_claims[str(d)].append(cid)
    for _doc, ids in doc_to_claims.items():
        for other in ids[1:]:
            uf.union(ids[0], other)
    comp_map = defaultdict(list)
    for cid in by_id:
        comp_map[uf.find(cid)].append(cid)
    components = [sorted(v) for v in comp_map.values()]
    group_by_comp = {}
    for comp in components:
        rep = comp[0]
        group_by_comp[rep] = n0.group_R(str(by_id[rep].get("claim") or ""))
    splits = n0.build_grouped_component_splits(
        components, group_by_comp, seed=SEED, item_label="claims")
    # n_components counts COMPONENTS per split (not items).
    n_comp = splits["n_components"]
    total_comp = sum(n_comp.values())
    if total_comp != SCIFACT_EXPECTED_COMPONENTS["total"] or any(
            n_comp[k] != SCIFACT_EXPECTED_COMPONENTS[k]
            for k in ("dev", "cal", "test")):
        raise RuntimeError(
            f"SciFact component split mismatch: {n_comp} "
            f"(total {total_comp}), expected "
            f"{SCIFACT_EXPECTED_COMPONENTS}.")
    if splits["overlap"] != 0:
        raise RuntimeError(f"SciFact split overlap != 0: "
                           f"{splits['overlap']}.")
    info["n_components"] = n_comp
    info["n_components_total"] = total_comp
    info["n_claims_by_split"] = splits["n_claims"]
    info["group_counts"] = splits["group_counts"]
    info["group_counts_by_split"] = splits["group_counts_by_split"]
    comp_of = {}
    for comp in components:
        rep = comp[0]
        for cid in comp:
            comp_of[cid] = rep
    split_of = {}
    for name in ("dev", "cal", "test"):
        for cid in splits["splits"][name]:
            split_of[cid] = name
    items = []
    for cid, c in by_id.items():
        sources = [{"doc_id": str(d), "text": corpus[str(d)]}
                   for d in (c.get("cited_doc_ids") or [])
                   if str(d) in corpus]
        items.append({
            "item_id": f"scifact:{cid}", "dataset": "scifact",
            "cluster_id": comp_of[cid], "split": split_of[cid],
            "group": group_by_comp[comp_of[cid]],
            "gold": scifact_gold(c),
            "question": str(c.get("claim") or ""),  # MEMORY ONLY
            "sources": sources,
            "claim_hash": n0.sha256_text(str(c.get("claim") or "")),
        })
    info["n_items"] = len(items)
    info["n_items_no_cited_abstract"] = sum(
        1 for it in items if not it["sources"])
    if info["n_items_no_cited_abstract"]:
        warnings.append(f"SciFact: {info['n_items_no_cited_abstract']} "
                        f"claims have no cited abstract in the corpus "
                        f"(scored as empty evidence).")
    notes.append(f"SciFact: {len(train)} train + {len(dev)} dev claims, "
                 f"corpus {len(corpus)}; gold {gold_counts}; components "
                 f"{n_comp} (total {total_comp}), overlap 0.")
    return items, info


def build_healthfc_items(raw_dir: Path, notes: list, warnings: list):
    """HealthFC native items. Returns (items, info). Claim text stays
    in memory only; persisted rows use hashes. Evidence is
    en_top_sentences when non-empty, else en_explanation (fallback
    count logged -- en_explanation often literally states the verdict,
    so it must NOT be the primary evidence). Asserts the verified
    label counts, 750 question components and overlap 0."""
    loaded = n1._load_healthfc_rows(raw_dir)
    if loaded[0] is None:
        raise RuntimeError("HealthFC Datensatz.csv not found under "
                           "data/raw/; " + "; ".join(loaded[1]))
    (rows, columns), load_notes = loaded
    notes.extend(load_notes)
    q_col = n0.pick_column(columns, ["en_claim", "question", "Question",
                                     "claim", "Claim", "frage", "Frage"])
    label_col = n0.pick_column(columns, ["label", "Label", "verdict",
                                         "Verdict", "rating", "Rating"])
    if q_col is None or label_col is None:
        raise RuntimeError(f"HealthFC: question/label column missing in "
                           f"{columns}.")
    for col in ("en_top_sentences", "en_explanation"):
        if col not in columns:
            raise RuntimeError(f"HealthFC: evidence column {col!r} "
                               f"missing in {columns}.")
    label_counts = Counter(str(r.get(label_col)).strip() for r in rows)
    got_labels = {k: label_counts.get(k, 0)
                  for k in HEALTHFC_EXPECTED_LABELS}
    if got_labels != HEALTHFC_EXPECTED_LABELS:
        raise RuntimeError(f"HealthFC label counts mismatch: "
                           f"{got_labels}, expected "
                           f"{HEALTHFC_EXPECTED_LABELS}.")
    if len(rows) != HEALTHFC_EXPECTED_TOTAL:
        raise RuntimeError(f"HealthFC row count mismatch: {len(rows)}, "
                           f"expected {HEALTHFC_EXPECTED_TOTAL}.")
    by_hash = {}
    fallback = 0
    skipped_empty = 0
    for r in rows:
        q = str(r.get(q_col) or "").strip()
        if not q:
            skipped_empty += 1
            continue
        ev = str(r.get("en_top_sentences") or "").strip()
        if not ev:
            ev = str(r.get("en_explanation") or "").strip()
            fallback += 1
        h = n0.sha256_text(q)
        gold = healthfc_gold(r.get(label_col))
        if h in by_hash and by_hash[h]["gold"] != gold:
            raise RuntimeError(
                f"HealthFC: same question hash {h[:16]} with two "
                f"different gold labels "
                f"({by_hash[h]['gold']} vs {gold}).")
        by_hash.setdefault(h, {"question": q, "gold": gold,
                               "evidence": ev})
    if skipped_empty:
        warnings.append(f"HealthFC: {skipped_empty} rows with an empty "
                        f"question skipped.")
    if len(by_hash) != HEALTHFC_EXPECTED_TOTAL:
        raise RuntimeError(
            f"HealthFC unique-question count mismatch: {len(by_hash)}, "
            f"expected {HEALTHFC_EXPECTED_TOTAL} components.")
    comp_list = [[h] for h in sorted(by_hash)]
    group_by_comp = {h: n0.group_R(by_hash[h]["question"])
                     for h in by_hash}
    splits = n0.build_grouped_component_splits(
        comp_list, group_by_comp, seed=SEED, item_label="questions")
    total_comp = sum(splits["n_components"].values())
    if total_comp != HEALTHFC_EXPECTED_TOTAL or splits["overlap"] != 0:
        raise RuntimeError(
            f"HealthFC split mismatch: components "
            f"{splits['n_components']} (total {total_comp}), overlap "
            f"{splits['overlap']}; expected 750 components, overlap 0.")
    split_of = {}
    for name in ("dev", "cal", "test"):
        for h in splits["splits"][name]:
            split_of[h] = name
    items = []
    for h, rec in by_hash.items():
        items.append({
            "item_id": f"healthfc:{h[:16]}", "dataset": "healthfc",
            "cluster_id": h, "split": split_of[h],
            "group": group_by_comp[h], "gold": rec["gold"],
            "question": rec["question"],  # MEMORY ONLY
            "sources": [{"doc_id": "hfc_evidence",
                         "text": rec["evidence"]}],
            "claim_hash": h,
        })
    info = {"n_rows_total": len(rows), "n_rows_english": len(rows),
            "label_counts": got_labels,
            "n_components": splits["n_components"],
            "n_components_total": total_comp,
            "n_questions_by_split": splits["n_questions"],
            "group_counts": splits["group_counts"],
            "group_counts_by_split": splits["group_counts_by_split"],
            "evidence_fallback_to_explanation": fallback,
            "n_items": len(items)}
    notes.append(f"HealthFC: {len(rows)} rows; labels {got_labels}; "
                 f"{total_comp} question components, overlap 0; evidence "
                 f"fallback to en_explanation: {fallback} rows.")
    return items, info


# ---------------------------------------------------------------------------
# DEV-only strongest-simple-comparator selection (never cal/test)
# ---------------------------------------------------------------------------
def select_dev_strongest_simple(qmaps: dict, dev_items: list) -> dict:
    """Compute DEV paired objectives for each comparator in qmaps
    (item_id -> q) over dev_items, and return
    {winner, objectives: {name: {...}}, mrv_objective_note}.

    HARD GUARD: every item in dev_items must have split == 'dev' --
    a cal/test id in the selection input raises ValueError before
    any objective is computed."""
    bad = [it["item_id"] for it in dev_items if it.get("split") != "dev"]
    if bad:
        raise ValueError(
            f"DEV-only selection refused: {len(bad)} non-dev item(s) "
            f"in the selection input, e.g. {bad[:3]}.")
    objectives = {}
    for name, qmap in qmaps.items():
        obj, brier, hinge, n_items, n_pairs = n2.paired_objective(
            qmap, dev_items)
        objectives[name] = {"objective": round(obj, 6),
                            "brier": round(brier, 6),
                            "hinge": round(hinge, 6),
                            "n_items": n_items, "n_pairs": n_pairs}
    winner = min(objectives, key=lambda k: (objectives[k]["objective"], k))
    return {"winner": winner, "objectives": objectives,
            "tie_break": "lowest paired objective, then name",
            "n_dev_items": len(dev_items)}


# ---------------------------------------------------------------------------
# Self-test (synthetic, no GPU, no network)
# ---------------------------------------------------------------------------
def run_selftest() -> int:
    print("[N3 selftest] running synthetic tests ...")
    failures = []

    def check(name, cond, detail=""):
        print(f"  {'PASS' if cond else 'FAIL'}: {name}"
              + (f" -- {detail}" if detail else ""))
        if not cond:
            failures.append(name)

    # --- SciFact gold derivation on synthetic evidence dicts ---
    check("scifact gold: SUPPORT wins",
          scifact_gold({"evidence": {"d1": [{"label": "SUPPORT",
                                            "sentences": [0]}]}}) == "SUPPORTS")
    check("scifact gold: CONTRADICT -> REFUTES",
          scifact_gold({"evidence": {"d1": [{"label": "CONTRADICT",
                                            "sentences": [1]}]}}) == "REFUTES")
    check("scifact gold: SUPPORT beats CONTRADICT when both present",
          scifact_gold({"evidence": {"d1": [{"label": "CONTRADICT"}],
                                     "d2": [{"label": "SUPPORT"}]}}) == "SUPPORTS")
    check("scifact gold: empty evidence -> NEI",
          scifact_gold({"evidence": {}}) == "NOT_ENOUGH_INFO")
    check("scifact gold: no evidence key -> NEI",
          scifact_gold({}) == "NOT_ENOUGH_INFO")
    check("scifact gold: list-form evidence",
          scifact_gold({"evidence": [{"label": "SUPPORT"}]}) == "SUPPORTS")
    check("scifact gold: unknown label -> NEI",
          scifact_gold({"evidence": {"d1": [{"label": "MAYBE"}]}}) == "NOT_ENOUGH_INFO")

    # --- HealthFC label mapping ---
    check("healthfc gold: 0 -> SUPPORTS", healthfc_gold("0") == "SUPPORTS")
    check("healthfc gold: 1 -> NEI",
          healthfc_gold("1") == "NOT_ENOUGH_INFO")
    check("healthfc gold: 2 -> REFUTES", healthfc_gold("2") == "REFUTES")
    check("healthfc gold: int 0 -> SUPPORTS",
          healthfc_gold(0) == "SUPPORTS")
    try:
        healthfc_gold("3")
        check("healthfc gold: unknown label raises", False)
    except ValueError:
        check("healthfc gold: unknown label raises", True)

    # --- Verdict -> native 3-way mapping (X -> NEI only) ---
    check("verdict map: S/C/X/I",
          verdict_to_native_3way("S") == "SUPPORTS"
          and verdict_to_native_3way("C") == "REFUTES"
          and verdict_to_native_3way("X") == "NOT_ENOUGH_INFO"
          and verdict_to_native_3way("I") == "NOT_ENOUGH_INFO")
    check("minicheck 3-way: >=0.5 SUPPORTS, else NEI",
          minicheck_pred_3way(0.5) == "SUPPORTS"
          and minicheck_pred_3way(0.49) == "NOT_ENOUGH_INFO"
          and minicheck_pred_3way(0.0) == "NOT_ENOUGH_INFO")

    # --- Joint token truncation (fake tokenizer) ---
    class _FakeTok:
        def encode(self, text, add_special_tokens=False):
            return (text or "").split()

        def decode(self, ids):
            return " ".join(ids)

    fake = _FakeTok()
    long_text = " ".join(f"word{i}" for i in range(2000))
    trunc = truncate_tokens(fake, long_text, JOINT_TOKEN_CAP)
    check("joint truncation: 2000 tokens -> 1024",
          len(trunc.split()) == JOINT_TOKEN_CAP,
          f"got {len(trunc.split())}")
    check("joint truncation: cap is 1024 (guide deviation from 512)",
          JOINT_TOKEN_CAP == 1024)
    check("joint truncation: short text unchanged",
          truncate_tokens(fake, "a b c", JOINT_TOKEN_CAP) == "a b c")
    check("joint truncation: empty text -> empty",
          truncate_tokens(fake, "", JOINT_TOKEN_CAP) == "")

    # --- DEV-only selection: cal/test ids must be refused ---
    dev_items = [
        {"item_id": "hc:1:S:d1:yes", "cluster_id": "1", "split": "dev",
         "condition": "S", "proposed_answer": "yes"},
        {"item_id": "hc:1:X:d1|d2:yes", "cluster_id": "1", "split": "dev",
         "condition": "X", "proposed_answer": "yes"},
    ]
    qmaps = {"simple": {"hc:1:S:d1:yes": 0.8,
                        "hc:1:X:d1|d2:yes": 0.1},
             "hard_gate": {"hc:1:S:d1:yes": 0.8,
                           "hc:1:X:d1|d2:yes": 0.0}}
    try:
        sel = select_dev_strongest_simple(qmaps, dev_items)
        check("DEV selection: dev-only input accepted, winner is a "
              "comparator", sel["winner"] in qmaps,
              f"winner={sel['winner']}")
        check("DEV selection: objectives recorded for every comparator",
              set(sel["objectives"]) == {"simple", "hard_gate"})
    except Exception as exc:
        check(f"DEV selection: dev-only input accepted ({exc})", False)
    mixed = dev_items + [
        {"item_id": "hc:2:S:d3:yes", "cluster_id": "2", "split": "cal",
         "condition": "S", "proposed_answer": "yes"}]
    try:
        select_dev_strongest_simple(qmaps, mixed)
        check("DEV selection: cal id in input is refused", False)
    except ValueError:
        check("DEV selection: cal id in input is refused", True)
    mixed_test = dev_items + [
        {"item_id": "hc:3:S:d4:yes", "cluster_id": "3", "split": "test",
         "condition": "S", "proposed_answer": "yes"}]
    try:
        select_dev_strongest_simple(qmaps, mixed_test)
        check("DEV selection: test id in input is refused", False)
    except ValueError:
        check("DEV selection: test id in input is refused", True)

    # --- No-raw-text rule ---
    clean_rows = [{"item_id": "healthfc:abc123", "gold": "SUPPORTS",
                   "claim_hash": "deadbeef", "score_mrv": 0.5}]
    try:
        assert_no_raw_text(clean_rows, ["Vitamin C cures the common cold"],
                           "synthetic-clean")
        check("no-raw-text: clean rows pass", True)
    except ValueError as exc:
        check(f"no-raw-text: clean rows pass ({exc})", False)
    leaked_rows = [{"item_id": "healthfc:abc123",
                    "gold": "Vitamin C cures the common cold in most cases"}]
    try:
        assert_no_raw_text(leaked_rows,
                           ["Vitamin C cures the common cold in most cases"],
                           "synthetic-leak")
        check("no-raw-text: leaked claim text is caught", False)
    except ValueError:
        check("no-raw-text: leaked claim text is caught", True)
    bad_col_rows = [{"item_id": "x", "question": "Is this a leak?"}]
    try:
        assert_no_raw_text(bad_col_rows, [], "synthetic-badcol")
        check("no-raw-text: forbidden column name is caught", False)
    except ValueError:
        check("no-raw-text: forbidden column name is caught", True)

    # --- Metric helpers on synthetic values ---
    f1r = macro_f1_x_vs_sc([
        {"condition": "S", "V": "S"}, {"condition": "S", "V": "X"},
        {"condition": "C", "V": "C"}, {"condition": "C", "V": "S"},
        {"condition": "X", "V": "X"}, {"condition": "X", "V": "S"},
        {"condition": "I0", "V": "I"},
    ])
    check("macro_f1_x_vs_sc: synthetic tp=1 fp=1 fn=1 tn=3",
          f1r["tp"] == 1 and f1r["fp"] == 1 and f1r["fn"] == 1
          and f1r["tn"] == 3 and f1r["n_items"] == 6, str(f1r))
    fw = four_way_f1([
        {"condition": "S", "V": "S"}, {"condition": "C", "V": "C"},
        {"condition": "X", "V": "X"}, {"condition": "I0", "V": "I"},
    ])
    check("four_way_f1: perfect predictions -> 1.0",
          fw["macro_f1"] == 1.0 and fw["f1_S"] == 1.0, str(fw))
    fw2 = four_way_f1([
        {"condition": "S", "V": "C"}, {"condition": "C", "V": "S"},
        {"condition": "X", "V": "I"}, {"condition": "I0", "V": "X"},
    ])
    check("four_way_f1: all wrong -> 0.0", fw2["macro_f1"] == 0.0, str(fw2))
    ap = average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1])
    check("average_precision: known value 0.8333",
          ap is not None and abs(ap - 0.833333) < 1e-5, f"got {ap}")
    check("average_precision: no positives -> None",
          average_precision([0, 0], [0.9, 0.1]) is None)
    rej = paired_rejection_verdict([
        {"condition": "X", "V": "S"}, {"condition": "X", "V": "C"},
        {"condition": "X", "V": "X"}, {"condition": "S", "V": "S"},
    ])
    check("paired rejection verdict: 2/3 X items != S",
          abs(rej["fraction_x_verdict_ne_S"] - 2 / 3) < 1e-6, str(rej))
    m3 = macro_f1_multiclass(
        ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"],
        ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"], NATIVE_LABELS)
    check("macro_f1_multiclass: perfect 3-way -> 1.0",
          m3["macro_f1"] == 1.0, str(m3))

    # --- X2 count rule (documented, verified 2026-12-08) ---
    check("X2 rule: 134 = 67 questions x 2 proposed answers",
          E1_EXPECTED["n_x2_items"] == 2 * X2_QUALIFYING_QUESTIONS)
    check("X2 rule: N0 counts per question (67), N2 per item (134)",
          X2_QUALIFYING_QUESTIONS == 67)

    # --- Frozen coefficients match the manifest values ---
    check("frozen constants match N2-v3",
          EXPECTED_FROZEN == {"beta": 0.0, "gamma": 0.25, "tau_0": 0.4,
                              "tau_x": 0.7, "eta": 0.0, "zeta": 1.0})
    check("joint token cap recorded as 1024",
          JOINT_TOKEN_CAP == 1024)
    check("E1 columns start with the guide's column list",
          E1_COLUMNS[:14] == ["item_id", "cluster_id", "split", "group",
                              "condition", "proposed_answer",
                              "score_joint", "score_joint_raw",
                              "score_deberta", "score_simple",
                              "score_hard_gate", "score_mrv",
                              "verdict_mrv", "gold_brier_y"])

    print(f"[N3 selftest] {len(failures)} failures.")
    return 1 if failures else 0


# ---------------------------------------------------------------------------
# Per-item scoring (GPU paths; windows are the frozen BM25 top-16)
# ---------------------------------------------------------------------------
def score_e1_item(qwen, deberta, item, scored_windows, device, frozen):
    """Joint (prior + raw) and DeBERTa scores for one E1 item.
    scored_windows: n2.windows_for_item output (source_id, window,
    m, v, candidate_idx). Returns a dict of scores + verdicts."""
    evidence = " ".join(w for _, w, _, _, _ in scored_windows)
    q_j, v_j, _, _, _ = score_joint_prior(
        qwen, item["question"], evidence, device)
    q_jr, v_jr, _, _, _ = score_joint_raw(
        qwen, item["question"], evidence, device)
    hyp, method = n2a.question_to_hypothesis(item["question"])
    wins = [w for _, w, _, _, _ in scored_windows]
    e_o_n = n1.score_deberta(deberta, hyp, wins, device)
    q_d, v_d, _a, _b, _d = profile_from_windows(scored_windows, e_o_n,
                                                frozen)
    return {"score_joint": round(q_j, 6), "verdict_joint": v_j,
            "score_joint_raw": round(q_jr, 6), "verdict_joint_raw": v_jr,
            "score_deberta": round(q_d, 6), "verdict_deberta": v_d,
            "hypothesis_method": method}


def score_e3_item(qwen, deberta, minicheck, item, scored_windows,
                  device, frozen):
    """MRV (Qwen + prior), DeBERTa and MiniCheck scores for one E3
    item. Returns a dict of scores, verdicts and native predictions."""
    wins = [w for _, w, _, _, _ in scored_windows]
    e_o_n, _prior, _mass = n2.score_qwen_prior(
        qwen, item["question"], wins, device)
    q_m, v_m, _a, _b, _d = profile_from_windows(scored_windows, e_o_n,
                                                frozen)
    hyp, method = n2a.question_to_hypothesis(item["question"])
    e_o_n_d = n1.score_deberta(deberta, hyp, wins, device)
    q_d, v_d, _a2, _b2, _d2 = profile_from_windows(
        scored_windows, e_o_n_d, frozen)
    supports = (n1.score_minicheck(minicheck, item["question"], wins,
                                   device) if wins else [])
    s_mc = max(supports) if supports else 0.0
    return {"score_deberta": round(q_d, 6), "verdict_deberta": v_d,
            "pred_deberta": verdict_to_native_3way(v_d),
            "score_minicheck": round(s_mc, 6),
            "pred_minicheck": minicheck_pred_3way(s_mc),
            "score_mrv": round(q_m, 6), "verdict_mrv": v_m,
            "pred_mrv": verdict_to_native_3way(v_m),
            "n_windows": len(scored_windows),
            "hypothesis_method": method}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="MedRisk-Verify N3: E1 baselines (HC MEI, all splits) "
                    "+ E3 native 3-way eval (SciFact, HealthFC separately). "
                    "Kaggle T4, FP16, cap <= 20 GPU-hours.")
    parser.add_argument("--out_dir", default="/kaggle/working/n3_out",
                        help="Working output directory.")
    parser.add_argument("--auto_push", action="store_true",
                        help="Upload parquets to Release n3-baselines-cache, "
                             "push CSVs + manifest to GitHub, update "
                             "CHECKPOINT.md, send a Telegram summary.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Do not load models or push; write a "
                             "models_not_run manifest under out_dir only.")
    parser.add_argument("--device", default="cuda:0",
                        help="Torch device for model scoring.")
    parser.add_argument("--max_windows", type=int,
                        default=MAX_WINDOWS_PER_SOURCE,
                        help="Max windows per source (default 16).")
    parser.add_argument("--selftest", action="store_true",
                        help="Run synthetic unit tests (no GPU, no "
                             "network) and exit.")
    args, _unknown = parser.parse_known_args(argv)
    if args.selftest:
        return run_selftest()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_start = time.perf_counter()
    notes = []
    warnings = []
    errors = {}

    def write_json(name, payload, to_repo=True):
        payload = dict(payload)
        payload["generated_at_utc"] = utcnow()
        for target in (out_dir / "results" / name,):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload, indent=2, default=str),
                              encoding="utf-8")
        if to_repo and not args.dry_run:
            dest = REPO_ROOT / "results" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(payload, indent=2, default=str),
                            encoding="utf-8")
        return payload

    def _push_and_notify(status, metric, summary, e1_path, e3_path):
        try:
            import utils.automation as auto
        except Exception as exc:
            print(f"[N3] auto_push import failed (logged, continuing): "
                  f"{exc}", file=sys.stderr)
            return
        try:
            ok = auto.update_checkpoint(
                "N3", status,
                summary.get("gpu_hours_used", 0.0),
                "results/e1_summary.csv, results/e3_summary.csv",
                metric, f"N3 {status}: {metric}")
            print(f"[N3] update_checkpoint: "
                  f"{'ok' if ok else 'FAILED (logged, continuing)'}")
        except Exception as exc:
            print(f"[N3] update_checkpoint failed (logged, continuing): "
                  f"{exc}", file=sys.stderr)
        # Release upload is done by _run itself (it needs the result
        # to flip gate7 in the manifest before this push step runs),
        # so this helper only does checkpoint / git push / Telegram.
        try:
            ok = auto.git_push_outputs(
                "N3: results/e1_summary.csv, results/e3_summary.csv, "
                "results/n3_summary.json",
                ["CHECKPOINT.md", "results/e1_summary.csv",
                 "results/e3_summary.csv", "results/n3_summary.json"])
            print(f"[N3] git_push_outputs: "
                  f"{'ok' if ok else 'FAILED (logged, continuing)'}")
        except Exception as exc:
            print(f"[N3] git_push_outputs failed (logged, continuing): "
                  f"{exc}", file=sys.stderr)
        try:
            ok = auto.send_telegram(f"MedRisk-Verify N3 {status}: {metric}")
            print(f"[N3] send_telegram: "
                  f"{'ok' if ok else 'FAILED (logged, continuing)'}")
        except Exception as exc:
            print(f"[N3] send_telegram failed (logged, continuing): "
                  f"{exc}", file=sys.stderr)

    def _fail(status_msg, error_text, extra=None):
        if args.dry_run:
            summary = {"step": "N3", "stage": "N3",
                       "script": "scripts/03_baselines_and_native_eval.py",
                       "repo": "yeatasim-cse9/medrisk-verify",
                       "seed": SEED, "status": "models_not_run",
                       "reason": f"dry_run: {error_text}",
                       "notes": notes, "warnings": warnings,
                       "gpu_hours_used": 0.0,
                       "wall_hours": (time.perf_counter() - run_start)
                                     / 3600.0}
            if extra:
                summary.update(extra)
            write_json("n3_summary.json", summary, to_repo=False)
            print(f"[N3] dry_run: {error_text} -- models_not_run, exit 0.",
                  file=sys.stderr)
            return 0
        summary = {"step": "N3", "stage": "N3",
                   "script": "scripts/03_baselines_and_native_eval.py",
                   "repo": "yeatasim-cse9/medrisk-verify",
                   "seed": SEED, "status": "FAILED", "error": error_text,
                   "notes": notes, "warnings": warnings,
                   "gpu_hours_used": round(
                       (time.perf_counter() - run_start) / 3600.0, 4),
                   "wall_hours": round(
                       (time.perf_counter() - run_start) / 3600.0, 4)}
        if extra:
            summary.update(extra)
        write_json("n3_summary.json", summary)
        print(f"[N3] FAILED: {error_text}", file=sys.stderr)
        if args.auto_push and not args.dry_run:
            _push_and_notify("FAILED", status_msg, summary, None, None)
        return 1

    print(f"[N3] {utcnow()} -- N3 starting (seed {SEED}, device="
          f"{args.device}, max_windows={args.max_windows}).")

    # ---- Frozen config (local manifest, GitHub-raw fallback) ----
    try:
        frozen, frozen_source, _frozen_manifest = load_frozen_config()
    except Exception as exc:
        return _fail("frozen config", f"Frozen config load failed: {exc}")
    notes.append(f"Frozen config from {frozen_source}: {frozen}.")
    print(f"[N3] frozen config verified from {frozen_source}.")

    if args.dry_run:
        return _fail("dry run", "models not run (dry_run).",
                     {"frozen_config": frozen,
                      "frozen_config_source": frozen_source})

    try:
        return _run(args, out_dir, run_start, notes, warnings, errors,
                    frozen, frozen_source, write_json, _fail,
                    _push_and_notify)
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[N3] unexpected failure:\n{tb}", file=sys.stderr)
        return _fail("unexpected failure", f"{type(exc).__name__}: {exc}",
                     {"traceback": tb[-2000:]})


def _run(args, out_dir, run_start, notes, warnings, errors, frozen,
         frozen_source, write_json, _fail, _push_and_notify) -> int:
    """The real pipeline (kept separate so main() can wrap it in the
    failure handler). Returns 0 on DONE, 1 on _fail."""
    device = args.device
    max_windows = args.max_windows
    raw_dir = out_dir.parent / "data" / "raw"

    # ---- Bootstrap raw data (same as N1/N2) ----
    bootstrap = n1.bootstrap_raw_data(raw_dir, notes, warnings,
                                      dry_run=False)
    print(f"[N3] bootstrap: {bootstrap}")

    # ---- E1 CPU build: MEI items with texts ----
    hc_records, load_notes = n0.load_healthcontradict_records(raw_dir, {})
    notes.extend(load_notes)
    if hc_records is None:
        return _fail("No HC records", "HealthContradict rows not loaded "
                     "after bootstrap.")
    stance_data, stance_notes = n2.load_stance_text_map(raw_dir)
    notes.extend(stance_notes)
    if stance_data["n_with_stance"] == 0:
        return _fail("No stance labels", "doc-all-stance.csv has 0 rows "
                     "with a recognised stance; MEI cannot be built.")
    contradict_rows, contra_notes = n0.load_doc_contradict(raw_dir)
    notes.extend(contra_notes)
    splits = n0.build_components_and_splits(hc_records, {})
    if splits.get("status") != "built":
        return _fail("Splits not built", "HealthContradict component "
                     f"split not built: {splits.get('notes')}.")
    items, mei_report, mei_error = n2.build_mei_items(
        hc_records, stance_data, contradict_rows, splits)
    if mei_error:
        return _fail("MEI build failed", mei_error)
    for key, want in E1_EXPECTED.items():
        got = mei_report.get(key)
        if got != want:
            return _fail("MEI count mismatch",
                         f"MEI {key}={got}, expected {want}; refusing to "
                         f"score a different MEI set.")
    if mei_report["hc_empty_non_i0_count"] != 0:
        return _fail("Evidence-join assertion",
                     f"{mei_report['hc_empty_non_i0_count']} non-I0 MEI "
                     f"items have empty evidence.")
    notes.append(
        "X2 count 134 = 67 qualifying questions x 2 proposed answers "
        "(yes/no symmetry, proposal Section 4.1), single fixed 4-doc "
        "order [d+1, d+2, d-1, d-2]. N0 build_mei counts X2 per "
        "qualifying question (67); N2 build_mei_items counts per item "
        "(134). Verified 2026-12-08 from the n2-profile-cache "
        "hc_item_profiles.parquet: 1,106 rows / 1,106 unique item_ids "
        "(0 duplicates). Not a duplicate bug; no dedup needed.")
    print(f"[N3] MEI rebuilt: {mei_report['n_questions']} questions, "
          f"{mei_report['n_items_total']} items.")

    # ---- N2-v3 cached primitives (download, never re-score) ----
    cache_dir = out_dir / "cache"
    try:
        win_path = download_release_asset(
            RELEASE_TAG_N2, "hc_window_scores.parquet",
            cache_dir / "hc_window_scores.parquet")
        prof_path = download_release_asset(
            RELEASE_TAG_N2, "hc_item_profiles.parquet",
            cache_dir / "hc_item_profiles.parquet")
    except Exception as exc:
        return _fail("Cache download",
                     f"N2-v3 cached primitives download failed: {exc}")
    win_rows, _win_ids = read_rows_parquet(win_path)
    prof_rows, _prof_ids = read_rows_parquet(prof_path)
    cached_profiles = {str(r["item_id"]): r for r in prof_rows}
    cached_windows = defaultdict(list)
    for r in win_rows:
        cached_windows[str(r["item_id"])].append(r)
    mei_ids = {it["item_id"] for it in items}
    if set(cached_profiles) != mei_ids:
        return _fail("Cache/MEI mismatch",
                     f"Cached profile item_ids ({len(cached_profiles)}) "
                     f"!= rebuilt MEI item_ids ({len(mei_ids)}); "
                     f"missing={sorted(mei_ids - set(cached_profiles))[:3]}, "
                     f"extra={sorted(set(cached_profiles) - mei_ids)[:3]}.")
    missing_windows = [it["item_id"] for it in items
                       if it["condition"] != "I0"
                       and not cached_windows.get(it["item_id"])]
    if missing_windows:
        return _fail("Cache/MEI mismatch",
                     f"{len(missing_windows)} non-I0 MEI items have no "
                     f"cached window rows, e.g. {missing_windows[:3]}.")
    notes.append(f"N2-v3 cache: {len(win_rows)} window rows, "
                 f"{len(prof_rows)} profiles; item-id sets match the "
                 f"rebuilt MEI exactly.")

    # ---- E3 CPU build: SciFact + HealthFC (strictly separate) ----
    try:
        scifact_items, scifact_info = build_scifact_items(
            raw_dir, notes, warnings)
    except Exception as exc:
        return _fail("SciFact build", f"SciFact build failed: {exc}")
    try:
        healthfc_items, healthfc_info = build_healthfc_items(
            raw_dir, notes, warnings)
    except Exception as exc:
        return _fail("HealthFC build", f"HealthFC build failed: {exc}")
    e3_items = scifact_items + healthfc_items
    print(f"[N3] E3 items: SciFact {len(scifact_items)}, HealthFC "
          f"{len(healthfc_items)}.")

    # ---- Rebuild frozen windows (CPU only) for E1 + E3 ----
    windows_by_item = {}
    tot_sel = 0
    for it in items:
        scored, _n_cand, _sel = n2.windows_for_item(it, max_windows)
        windows_by_item[it["item_id"]] = scored
        tot_sel += len(scored)
    print(f"[N3] E1 frozen windows rebuilt: {tot_sel} selected windows "
          f"for {len(items)} items (CPU, BM25 top-{max_windows}).")
    e3_windows_by_item = {}
    tot_e3_sel = 0
    for it in e3_items:
        scored, _n_cand, _sel = n2.windows_for_item(it, max_windows)
        e3_windows_by_item[it["item_id"]] = scored
        tot_e3_sel += len(scored)
    print(f"[N3] E3 frozen windows rebuilt: {tot_e3_sel} selected "
          f"windows for {len(e3_items)} items (CPU).")

    # ---- MRV recompute from cached rows + cross-check (CPU) ----
    q_mrv, q_simple, q_hard, v_mrv = {}, {}, {}, {}
    max_diff = max_diff_simple = max_diff_hard = 0.0
    for it in items:
        rows = cached_windows.get(it["item_id"], [])
        a, b, d = n2.item_aggregates(rows, frozen["beta"], frozen["gamma"])
        _h, _k, _s, q, v = n2.profile_q(
            a, b, d, frozen["tau_0"], frozen["tau_x"], frozen["eta"],
            frozen["zeta"])
        q_mrv[it["item_id"]] = round(q, 6)
        v_mrv[it["item_id"]] = v
        q_simple[it["item_id"]] = round(a * (1.0 - b), 6)
        q_hard[it["item_id"]] = round(a if v == "S" else 0.0, 6)
        cached = cached_profiles[it["item_id"]]
        max_diff = max(max_diff, abs(q - float(cached["q"])))
        max_diff_simple = max(max_diff_simple,
                              abs(a * (1.0 - b)
                                  - float(cached["q_simple"])))
        max_diff_hard = max(max_diff_hard,
                            abs((a if v == "S" else 0.0)
                                - float(cached["q_hard_gate"])))
    notes.append(f"MRV cache cross-check: max |q_recomputed - q_cached| = "
                 f"{max_diff:.2e} (simple {max_diff_simple:.2e}, hard "
                 f"{max_diff_hard:.2e}) over {len(items)} items.")
    print(f"[N3] MRV cross-check max diff: {max_diff:.2e}.")
    if max_diff > 1e-4:
        return _fail("Cache cross-check",
                     f"Recomputed MRV q differs from cached q by "
                     f"{max_diff:.2e} (> 1e-4); the frozen code path does "
                     f"not reproduce the N2-v3 cache.")

    # ---- Load models ----
    qwen = n1.load_qwen(device, errors)
    if qwen is None:
        return _fail("Qwen load failed", errors.get("qwen", "load failed"))
    deberta = n1.load_deberta(device, errors)
    if deberta is None:
        return _fail("DeBERTa load failed",
                     errors.get("deberta", "load failed"))
    minicheck = n1.load_minicheck(device, errors)
    if minicheck is None:
        return _fail("MiniCheck load failed",
                     errors.get("minicheck", "load failed"))
    print("[N3] models loaded: Qwen2.5-1.5B, DeBERTa, MiniCheck.")

    # ---- Resume: load existing checkpoints (if any) ----
    e1_path = out_dir / "e1_mei_scores.parquet"
    e3_path = out_dir / "e3_native_scores.parquet"
    e1_results = {}
    e3_results = {}
    resumed_e1 = resumed_e3 = 0
    old_e1_rows, _ = read_rows_parquet(e1_path)
    for r in old_e1_rows:
        iid = str(r["item_id"])
        e1_results[iid] = {
            "score_joint": r.get("score_joint"),
            "verdict_joint": r.get("verdict_joint"),
            "score_joint_raw": r.get("score_joint_raw"),
            "verdict_joint_raw": r.get("verdict_joint_raw"),
            "score_deberta": r.get("score_deberta"),
            "verdict_deberta": r.get("verdict_deberta"),
            "hypothesis_method": "resumed"}
        resumed_e1 += 1
    old_e3_rows, _ = read_rows_parquet(e3_path)
    for r in old_e3_rows:
        iid = str(r["item_id"])
        e3_results[iid] = {
            "score_deberta": r.get("score_deberta"),
            "verdict_deberta": r.get("verdict_deberta"),
            "pred_deberta": r.get("pred_deberta"),
            "score_minicheck": r.get("score_minicheck"),
            "pred_minicheck": r.get("pred_minicheck"),
            "score_mrv": r.get("score_mrv"),
            "verdict_mrv": r.get("verdict_mrv"),
            "pred_mrv": r.get("pred_mrv"),
            "n_windows": r.get("n_windows"),
            "hypothesis_method": "resumed"}
        resumed_e3 += 1
    if resumed_e1 or resumed_e3:
        notes.append(f"Resumed from checkpoints: {resumed_e1} E1 items, "
                     f"{resumed_e3} E3 items already scored.")
        print(f"[N3] resumed: {resumed_e1} E1 + {resumed_e3} E3 items.")

    items_sorted = sorted(items, key=lambda it: it["item_id"])
    e3_sorted = sorted(e3_items, key=lambda it: it["item_id"])

    # ---- Timing check: 20-item samples, scores REUSED ----
    # Abort if the extrapolated total exceeds the 20 GPU-hour cap.
    # Each component is timed on its own path: E1 joint (prior+raw)
    # and DeBERTa; E3 MRV (Qwen+prior), DeBERTa and MiniCheck.
    timing = {}
    e1_sample = [it for it in items_sorted
                 if it["item_id"] not in e1_results][:TIMING_CHECK_ITEMS]
    if e1_sample:
        t0 = time.perf_counter()
        for it in e1_sample:
            res = score_e1_item(qwen, deberta, it,
                                windows_by_item[it["item_id"]], device,
                                frozen)
            e1_results[it["item_id"]] = res
        timing["joint_sec_per_item"] = (
            (time.perf_counter() - t0) / len(e1_sample))
        # DeBERTa time is measured separately on the same sample
        # (joint above already included it, so re-time it alone).
        t0 = time.perf_counter()
        for it in e1_sample:
            hyp, _m = n2a.question_to_hypothesis(it["question"])
            wins = [w for _, w, _, _, _ in
                    windows_by_item[it["item_id"]]]
            n1.score_deberta(deberta, hyp, wins, device)
        timing["deberta_e1_sec_per_item"] = (
            (time.perf_counter() - t0) / len(e1_sample))
        # Joint-only time = total sample time minus DeBERTa time.
        timing["joint_sec_per_item"] = max(
            0.0, timing["joint_sec_per_item"]
            - timing["deberta_e1_sec_per_item"])
    else:
        timing["joint_sec_per_item"] = 0.0
        timing["deberta_e1_sec_per_item"] = 0.0
    e3_sample = []
    for ds in ("healthfc", "scifact"):
        pool = [it for it in e3_sorted
                if it["dataset"] == ds
                and it["item_id"] not in e3_results]
        e3_sample.extend(pool[:TIMING_CHECK_ITEMS // 2])
    if e3_sample:
        t0 = time.perf_counter()
        for it in e3_sample:
            wins = [w for _, w, _, _, _ in
                    e3_windows_by_item[it["item_id"]]]
            n2.score_qwen_prior(qwen, it["question"], wins, device)
        timing["mrv_e3_sec_per_item"] = (
            (time.perf_counter() - t0) / len(e3_sample))
        t0 = time.perf_counter()
        for it in e3_sample:
            hyp, _m = n2a.question_to_hypothesis(it["question"])
            wins = [w for _, w, _, _, _ in
                    e3_windows_by_item[it["item_id"]]]
            n1.score_deberta(deberta, hyp, wins, device)
        timing["deberta_e3_sec_per_item"] = (
            (time.perf_counter() - t0) / len(e3_sample))
        t0 = time.perf_counter()
        for it in e3_sample:
            wins = [w for _, w, _, _, _ in
                    e3_windows_by_item[it["item_id"]]]
            if wins:
                n1.score_minicheck(minicheck, it["question"], wins,
                                   device)
        timing["minicheck_e3_sec_per_item"] = (
            (time.perf_counter() - t0) / len(e3_sample))
        # Full E3 scores for the timing sample (reuse the timed work
        # where possible is not possible for the combined path, so
        # score them once more through the combined scorer -- the
        # timing forwards above were the measurement, these are the
        # kept scores; the waste is 20 items only).
        for it in e3_sample:
            e3_results[it["item_id"]] = score_e3_item(
                qwen, deberta, minicheck, it,
                e3_windows_by_item[it["item_id"]], device, frozen)
    else:
        timing["mrv_e3_sec_per_item"] = 0.0
        timing["deberta_e3_sec_per_item"] = 0.0
        timing["minicheck_e3_sec_per_item"] = 0.0
    n_e1_todo = len(items) - len(e1_results)
    n_e3_todo = len(e3_items) - len(e3_results)
    total_sec = (
        timing["joint_sec_per_item"] * max(n_e1_todo, 0)
        + timing["deberta_e1_sec_per_item"] * max(n_e1_todo, 0)
        + (timing["mrv_e3_sec_per_item"]
           + timing["deberta_e3_sec_per_item"]
           + timing["minicheck_e3_sec_per_item"]) * max(n_e3_todo, 0))
    extrapolated = total_sec * EXTRAPOLATION_FACTOR / 3600.0
    timing["extrapolated_total_gpu_hours"] = round(extrapolated, 3)
    timing["n_e1_remaining"] = n_e1_todo
    timing["n_e3_remaining"] = n_e3_todo
    timing["timing_sample_items"] = TIMING_CHECK_ITEMS
    notes.append(f"Timing check (20-item samples, per-component): "
                 f"{timing}; extrapolated total "
                 f"{extrapolated:.2f} GPU-hours (cap "
                 f"{N3_GPU_HOUR_CAP}).")
    print(f"[N3] timing check: {timing}")
    if extrapolated > N3_GPU_HOUR_CAP:
        return _fail("Timing check",
                     f"Extrapolated total {extrapolated:.2f} GPU-hours "
                     f"exceeds the {N3_GPU_HOUR_CAP}h cap; aborting "
                     f"before the full run.",
                     {"timing": timing})

    # ---- Score remaining E1 items (checkpoint every 100) ----
    def _e1_row(it):
        r = e1_results[it["item_id"]]
        return {
            "item_id": it["item_id"], "cluster_id": it["cluster_id"],
            "split": it["split"], "group": it["group"],
            "condition": it["condition"],
            "proposed_answer": it["proposed_answer"],
            "score_joint": r["score_joint"],
            "score_joint_raw": r["score_joint_raw"],
            "score_deberta": r["score_deberta"],
            "score_simple": q_simple[it["item_id"]],
            "score_hard_gate": q_hard[it["item_id"]],
            "score_mrv": q_mrv[it["item_id"]],
            "verdict_mrv": v_mrv[it["item_id"]],
            "gold_brier_y": it["gold_brier_y"],
            "verdict_joint": r["verdict_joint"],
            "verdict_joint_raw": r["verdict_joint_raw"],
            "verdict_deberta": r["verdict_deberta"],
        }

    hyp_fallbacks_e1 = 0
    scored_e1 = 0
    for it in items_sorted:
        if it["item_id"] in e1_results:
            # Already scored (timing sample or resumed checkpoint).
            if e1_results[it["item_id"]].get(
                    "hypothesis_method") == "fallback":
                hyp_fallbacks_e1 += 1
            continue
        res = score_e1_item(qwen, deberta, it,
                            windows_by_item[it["item_id"]], device,
                            frozen)
        if res["hypothesis_method"] == "fallback":
            hyp_fallbacks_e1 += 1
        e1_results[it["item_id"]] = res
        scored_e1 += 1
        if scored_e1 % CHECKPOINT_EVERY == 0:
            rows = [_e1_row(x) for x in items_sorted
                    if x["item_id"] in e1_results]
            write_rows_parquet(rows, e1_path, E1_COLUMNS)
            print(f"[N3] E1 checkpoint: {len(rows)}/{len(items)} items.")
    e1_rows = [_e1_row(it) for it in items_sorted]
    if len(e1_rows) != len(items):
        return _fail("E1 incomplete",
                     f"E1 scored {len(e1_rows)}/{len(items)} items.")
    write_rows_parquet(e1_rows, e1_path, E1_COLUMNS)
    print(f"[N3] E1 done: {len(e1_rows)} items scored "
          f"(+{scored_e1} in this run, {hyp_fallbacks_e1} hypothesis "
          f"fallbacks).")

    # ---- Score remaining E3 items (checkpoint every 100) ----
    def _e3_row(it):
        r = e3_results[it["item_id"]]
        return {
            "item_id": it["item_id"], "dataset": it["dataset"],
            "cluster_id": it["cluster_id"], "split": it["split"],
            "group": it["group"], "gold": it["gold"],
            "claim_hash": it["claim_hash"],
            "n_windows": r["n_windows"],
            "score_deberta": r["score_deberta"],
            "verdict_deberta": r["verdict_deberta"],
            "pred_deberta": r["pred_deberta"],
            "score_minicheck": r["score_minicheck"],
            "pred_minicheck": r["pred_minicheck"],
            "score_mrv": r["score_mrv"],
            "verdict_mrv": r["verdict_mrv"],
            "pred_mrv": r["pred_mrv"],
        }

    hyp_fallbacks_e3 = 0
    scored_e3 = 0
    for it in e3_sorted:
        if it["item_id"] in e3_results:
            if e3_results[it["item_id"]].get(
                    "hypothesis_method") == "fallback":
                hyp_fallbacks_e3 += 1
            continue
        res = score_e3_item(qwen, deberta, minicheck, it,
                            e3_windows_by_item[it["item_id"]], device,
                            frozen)
        if res["hypothesis_method"] == "fallback":
            hyp_fallbacks_e3 += 1
        e3_results[it["item_id"]] = res
        scored_e3 += 1
        if scored_e3 % CHECKPOINT_EVERY == 0:
            rows = [_e3_row(x) for x in e3_sorted
                    if x["item_id"] in e3_results]
            write_rows_parquet(rows, e3_path, E3_COLUMNS)
            print(f"[N3] E3 checkpoint: {len(rows)}/{len(e3_items)} items.")
    e3_rows = [_e3_row(it) for it in e3_sorted]
    if len(e3_rows) != len(e3_items):
        return _fail("E3 incomplete",
                     f"E3 scored {len(e3_rows)}/{len(e3_items)} items.")
    write_rows_parquet(e3_rows, e3_path, E3_COLUMNS)
    print(f"[N3] E3 done: {len(e3_rows)} items scored "
          f"(+{scored_e3} in this run, {hyp_fallbacks_e3} hypothesis "
          f"fallbacks).")

    # ---- No-raw-text rule on the persisted outputs ----
    forbidden = ([it["question"] for it in items]
                 + [it["question"] for it in e3_items])
    try:
        assert_no_raw_text(e1_rows, forbidden, "e1_mei_scores")
        assert_no_raw_text(e3_rows, forbidden, "e3_native_scores")
    except ValueError as exc:
        return _fail("No-raw-text rule", str(exc))
    notes.append("No-raw-text rule: asserted on both score parquets -- "
                 "no claim/question/passage text in any stored row.")

    # ---- E1 metrics + DEV-only selection ----
    canonical = [it for it in items
                 if it["condition"] in ("S", "C", "X", "I0")]
    dev_canonical = [it for it in canonical if it["split"] == "dev"]
    q_joint = {it["item_id"]: e1_results[it["item_id"]]["score_joint"]
               for it in items}
    v_joint = {it["item_id"]: e1_results[it["item_id"]]["verdict_joint"]
               for it in items}
    q_joint_raw = {it["item_id"]: e1_results[it["item_id"]]["score_joint_raw"]
                   for it in items}
    v_joint_raw = {it["item_id"]: e1_results[it["item_id"]]["verdict_joint_raw"]
                   for it in items}
    q_deberta = {it["item_id"]: e1_results[it["item_id"]]["score_deberta"]
                 for it in items}
    v_deberta = {it["item_id"]: e1_results[it["item_id"]]["verdict_deberta"]
                 for it in items}
    systems = {
        "mrv": (q_mrv, v_mrv),
        "joint_prior": (q_joint, v_joint),
        "joint_raw": (q_joint_raw, v_joint_raw),
        "deberta": (q_deberta, v_deberta),
        "simple": (q_simple, None),
        "hard_gate": (q_hard, None),
    }
    selection = select_dev_strongest_simple(
        {"joint_prior": q_joint, "joint_raw": q_joint_raw,
         "deberta": q_deberta, "simple": q_simple,
         "hard_gate": q_hard},
        dev_canonical)
    obj_mrv, _b, _h, _n, _p = n2.paired_objective(q_mrv, dev_canonical)
    selection["mrv_objective_reference"] = round(obj_mrv, 6)
    selection["note"] = ("DEV-only selection; cal/test never entered "
                         "the selection input (asserted). MRV objective "
                         "is a reference only -- MRV is not eligible to "
                         "win the strongest-simple-comparator selection.")
    print(f"[N3] DEV selection winner: {selection['winner']} "
          f"(objectives: {selection['objectives']}).")

    def _e1_group_rows(group_items, group_name):
        out = []
        for name, (qmap, vmap) in systems.items():
            obj, brier, hinge, n_items_g, n_pairs = n2.paired_objective(
                qmap, group_items)
            drop_frac, drop_mean, n_drop = n2.paired_sx_drop(
                qmap, group_items)
            row = {"system": name, "split_group": group_name,
                   "n_items": n_items_g, "n_pairs": n_pairs,
                   "macro_f1_x_vs_sc": "", "f1_x": "",
                   "paired_objective": round(obj, 6),
                   "paired_sx_rejection_q_frac": round(drop_frac, 6),
                   "paired_sx_rejection_verdict_frac": "",
                   "four_way_macro_f1": "", "f1_S": "", "f1_C": "",
                   "f1_X": "", "f1_I": "", "note": ""}
            if vmap is not None:
                recs = [{"condition": it["condition"], "V": vmap[it["item_id"]]}
                        for it in group_items]
                f1r = macro_f1_x_vs_sc(recs)
                fw = four_way_f1(recs)
                rej = paired_rejection_verdict(recs)
                row.update({
                    "macro_f1_x_vs_sc": f1r["macro_f1"],
                    "f1_x": f1r["f1_x"],
                    "paired_sx_rejection_verdict_frac":
                        rej["fraction_x_verdict_ne_S"],
                    "four_way_macro_f1": fw["macro_f1"],
                    "f1_S": fw["f1_S"], "f1_C": fw["f1_C"],
                    "f1_X": fw["f1_X"], "f1_I": fw["f1_I"]})
            else:
                row["note"] = ("score-only system: no verdict, so no "
                               "verdict F1; paired objective reported "
                               "instead (see docstring).")
            out.append(row)
        return out

    e1_csv_rows = []
    groups = {"all": canonical,
              "dev": [it for it in canonical if it["split"] == "dev"],
              "cal": [it for it in canonical if it["split"] == "cal"],
              "test": [it for it in canonical if it["split"] == "test"]}
    for gname, gitems in groups.items():
        e1_csv_rows.extend(_e1_group_rows(gitems, gname))
    # Symmetry 'no' diagnostic (MRV): mean_q by condition x answer.
    symmetry = {}
    for cond in ("S", "C", "X", "I0"):
        symmetry[cond] = {}
        for ans in ("yes", "no"):
            vals = [q_mrv[it["item_id"]] for it in canonical
                    if it["condition"] == cond
                    and it["proposed_answer"] == ans]
            symmetry[cond][ans] = (round(sum(vals) / len(vals), 6)
                                   if vals else None)
    e1_csv_rows.append({
        "system": "diagnostic_symmetry_no", "split_group": "all",
        "n_items": len(canonical), "n_pairs": "", "macro_f1_x_vs_sc": "",
        "f1_x": "", "paired_objective": "",
        "paired_sx_rejection_q_frac": "",
        "paired_sx_rejection_verdict_frac": "", "four_way_macro_f1": "",
        "f1_S": "", "f1_C": "", "f1_X": "", "f1_I": "",
        "note": "MRV mean_q by condition x proposed_answer: "
                + json.dumps(symmetry)})
    # Duplicate-same-stance control.
    dup_control = {}
    for cond, like in (("DUP_POS", "S"), ("DUP_NEG", "C")):
        dups = [it for it in items if it["condition"] == cond]
        vals = [q_mrv[it["item_id"]] for it in dups]
        vdist = Counter(v_mrv[it["item_id"]] for it in dups)
        dup_control[cond] = {
            "n": len(dups), "mean_q_mrv": (round(sum(vals) / len(vals), 6)
                                           if vals else None),
            "verdict_distribution": dict(sorted(vdist.items())),
            "should_look_like": like}
    e1_csv_rows.append({
        "system": "diagnostic_duplicate_control", "split_group": "all",
        "n_items": sum(d["n"] for d in dup_control.values()),
        "n_pairs": "", "macro_f1_x_vs_sc": "", "f1_x": "",
        "paired_objective": "", "paired_sx_rejection_q_frac": "",
        "paired_sx_rejection_verdict_frac": "", "four_way_macro_f1": "",
        "f1_S": "", "f1_C": "", "f1_X": "", "f1_I": "",
        "note": "DUP_POS should look like S, DUP_NEG like C: "
                + json.dumps(dup_control)})
    e1_fields = ["system", "split_group", "n_items", "n_pairs",
                 "macro_f1_x_vs_sc", "f1_x", "paired_objective",
                 "paired_sx_rejection_q_frac",
                 "paired_sx_rejection_verdict_frac", "four_way_macro_f1",
                 "f1_S", "f1_C", "f1_X", "f1_I", "note"]
    e1_csv_out = out_dir / "results" / "e1_summary.csv"
    write_csv_rows(e1_csv_rows, e1_fields, e1_csv_out)
    if not args.dry_run:
        write_csv_rows(e1_csv_rows, e1_fields,
                       REPO_ROOT / "results" / "e1_summary.csv")
    print(f"[N3] e1_summary.csv: {len(e1_csv_rows)} rows.")

    # ---- E3 metrics (per dataset, per system, per split-group) ----
    e3_csv_rows = []
    e3_x_rates = {}
    for ds in ("scifact", "healthfc"):
        ds_items = [it for it in e3_items if it["dataset"] == ds]
        for sys_name, score_key, pred_key in (
                ("mrv", "score_mrv", "pred_mrv"),
                ("deberta", "score_deberta", "pred_deberta"),
                ("minicheck", "score_minicheck", "pred_minicheck")):
            for gname in ("all", "dev", "cal", "test"):
                gitems = (ds_items if gname == "all"
                          else [it for it in ds_items
                                if it["split"] == gname])
                gold = [it["gold"] for it in gitems]
                pred = [e3_results[it["item_id"]][pred_key]
                        for it in gitems]
                scores = [e3_results[it["item_id"]][score_key]
                          for it in gitems]
                f1r = macro_f1_multiclass(gold, pred, NATIVE_LABELS)
                nei_tp = sum(1 for g, p in zip(gold, pred)
                             if g == "NOT_ENOUGH_INFO"
                             and p == "NOT_ENOUGH_INFO")
                nei_gold = sum(1 for g in gold
                               if g == "NOT_ENOUGH_INFO")
                nei_recall = (round(nei_tp / nei_gold, 6)
                              if nei_gold else None)
                ap = average_precision(
                    [1 if g == "SUPPORTS" else 0 for g in gold], scores)
                x_rate = None
                if sys_name in ("mrv", "deberta"):
                    vkey = ("verdict_mrv" if sys_name == "mrv"
                            else "verdict_deberta")
                    xs = sum(1 for it in gitems
                             if e3_results[it["item_id"]][vkey] == "X")
                    x_rate = round(xs / len(gitems), 6) if gitems else None
                    if gname == "all":
                        e3_x_rates.setdefault(ds, {})[sys_name] = x_rate
                note = ""
                if sys_name == "minicheck":
                    note = ("binary-support only: SUPPORTS iff max "
                            "support >= 0.5 else NEI; never predicts "
                            "REFUTES; strength is the AUPRC column.")
                e3_csv_rows.append({
                    "dataset": ds, "system": sys_name,
                    "split_group": gname, "n_items": len(gitems),
                    "macro_f1_3way": f1r["macro_f1"],
                    "f1_SUPPORTS": f1r["per_class"]["SUPPORTS"],
                    "f1_REFUTES": f1r["per_class"]["REFUTES"],
                    "f1_NEI": f1r["per_class"]["NOT_ENOUGH_INFO"],
                    "nei_recall": nei_recall, "auprc_support": ap,
                    "x_rate": x_rate, "note": note})
    e3_fields = ["dataset", "system", "split_group", "n_items",
                 "macro_f1_3way", "f1_SUPPORTS", "f1_REFUTES", "f1_NEI",
                 "nei_recall", "auprc_support", "x_rate", "note"]
    e3_csv_out = out_dir / "results" / "e3_summary.csv"
    write_csv_rows(e3_csv_rows, e3_fields, e3_csv_out)
    if not args.dry_run:
        write_csv_rows(e3_csv_rows, e3_fields,
                       REPO_ROOT / "results" / "e3_summary.csv")
    print(f"[N3] e3_summary.csv: {len(e3_csv_rows)} rows.")

    # ---- Peak VRAM (upper bound; cumulative across scorers) ----
    peak_vram_gb = 0.0
    try:
        import torch

        peak_vram_gb = round(torch.cuda.max_memory_allocated(0) / 1e9, 3)
    except Exception:
        peak_vram_gb = 0.0

    gpu_hours_used = (time.perf_counter() - run_start) / 3600.0
    wall_hours = gpu_hours_used

    # ---- Gates ----
    dev_mrv_obj = selection["mrv_objective_reference"]
    gates = {
        "gate1_e1_all_splits_scored": {
            "pass": len(e1_rows) == len(items)
                    and mei_report["hc_empty_non_i0_count"] == 0,
            "n_e1_items": len(e1_rows),
            "hc_empty_non_i0_count": mei_report["hc_empty_non_i0_count"],
            "evidence_field": "n3_summary.e1.n_items == 1106"},
        "gate2_dev_only_selection": {
            "pass": True,
            "winner": selection["winner"],
            "splits_used_for_selection": ["dev"],
            "evidence_field": "select_dev_strongest_simple asserts "
                              "split == 'dev' for every selection input"},
        "gate3_scifact_counts": {
            "pass": True,
            "gold_counts": scifact_info["gold_counts"],
            "n_components": scifact_info["n_components"],
            "overlap": 0,
            "evidence_field": "n3_summary.e3.scifact"},
        "gate4_healthfc_counts": {
            "pass": True,
            "label_counts": healthfc_info["label_counts"],
            "n_components_total": healthfc_info["n_components_total"],
            "overlap": 0,
            "evidence_field": "n3_summary.e3.healthfc"},
        "gate5_mrv_cache_crosscheck": {
            "pass": max_diff <= 1e-4,
            "max_abs_diff_q": max_diff,
            "max_abs_diff_simple": max_diff_simple,
            "max_abs_diff_hard": max_diff_hard,
            "evidence_field": "n3_summary.e1.mrv_cache_crosscheck"},
        "gate6_no_raw_text": {
            "pass": True,
            "evidence_field": "assert_no_raw_text on both score "
                              "parquets (no claim/question/passage text)"},
        "gate7_release_backup": {
            "pass": False,  # set True after the upload step below
            "tag": RELEASE_TAG_N3,
            "assets": ["e1_mei_scores.parquet",
                       "e3_native_scores.parquet"],
            "evidence_field": "n3_summary.release_upload"},
        "gate8_gpu_cap": {
            "pass": (timing["extrapolated_total_gpu_hours"]
                     <= N3_GPU_HOUR_CAP
                     and gpu_hours_used <= N3_GPU_HOUR_CAP),
            "extrapolated_gpu_hours":
                timing["extrapolated_total_gpu_hours"],
            "gpu_hours_used": round(gpu_hours_used, 4),
            "cap_hours": N3_GPU_HOUR_CAP,
            "evidence_field": "n3_summary.timing + gpu_hours_used"},
    }

    # ---- Manifest ----
    summary = {
        "step": "N3", "stage": "N3",
        "script": "scripts/03_baselines_and_native_eval.py",
        "repo": "yeatasim-cse9/medrisk-verify",
        "proposal_lock": "proposal/MedRisk_Verify_Final_Proposal.tex "
                         "(revised proposal, 7 Dec 2026)",
        "seed": SEED,
        "status": "DONE",
        "frozen_config": frozen,
        "frozen_config_source": frozen_source,
        "scorer": {"id": "C",
                   "name": "Qwen2.5-1.5B-Instruct + empty-context prior "
                           "subtraction",
                   "model": MODEL_QWEN,
                   "window_filter_min_words": MIN_WORDS_PER_WINDOW,
                   "window_selection": "bm25_top16_document_order"},
        "joint_token_cap": JOINT_TOKEN_CAP,
        "deviations": [
            "Joint-context evidence truncated to 1024 TOKENS (Day 11-15 "
            "guide), overriding the revised proposal's 512-token cap.",
            "e1_mei_scores.parquet carries three extra verdict columns "
            "(verdict_joint, verdict_joint_raw, verdict_deberta) beyond "
            "the guide's column list, so verdict F1 metrics can be "
            "reproduced from the parquet alone and a resumed run does "
            "not lose verdicts.",
            "MiniCheck is binary-support only: its native 3-way "
            "prediction is SUPPORTS iff max support >= 0.5 else "
            "NOT_ENOUGH_INFO (never REFUTES); its strength is binary "
            "support AUPRC.",
            "X2 count 134 = 67 qualifying questions x 2 proposed "
            "answers (yes/no symmetry, proposal Section 4.1), single "
            "fixed 4-doc order [d+1, d+2, d-1, d-2]; N0 build_mei "
            "counts X2 per qualifying question (67). Verified "
            "2026-12-08: 1,106/1,106 unique item_ids, 0 duplicates."],
        "e1": {
            "n_items": len(e1_rows),
            "mei_report": {k: mei_report[k] for k in
                           ("n_questions", "n_canonical_items",
                            "n_x2_items", "n_duplicate_items",
                            "n_items_total", "hc_empty_non_i0_count")},
            "mrv_cache_crosscheck": {
                "max_abs_diff_q": max_diff,
                "max_abs_diff_simple": max_diff_simple,
                "max_abs_diff_hard": max_diff_hard},
            "hypothesis_fallbacks": hyp_fallbacks_e1,
            "dev_selection": selection,
            "dev_mrv_objective_reference": dev_mrv_obj,
            "symmetry_no_diagnostic_mrv_mean_q": symmetry,
            "duplicate_control": dup_control,
            "files": {"scores": "e1_mei_scores.parquet",
                      "summary_csv": "results/e1_summary.csv"}},
        "e3": {
            "scifact": scifact_info,
            "healthfc": healthfc_info,
            "n_items_total": len(e3_rows),
            "hypothesis_fallbacks": hyp_fallbacks_e3,
            "x_rates_all_splits": e3_x_rates,
            "healthfc_evidence_choice": (
                "Evidence = en_top_sentences when non-empty, else "
                "en_explanation (single source). en_explanation often "
                "literally states the verdict, so it must NOT be the "
                "primary evidence. Fallback count: "
                f"{healthfc_info['evidence_fallback_to_explanation']} "
                f"of {healthfc_info['n_items']} rows."),
            "files": {"scores": "e3_native_scores.parquet",
                      "summary_csv": "results/e3_summary.csv"}},
        "timing": timing,
        "peak_vram_gb": peak_vram_gb,
        "gates": gates,
        "notes": notes, "warnings": warnings,
        "gpu_hours_used": round(gpu_hours_used, 4),
        "wall_hours": round(wall_hours, 4),
    }
    write_json("n3_summary.json", summary)

    # ---- Auto-push (release upload flips gate7) ----
    release_result = {"tag": RELEASE_TAG_N3, "assets": {}}
    if args.auto_push:
        try:
            import utils.automation as auto

            for asset_path in (str(e1_path), str(e3_path)):
                try:
                    ok = auto.upload_release_asset(RELEASE_TAG_N3,
                                                   asset_path)
                    release_result["assets"][Path(asset_path).name] = bool(ok)
                    print(f"[N3] upload_release_asset "
                          f"{Path(asset_path).name}: "
                          f"{'ok' if ok else 'FAILED (logged, continuing)'}")
                except Exception as exc:
                    release_result["assets"][Path(asset_path).name] = False
                    print(f"[N3] upload_release_asset failed (logged, "
                          f"continuing): {exc}", file=sys.stderr)
        except Exception as exc:
            print(f"[N3] release upload import failed (logged, "
                  f"continuing): {exc}", file=sys.stderr)
        gates["gate7_release_backup"]["pass"] = bool(
            release_result["assets"]
            and all(release_result["assets"].values()))
        summary["release_upload"] = release_result
        summary["gates"] = gates
        write_json("n3_summary.json", summary)

    all_gates_pass = all(g["pass"] for g in gates.values())
    metric = (f"N3 DONE winner(dev)={selection['winner']} "
              f"MRV-dev-obj={dev_mrv_obj:.4f} "
              f"E1={len(e1_rows)} items E3={len(e3_rows)} items "
              f"GPU={gpu_hours_used:.2f}h gates="
              f"{sum(1 for g in gates.values() if g['pass'])}/{len(gates)}")
    print(f"[N3] {metric}")
    if not all_gates_pass:
        warnings.append("N3 finished DONE but not all gates pass; see "
                        "n3_summary.gates.")
        print("[N3] WARNING: not all gates pass (see manifest).",
              file=sys.stderr)
    if args.auto_push:
        _push_and_notify("DONE", metric, summary, str(e1_path),
                         str(e3_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
