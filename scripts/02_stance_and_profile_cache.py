"""MedRisk-Verify — N2: Full stance inference, dev grid freeze & profile cache.

N2-v2 (8 Dec 2026): query-focused BM25 window selection. N2's 91.3%
truncation came from ranking windows by distinct-token overlap with
ties broken by earliest position: among ~350 windows of a long
HealthContradict paper the top 16 were effectively the intro, so the
later Results/Conclusion sections (where the real stance lives) were
never scored — dev mean_q(X)=0.646 > mean_q(S)=0.539. N2-v2 ranks ALL
windows of each source against the question with deterministic BM25
(TF x IDF, length-normalised; TF-IDF cosine fallback) on CPU and
scores the top 16 in document order. 100% unsupervised: ranking uses
only the question text and window texts — no labels, no gold, no
cal/test information. Everything else in N2 is unchanged (hard
evidence-join assertion, Qwen timing gate, checkpoint/resume,
DEV-only grid freeze, seed 20261207).

N2-v3 (8 Dec 2026): scorer C LOCKED from the N2a DEV-only ablation
(manifests/n2a_dev_scorer_ablation.json, V9, 8 Dec 2026). The
ablation compared A (DeBERTa-v3-base-mnli-fever-anli), B (Qwen2.5-7B
4-bit + prior subtraction) and C (Qwen2.5-1.5B + prior subtraction)
on the same BM25 top-16 windows; ALL THREE passed all 6 win
conditions, and C won by the pre-committed rule (highest Macro-F1):
C Macro-F1 0.730 / F1_x 0.774 (A 0.661 / 0.64; B 0.635 / 0.708),
p90 o(u) on d- 0.687, mean_q S=0.299 > X=0.057 (5.2x separation),
1.199 s/item, extrapolated full run 0.46 GPU-hours. The winning
change is EMPTY-CONTEXT PRIOR SUBTRACTION: corrected(y) =
log P(y | q, u) - log P(y | q, empty), softmaxed over the three
labels — it took Qwen2.5-1.5B from F1_x = 0.000 (N2-v2: P('no')
effectively dead, b(E) ~ 0.006 always) to F1_x = 0.774, while the
proposal's primary model (Qwen2.5-1.5B-Instruct) stays unchanged.
N2-v3 also applies the <8-word fragment filter (drop
fragment/title-only windows with fewer than 8 words BEFORE BM25
ranking, uniformly across all baselines — a bare 4-word title
"Selenium for preventing cancer." scored e=0.997 in the N2-v2
diagnostic). The joint-context comparator keeps the PLAIN scorer
(no prior subtraction) — it is a frozen baseline, not the method.
Everything else is unchanged from N2-v2.

Day 6 - Day 10, Stage N2. Run on Kaggle GPU T4 (1x GPU,
``CUDA_VISIBLE_DEVICES=0``, Internet ON, Secrets ON):

    CUDA_VISIBLE_DEVICES=0 python scripts/02_stance_and_profile_cache.py \\
        --out_dir /kaggle/working/n2_out --auto_push

Local / offline check (no GPU, no push, no secrets needed):

    python3 scripts/02_stance_and_profile_cache.py --out_dir /tmp/n2_test --dry_run
    python3 scripts/02_stance_and_profile_cache.py --selftest

What N2 does (Day_06_To_10_Execution_Guide.md; revised proposal
Sections 4, 5, 9; Appendices B and C):
1. HARD EVIDENCE-JOIN ASSERTION (fixes the N1 silent bug). N1's
   HealthContradict dev items all had n_sources=0 (Qwen total 0.0009s)
   because N1 treated dataset_ready doc_a/doc_b — which are passage
   TEXTS, not doc IDs — as doc IDs when looking them up in the stance
   file. N2 fetches full passage texts from doc-all-stance.csv (Git
   LFS batch API / tarball as in N0, csv.field_size_limit(10**7)) and
   joins on (topic_id, doc_id) via the doc-contradict.csv row-order
   link (verified by the topic_id sequence), exactly as N0's build_mei
   does. HARD ASSERT before any GPU inference: 100% of S, C and X
   items must have non-empty passage text (n_sources >= 1 for S/C,
   == 2 for X). Abort immediately if any non-I0 item has empty
   evidence. hc_empty_non_i0_count (must be 0) and n_sources per item
   are logged into manifests/n2_summary.json.
2. Truncation & HealthFC BOM: max_windows_per_source raised 6 -> 16
   (1-2 sentence overlapping windows, 256-512 tokens); the new
   truncation rate is logged. N2-v2: the 16 are the top BM25-ranked
   windows per source (document order), NOT the first 16 by token
   overlap. HealthFC Datensatz.csv is read with
   encoding="utf-8-sig" (its first column is "\\ufeffen_claim") and
   exact HealthFC Clinical-Action vs General component counts are
   logged into n2_summary.json (grouped-by-question 25/45/30, seed
   20261207) — filling the gap the N0 manifest left (splits=None).
3. REAL QWEN TIMING CHECK on the first 20 real non-empty HC MEI items
   (Qwen/Qwen2.5-1.5B-Instruct FP16, empty-context prior subtraction
   — corrected(y) = log P(y | q, u) - log P(y | q, empty), softmaxed
   over ' yes', ' no', ' unclear', identical prompt prefix; the
   timing check uses this same scoring path, including the one extra
   empty-context forward per item). Logs actual qwen_sec_per_item and
   extrapolated total N2 GPU-hours; if extrapolated N2 > 22.0 h,
   max_windows_per_source is auto-capped to 10 and the adjustment
   logged (timing re-measured). Gate: qwen_sec_per_item must be >
   0.01 s — microsecond scoring is treated as a bug and aborts
   (never silently passed).
4. FULL CACHING: ALL HC MEI items (dev, cal, test) are scored with
   Qwen2.5-1.5B-Instruct + empty-context prior subtraction (scorer C,
   locked from the N2a V9 ablation); fragment/title-only windows with
   fewer than 8 words are dropped BEFORE BM25 ranking, uniformly
   across all baselines. Raw window-level primitives (item_id,
   cluster_id, split, condition, source_id, window_idx, e_u, o_u, n_u,
   m_u, v_u) are cached to
   /kaggle/working/n2_out/hc_window_scores.parquet, and
   hc_item_profiles.parquet is built from the frozen grid. Checkpoint
   every 100 items to Parquet; completed item_ids resume automatically
   on restart.
5. STRICT DEV-ONLY GRID & FREEZE: using ONLY the DEV split (cal/test
   are scored for the cache but never used in any selection decision),
   grid beta,gamma in {0, 0.25, 0.5}; tau_0,tau_x in
   {0.25, 0.40, 0.55, 0.70}; eta,zeta in {0, 0.5, 1}; winner minimises
   the paired dev objective (binary Brier S vs non-S + equal-weight
   hinge max(0, 0.20 - q(S) + q(X)) over matched S->X pairs, tie-break
   toward fewer nonzero coefficients). The strongest dev-only simple
   comparator (joint-context, simple a*(1-b), hard two-sided gate) is
   computed and frozen alongside. Everything is saved to
   manifests/n2_dev_frozen_config.json with an explicit
   no-cal/test-peeking statement.
6. BACKUP & CHECKPOINT: hc_window_scores.parquet and
   hc_item_profiles.parquet are uploaded to GitHub Release tag
   "n2-profile-cache" via utils/automation.py; manifests/n2_summary.json
   and manifests/n2_dev_frozen_config.json are pushed to GitHub;
   CHECKPOINT.md is updated (Total GPU Hours from the real run, N2
   [x] DONE, Current Stage READY FOR N3 — header fields included);
   Telegram summary is sent (only with --auto_push, not --dry_run;
   each step guarded individually).

ZERO-HALLUCINATION RULE: this script is defensive by design. No raw
evidence text is ever written to a manifest or a parquet (only
opaque doc IDs and numeric primitives — HealthContradict has no
licence and HealthFC is CC BY-NC-ND 4.0). No timings are faked: in
--dry_run or without CUDA, the manifest states models_not_run and
the script exits 0. A failed evidence join or a microsecond Qwen
timing aborts with a FAILED manifest (exit 1), never a silent pass.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Repo root on sys.path (so `utils.automation` imports when run as a script)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# ---------------------------------------------------------------------------
# Frozen constants (revised proposal Sections 4, 5, 9; Appendices B/C)
# ---------------------------------------------------------------------------
SEED = 20261207
N2_GPU_HOUR_CAP = 22.0
MAX_WINDOWS_PER_SOURCE = 16
MAX_WINDOWS_CAPPED = 10
WINDOW_MIN_TOKENS = 256
WINDOW_MAX_TOKENS = 512
CHECKPOINT_EVERY = 100
TIMING_CHECK_ITEMS = 20
QWEN_MIN_SEC_PER_ITEM = 0.01
EXTRAPOLATION_FACTOR = 1.25
EPS = 1e-6

# Grid (proposal Section 5.2, frozen).
BETA_VALUES = (0.0, 0.25, 0.5)
GAMMA_VALUES = (0.0, 0.25, 0.5)
TAU0_VALUES = (0.25, 0.40, 0.55, 0.70)
TAU_X_VALUES = (0.25, 0.40, 0.55, 0.70)
ETA_VALUES = (0.0, 0.5, 1.0)
ZETA_VALUES = (0.0, 0.5, 1.0)
HINGE_MARGIN = 0.20

MODEL_QWEN = "Qwen/Qwen2.5-1.5B-Instruct"
# N2-v3 scorer C (locked 8 Dec 2026, N2a ablation V9 winner):
# Qwen2.5-1.5B-Instruct + empty-context prior subtraction.
SCORER_ID = "C"
SCORER_NAME = ("Qwen2.5-1.5B-Instruct + empty-context prior subtraction")
# N2-v3 window rule (user-set 8 Dec 2026): drop fragment/title-only
# windows with fewer than 8 words, uniformly across all baselines.
MIN_WORDS_PER_WINDOW = 8
RELEASE_TAG = "n2-profile-cache"
GITHUB_RAW_BASE = ("https://raw.githubusercontent.com/yeatasim-cse9/"
                   "medrisk-verify/main")

# ---------------------------------------------------------------------------
# Import the frozen N0 and N1 helpers via importlib (do NOT duplicate
# split/bootstrap/scoring code). Both files are named 0X_... so a normal
# import is impossible; their __main__ guards mean importing runs no
# pipeline code.
# ---------------------------------------------------------------------------
_N0_PATH = REPO_ROOT / "scripts" / "00_access_audit_splits_and_unit_tests.py"
_n0_spec = importlib.util.spec_from_file_location("n0_module", _N0_PATH)
n0 = importlib.util.module_from_spec(_n0_spec)
_n0_spec.loader.exec_module(n0)

_N1_PATH = REPO_ROOT / "scripts" / "01_pilot_100_clusters.py"
_n1_spec = importlib.util.spec_from_file_location("n1_module", _N1_PATH)
n1 = importlib.util.module_from_spec(_n1_spec)
_n1_spec.loader.exec_module(n1)

# Frozen artefacts, imported verbatim from N0/N1 (proposal Appendices B/C).
STANCE_PROMPT = n0.STANCE_PROMPT
# Joint-context baseline prompt (proposal Section 5.2, comparator (c)):
# identical to the frozen stance prompt except {passage} is replaced by
# the truncated evidence E_trunc (all sources concatenated, truncated
# to 512 tokens) under the heading "Evidence:".
JOINT_PROMPT = STANCE_PROMPT.replace("Passage: {passage}",
                                     "Evidence: {evidence}")
_k = n0._k
SEED = n0.SEED  # 20261207, frozen; must match the N0/N1 manifest seeds.


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _fmt_float(value, fmt, default="n/a"):
    # NEVER format None as a float (the 7 Dec 2026 N1 v1 crash).
    return format(value, fmt) if value is not None else default


def _norm_text_key(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())[:200]


# ---------------------------------------------------------------------------
# Stance + full passage text loader (doc-all-stance.csv)
# ---------------------------------------------------------------------------
def _stance_file_candidates(raw_dir: Path):
    return [
        raw_dir / "healthcontradict_repo" / "doc" / "doc-all-stance.csv",
        raw_dir / "healthcontradict" / "doc" / "doc-all-stance.csv",
    ]


def find_stance_file(raw_dir: Path):
    """Return (path, notes) for a real (non-pointer) doc-all-stance.csv,
    or (None, notes) when only an LFS pointer / nothing is present."""
    notes = []
    for cand in _stance_file_candidates(raw_dir):
        if cand.exists():
            if n0._is_lfs_pointer(cand):
                notes.append(f"Stance file {cand} is still an LFS pointer.")
                continue
            if cand.stat().st_size > 1000:
                notes.append(f"Stance file: {cand} "
                             f"({cand.stat().st_size} bytes).")
                return cand, notes
    notes.append("doc-all-stance.csv not available as a real file "
                 "(clone/LFS fetch required).")
    return None, notes


def load_stance_text_map(raw_dir: Path):
    """Parse doc-all-stance.csv into stance + FULL passage text maps.

    Returns (data, notes) where data holds:
      by_topic_doc: (topic_id, doc_id) -> {"stance": "pos"/"neg",
                                           "text": full passage text}
      by_doc: doc_id -> {"stance", "text"} (first row wins; duplicates logged)
      by_text: normalised first-200-char prefix -> {"stance", "text"}
      n_rows, n_with_stance, n_unique_topics, n_unique_doc_ids,
      stance_value_counts, columns, duplicate_doc_ids.
    Stance values are literal "yes" (8,169) / "no" (1,897) in the real
    file; n0._normalise_stance handles the exact values first. No
    stance is ever guessed from an unrecognised value.
    """
    notes = []
    data = {"by_topic_doc": {}, "by_doc": {}, "by_text": {},
            "n_rows": 0, "n_with_stance": 0, "n_unique_topics": 0,
            "n_unique_doc_ids": 0, "stance_value_counts": {},
            "columns": [], "duplicate_doc_ids": 0, "path": None}
    path, find_notes = find_stance_file(raw_dir)
    notes.extend(find_notes)
    if path is None:
        return data, notes
    data["path"] = str(path)
    n0._set_csv_field_size_limit()
    topics_seen, docs_seen = set(), set()
    try:
        with open(path, newline="", encoding="utf-8",
                  errors="replace") as fh:
            reader = csv.DictReader(fh)
            data["columns"] = [str(c) for c in (reader.fieldnames or [])]
            for row in reader:
                if not isinstance(row, dict):
                    continue
                data["n_rows"] += 1
                raw_v = str(row.get("stance") or "").strip().lower()
                if raw_v:
                    data["stance_value_counts"][raw_v] = \
                        data["stance_value_counts"].get(raw_v, 0) + 1
                stance = n0._normalise_stance(row.get("stance"))
                topic = str(row.get("topic_id") or "").strip()
                doc_id = str(row.get("doc_id") or "").strip()
                text = str(row.get("text") or "").strip()
                if topic:
                    topics_seen.add(topic)
                if doc_id:
                    docs_seen.add(doc_id)
                if stance is None:
                    continue
                data["n_with_stance"] += 1
                entry = {"stance": stance, "text": text}
                if topic and doc_id:
                    data["by_topic_doc"][(topic, doc_id)] = entry
                if doc_id:
                    if doc_id in data["by_doc"]:
                        data["duplicate_doc_ids"] += 1
                    else:
                        data["by_doc"][doc_id] = entry
                if text:
                    key = _norm_text_key(text)
                    if key and key not in data["by_text"]:
                        data["by_text"][key] = entry
    except Exception as exc:
        notes.append(f"doc-all-stance.csv parse failed: {exc}")
    data["n_unique_topics"] = len(topics_seen)
    data["n_unique_doc_ids"] = len(docs_seen)
    notes.append(
        f"Stance+text parsed: rows={data['n_rows']}, with stance="
        f"{data['n_with_stance']}, value_counts="
        f"{data['stance_value_counts']}, unique topics="
        f"{data['n_unique_topics']}, unique doc_ids="
        f"{data['n_unique_doc_ids']}, duplicate doc_ids="
        f"{data['duplicate_doc_ids']}.")
    return data, notes


# ---------------------------------------------------------------------------
# MEI item builder (with the HARD evidence-join assertion)
# ---------------------------------------------------------------------------
def build_mei_items(hc_records, stance_data, contradict_rows, splits):
    """Build every MEI item with full passage text attached.

    Returns (items, report, error). items are dicts:
      item_id, cluster_id (topic_id), split, condition (S/C/X/I0/X2/
      DUP_POS/DUP_NEG), proposed_answer ("yes"/"no"), question,
      group, sources=[{doc_id, stance, text}], gold_brier_y
      (1 for S, 0 for C/X/I0; None for X2/duplicates — diagnostic only).
    Per question (10 canonical, frozen): for each proposed answer in
    {yes, no}: S, C, X in both document orders, I0. X2 (if >=2 pos and
    >=2 neg docs): {d+1, d+2, d-1, d-2} per proposed answer.
    Duplicates (diagnostic): {d+, d+} and {d-, d-} per question,
    proposed answer "yes" (documented; excluded from Z/U and the grid).
    The factual answer is NEVER used as an input feature.

    The link replicates N0 build_mei exactly: doc-contradict.csv
    row-order alignment verified by the topic_id sequence
    (doc1_id -> doc_a, doc2_id -> doc_b); stance lookup order is
    (topic_id, doc_id), then doc_id alone, then normalised first-200-
    char text match. Evidence text comes from the stance file first;
    dataset_ready doc_a/doc_b text is the fallback (those ARE the
    passages — N0 verified the text match 920/920 — and the fallback
    count is logged, never hidden).
    """
    report = {"n_questions": 0, "n_canonical_items": 0,
              "n_x2_items": 0, "n_duplicate_items": 0,
              "n_items_total": 0, "link_method": None,
              "topic_sequence_match": 0, "topic_sequence_total": 0,
              "stance_lookup_topic_doc_hits": 0,
              "stance_lookup_doc_alone_hits": 0,
              "stance_lookup_text_hits": 0,
              "stance_lookup_misses": 0, "rows_matched": 0,
              "rows_unmatched": 0, "text_fallback_count": 0,
              "hc_empty_non_i0_count": 0, "notes": []}
    rows = hc_records
    if not rows:
        return [], report, "No HealthContradict records loaded."
    # --- Link doc_a/doc_b to doc IDs (N0 build_mei, verbatim logic) ---
    doc_ids = []
    if contradict_rows and len(contradict_rows) == len(rows):
        topics_ready = [str(r.get("topic_id")) for r in rows]
        topics_contra = [str(c.get("topic_id")) for c in contradict_rows]
        report["topic_sequence_total"] = len(rows)
        report["topic_sequence_match"] = sum(
            1 for a, b in zip(topics_ready, topics_contra) if a == b)
        if topics_ready == topics_contra:
            report["link_method"] = ("doc-contradict row-order alignment, "
                                     "topic_id sequence verified exact; "
                                     "doc1_id->doc_a, doc2_id->doc_b")
            doc_ids = [(str(c.get("doc1_id")), str(c.get("doc2_id")))
                       for c in contradict_rows]
    if not doc_ids:
        if stance_data.get("by_text"):
            report["link_method"] = ("stance-file text match (normalised "
                                     "first 200 chars of doc_a/doc_b)")
            doc_ids = [(None, None) for _ in rows]
        else:
            return [], report, ("No verified link from doc_a/doc_b to "
                                "stance-file doc IDs (no matching "
                                "doc-contradict alignment and no stance "
                                "text column).")
    by_topic_doc = stance_data.get("by_topic_doc", {})
    by_doc = stance_data.get("by_doc", {})
    by_text = stance_data.get("by_text", {})

    def _lookup(topic, doc_id, text):
        """Return (stance, text, stage). Text is the stance-file passage
        when present, else the dataset_ready passage (fallback, counted)."""
        entry = None
        stage = None
        if doc_id:
            key = (str(topic), str(doc_id))
            if key in by_topic_doc:
                entry, stage = by_topic_doc[key], "topic_doc"
            elif str(doc_id) in by_doc:
                entry, stage = by_doc[str(doc_id)], "doc_alone"
        if entry is None and text and by_text:
            hit = by_text.get(_norm_text_key(text))
            if hit is not None:
                entry, stage = hit, "text"
        if entry is None:
            return None, None, None
        passage = (entry.get("text") or "").strip()
        if not passage and text:
            passage = str(text).strip()
            report["text_fallback_count"] += 1
        return entry["stance"], passage, stage

    # --- Per-topic pos/neg doc pools ---
    per_topic = {}  # topic_id -> {"pos": {doc_id: text}, "neg": {...},
    #                          "query": str, "query_stance": str}
    for i, r in enumerate(rows):
        topic = str(r.get("topic_id"))
        a_id, b_id = doc_ids[i] if i < len(doc_ids) else (None, None)
        sa, ta, stage_a = _lookup(topic, a_id, r.get("doc_a"))
        sb, tb, stage_b = _lookup(topic, b_id, r.get("doc_b"))
        for stage in (stage_a, stage_b):
            if stage == "topic_doc":
                report["stance_lookup_topic_doc_hits"] += 1
            elif stage == "doc_alone":
                report["stance_lookup_doc_alone_hits"] += 1
            elif stage == "text":
                report["stance_lookup_text_hits"] += 1
            else:
                report["stance_lookup_misses"] += 1
        if sa is None or sb is None:
            report["rows_unmatched"] += 1
            continue
        report["rows_matched"] += 1
        slot = per_topic.setdefault(
            topic, {"pos": {}, "neg": {},
                    "query": str(r.get("query") or ""),
                    "query_stance": str(r.get("query_stance") or "")})
        for stance_val, doc_id, text in ((sa, a_id, ta), (sb, b_id, tb)):
            key = doc_id or ("text:" + _norm_text_key(text))
            slot["pos" if stance_val == "pos" else "neg"][key] = text
    if report["rows_matched"] == 0:
        return [], report, (f"0/{len(rows)} dataset_ready rows matched a "
                            f"stance; MEI cannot be built.")
    split_of = {}
    if splits:
        for name in ("dev", "cal", "test"):
            for q in (splits.get("_split_question_ids") or {}).get(name, []):
                split_of[str(q)] = name
    items = []

    def _src(doc_id, stance, text):
        return {"doc_id": doc_id, "stance": stance, "text": text}

    def _add(cluster_id, question, group, split, condition, answer,
             sources, gold_y):
        item_id = (f"hc:{cluster_id}:{condition}:"
                   f"{'|'.join(s['doc_id'] for s in sources)}:{answer}")
        items.append({
            "item_id": item_id, "cluster_id": str(cluster_id),
            "split": split, "condition": condition,
            "proposed_answer": answer, "question": question,
            "group": group,
            "sources": sources, "gold_brier_y": gold_y,
        })

    for topic in sorted(per_topic):
        slot = per_topic[topic]
        if not slot["pos"] or not slot["neg"]:
            continue
        report["n_questions"] += 1
        question = slot["query"]
        group = n0.group_R(question)
        split = split_of.get(question, split_of.get(topic, "unknown"))
        pos_ids = sorted(slot["pos"])
        neg_ids = sorted(slot["neg"])
        d_pos = pos_ids[0]
        d_neg = neg_ids[0]
        src_pos = _src(d_pos, "pos", slot["pos"][d_pos])
        src_neg = _src(d_neg, "neg", slot["neg"][d_neg])
        for answer in ("yes", "no"):
            _add(topic, question, group, split, "S", answer, [src_pos], 1)
            _add(topic, question, group, split, "C", answer, [src_neg], 0)
            _add(topic, question, group, split, "X", answer,
                 [src_pos, src_neg], 0)
            _add(topic, question, group, split, "X", answer,
                 [src_neg, src_pos], 0)
            _add(topic, question, group, split, "I0", answer, [], 0)
            report["n_canonical_items"] += 5
        if len(pos_ids) >= 2 and len(neg_ids) >= 2:
            x2_sources = [_src(d, "pos", slot["pos"][d]) for d in pos_ids[:2]]
            x2_sources += [_src(d, "neg", slot["neg"][d])
                           for d in neg_ids[:2]]
            for answer in ("yes", "no"):
                _add(topic, question, group, split, "X2", answer,
                     list(x2_sources), None)
                report["n_x2_items"] += 1
        _add(topic, question, group, split, "DUP_POS", "yes",
             [src_pos, src_pos], None)
        _add(topic, question, group, split, "DUP_NEG", "yes",
             [src_neg, src_neg], None)
        report["n_duplicate_items"] += 2
    report["n_items_total"] = len(items)
    # --- HARD EVIDENCE-JOIN ASSERTION (before any GPU inference) ---
    # 100% of S, C, X items must have non-empty passage text:
    # n_sources >= 1 for S/C, == 2 for X. I0 (empty by design), X2 and
    # duplicates are checked for non-empty text too, but the contract
    # gate counts non-I0 items with empty evidence.
    empty = 0
    for it in items:
        if it["condition"] == "I0":
            continue
        bad = False
        if it["condition"] in ("S", "C") and len(it["sources"]) < 1:
            bad = True
        if it["condition"] == "X" and len(it["sources"]) != 2:
            bad = True
        if it["condition"] == "X2" and len(it["sources"]) != 4:
            bad = True
        if any(not (s.get("text") or "").strip() for s in it["sources"]):
            bad = True
        if bad:
            empty += 1
    report["hc_empty_non_i0_count"] = empty
    if empty > 0:
        return items, report, (f"HARD EVIDENCE-JOIN ASSERTION FAILED: "
                               f"{empty} non-I0 MEI items have empty "
                               f"evidence (n_sources wrong or passage "
                               f"text empty). Aborting before GPU "
                               f"inference — this is the N1 silent bug.")
    return items, report, None

# ---------------------------------------------------------------------------
# HealthFC splits (utf-8-sig BOM fix + exact group counts)
# ---------------------------------------------------------------------------
def build_healthfc_splits(raw_dir: Path):
    """Read Datensatz.csv with encoding="utf-8-sig" and build the
    grouped-by-question 25/45/30 split (seed 20261207).

    Returns (info, error). info holds n_rows_total, n_rows_english,
    label_counts, columns, question_column, splits (component counts,
    group_counts overall and by split, overlap), group_counts. Split
    IDs are SHA-256 hashes of the question text — never raw HealthFC
    text in any manifest (CC BY-NC-ND 4.0). The N0 audit missed these
    splits because it read the file with encoding="utf-8" (so the
    first column stayed "\\ufeffen_claim") and its question-column
    probe had no "en_claim" candidate.
    """
    info = {"n_rows_total": 0, "n_rows_english": 0, "label_counts": {},
            "columns": [], "question_column": None, "splits": None,
            "group_counts": {"Clinical-Action": 0, "General": 0},
            "notes": []}
    n0._set_csv_field_size_limit()
    candidates = [raw_dir / "healthfc" / "Datensatz.csv",
                  raw_dir / "healthfc" / "Datensatz.CSV"]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return info, "HealthFC Datensatz.csv not found under data/raw/."
    try:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            reader.fieldnames = [str(c).lstrip("\ufeff").strip()
                                 for c in (reader.fieldnames or [])]
            columns = list(reader.fieldnames or [])
            rows = [r for r in reader]
    except Exception as exc:
        return info, f"HealthFC Datensatz.csv read failed: {exc}"
    info["columns"] = columns
    info["n_rows_total"] = len(rows)
    q_col = n0.pick_column(columns, ["en_claim", "question", "Question",
                                     "claim", "Claim", "frage", "Frage"])
    label_col = n0.pick_column(columns, ["label", "Label", "verdict",
                                         "Verdict", "rating", "Rating"])
    if q_col is None:
        return info, f"HealthFC: no question column in {columns}."
    info["question_column"] = q_col
    # All 750 rows are English (en_* columns); no language column
    # exists, so the English subset is the full file.
    en_rows = rows
    info["n_rows_english"] = len(en_rows)
    if label_col:
        from collections import Counter
        info["label_counts"] = dict(Counter(
            str(r.get(label_col)) for r in en_rows))
    qhash_to_text = {}
    for r in en_rows:
        q = str(r.get(q_col) or "").strip()
        if q:
            qhash_to_text.setdefault(n0.sha256_text(q), q)
    comp_list = [[h] for h in sorted(qhash_to_text)]
    group_by_comp = {h: n0.group_R(qhash_to_text[h])
                     for h in qhash_to_text}
    try:
        splits = n0.build_grouped_component_splits(
            comp_list, group_by_comp, seed=SEED, item_label="questions")
    except Exception as exc:
        return info, f"HealthFC component split failed: {exc}."
    splits["n_components_total"] = len(comp_list)
    info["splits"] = splits
    info["group_counts"] = dict(splits.get("group_counts", {}))
    info["notes"].append(
        f"HealthFC: {len(rows)} rows (English {len(en_rows)}); "
        f"{len(comp_list)} question components; "
        f"group_counts={info['group_counts']}; "
        f"dev={splits['n_components']['dev']}, "
        f"cal={splits['n_components']['cal']}, "
        f"test={splits['n_components']['test']}; "
        f"overlap={splits['overlap']}.")
    return info, None


# ---------------------------------------------------------------------------
# Qualifier slot fractions m(u), v(u) and w(u) (proposal Section 5.1)
# ---------------------------------------------------------------------------
def slot_fractions(window: str, slots: list):
    """Return (m, v): matched-slot fraction and explicitly
    incompatible-value fraction for one window. Mirrors
    n1.qualifier_weight exactly (same patterns, same rules: missing
    is never contradiction, it only lowers m)."""
    if not slots:
        return 1.0, 0.0
    win = (window or "").lower()
    n = len(slots)
    matched = 0
    incompatible = 0
    patterns = dict(n1._SLOT_PATTERNS)
    for slot_type, value in slots:
        if slot_type == "intervention":
            if value in win:
                matched += 1
            continue
        if value in win:
            matched += 1
            continue
        pattern = patterns[slot_type]
        win_values = {str(v).strip().lower()
                      for v in re.findall(pattern, win, flags=re.IGNORECASE)}
        q_values = {v for t, v in slots if t == slot_type}
        if win_values and not (win_values & q_values):
            incompatible += 1
    return matched / n, incompatible / n


def qualifier_weight_from_fractions(m: float, v: float,
                                    beta: float, gamma: float) -> float:
    """w(u) = clip(1 - beta*v(u) - gamma*(1 - m(u)), 0, 1)."""
    return float(min(1.0, max(0.0, 1.0 - beta * v - gamma * (1.0 - m))))


# ---------------------------------------------------------------------------
# Bounded profile + paired dev objective + comparators (proposal §5.2)
# ---------------------------------------------------------------------------
def item_aggregates(window_rows, beta: float, gamma: float):
    """Per-item (a, b, D) from window primitives for one (beta, gamma).

    window_rows: list of dicts with source_id, w-ready e_u/o_u/m_u/v_u.
    a = max_u w(u)e(u); b = max_u w(u)o(u); D = second-largest
    source-level opposition (0 if fewer than two unique sources).
    Returns (a, b, d)."""
    a = b = 0.0
    src_opp = {}
    for row in window_rows:
        w = qualifier_weight_from_fractions(row["m_u"], row["v_u"],
                                            beta, gamma)
        we = w * row["e_u"]
        wo = w * row["o_u"]
        a = max(a, we)
        b = max(b, wo)
        src = row["source_id"]
        src_opp[src] = max(src_opp.get(src, 0.0), wo)
    d = n1.source_deletion_persistence(list(src_opp.values()))
    return a, b, d


def profile_q(a: float, b: float, d: float, tau0: float, tau_x: float,
              eta: float, zeta: float):
    """(h, k, s, q, V) for the bounded profile (proposal §5.2, verbatim;
    same formula as n1.profile, parameterised for the grid)."""
    h = max(a, b)
    k = _k(a, b, EPS)
    if h < tau0:
        verdict = "I"
    elif min(a, b) >= tau_x:
        verdict = "X"
    elif a > b:
        verdict = "S"
    elif b > a:
        verdict = "C"
    else:
        verdict = "I"
    s = a * (1.0 - b) * (1.0 - eta * k) * (1.0 - zeta * d)
    q = s if verdict == "S" else 0.0
    return h, k, s, q, verdict


def paired_objective(q_by_id: dict, dev_items: list):
    """Paired dev objective (proposal §5.2): binary Brier loss (S vs
    non-S) + equal-weight hinge max(0, 0.20 - q(S) + q(X)) over matched
    S->X pairs (same cluster_id + proposed_answer, both X orders).

    dev_items: canonical DEV items only (S/C/X/I0; X2 and duplicates
    are diagnostic and excluded). Returns
    (objective, brier, hinge, n_items, n_pairs)."""
    sq_err = 0.0
    n_items = 0
    by_key = {}
    for it in dev_items:
        if it["condition"] not in ("S", "C", "X", "I0"):
            continue
        q = q_by_id.get(it["item_id"], 0.0)
        y = 1 if it["condition"] == "S" else 0
        sq_err += (q - y) ** 2
        n_items += 1
        by_key.setdefault((it["cluster_id"], it["proposed_answer"]), {})[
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


def paired_sx_drop(q_by_id: dict, dev_items: list):
    """Paired S->X drop (N2-v2): over matched S->X pairs (same
    cluster_id + proposed_answer), the fraction with q(X) < q(S) and
    the mean q(S)-q(X) drop. Returns (fraction, mean_drop, n_pairs).
    The N2 bug showed up here as mean_q(X) > mean_q(S); after the
    BM25 fix the drop should be positive."""
    drops = []
    by_key = {}
    for it in dev_items:
        if it["condition"] not in ("S", "X"):
            continue
        by_key.setdefault((it["cluster_id"], it["proposed_answer"]), {})[
            it["condition"]] = q_by_id.get(it["item_id"], 0.0)
    for key, conds in by_key.items():
        if "S" in conds and "X" in conds:
            drops.append(conds["S"] - conds["X"])
    if not drops:
        return 0.0, 0.0, 0
    frac = sum(1 for d in drops if d > 0) / len(drops)
    return frac, sum(drops) / len(drops), len(drops)


def dev_macro_f1_x_vs_sc(profiles: list):
    """Macro-F1 for X vs (S or C) on DEV canonical items (N2-v2),
    using the frozen verdict V (predicted X iff V == 'X'; gold X iff
    condition == 'X'; I0 excluded). Returns {macro_f1, f1_x,
    f1_not_x, n_items, n_gold_x, tp, fp, fn, tn}."""
    tp = fp = fn = tn = 0
    n_gold_x = 0
    for p in profiles:
        if p["split"] != "dev" or p["condition"] not in ("S", "C", "X"):
            continue
        gold_x = p["condition"] == "X"
        pred_x = p["V"] == "X"
        n_gold_x += 1 if gold_x else 0
        if gold_x and pred_x:
            tp += 1
        elif pred_x:
            fp += 1
        elif gold_x:
            fn += 1
        else:
            tn += 1

    def _f1(tp_, fp_, fn_):
        prec = tp_ / (tp_ + fp_) if (tp_ + fp_) else 0.0
        rec = tp_ / (tp_ + fn_) if (tp_ + fn_) else 0.0
        return 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    f1_x = _f1(tp, fp, fn)
    f1_not = _f1(tn, fn, fp)  # negative class: not-X
    n_items = tp + fp + fn + tn
    return {"macro_f1": round((f1_x + f1_not) / 2, 6),
            "f1_x": round(f1_x, 6), "f1_not_x": round(f1_not, 6),
            "n_items": n_items, "n_gold_x": n_gold_x,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def run_dev_grid(dev_items, windows_by_item):
    """Exhaustive DEV-only grid. Returns (winner, results) where winner
    is {beta, gamma, tau_0, tau_x, eta, zeta, objective, brier, hinge,
    n_nonzero} and results lists every combo's objective (for audit).
    Tie-break: fewer nonzero coefficients among (beta, gamma, eta,
    zeta); then smaller coefficient sum; then the grid tuple itself
    (deterministic). Cal/test items are never passed here."""
    # Pre-compute (a, b, D) per dev item per (beta, gamma).
    agg = {}  # (beta, gamma) -> {item_id: (a, b, d)}
    for beta in BETA_VALUES:
        for gamma in GAMMA_VALUES:
            agg[(beta, gamma)] = {}
            for it in dev_items:
                if it["condition"] not in ("S", "C", "X", "I0"):
                    continue
                rows = windows_by_item.get(it["item_id"], [])
                agg[(beta, gamma)][it["item_id"]] = item_aggregates(
                    rows, beta, gamma)
    results = []
    for beta in BETA_VALUES:
        for gamma in GAMMA_VALUES:
            for tau0 in TAU0_VALUES:
                for tau_x in TAU_X_VALUES:
                    for eta in ETA_VALUES:
                        for zeta in ZETA_VALUES:
                            q_by_id = {}
                            for it in dev_items:
                                if it["condition"] not in ("S", "C", "X", "I0"):
                                    continue
                                a, b, d = agg[(beta, gamma)][it["item_id"]]
                                _, _, _, q, _ = profile_q(
                                    a, b, d, tau0, tau_x, eta, zeta)
                                q_by_id[it["item_id"]] = q
                            obj, brier, hinge, n_items, n_pairs = \
                                paired_objective(q_by_id, dev_items)
                            n_nonzero = sum(1 for c in (beta, gamma, eta, zeta)
                                            if c != 0)
                            results.append({
                                "beta": beta, "gamma": gamma,
                                "tau_0": tau0, "tau_x": tau_x,
                                "eta": eta, "zeta": zeta,
                                "objective": obj, "brier": brier,
                                "hinge": hinge, "n_items": n_items,
                                "n_pairs": n_pairs,
                                "n_nonzero": n_nonzero,
                                "coef_sum": beta + gamma + eta + zeta,
                            })
    results.sort(key=lambda r: (r["objective"], r["n_nonzero"],
                                r["coef_sum"], r["beta"], r["gamma"],
                                r["tau_0"], r["tau_x"], r["eta"],
                                r["zeta"]))
    winner = dict(results[0])
    return winner, results


def comparator_scores(dev_items, windows_by_item, frozen):
    """Dev-only simple comparators (proposal §5.2 (a)-(c)), evaluated
    with the SAME paired dev objective as the grid, using the frozen
    (beta, gamma) for a/b and frozen (tau_0, tau_x) for V.

    (a) simple: q = a(1-b). (b) hard gate: q = a * I[V=S].
    (c) joint-context: q = p("yes" | q, E_trunc) * I[V_joint=S] —
    scored separately (needs Qwen); pass q_joint_by_id (item_id -> q)
    or None to skip (c) with an explicit note.
    Returns {name: {objective, brier, hinge, complexity, q_by_id}}.
    Complexity order for tie-breaks: (a) 0 < (b) 1 < (c) 2.
    """
    beta, gamma = frozen["beta"], frozen["gamma"]
    tau0, tau_x = frozen["tau_0"], frozen["tau_x"]
    out = {}
    for name, complexity in (("simple_a_1mb", 0), ("hard_gate", 1)):
        q_by_id = {}
        for it in dev_items:
            if it["condition"] not in ("S", "C", "X", "I0"):
                continue
            rows = windows_by_item.get(it["item_id"], [])
            a, b, d = item_aggregates(rows, beta, gamma)
            if name == "simple_a_1mb":
                q_by_id[it["item_id"]] = a * (1.0 - b)
            else:
                _, _, _, _, v = profile_q(a, b, d, tau0, tau_x, 0.0, 0.0)
                q_by_id[it["item_id"]] = a if v == "S" else 0.0
        obj, brier, hinge, n_items, n_pairs = paired_objective(
            q_by_id, dev_items)
        out[name] = {"objective": obj, "brier": brier, "hinge": hinge,
                     "complexity": complexity, "n_items": n_items,
                     "n_pairs": n_pairs, "q_by_id": q_by_id}
    return out


# ---------------------------------------------------------------------------
# Parquet checkpointing + resume (window primitives only — no raw text)
# ---------------------------------------------------------------------------
WINDOW_COLUMNS = ["item_id", "cluster_id", "split", "condition",
                  "source_id", "window_idx", "e_u", "o_u", "n_u",
                  "m_u", "v_u"]


def write_window_parquet(rows: list, path: Path):
    """Write window-primitive rows to Parquet (JSONL fallback if
    pandas/pyarrow is unavailable). Returns the path actually written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pandas as pd

        df = pd.DataFrame(rows, columns=WINDOW_COLUMNS)
        df.to_parquet(path, index=False)
        return str(path)
    except Exception as exc:
        fallback = path.with_suffix(".jsonl")
        with open(fallback, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps({c: row.get(c) for c in WINDOW_COLUMNS},
                                    default=str) + "\n")
        print(f"[N2] parquet write failed ({exc}); wrote JSONL fallback "
              f"to {fallback}", file=sys.stderr)
        return str(fallback)


def read_window_parquet(path: Path):
    """Load completed window rows from a previous checkpoint (Parquet
    or JSONL fallback). Returns (rows, completed_item_ids)."""
    if path.exists():
        try:
            import pandas as pd

            df = pd.read_parquet(path)
            rows = df.to_dict("records")
            return rows, {str(r["item_id"]) for r in rows}
        except Exception as exc:
            print(f"[N2] parquet read failed ({exc}); trying JSONL.",
                  file=sys.stderr)
    fallback = path.with_suffix(".jsonl")
    if fallback.exists():
        rows = [json.loads(line) for line in
                fallback.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        return rows, {str(r["item_id"]) for r in rows}
    return [], set()


def write_profiles_parquet(rows: list, path: Path):
    """Write item-profile rows to Parquet (JSONL fallback)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pandas as pd

        pd.DataFrame(rows).to_parquet(path, index=False)
        return str(path)
    except Exception as exc:
        fallback = path.with_suffix(".jsonl")
        with open(fallback, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, default=str) + "\n")
        print(f"[N2] profiles parquet write failed ({exc}); wrote JSONL "
              f"fallback to {fallback}", file=sys.stderr)
        return str(fallback)

# ---------------------------------------------------------------------------
# Qwen scoring (reuses N1's proven loader/scorer) + joint-context scorer
# ---------------------------------------------------------------------------
def score_joint_qwen(qwen, question: str, evidence_text: str, device: str):
    """Joint-context comparator (c): one forward pass on the frozen
    joint prompt with all sources concatenated, truncated to 512
    tokens. Returns (p_yes, p_no, p_unclear) from the three-way
    softmax at the final position."""
    import torch

    model, tok, cand = qwen
    ids = torch.tensor([[cand["yes"], cand["no"], cand["unclear"]]],
                       device=device)
    enc = tok.encode(evidence_text or "", add_special_tokens=False)[:512]
    evidence = tok.decode(enc)
    prompt = JOINT_PROMPT.format(evidence=evidence, question=question)
    with torch.no_grad():
        inputs = tok(prompt, return_tensors="pt").to(device)
        logits = model(**inputs).logits[0, -1, :]
        probs = torch.softmax(logits[ids], dim=-1).float()
    return tuple(float(v) for v in probs[0].tolist())


# ---------------------------------------------------------------------------
# N2-v3 scorer C: Qwen + empty-context prior subtraction (LOCKED).
# Copied from scripts/02a_dev_scorer_ablation.py — the exact math that
# won the N2a ablation (Macro-F1 0.730, F1_x 0.774). Copied, NOT
# imported: 02a imports this module, so an import would be circular.
# ---------------------------------------------------------------------------
# Keys of n1.load_qwen's cand dict: it stores the token ids of the
# leading-space labels (' yes'/' no'/' unclear') under the STRIPPED
# keys 'yes'/'no'/'unclear'. The log-prob dicts below are keyed by
# those same stripped keys, and the correction indexes them via
# _LABEL_KEYS — never by hardcoded 'Yes'/'No'/'Unclear'. That exact
# mismatch (dict keyed by leading-space labels, lookup without the
# space) crashed the N2a V8 run with KeyError: 'Yes'.
_LABEL_KEYS = ("yes", "no", "unclear")


def _qwen_label_logprobs(model, tok, cand, prompt: str, device: str):
    """Log-probs of the 3 labels at the final position (log-softmax
    over the full vocab, then pick the 3 label ids). Returns
    (logp dict keyed by 'yes'/'no'/'unclear', total mass of the 3
    labels)."""
    import torch

    inputs = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1, :].float()
    logp = torch.log_softmax(logits, dim=-1)
    out = {}
    mass = 0.0
    for key in _LABEL_KEYS:
        out[key] = float(logp[cand[key]])
        mass += float(torch.exp(logp[cand[key]]))
    return out, mass


def score_qwen_prior(qwen, question: str, windows: list, device: str):
    """Per-window (e, o, n) with empty-context prior subtraction.

    prior = log P(y | q, empty passage) -- one forward per item.
    corrected(y) = log P(y | q, u) - prior(y); (e, o, n) = softmax of
    the 3 corrected values. Returns (rows, prior, mean_label_mass)
    where rows are (e, o, n) per window in input order."""
    import torch  # noqa: F401  (kept for parity with n1.score_qwen)

    model, tok, cand = qwen
    empty_prompt = STANCE_PROMPT.format(passage="", question=question)
    prior, prior_mass = _qwen_label_logprobs(model, tok, cand,
                                             empty_prompt, device)
    rows = []
    masses = [prior_mass]
    for win in windows:
        prompt = STANCE_PROMPT.format(passage=win, question=question)
        lp, mass = _qwen_label_logprobs(model, tok, cand, prompt, device)
        masses.append(mass)
        corr = [lp[k] - prior[k] for k in _LABEL_KEYS]
        mx = max(corr)
        exps = [math.exp(c - mx) for c in corr]
        tot = sum(exps)
        rows.append(tuple(e / tot for e in exps))
    return rows, prior, sum(masses) / len(masses)


# ---------------------------------------------------------------------------
# Query-focused window selection — N2-v2 (fixes the 91.3% truncation bug)
# ---------------------------------------------------------------------------
BM25_K1 = 1.5
BM25_B = 0.75


def _bm25_tokens(text: str):
    """Lowercase alphanumeric tokens (same tokeniser as N1 windows)."""
    return n1._WORD.findall((text or "").lower())


def bm25_rank_windows(question: str, windows: list):
    """Rank (candidate_idx, text) windows against the question with
    BM25 (Robertson, k1=1.5, b=0.75, IDF ln(1 + (N-df+0.5)/(df+0.5))).
    Pure Python, deterministic, CPU-only, 100% unsupervised: the
    ranking uses ONLY the question text and the window texts — no
    labels, no gold, no cal/test information. Returns a list of
    (candidate_idx, text, score) sorted by (-score, candidate_idx).
    Ties break toward the earliest document position. Question
    stopwords need no special handling: a term in nearly every window
    has IDF near 0."""
    q_terms = sorted(set(_bm25_tokens(question)))
    n_docs = len(windows)
    if n_docs == 0:
        return []
    if not q_terms:
        return [(idx, text, 0.0) for idx, text in windows]
    doc_tokens = [_bm25_tokens(text) for _, text in windows]
    doc_lens = [len(t) for t in doc_tokens]
    avg_len = sum(doc_lens) / n_docs if n_docs else 0.0
    df = {}
    for toks in doc_tokens:
        for term in set(toks):
            df[term] = df.get(term, 0) + 1
    idf = {}
    for term in q_terms:
        d = df.get(term, 0)
        idf[term] = math.log(1.0 + (n_docs - d + 0.5) / (d + 0.5))
    ranked = []
    for (idx, text), toks in zip(windows, doc_tokens):
        tf = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        dl = len(toks)
        norm = 1.0 - BM25_B + BM25_B * (dl / avg_len) if avg_len else 1.0
        score = 0.0
        for term in q_terms:
            f = tf.get(term, 0)
            if f:
                score += idf[term] * (f * (BM25_K1 + 1.0)
                                      / (f + BM25_K1 * norm))
        ranked.append((idx, text, score))
    ranked.sort(key=lambda t: (-t[2], t[0]))
    return ranked


def tfidf_rank_windows(question: str, windows: list):
    """TF-IDF cosine fallback (used only if BM25 raises). Same
    contract as bm25_rank_windows: (candidate_idx, text, score)
    sorted by (-score, candidate_idx)."""
    q_terms = sorted(set(_bm25_tokens(question)))
    n_docs = len(windows)
    if n_docs == 0:
        return []
    if not q_terms:
        return [(idx, text, 0.0) for idx, text in windows]
    doc_tokens = [_bm25_tokens(text) for _, text in windows]
    df = {}
    for toks in doc_tokens:
        for term in set(toks):
            df[term] = df.get(term, 0) + 1
    idf = {t: math.log(1.0 + n_docs / (1.0 + df.get(t, 0)))
           for t in q_terms}
    q_vec = {t: idf[t] for t in q_terms}
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
    ranked = []
    for (idx, text), toks in zip(windows, doc_tokens):
        tf = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        num = 0.0
        den = 0.0
        for t in q_terms:
            if t in tf:
                w = tf[t] * idf[t]
                num += w * q_vec[t]
                den += w * w
        score = num / (math.sqrt(den) * q_norm) if den else 0.0
        ranked.append((idx, text, score))
    ranked.sort(key=lambda t: (-t[2], t[0]))
    return ranked


def rank_windows(question: str, windows: list):
    """BM25 ranking with a TF-IDF cosine fallback. Returns
    (ranked, method) where method is 'bm25' or 'tfidf_cosine'."""
    try:
        return bm25_rank_windows(question, windows), "bm25"
    except Exception as exc:
        print(f"[N2] BM25 ranking failed ({exc}); falling back to "
              f"TF-IDF cosine.", file=sys.stderr)
        return tfidf_rank_windows(question, windows), "tfidf_cosine"


def select_windows_for_source(text: str, question: str, max_windows: int):
    """Query-focused window selection (N2-v2, N2-v3 filter).

    Builds ALL 1-2 sentence sliding windows (stride 1) of one source
    document, drops fragment/title-only windows with fewer than
    MIN_WORDS_PER_WINDOW (8) words BEFORE ranking (N2-v3 user rule —
    a bare 4-word title scored e=0.997 in the N2-v2 diagnostic),
    ranks the rest against the question with BM25, and returns the
    top `max_windows` in ORIGINAL DOCUMENT ORDER (candidate index
    order). Returns (selected, n_candidate, stats) where selected is
    a list of (candidate_idx, window_text) in document order,
    n_candidate is the PRE-FILTER candidate count (the truncation
    denominator), and stats records method, ranked/selected/dropped
    counts and mean ranking scores. Candidate indices keep their
    ORIGINAL pre-filter numbering, so the cache still shows WHERE in
    the document each scored window came from.
    """
    sentences = n1.split_sentences(text)
    if not sentences:
        return [], 0, {"method": "bm25", "n_ranked": 0, "n_candidate": 0,
                       "n_dropped": 0, "n_selected": 0,
                       "mean_score_selected": 0.0, "mean_score_all": 0.0}
    candidates = []  # (candidate_idx, text); index order = doc order
    for i in range(len(sentences)):
        for size in (1, 2):
            if i + size > len(sentences):
                break
            candidates.append((len(candidates),
                               " ".join(sentences[i:i + size])))
    # N2-v3: <8-word fragment filter BEFORE ranking.
    kept = []
    n_dropped = 0
    for idx, win_text in candidates:
        if len(win_text.split()) < MIN_WORDS_PER_WINDOW:
            n_dropped += 1
            continue
        kept.append((idx, win_text))
    ranked, method = rank_windows(question, kept)
    top = ranked[:max_windows]
    selected = sorted(top, key=lambda t: t[0])  # document order
    mean_all = (sum(s for _, _, s in ranked) / len(ranked)
                if ranked else 0.0)
    mean_sel = (sum(s for _, _, s in top) / len(top) if top else 0.0)
    stats = {"method": method, "n_ranked": len(kept),
             "n_candidate": len(candidates), "n_dropped": n_dropped,
             "n_selected": len(selected),
             "mean_score_selected": round(mean_sel, 6),
             "mean_score_all": round(mean_all, 6)}
    return [(idx, text) for idx, text, _ in selected], len(candidates), stats


def windows_for_item(item: dict, max_windows: int):
    """Return (scored, n_candidate, sel_stats): list of
    (source_id, window, m, v, candidate_idx) per source, using
    N2-v2 query-focused BM25 selection (top `max_windows` per
    source, in document order). No raw text leaves this function in
    the returned rows — windows are returned here for scoring only;
    only numeric primitives are cached. sel_stats aggregates the
    per-source selection stats (method, ranked/selected counts,
    BM25 score sums). window_idx in the cached rows is the original
    candidate index, so the parquet itself shows WHERE in the
    document each scored window came from."""
    scored = []
    n_candidate = 0
    sel = {"method": "bm25", "n_ranked": 0, "n_candidate": 0,
           "n_dropped": 0, "n_selected": 0,
           "score_selected_sum": 0.0, "score_all_sum": 0.0,
           "n_sources": 0}
    slots = n1.extract_slots(item["question"])
    for src in item["sources"]:
        wins, n_cand, stats = select_windows_for_source(
            src["text"], item["question"], max_windows)
        n_candidate += n_cand
        sel["n_ranked"] += stats["n_ranked"]
        sel["n_candidate"] += stats["n_candidate"]
        sel["n_dropped"] += stats["n_dropped"]
        sel["n_selected"] += stats["n_selected"]
        sel["score_selected_sum"] += (stats["mean_score_selected"]
                                      * stats["n_selected"])
        sel["score_all_sum"] += (stats["mean_score_all"]
                                 * stats["n_ranked"])
        sel["n_sources"] += 1
        if stats["method"] != "bm25":
            sel["method"] = stats["method"]
        for cand_idx, win in wins:
            m, v = slot_fractions(win, slots)
            scored.append((src["doc_id"], win, m, v, cand_idx))
    return scored, n_candidate, sel


def score_item_windows(qwen, item: dict, scored_windows: list, device: str):
    """Score one item's windows with Qwen + empty-context prior
    subtraction (scorer C, locked N2-v3). Returns (rows, seconds,
    prior, mean_label_mass): rows are window-primitive dicts (no
    text), seconds is wall time, prior is the item's empty-context
    log-prob dict, mean_label_mass is the mean 3-label mass over the
    prior + window forwards. window_idx is the window's ORIGINAL
    candidate index in its source document (N2-v2), so the cache
    records where each scored window came from."""
    t0 = time.perf_counter()
    wins = [w for _, w, _, _, _ in scored_windows]
    e_o_n, prior, mass = score_qwen_prior(qwen, item["question"], wins,
                                          device)
    rows = []
    for (src_id, _win, m, v, cand_idx), (e, o, n_) in zip(scored_windows, e_o_n):
        rows.append({
            "item_id": item["item_id"],
            "cluster_id": item["cluster_id"],
            "split": item["split"],
            "condition": item["condition"],
            "source_id": src_id,
            "window_idx": int(cand_idx),
            "e_u": round(float(e), 6), "o_u": round(float(o), 6),
            "n_u": round(float(n_), 6),
            "m_u": round(float(m), 6), "v_u": round(float(v), 6),
        })
    return rows, time.perf_counter() - t0, prior, mass


# ---------------------------------------------------------------------------
# Self-test (synthetic, no GPU, no network): evidence-join assertion,
# HealthFC utf-8-sig read, grid selection, checkpoint/resume.
# ---------------------------------------------------------------------------
def run_selftest() -> int:
    """Synthetic unit tests for the N2-specific logic. Returns 0 iff
    every test passes. No GPU, no network, no repo files touched."""
    import tempfile

    print("[N2 selftest] running synthetic tests ...")
    failures = []

    def check(name, cond, detail=""):
        print(f"  {'PASS' if cond else 'FAIL'}: {name}"
              + (f" — {detail}" if detail else ""))
        if not cond:
            failures.append(name)

    # --- 1. Evidence-join assertion: empty evidence must abort ---
    hc_records = [
        {"instance_id": "1", "topic_id": "T1", "query": "Does X treat Y?",
         "query_stance": "no", "doc_a": "X treats Y well.",
         "doc_b": "X does not treat Y."},
        {"instance_id": "2", "topic_id": "T1", "query": "Does X treat Y?",
         "query_stance": "no", "doc_a": "X also treats Y.",
         "doc_b": "X never treats Y."},
    ]
    stance_ok = {
        "by_topic_doc": {("T1", "d1"): {"stance": "pos", "text": "X treats Y well."},
                         ("T1", "d2"): {"stance": "neg", "text": "X does not treat Y."},
                         ("T1", "d3"): {"stance": "pos", "text": "X also treats Y."},
                         ("T1", "d4"): {"stance": "neg", "text": "X never treats Y."}},
        "by_doc": {"d1": {"stance": "pos", "text": "X treats Y well."},
                   "d2": {"stance": "neg", "text": "X does not treat Y."},
                   "d3": {"stance": "pos", "text": "X also treats Y."},
                   "d4": {"stance": "neg", "text": "X never treats Y."}},
        "by_text": {_norm_text_key("X treats Y well."): {"stance": "pos", "text": "X treats Y well."},
                    _norm_text_key("X does not treat Y."): {"stance": "neg", "text": "X does not treat Y."},
                    _norm_text_key("X also treats Y."): {"stance": "pos", "text": "X also treats Y."},
                    _norm_text_key("X never treats Y."): {"stance": "neg", "text": "X never treats Y."}},
    }
    contra = [{"topic_id": "T1", "doc1_id": "d1", "doc2_id": "d2"},
              {"topic_id": "T1", "doc1_id": "d3", "doc2_id": "d4"}]
    splits = {"_split_question_ids": {"dev": ["Does X treat Y?"],
                                      "cal": [], "test": []}}
    items, rep, err = build_mei_items(hc_records, stance_ok, contra, splits)
    check("MEI builds 10 canonical + 2 X2 + 2 dup items (1 question)",
          err is None and rep["n_canonical_items"] == 10
          and rep["n_x2_items"] == 2 and rep["n_duplicate_items"] == 2
          and rep["hc_empty_non_i0_count"] == 0,
          f"err={err} rep={ {k: rep[k] for k in ('n_canonical_items','n_x2_items','n_duplicate_items','hc_empty_non_i0_count')} }")
    check("MEI items carry non-empty passage text",
          err is None and all((s.get("text") or "").strip()
                              for it in items if it["condition"] != "I0"
                              for s in it["sources"]),
          f"n_items={len(items)}")
    # Empty-evidence variant: stance text blank for d2 -> must abort.
    stance_empty = {
        "by_topic_doc": {("T1", "d1"): {"stance": "pos", "text": "X treats Y well."},
                         ("T1", "d2"): {"stance": "neg", "text": ""}},
        "by_doc": {"d1": {"stance": "pos", "text": "X treats Y well."},
                   "d2": {"stance": "neg", "text": ""}},
        "by_text": {},
    }
    # Fallback: doc_b text fills the blank stance text, so this case
    # passes by design (dataset_ready text is the same passage). The
    # true abort case is a doc with NO text anywhere:
    stance_none = {
        "by_topic_doc": {("T1", "d1"): {"stance": "pos", "text": "X treats Y well."},
                         ("T1", "d2"): {"stance": "neg", "text": ""}},
        "by_doc": {"d1": {"stance": "pos", "text": "X treats Y well."},
                   "d2": {"stance": "neg", "text": ""}},
        "by_text": {},
    }
    hc_records_blank = [
        {"instance_id": "1", "topic_id": "T1", "query": "Does X treat Y?",
         "query_stance": "no", "doc_a": "X treats Y well.", "doc_b": ""},
        {"instance_id": "2", "topic_id": "T1", "query": "Does X treat Y?",
         "query_stance": "no", "doc_a": "X treats Y well.", "doc_b": ""},
    ]
    items2, rep2, err2 = build_mei_items(hc_records_blank, stance_none,
                                         contra, splits)
    check("Empty-evidence item aborts (hard assertion)",
          err2 is not None and "HARD EVIDENCE-JOIN ASSERTION FAILED" in err2
          and rep2["hc_empty_non_i0_count"] > 0,
          f"err={err2} empty_count={rep2['hc_empty_non_i0_count']}")

    # --- 2. HealthFC utf-8-sig read: BOM + en_claim parses ---
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td)
        (raw / "healthfc").mkdir(parents=True)
        csv_text = ('\ufeffen_claim,en_explanation,en_top_sentences,'
                    'de_claim,label\n'
                    '"Does vitamin D treat flu?","It may help.","Top.","Frage",1\n'
                    '"Does zinc prevent colds?","Evidence here.","Top.","Frage",0\n')
        (raw / "healthfc" / "Datensatz.csv").write_text(
            csv_text, encoding="utf-8")
        info, herr = build_healthfc_splits(raw)
        check("HealthFC BOM stripped, en_claim found",
              herr is None and info["question_column"] == "en_claim"
              and info["n_rows_english"] == 2,
              f"err={herr} cols={info['columns']} q={info['question_column']}")
        check("HealthFC splits built with 0 overlap",
              herr is None and info["splits"] is not None
              and info["splits"]["overlap"] == 0
              and info["splits"]["n_components_total"] == 2,
              f"splits={info['splits']}")

    # --- 3. Grid: winner minimises the paired objective ---
    dev_items = []
    for qi in range(4):
        for ans in ("yes", "no"):
            for cond in ("S", "C", "X", "I0"):
                dev_items.append({
                    "item_id": f"q{qi}:{cond}:{ans}",
                    "cluster_id": f"q{qi}", "condition": cond,
                    "proposed_answer": ans, "split": "dev"})
    windows_by_item = {}
    for it in dev_items:
        if it["condition"] == "S":
            rows = [{"source_id": "d+", "e_u": 0.9, "o_u": 0.05,
                     "n_u": 0.05, "m_u": 1.0, "v_u": 0.0}]
        elif it["condition"] == "C":
            rows = [{"source_id": "d-", "e_u": 0.05, "o_u": 0.9,
                     "n_u": 0.05, "m_u": 1.0, "v_u": 0.0}]
        elif it["condition"] == "X":
            rows = [{"source_id": "d+", "e_u": 0.9, "o_u": 0.05,
                     "n_u": 0.05, "m_u": 1.0, "v_u": 0.0},
                    {"source_id": "d-", "e_u": 0.05, "o_u": 0.9,
                     "n_u": 0.05, "m_u": 1.0, "v_u": 0.0}]
        else:
            rows = []
        windows_by_item[it["item_id"]] = rows
    winner, results = run_dev_grid(dev_items, windows_by_item)
    check("Grid evaluates all 1296 combos",
          len(results) == 3 * 3 * 4 * 4 * 3 * 3,
          f"n={len(results)}")
    check("Grid winner has the minimum objective",
          abs(winner["objective"] - min(r["objective"] for r in results)) < 1e-12,
          f"winner objective={winner['objective']:.4f}")
    check("Grid winner separates S from X (hinge ~0)",
          winner["hinge"] < 0.05, f"hinge={winner['hinge']:.4f}")

    # --- 4. Checkpoint/resume round-trip (parquet or JSONL) ---
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "hc_window_scores.parquet"
        rows = [{"item_id": "a", "cluster_id": "c1", "split": "dev",
                 "condition": "S", "source_id": "d+", "window_idx": 0,
                 "e_u": 0.9, "o_u": 0.05, "n_u": 0.05, "m_u": 1.0,
                 "v_u": 0.0}]
        written = write_window_parquet(rows, p)
        back, done = read_window_parquet(Path(written))
        check("Checkpoint write/read round-trip + resume set",
              len(back) == 1 and done == {"a"},
              f"written={written}")

    # --- 5. N2-v2 BM25 window selection: late relevant window wins ---
    q = "Does vitamin D reduce influenza risk?"
    filler = ("The study was conducted at a university hospital. "
              "Funding was provided by a research council. "
              "The authors declare no competing interests. "
              "Participants were recruited over twelve months. "
              "Ethical approval was granted by the review board. "
              "Data were collected using standardised forms. "
              "Statistical analysis used standard software. "
              "The trial protocol was registered in advance.")
    results_sentence = ("Results showed vitamin D significantly reduced "
                        "influenza risk in the treatment group.")
    doc = filler + " " + results_sentence
    sel, n_cand, stats = select_windows_for_source(doc, q, 2)
    sel_texts = [t for _, t in sel]
    check("BM25 selects the late Results window over early filler",
          any("vitamin D significantly reduced influenza risk" in t
              for t in sel_texts),
          f"selected={sel_texts}")
    check("BM25 ranks ~all windows of a long doc (candidates >> selected)",
          n_cand > 10 and len(sel) == 2,
          f"n_cand={n_cand} n_sel={len(sel)}")
    check("Selected windows keep document order",
          [i for i, _ in sel] == sorted(i for i, _ in sel),
          f"idx={[i for i, _ in sel]}")
    # BM25 beats distinct-overlap ties: same distinct overlap, higher
    # term frequency of a rare question term must rank higher.
    ranked, method = rank_windows(
        "Does zinc reduce cold duration?",
        [(0, "zinc zinc zinc"), (1, "zinc supplements")])
    check("BM25 outranks equal-overlap window with higher rare-term TF",
          ranked[0][0] == 0 and method == "bm25",
          f"ranked={ranked}")
    # No label is used: ranking is a pure function of (question,
    # windows) — deterministic, and its signature takes no gold/label.
    import inspect
    sig = inspect.signature(bm25_rank_windows)
    check("BM25 ranking takes no label/gold argument",
          "label" not in sig.parameters and "gold" not in sig.parameters,
          f"params={list(sig.parameters)}")
    sent_windows = [(i, t) for i, t in enumerate(n1.split_sentences(doc))]
    ranked2, _ = rank_windows(q, sent_windows)
    ranked3, _ = rank_windows(q, sent_windows)
    check("BM25 ranking is deterministic on identical inputs",
          ranked2 == ranked3)
    # Macro-F1 + paired drop helpers on synthetic profiles.
    synth_profiles = []
    for cond, v in (("S", "S"), ("S", "S"), ("C", "C"), ("X", "X"),
                    ("X", "S")):
        synth_profiles.append({"split": "dev", "condition": cond, "V": v})
    mf1 = dev_macro_f1_x_vs_sc(synth_profiles)
    check("Macro-F1 X-vs-S/C computes (synthetic)",
          mf1["n_items"] == 5 and mf1["n_gold_x"] == 2
          and 0.0 <= mf1["macro_f1"] <= 1.0,
          f"macro_f1={mf1}")
    frac, drop, n_pairs = paired_sx_drop(
        {"s1": 0.8, "x1": 0.2, "s2": 0.3, "x2": 0.6},
        [{"item_id": "s1", "cluster_id": "c1", "proposed_answer": "yes",
          "condition": "S"},
         {"item_id": "x1", "cluster_id": "c1", "proposed_answer": "yes",
          "condition": "X"},
         {"item_id": "s2", "cluster_id": "c2", "proposed_answer": "no",
          "condition": "S"},
         {"item_id": "x2", "cluster_id": "c2", "proposed_answer": "no",
          "condition": "X"}])
    check("Paired S->X drop computes (synthetic)",
          n_pairs == 2 and abs(frac - 0.5) < 1e-9
          and abs(drop - 0.15) < 1e-9,
          f"frac={frac} drop={drop} n={n_pairs}")

    # --- 6. N2-v3: <8-word fragment filter + scorer-C wiring ---
    text = ("Selenium for preventing cancer. "
            "Selenium is a trace element that the body needs in small "
            "amounts for normal functioning and health maintenance over "
            "many years of life. "
            "Some studies suggest selenium may lower cancer risk in some "
            "populations with low baseline selenium status and intake.")
    sel3, n_cand3, stats3 = select_windows_for_source(
        text, "Does selenium help prevent cancer?", 16)
    texts3 = [t for _, t in sel3]
    check("fragment filter drops 4-word title-only window",
          not any(t.strip() == "Selenium for preventing cancer."
                  for t in texts3) and stats3["n_dropped"] >= 1,
          f"n_dropped={stats3['n_dropped']} n_cand={n_cand3}")
    check("fragment filter keeps original candidate indices",
          all(idx >= 0 for idx, _ in sel3) and len(sel3) > 0)
    check("fragment filter reports pre-filter candidate count",
          stats3["n_candidate"] == n_cand3 and n_cand3 > len(sel3),
          f"n_candidate={stats3['n_candidate']} n_cand={n_cand3}")
    check("scorer C is locked (SCORER_ID == 'C')",
          SCORER_ID == "C" and MIN_WORDS_PER_WINDOW == 8,
          f"SCORER_ID={SCORER_ID} MIN_WORDS={MIN_WORDS_PER_WINDOW}")
    # Regression (N2a V8 crash): the prior-subtraction lookup must
    # index the label dict via _LABEL_KEYS, never by hardcoded
    # 'Yes'/'No'/'Unclear' — n1's cand dict is keyed by the STRIPPED
    # forms, and the hardcoded no-space-capitals form raised
    # KeyError: 'Yes' on scorer B's first item.
    src = Path(__file__).read_text()
    _start = src.index("def score_qwen_prior")
    _end = src.index("# ---", _start)
    _body = src[_start:_end]
    check("score_qwen_prior indexes labels via _LABEL_KEYS only",
          not re.search(r'\b(lp|prior)\["(Yes|No|Unclear)"\]', _body)
          and "for k in _LABEL_KEYS" in _body,
          "hardcoded label lookup still present")
    check("_LABEL_KEYS are n1 cand keys (stripped leading-space labels)",
          list(_LABEL_KEYS) == [w.strip() for w in
                                (" yes", " no", " unclear")],
          str(_LABEL_KEYS))
    _siw = src[src.index("def score_item_windows"):
               src.index("# ---", src.index("def score_item_windows"))]
    check("score_item_windows uses the prior-subtraction scorer",
          "score_qwen_prior(qwen" in _siw
          and "n1.score_qwen" not in _siw,
          "window scoring still calls the plain scorer")
    _tc = src[src.index("\n    def _timing_check(max_w):"):
              src.index("qwen_sec_per_item, extrapolated_n2",
                        src.index("\n    def _timing_check(max_w):"))]
    check("timing check measures the real (prior-subtraction) path",
          "score_qwen_prior(qwen" in _tc,
          "timing check still calls the plain scorer")

    print(f"[N2 selftest] {'ALL PASS' if not failures else str(failures)} "
          f"({len(failures)} failures).")
    return 1 if failures else 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="MedRisk-Verify N2-v3: full stance inference with "
                    "locked scorer C (Qwen2.5-1.5B + empty-context prior "
                    "subtraction), <8-word fragment filter, BM25 top-16; "
                    "dev grid freeze & profile cache (Kaggle T4 1x, FP16, "
                    "<= 22 GPU-device-hours; HC MEI all splits).")
    parser.add_argument("--out_dir", default="/kaggle/working/n2_out",
                        help="Working output directory.")
    parser.add_argument("--auto_push", action="store_true",
                        help="Update CHECKPOINT.md, push manifests to "
                             "GitHub, upload parquets to Release "
                             "n2-profile-cache and send a Telegram summary.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Do not load models or push; write a "
                             "models_not_run manifest under out_dir only.")
    parser.add_argument("--device", default="cuda:0",
                        help="Torch device for model scoring (default cuda:0).")
    parser.add_argument("--max_windows", type=int,
                        default=MAX_WINDOWS_PER_SOURCE,
                        help="Max windows per source (default 16; "
                             "auto-capped to 10 if extrapolated N2 > 22h).")
    parser.add_argument("--selftest", action="store_true",
                        help="Run synthetic unit tests (no GPU, no "
                             "network) and exit.")
    args, _unknown = parser.parse_known_args(argv)
    if args.selftest:
        return run_selftest()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    window_path = out_dir / "hc_window_scores.parquet"
    profiles_path = out_dir / "hc_item_profiles.parquet"
    raw_dir = out_dir.parent / "data" / "raw"
    print(f"[N2] {utcnow()} — MedRisk-Verify N2 starting (seed {SEED}, "
          f"max_windows={args.max_windows}, device={args.device}).")
    print(f"[N2] out_dir={out_dir} raw_dir={raw_dir}")

    run_start = time.perf_counter()
    notes = []
    warnings = []
    max_windows = args.max_windows

    def write_json(name, payload, to_repo=True):
        """Write a JSON manifest under out_dir (always) and, for real
        runs only, under out_dir/manifests/ and REPO_ROOT/manifests/.
        Dry-run artefacts never reach the repo tree (a stale local
        manifest must never be pushed over the Kaggle-updated one)."""
        payload = dict(payload)
        payload["generated_at_utc"] = utcnow()
        for target in (out_dir / name, out_dir / "manifests" / name):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload, indent=2, default=str),
                              encoding="utf-8")
        if to_repo and not args.dry_run:
            dest = REPO_ROOT / "manifests" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(payload, indent=2, default=str),
                            encoding="utf-8")
        return payload

    def _fail(status_msg, error_text, extra=None):
        """Write FAILED summary + frozen-config stub (out_dir only when
        dry-run), push/notify if --auto_push, return exit code 1.
        In --dry_run, missing local data is expected (bootstrap is
        skipped): report models_not_run instead and exit 0 — never a
        fake FAILED/PASS, never a misleading manifest."""
        if args.dry_run:
            summary = {
                "step": "N2",
                "stage": "N2-v3",
                "script": "scripts/02_stance_and_profile_cache.py",
                "repo": "yeatasim-cse9/medrisk-verify",
                "proposal_lock": "proposal/MedRisk_Verify_Final_Proposal.tex "
                                 "(revised proposal, 7 Dec 2026)",
                "seed": SEED,
                "status": "models_not_run",
                "reason": f"dry_run: {error_text}",
                "notes": notes, "warnings": warnings,
                "gpu_hours_used": 0.0,
                "wall_hours": (time.perf_counter() - run_start) / 3600.0,
            }
            if extra:
                summary.update(extra)
            write_json("n2_summary.json", summary)
            print(f"[N2] dry_run: {error_text} — models_not_run, exit 0.",
                  file=sys.stderr)
            return 0
        summary = {
            "step": "N2",
            "stage": "N2-v3",
            "script": "scripts/02_stance_and_profile_cache.py",
            "repo": "yeatasim-cse9/medrisk-verify",
            "proposal_lock": "proposal/MedRisk_Verify_Final_Proposal.tex "
                             "(revised proposal, 7 Dec 2026)",
            "seed": SEED,
            "status": "FAILED",
            "error": error_text,
            "notes": notes, "warnings": warnings,
            "gpu_hours_used": 0.0,
            "wall_hours": (time.perf_counter() - run_start) / 3600.0,
        }
        if extra:
            summary.update(extra)
        write_json("n2_summary.json", summary)
        print(f"[N2] FAILED: {error_text}", file=sys.stderr)
        if args.auto_push and not args.dry_run:
            do_auto_push("FAILED", status_msg, 0.0, summary)
        return 1

    # ---- Live N0/N1 manifests (reference counts only) ----
    n0_manifest, n0_src = n1._load_n0_manifest()
    if n0_manifest is not None:
        notes.append(f"N0 manifest read from {n0_src}.")
    n1_manifest = n1._read_json(REPO_ROOT / "manifests" / "n1_pilot.json")
    if n1_manifest is None:
        n1_manifest = n1._fetch_remote_json(
            f"{GITHUB_RAW_BASE}/manifests/n1_pilot.json")
    if n1_manifest is not None:
        notes.append("N1 manifest read (extrapolated "
                     f"{n1_manifest.get('extrapolated_gpu_device_hours')}h "
                     f"PASS; truncation "
                     f"{n1_manifest.get('window_truncation_rate_pct')}%).")

    # ---- Bootstrap raw data (fresh-notebook fix, as in N1) ----
    bootstrap = n1.bootstrap_raw_data(raw_dir, notes, warnings,
                                      dry_run=args.dry_run)

    # ---- Load HealthContradict records + stance text + splits ----
    hc_records, load_notes = n0.load_healthcontradict_records(raw_dir, {})
    notes.extend(load_notes)
    if hc_records is None:
        return _fail("No HC records", "HealthContradict rows not loaded "
                     "after bootstrap; see notes/bootstrap.")
    stance_data, stance_notes = load_stance_text_map(raw_dir)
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
    notes.append(f"HC splits: {splits['n_components']} components; "
                 f"dev={splits['splits']['n_components']['dev']}, "
                 f"cal={splits['splits']['n_components']['cal']}, "
                 f"test={splits['splits']['n_components']['test']}; "
                 f"overlap={splits['overlap']}.")
    # Cross-check against N0's own MEI builder (counts must agree).
    try:
        stance_parsed = n0.parse_stance_csv(
            Path(stance_data["path"])) if stance_data.get("path") else None
        mei_check = n0.build_mei(hc_records, {}, stance_parsed,
                                 contradict_rows)
        notes.append(f"N0 build_mei cross-check: status="
                     f"{mei_check.get('status')}, n_questions="
                     f"{mei_check.get('n_questions')}, canonical="
                     f"{mei_check.get('n_canonical_items')}, X2="
                     f"{mei_check.get('n_x2_items')}, duplicates="
                     f"{mei_check.get('n_duplicate_controls')}, matched="
                     f"{mei_check.get('n_rows_matched')}.")
        mei_check_counts = {
            "n_questions": mei_check.get("n_questions"),
            "n_canonical_items": mei_check.get("n_canonical_items"),
            "n_x2_items": mei_check.get("n_x2_items"),
            "n_duplicate_controls": mei_check.get("n_duplicate_controls"),
        }
    except Exception as exc:
        mei_check_counts = None
        notes.append(f"N0 build_mei cross-check failed (logged, "
                     f"continuing): {exc}")

    # ---- Build MEI items + HARD EVIDENCE-JOIN ASSERTION ----
    items, mei_report, mei_error = build_mei_items(
        hc_records, stance_data, contradict_rows, splits)
    notes.append(f"MEI items: {mei_report['n_questions']} questions, "
                 f"{mei_report['n_canonical_items']} canonical, "
                 f"{mei_report['n_x2_items']} X2, "
                 f"{mei_report['n_duplicate_items']} duplicates, "
                 f"{mei_report['n_items_total']} total; link="
                 f"{mei_report['link_method']}; rows matched="
                 f"{mei_report['rows_matched']}, unmatched="
                 f"{mei_report['rows_unmatched']}; text fallback="
                 f"{mei_report['text_fallback_count']}; "
                 f"hc_empty_non_i0_count="
                 f"{mei_report['hc_empty_non_i0_count']}.")
    if mei_check_counts is not None:
        agree = (mei_check_counts["n_questions"] == mei_report["n_questions"]
                 and mei_check_counts["n_canonical_items"] == mei_report["n_canonical_items"]
                 and mei_check_counts["n_x2_items"] == mei_report["n_x2_items"]
                 and mei_check_counts["n_duplicate_controls"] == mei_report["n_duplicate_items"])
        notes.append(f"MEI cross-check vs N0 build_mei: "
                     f"{'AGREE' if agree else 'MISMATCH — see counts'}; "
                     f"N2={mei_report['n_questions']}/"
                     f"{mei_report['n_canonical_items']}/"
                     f"{mei_report['n_x2_items']}/"
                     f"{mei_report['n_duplicate_items']}, N0="
                     f"{mei_check_counts}.")
        if not agree:
            warnings.append("MEI item counts disagree with N0 build_mei; "
                            "see notes for both counts.")
    if mei_error is not None:
        return _fail("MEI build failed", mei_error,
                     {"mei_report": mei_report})

    # ---- HealthFC splits (Gate 5 evidence; abort loudly if missing) ----
    healthfc_info, healthfc_error = build_healthfc_splits(raw_dir)
    notes.extend(healthfc_info.get("notes", []))
    if healthfc_error is not None:
        return _fail("HealthFC splits failed", healthfc_error,
                     {"mei_report": mei_report,
                      "healthfc": healthfc_info})

    # ---- No-GPU / dry-run path: never fake timings ----
    torch_ok = False
    cuda_ok = False
    try:
        import torch

        torch_ok = True
        cuda_ok = bool(torch.cuda.is_available())
    except Exception as exc:
        warnings.append(f"torch import failed: {type(exc).__name__}: {exc}")
    if args.dry_run or not torch_ok or not cuda_ok:
        reason = ("dry_run requested" if args.dry_run else
                  ("torch unavailable" if not torch_ok else
                   "CUDA unavailable (no GPU in this environment)"))
        print(f"[N2] {reason}; writing models_not_run manifest, exit 0.")
        summary = {
            "step": "N2",
            "stage": "N2-v3",
            "script": "scripts/02_stance_and_profile_cache.py",
            "repo": "yeatasim-cse9/medrisk-verify",
            "proposal_lock": "proposal/MedRisk_Verify_Final_Proposal.tex "
                             "(revised proposal, 7 Dec 2026)",
            "seed": SEED,
            "status": "models_not_run",
            "reason": reason,
            "mei_report": mei_report,
            "healthfc": healthfc_info,
            "bootstrap": bootstrap,
            "notes": notes, "warnings": warnings,
            "gpu_hours_used": 0.0,
            "wall_hours": (time.perf_counter() - run_start) / 3600.0,
        }
        write_json("n2_summary.json", summary)
        return 0

    # ---- GPU run: load Qwen (FP16) ----
    import torch

    device = args.device
    gpu_start = time.perf_counter()
    errors = {}
    qwen = n1.load_qwen(device, errors)
    if qwen is None:
        return _fail("Qwen load failed",
                     f"Qwen2.5-1.5B-Instruct failed to load: "
                     f"{errors.get('qwen')}",
                     {"mei_report": mei_report, "healthfc": healthfc_info})
    print("[N2] Qwen2.5-1.5B-Instruct loaded (FP16).")

    # ---- REAL QWEN TIMING CHECK (first 20 non-empty HC MEI items) ----
    timing_items = [it for it in sorted(items, key=lambda x: x["item_id"])
                    if it["condition"] != "I0" and it["sources"]][:TIMING_CHECK_ITEMS]
    if len(timing_items) < TIMING_CHECK_ITEMS:
        return _fail("Timing check impossible",
                     f"Only {len(timing_items)} non-empty MEI items for "
                     f"the Qwen timing check (need {TIMING_CHECK_ITEMS}).",
                     {"mei_report": mei_report, "healthfc": healthfc_info})

    def _timing_check(max_w):
        """Score the first 20 real non-empty items with the N2-v3
        scorer (Qwen + empty-context prior subtraction — the REAL
        scoring path, including the one extra empty-context forward
        per item); return (sec_per_item, extrapolated_n2_hours)."""
        t0 = time.perf_counter()
        n_windows = 0
        for it in timing_items:
            scored, _, _ = windows_for_item(it, max_w)
            n_windows += len(scored)
            if scored:
                score_qwen_prior(qwen, it["question"],
                                 [w for _, w, _, _, _ in scored], device)
        secs = time.perf_counter() - t0
        sec_per_item = secs / len(timing_items)
        extrapolated = (sec_per_item * len(items) / 3600.0
                        * EXTRAPOLATION_FACTOR)
        return sec_per_item, extrapolated, n_windows

    qwen_sec_per_item, extrapolated_n2, timing_windows = _timing_check(max_windows)
    print(f"[N2] Qwen timing check: {qwen_sec_per_item:.4f} s/item over "
          f"{len(timing_items)} items ({timing_windows} windows); "
          f"extrapolated N2 = {extrapolated_n2:.2f} GPU-hours "
          f"(cap {N2_GPU_HOUR_CAP}).")
    timing_adjustment = None
    if qwen_sec_per_item <= QWEN_MIN_SEC_PER_ITEM:
        return _fail("Qwen timing gate failed",
                     f"qwen_sec_per_item = {qwen_sec_per_item:.6f}s "
                     f"<= {QWEN_MIN_SEC_PER_ITEM}s — Qwen scored in "
                     f"microseconds, i.e. it did NOT score real evidence "
                     f"(the N1 silent bug). Aborting.",
                     {"mei_report": mei_report, "healthfc": healthfc_info,
                      "qwen_sec_per_item": qwen_sec_per_item,
                      "extrapolated_n2_gpu_hours": extrapolated_n2})
    if extrapolated_n2 > N2_GPU_HOUR_CAP:
        timing_adjustment = (f"Extrapolated N2 {extrapolated_n2:.2f}h > "
                             f"cap {N2_GPU_HOUR_CAP}h at max_windows="
                             f"{max_windows}; auto-capping to "
                             f"{MAX_WINDOWS_CAPPED} and re-measuring.")
        print(f"[N2] {timing_adjustment}")
        warnings.append(timing_adjustment)
        max_windows = MAX_WINDOWS_CAPPED
        qwen_sec_per_item, extrapolated_n2, timing_windows = _timing_check(max_windows)
        print(f"[N2] Qwen timing re-check at max_windows={max_windows}: "
              f"{qwen_sec_per_item:.4f} s/item; extrapolated N2 = "
              f"{extrapolated_n2:.2f} GPU-hours.")
        if qwen_sec_per_item <= QWEN_MIN_SEC_PER_ITEM:
            return _fail("Qwen timing gate failed (re-check)",
                         f"qwen_sec_per_item = {qwen_sec_per_item:.6f}s "
                         f"after capping — Qwen did not score real evidence.",
                         {"mei_report": mei_report,
                          "healthfc": healthfc_info,
                          "qwen_sec_per_item": qwen_sec_per_item,
                          "extrapolated_n2_gpu_hours": extrapolated_n2})
        if extrapolated_n2 > N2_GPU_HOUR_CAP:
            return _fail("N2 over GPU cap",
                         f"Extrapolated N2 {extrapolated_n2:.2f}h still > "
                         f"cap {N2_GPU_HOUR_CAP}h at max_windows="
                         f"{max_windows}. Aborting rather than silently "
                         f"exceeding the budget.",
                         {"mei_report": mei_report,
                          "healthfc": healthfc_info,
                          "qwen_sec_per_item": qwen_sec_per_item,
                          "extrapolated_n2_gpu_hours": extrapolated_n2,
                          "timing_adjustment": timing_adjustment})

    # ---- FULL SCORING with checkpoint/resume ----
    existing_rows, completed_ids = read_window_parquet(window_path)
    if completed_ids:
        print(f"[N2] Resuming: {len(completed_ids)} items already scored "
              f"({len(existing_rows)} window rows) from {window_path}.")
        notes.append(f"Resume: {len(completed_ids)} items, "
                     f"{len(existing_rows)} window rows from checkpoint.")
    all_rows = list(existing_rows)
    windows_by_item = {}
    for r in all_rows:
        windows_by_item.setdefault(str(r["item_id"]), []).append(r)
    n_candidate_windows = 0
    n_scored_windows = len(all_rows)
    qwen_seconds = 0.0
    qwen_items_scored = 0
    failed_items = []
    scored_count = 0
    # N2-v2 window-selection totals (only items scored in THIS run;
    # resumed items were selected in the run that checkpointed them).
    sel_totals = {"method": "bm25", "n_ranked": 0, "n_candidate": 0,
                  "n_dropped": 0, "n_selected": 0,
                  "score_selected_sum": 0.0, "score_all_sum": 0.0,
                  "n_sources": 0, "n_items": 0}
    n_resumed = 0
    prior_masses = []  # mean 3-label mass per scored item (N2-v3)
    items_sorted = sorted(items, key=lambda x: x["item_id"])
    for it in items_sorted:
        if it["item_id"] in completed_ids:
            n_resumed += 1
            continue
        if it["condition"] == "I0":
            # Empty context by design: no windows, no Qwen calls.
            completed_ids.add(it["item_id"])
            windows_by_item.setdefault(it["item_id"], [])
            scored_count += 1
            continue
        try:
            scored, n_cand, sel_stats = windows_for_item(it, max_windows)
            n_candidate_windows += n_cand
            n_scored_windows += len(scored)
            rows, secs, _prior, mass = score_item_windows(
                qwen, it, scored, device)
            qwen_seconds += secs
            qwen_items_scored += 1
            prior_masses.append(mass)
            sel_totals["n_ranked"] += sel_stats["n_ranked"]
            sel_totals["n_candidate"] += sel_stats["n_candidate"]
            sel_totals["n_dropped"] += sel_stats["n_dropped"]
            sel_totals["n_selected"] += sel_stats["n_selected"]
            sel_totals["score_selected_sum"] += sel_stats["score_selected_sum"]
            sel_totals["score_all_sum"] += sel_stats["score_all_sum"]
            sel_totals["n_sources"] += sel_stats["n_sources"]
            sel_totals["n_items"] += 1
            if sel_stats["method"] != "bm25":
                sel_totals["method"] = sel_stats["method"]
        except Exception as exc:
            failed_items.append(it["item_id"])
            print(f"[N2] scoring failed for {it['item_id']}: {exc}",
                  file=sys.stderr)
            warnings.append(f"Scoring failed for {it['item_id']}: "
                            f"{type(exc).__name__}: {exc}")
            continue
        all_rows.extend(rows)
        windows_by_item[it["item_id"]] = rows
        completed_ids.add(it["item_id"])
        scored_count += 1
        if scored_count % CHECKPOINT_EVERY == 0:
            written = write_window_parquet(all_rows, window_path)
            print(f"[N2] Checkpoint {scored_count}/{len(items_sorted)} "
                  f"items -> {written}")
    written_cache = write_window_parquet(all_rows, window_path)
    print(f"[N2] Window cache written: {len(all_rows)} rows -> {written_cache}")
    if failed_items:
        return _fail("Scoring failures",
                     f"{len(failed_items)} items failed Qwen scoring "
                     f"(first: {failed_items[:3]}); see warnings. "
                     f"Completed items are checkpointed and resume on "
                     f"re-run.",
                     {"mei_report": mei_report, "healthfc": healthfc_info,
                      "failed_items": failed_items,
                      "n_window_rows": len(all_rows)})
    truncation_rate = (100.0 * (n_candidate_windows - n_scored_windows)
                       / n_candidate_windows) if n_candidate_windows else 0.0
    notes.append("N2-v3: scorer C (Qwen2.5-1.5B + empty-context prior "
                 "subtraction, locked from the N2a V9 ablation); windows "
                 "selected by BM25 top-16 per source in document order "
                 "after the <8-word fragment filter (not first-16 by "
                 "token overlap).")
    print(f"[N2] Windows (BM25 top-{max_windows}/source, <8-word filter): "
          f"{n_scored_windows} scored of "
          f"{n_candidate_windows} candidates; "
          f"{sel_totals['n_dropped']} fragments dropped; truncation "
          f"{truncation_rate:.2f}% (N1 was 53.8% at 6 windows; N2 was "
          f"91.27% at first-16). Raw truncation stays high by "
          f"construction (~350 candidates/item vs a 16/source cap) — "
          f"the N2-v2 fix changes WHICH windows are scored, judged by "
          f"mean_q(S) vs mean_q(X), the paired objective and Macro-F1.")
    gpu_hours_scoring = (time.perf_counter() - gpu_start) / 3600.0

    # ---- STRICT DEV-ONLY GRID & FREEZE (cal/test never used here) ----
    dev_items = [it for it in items_sorted if it["split"] == "dev"]
    dev_canonical = [it for it in dev_items
                     if it["condition"] in ("S", "C", "X", "I0")]
    cal_test_never_used = (
        "Grid search and comparator selection used ONLY DEV-split items "
        f"(n={len(dev_canonical)} canonical DEV items from "
        f"{len({it['cluster_id'] for it in dev_canonical})} DEV clusters). "
        "Cal/test items were scored for the window cache but NEVER loaded "
        "for any selection decision: no cal/test item_id, score, or gold "
        "label entered run_dev_grid or comparator_scores.")
    print(f"[N2] {cal_test_never_used}")
    winner, grid_results = run_dev_grid(dev_canonical, windows_by_item)
    print(f"[N2] Grid winner: beta={winner['beta']} gamma={winner['gamma']} "
          f"tau_0={winner['tau_0']} tau_x={winner['tau_x']} "
          f"eta={winner['eta']} zeta={winner['zeta']} objective="
          f"{winner['objective']:.4f} (brier={winner['brier']:.4f}, "
          f"hinge={winner['hinge']:.4f}) over {len(grid_results)} combos.")
    frozen = {"beta": winner["beta"], "gamma": winner["gamma"],
              "tau_0": winner["tau_0"], "tau_x": winner["tau_x"],
              "eta": winner["eta"], "zeta": winner["zeta"],
              "max_windows_per_source": max_windows,
              "window_tokens": [WINDOW_MIN_TOKENS, WINDOW_MAX_TOKENS],
              "seed": SEED}

    # ---- Comparators (DEV only; joint-context needs Qwen, still loaded) --
    comp = comparator_scores(dev_canonical, windows_by_item, frozen)
    # Joint-context (c): one Qwen pass per DEV canonical item on the
    # concatenated evidence truncated to 512 tokens. N2-v2: the
    # evidence is the SAME BM25-selected windows, in document order
    # (recomputed deterministically — CPU only, no Qwen call — so
    # resumed items work too), NOT the full passage truncated to its
    # first 512 tokens, which was intro-only in N2.
    joint_q = {}
    joint_errors = []
    for it in dev_canonical:
        joint_scored, _, _ = windows_for_item(it, max_windows)
        evidence = " ".join(w for _, w, _, _, _ in joint_scored)
        try:
            p_yes, p_no, p_unc = score_joint_qwen(qwen, it["question"],
                                                  evidence, device)
            probs = {"yes": p_yes, "no": p_no, "unclear": p_unc}
            v_joint = max(probs, key=probs.get)
            if list(probs.values()).count(probs[v_joint]) > 1:
                v_joint = "unclear"  # tie abstains as I
            joint_q[it["item_id"]] = (p_yes if v_joint == "yes" else 0.0)
        except Exception as exc:
            joint_errors.append(it["item_id"])
            print(f"[N2] joint-context scoring failed for {it['item_id']}: "
                  f"{exc}", file=sys.stderr)
    if joint_errors:
        warnings.append(f"Joint-context scoring failed for "
                        f"{len(joint_errors)} DEV items; comparator (c) "
                        f"computed on the remaining "
                        f"{len(joint_q)} items only.")
    if joint_q:
        obj, brier, hinge, n_items, n_pairs = paired_objective(
            joint_q, [it for it in dev_canonical
                      if it["item_id"] in joint_q])
        comp["joint_context"] = {"objective": obj, "brier": brier,
                                 "hinge": hinge, "complexity": 2,
                                 "n_items": n_items, "n_pairs": n_pairs,
                                 "q_by_id": joint_q}
    else:
        comp["joint_context"] = {"objective": None, "brier": None,
                                 "hinge": None, "complexity": 2,
                                 "n_items": 0, "n_pairs": 0, "q_by_id": {}}
        warnings.append("Joint-context comparator could not be scored "
                        "(Qwen joint pass failed for all DEV items).")
    ranked = sorted(
        ((name, c) for name, c in comp.items()
         if c["objective"] is not None),
        key=lambda kv: (kv[1]["objective"], kv[1]["complexity"], kv[0]))
    strongest = ranked[0][0] if ranked else None
    print(f"[N2] Comparators (DEV paired objective): "
          + "; ".join(f"{name}={c['objective']:.4f}" if c["objective"] is not None
                      else f"{name}=n/a" for name, c in comp.items())
          + f". Strongest: {strongest}.")
    gpu_hours_used = (time.perf_counter() - gpu_start) / 3600.0

    # ---- Item profiles with the FROZEN config (all splits) ----
    profiles = []
    w_below_1_dev = 0
    w_total_dev = 0
    for it in items_sorted:
        rows = windows_by_item.get(it["item_id"], [])
        a, b, d = item_aggregates(rows, frozen["beta"], frozen["gamma"])
        h, k, s, q, v = profile_q(a, b, d, frozen["tau_0"],
                                  frozen["tau_x"], frozen["eta"],
                                  frozen["zeta"])
        q_simple = a * (1.0 - b)
        q_hard = a if v == "S" else 0.0
        q_joint = comp.get("joint_context", {}).get("q_by_id", {}).get(
            it["item_id"]) if it["split"] == "dev" else None
        if it["split"] == "dev":
            for r in rows:
                w = qualifier_weight_from_fractions(
                    r["m_u"], r["v_u"], frozen["beta"], frozen["gamma"])
                w_total_dev += 1
                if w < 1.0:
                    w_below_1_dev += 1
        profiles.append({
            "item_id": it["item_id"], "cluster_id": it["cluster_id"],
            "split": it["split"], "condition": it["condition"],
            "proposed_answer": it["proposed_answer"],
            "group": it["group"], "gold_brier_y": it["gold_brier_y"],
            "n_sources": len(it["sources"]),
            "n_unique_sources": len({s["doc_id"] for s in it["sources"]}),
            "n_windows_scored": len(rows),
            "a": round(a, 6), "b": round(b, 6), "h": round(h, 6),
            "k": round(k, 6), "D": round(d, 6), "s": round(s, 6),
            "q": round(q, 6), "V": v,
            "q_simple": round(q_simple, 6), "q_hard_gate": round(q_hard, 6),
            "q_joint": (round(q_joint, 6) if q_joint is not None else None),
        })
    written_profiles = write_profiles_parquet(profiles, profiles_path)
    print(f"[N2] Item profiles written: {len(profiles)} rows -> "
          f"{written_profiles}")

    # ---- Prevalence audits (frozen params, DEV only) ----
    dev_x2 = [it for it in dev_items if it["condition"] == "X2"]
    d_gt = 0
    for it in dev_x2:
        rows = windows_by_item.get(it["item_id"], [])
        _, _, d = item_aggregates(rows, frozen["beta"], frozen["gamma"])
        if d > 0.1:
            d_gt += 1
    prevalence = {
        "fraction_dev_items_w_lt_1": (w_below_1_dev / w_total_dev
                                      if w_total_dev else None),
        "n_dev_windows_w_lt_1": w_below_1_dev,
        "n_dev_windows": w_total_dev,
        "fraction_dev_x2_D_gt_0.1": (d_gt / len(dev_x2) if dev_x2 else None),
        "n_dev_x2": len(dev_x2),
        "n_dev_x2_D_gt_0.1": d_gt,
        "qualifier_claim": ("diagnostic only" if
                            (w_below_1_dev / w_total_dev if w_total_dev else 0) < 0.20
                            else "retained (dev w<1 fraction >= 20%)"),
        "D_claim": ("diagnostic only" if
                    (d_gt / len(dev_x2) if dev_x2 else 0) < 0.20
                    else "retained (dev X2 D>0.1 fraction >= 20%)"),
    }
    # Dev metrics for the frozen config.
    dev_q = {p["item_id"]: p["q"] for p in profiles
             if p["split"] == "dev" and p["condition"] in ("S", "C", "X", "I0")}
    obj, brier, hinge, n_items, n_pairs = paired_objective(dev_q, dev_canonical)
    mean_q_by_condition = {}
    for cond in ("S", "C", "X", "I0"):
        vals = [p["q"] for p in profiles
                if p["split"] == "dev" and p["condition"] == cond]
        mean_q_by_condition[cond] = (sum(vals) / len(vals) if vals else None)
    # N2-v2 dev diagnostics: paired S->X drop + X-vs-S/C Macro-F1.
    sx_frac, sx_mean_drop, sx_n = paired_sx_drop(dev_q, dev_canonical)
    macro_f1 = dev_macro_f1_x_vs_sc(profiles)
    print(f"[N2] Dev mean_q by condition: {mean_q_by_condition} "
          f"(N2 was S=0.539, X=0.646 — X > S). Paired S->X drop: "
          f"fraction q(X)<q(S)={sx_frac:.3f}, mean drop="
          f"{sx_mean_drop:.4f} over {sx_n} pairs. X-vs-S/C Macro-F1="
          f"{macro_f1['macro_f1']:.4f}.")

    # ---- Write manifests ----
    frozen_config = {
        "step": "N2",
        "stage": "N2-v3",
        "script": "scripts/02_stance_and_profile_cache.py",
        "repo": "yeatasim-cse9/medrisk-verify",
        "proposal_lock": "proposal/MedRisk_Verify_Final_Proposal.tex "
                         "(revised proposal, 7 Dec 2026)",
        "seed": SEED,
        "status": "DONE",
        "scorer": {
            "id": SCORER_ID,
            "name": SCORER_NAME,
            "model": MODEL_QWEN,
            "method": ("empty-context prior subtraction: corrected(y) = "
                       "log P(y | q, u) - log P(y | q, empty), softmaxed "
                       "over ' yes'/' no'/' unclear'"),
            "locked_from": ("N2a DEV-only ablation, "
                            "manifests/n2a_dev_scorer_ablation.json, V9, "
                            "8 Dec 2026 — winner C by highest Macro-F1 "
                            "(0.730; F1_x 0.774; A DeBERTa 0.661; "
                            "B Qwen-7B 0.635)"),
            "window_filter_min_words": MIN_WORDS_PER_WINDOW,
            "window_selection": "bm25_top16_document_order",
        },
        "frozen": frozen,
        "grid": {"winner": winner, "n_combos": len(grid_results),
                 "tie_break": ("lowest paired objective, then fewer "
                               "nonzero coefficients among (beta, gamma, "
                               "eta, zeta), then smaller coefficient sum, "
                               "then grid order"),
                 "objective_definition": ("binary Brier S vs non-S + "
                                          "equal-weight hinge max(0, 0.20 - "
                                          "q(S) + q(X)) over matched S->X "
                                          "pairs (same cluster_id + "
                                          "proposed_answer)")},
        "comparators": {name: {k: c[k] for k in
                               ("objective", "brier", "hinge", "complexity",
                                "n_items", "n_pairs")}
                        for name, c in comp.items()},
        "strongest_comparator": strongest,
        "dev_metrics": {"objective": obj, "brier": brier, "hinge": hinge,
                        "n_items": n_items, "n_pairs": n_pairs,
                        "mean_q_by_condition": mean_q_by_condition,
                        "macro_f1_x_vs_sc": macro_f1,
                        "paired_sx_drop": {
                            "fraction_qx_lt_qs": round(sx_frac, 6),
                            "mean_qs_minus_qx": round(sx_mean_drop, 6),
                            "n_pairs": sx_n}},
        "prevalence_audit": prevalence,
        "no_peeking_statement": cal_test_never_used,
        "splits_used_for_selection": ["dev"],
        "splits_never_loaded_for_selection": ["cal", "test"],
        "n_dev_canonical_items": len(dev_canonical),
        "qwen_timing": {"qwen_sec_per_item": qwen_sec_per_item,
                        "extrapolated_n2_gpu_hours": extrapolated_n2,
                        "timing_adjustment": timing_adjustment},
    }
    write_json("n2_dev_frozen_config.json", frozen_config)
    gates = {
        "gate1_no_empty_evidence": {
            "pass": mei_report["hc_empty_non_i0_count"] == 0
                    and qwen_sec_per_item > QWEN_MIN_SEC_PER_ITEM,
            "hc_empty_non_i0_count": mei_report["hc_empty_non_i0_count"],
            "qwen_sec_per_item": qwen_sec_per_item,
            "evidence_field": "n2_summary.hc_empty_non_i0_count == 0 "
                              "and qwen_sec_per_item > 0.01",
        },
        "gate2_low_truncation": {
            "pass": truncation_rate < 53.8,
            "window_truncation_rate_pct": round(truncation_rate, 2),
            "n1_truncation_rate_pct": 53.8,
            "evidence_field": "n2_summary.window_truncation_rate_pct",
        },
        "gate3_frozen_dev_config": {
            "pass": True,
            "file": "manifests/n2_dev_frozen_config.json",
            "no_peeking_statement": cal_test_never_used,
            "evidence_field": "n2_dev_frozen_config.no_peeking_statement",
        },
        "gate4_release_backup": {
            "pass": False,  # set True after the upload step below
            "tag": RELEASE_TAG,
            "assets": ["hc_window_scores.parquet",
                       "hc_item_profiles.parquet"],
            "evidence_field": "n2_summary.release_upload",
        },
        "gate5_healthfc_groups_logged": {
            "pass": healthfc_info.get("splits") is not None,
            "healthfc_group_counts": healthfc_info.get("group_counts"),
            "healthfc_group_counts_by_split": (
                healthfc_info.get("splits") or {}).get(
                    "group_counts_by_split"),
            "evidence_field": "n2_summary.healthfc.group_counts",
        },
    }
    summary = {
        "step": "N2",
        "stage": "N2-v3",
        "script": "scripts/02_stance_and_profile_cache.py",
        "repo": "yeatasim-cse9/medrisk-verify",
        "proposal_lock": "proposal/MedRisk_Verify_Final_Proposal.tex "
                         "(revised proposal, 7 Dec 2026)",
        "seed": SEED,
        "status": "DONE",
        "scorer": {
            "id": SCORER_ID,
            "name": SCORER_NAME,
            "model": MODEL_QWEN,
            "method": ("empty-context prior subtraction: corrected(y) = "
                       "log P(y | q, u) - log P(y | q, empty), softmaxed "
                       "over ' yes'/' no'/' unclear'"),
            "locked_from": ("N2a DEV-only ablation, "
                            "manifests/n2a_dev_scorer_ablation.json, V9, "
                            "8 Dec 2026 — winner C by highest Macro-F1 "
                            "(0.730; F1_x 0.774)"),
            "window_filter_min_words": MIN_WORDS_PER_WINDOW,
            "window_selection": "bm25_top16_document_order",
            "mean_label_mass": (
                round(sum(prior_masses) / len(prior_masses), 6)
                if prior_masses else None),
            "n_items_with_prior": len(prior_masses),
        },
        "gates": gates,
        "mei_report": mei_report,
        "mei_cross_check_n0": mei_check_counts,
        "healthfc": {k: healthfc_info[k] for k in
                     ("n_rows_total", "n_rows_english", "label_counts",
                      "columns", "question_column", "group_counts")
                     if k in healthfc_info},
        "healthfc_splits": healthfc_info.get("splits"),
        "qwen_sec_per_item": qwen_sec_per_item,
        "qwen_seconds_total": qwen_seconds,
        "qwen_items_scored": qwen_items_scored,
        "extrapolated_n2_gpu_hours": extrapolated_n2,
        "timing_adjustment": timing_adjustment,
        "max_windows_per_source": max_windows,
        "window_truncation_rate_pct": round(truncation_rate, 2),
        "n_candidate_windows": n_candidate_windows,
        "n_scored_windows": n_scored_windows,
        "mean_q_by_condition": mean_q_by_condition,
        "window_selection": {
            "method": sel_totals["method"],
            "bm25_k1": BM25_K1, "bm25_b": BM25_B,
            "fallback_method": "tfidf_cosine",
            "windows_ranked_total": sel_totals["n_ranked"],
            "windows_candidates_total": sel_totals["n_candidate"],
            "fragments_dropped_total": sel_totals["n_dropped"],
            "min_words_per_window": MIN_WORDS_PER_WINDOW,
            "windows_selected_total": sel_totals["n_selected"],
            "mean_bm25_selected": (
                round(sel_totals["score_selected_sum"]
                      / sel_totals["n_selected"], 6)
                if sel_totals["n_selected"] else 0.0),
            "mean_bm25_all_candidates": (
                round(sel_totals["score_all_sum"]
                      / sel_totals["n_ranked"], 6)
                if sel_totals["n_ranked"] else 0.0),
            "n_items_covered": sel_totals["n_items"],
            "n_items_resumed_without_selection_stats": n_resumed,
            "selection_order": ("document order (original candidate "
                                "position) after BM25 ranking, after the "
                                "<8-word fragment filter"),
            "note": ("N2-v3: scorer C (Qwen2.5-1.5B + empty-context prior "
                     "subtraction) + <8-word fragment filter. Raw "
                     "truncation stays high by construction (~350 "
                     "candidate windows per item vs a 16-per-source "
                     "cap). The fix changes WHICH windows are scored; "
                     "judge it by mean_q(S) vs mean_q(X), the paired "
                     "objective and Macro-F1, not by the raw truncation "
                     "fraction."),
        },
        "n_window_rows": len(all_rows),
        "n_profiles": len(profiles),
        "n_items_total": len(items),
        "window_cache": written_cache,
        "profiles_cache": written_profiles,
        "gpu_hours_used": gpu_hours_used,
        "gpu_hours_scoring": gpu_hours_scoring,
        "wall_hours": (time.perf_counter() - run_start) / 3600.0,
        "bootstrap": bootstrap,
        "prevalence_audit": prevalence,
        "frozen_summary": frozen,
        "notes": notes, "warnings": warnings,
    }
    metric = (f"N2-v3 scorer C (Qwen2.5-1.5B + prior subtraction): "
              f"Qwen sec/item: {qwen_sec_per_item:.3f}; truncation: "
              f"{truncation_rate:.1f}%; items: {len(items)}; windows: "
              f"{len(all_rows)}; extrapolated N2: {extrapolated_n2:.2f}h; "
              f"GPU hours: {gpu_hours_used:.2f}")
    write_json("n2_summary.json", summary)

    # ---- Checkpoint / push / release / Telegram (only --auto_push) ----
    release_result = {"tag": RELEASE_TAG, "assets": {}}
    if args.auto_push:
        do_auto_push("DONE", metric, gpu_hours_used, summary,
                     frozen_config, window_path, profiles_path,
                     release_result)
        # Gate 4 truth is only known after the upload attempt: rewrite
        # the summary with the real result and push again if it changed.
        gate4_pass = all(release_result["assets"].get(a, False)
                         for a in ("hc_window_scores.parquet",
                                   "hc_item_profiles.parquet"))
        if summary["gates"]["gate4_release_backup"]["pass"] != gate4_pass:
            summary["gates"]["gate4_release_backup"]["pass"] = gate4_pass
            summary["release_upload"] = release_result
            write_json("n2_summary.json", summary)
            try:
                import utils.automation as auto

                auto.git_push_outputs(
                    "N2: update n2_summary.json (release gate)",
                    ["manifests/n2_summary.json"])
            except Exception as exc:
                print(f"[N2] re-push of updated summary failed: {exc}",
                      file=sys.stderr)
    else:
        print("[N2] --auto_push not set; manifests written locally only.")
    print(f"[N2] {utcnow()} — N2-v3 finished (DONE). {metric}")
    return 0


def do_auto_push(status, metric, gpu_hours_used, summary, frozen_config=None,
                 window_path=None, profiles_path=None, release_result=None):
    """Checkpoint / push / release / Telegram (only --auto_push).
    Each step guarded separately; one failure never aborts the others.
    With frozen_config=None (failure path) the release upload and the
    frozen-config part of the Telegram text are skipped."""
    try:
        import utils.automation as auto

        try:
            ok = auto.update_checkpoint(
                "N2", status, gpu_hours_used, "manifests/n2_summary.json",
                metric, f"N2 {status}: {metric}")
            print(f"[N2] update_checkpoint: "
                  f"{'ok' if ok else 'FAILED (logged, continuing)'}")
        except Exception as exc:
            print(f"[N2] update_checkpoint failed (logged, continuing): "
                  f"{exc}", file=sys.stderr)
        try:
            ok = auto.git_push_outputs(
                "N2-v3: manifests/n2_summary.json, "
                "manifests/n2_dev_frozen_config.json",
                ["CHECKPOINT.md", "manifests/n2_summary.json",
                 "manifests/n2_dev_frozen_config.json"])
            print(f"[N2] git_push_outputs: "
                  f"{'ok' if ok else 'FAILED (logged, continuing)'}")
        except Exception as exc:
            print(f"[N2] git_push_outputs failed (logged, continuing): "
                  f"{exc}", file=sys.stderr)
        if window_path is not None and profiles_path is not None \
                and release_result is not None:
            for asset_path in (window_path, profiles_path):
                name = Path(asset_path).name
                try:
                    ok = auto.upload_release_asset(RELEASE_TAG, asset_path)
                    release_result["assets"][name] = bool(ok)
                    print(f"[N2] upload_release_asset {name}: "
                          f"{'ok' if ok else 'FAILED (logged, continuing)'}")
                except Exception as exc:
                    release_result["assets"][name] = False
                    print(f"[N2] upload_release_asset {name} failed (logged, "
                          f"continuing): {exc}", file=sys.stderr)
        try:
            extra = ""
            if frozen_config is not None:
                extra = (f" Frozen beta={frozen_config['frozen']['beta']} "
                         f"gamma={frozen_config['frozen']['gamma']} "
                         f"tau_0={frozen_config['frozen']['tau_0']} "
                         f"tau_x={frozen_config['frozen']['tau_x']} "
                         f"eta={frozen_config['frozen']['eta']} "
                         f"zeta={frozen_config['frozen']['zeta']}; strongest "
                         f"comparator={frozen_config['strongest_comparator']}; "
                         f"release {RELEASE_TAG}: {release_result['assets']}.")
            ok = auto.send_telegram(
                f"MedRisk-Verify N2-v3 {status}: {metric}.{extra}")
            print(f"[N2] send_telegram: "
                  f"{'ok' if ok else 'FAILED (logged, continuing)'}")
        except Exception as exc:
            print(f"[N2] send_telegram failed (logged, continuing): {exc}",
                  file=sys.stderr)
    except Exception as exc:
        print(f"[N2] auto_push import failed (logged, continuing): {exc}",
              file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
