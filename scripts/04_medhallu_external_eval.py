"""MedRisk-Verify N4: MedHallu external evaluation (E4).

Why this exists (proposal Section 7.2 & Table E4, Day 11-15 guide):
N2-v3 locked scorer C (Qwen2.5-1.5B-Instruct + empty-context prior
subtraction) with frozen config beta=0, gamma=0.25, tau_0=0.4,
tau_x=0.7, eta=0, zeta=1, and the inversion flipped on the full
HealthContradict cache (dev mean_q S=0.565 vs X=0.219, objective
0.152). But Qwen scored the evidence in N2/N2-v3, and MedHallu's
hallucinated answers were themselves generated with a Qwen-family
pipeline -- so a Qwen-only external eval would carry a
Qwen-generation confound. E4 therefore scores MedHallu on THREE
systems side by side, on the SAME 1,000 original answer pairs:

  (a) Qwen2.5-1.5B joint judge WITH empty-context prior subtraction
      (1,024-token cap, N4-specific judge prompt -- see below).
  (b) MiniCheck-Flan-T5-Large, response-level binary support (the
      NON-Qwen scorer the proposal requires for the confound control).
  (c) Frozen MedRisk-Verify profile, TWO views: (i) response-level
      grounding (knowledge windows BM25-ranked against the question,
      frozen profile_q) and (ii) sentence-decomposition aggregation
      (primary MRV score): per answer sentence, knowledge windows
      BM25-ranked against THAT sentence, frozen profile_q per
      sentence; item mrv_score = min_s q_s (weakest sentence),
      mrv_max_opposition = max_s b_s; zero sentences -> abstain.

Dataset (verified): Hugging Face "UTAustin-AIHealth/MedHallu",
MIT license, config "pqa_labeled": 1,000 high-quality samples
derived from PubMedQA pqa_labeled. Each row IS one source question
with BOTH a truthful (Ground Truth) and a hallucinated
(Hallucinated Answer) response -- so 1,000 pairs = 2,000 answer
items. Pairing is strictly by the row's source question (row index
as pair_id, plus a SHA-256 hash of the question text). pqa_artificial
(9,000) is NEVER loaded for the primary endpoint. No replacement
answers are generated; no sentence-level labels are fabricated.

Judge prompt (N4-specific, NOT the frozen Appendix-B stance prompt):
the frozen prompt scores a QUESTION against a passage; the N4 judge
scores a CANDIDATE ANSWER against knowledge, so it needs its own
prompt. The exact prompt text is recorded in the manifest.

Metrics (all three systems): Response AUPRC, AUROC, and Paired
Accuracy (fraction of the 1,000 questions where score(Truthful) >
score(Hallucinated)), each with a 2,000-resample paired cluster
bootstrap 95% CI grouped by source question. Abstained MRV items
are excluded from MRV metrics (exclusion count logged).

Outputs: e4_medhallu_scores.parquet (hashes only -- NO raw
question/knowledge/answer text), results/e4_medhallu.csv (one row
per system), results/n4_summary.json (manifest). With --auto_push:
parquet -> GitHub Release "n4-medhallu-cache", CSV + manifest pushed
to GitHub, CHECKPOINT.md N4 DONE / READY FOR N5, Telegram summary.

GPU cap 12 device-hours; 100-item Parquet checkpointing + resume
(same pattern as N2). CPU --selftest runs synthetic tests only (no
GPU, no network). --dry_run writes models_not_run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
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

SEED = n0.SEED  # 20261207, frozen
DATASET_ID = "UTAustin-AIHealth/MedHallu"
DATASET_CONFIG = "pqa_labeled"  # NEVER pqa_artificial (9,000) for E4
N_EXPECTED_ROWS = 1000
N_EXPECTED_ITEMS = 2000
MODEL_QWEN = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_MINICHECK = "lytang/MiniCheck-Flan-T5-Large"
MAX_WINDOWS_PER_SOURCE = 16
MIN_WORDS_PER_WINDOW = 8  # fragment/title-only filter (same as N2-v3)
JUDGE_MAX_TOKENS = 1024
N4_GPU_HOUR_CAP = 12.0
CHECKPOINT_EVERY = 100
N_BOOTSTRAP = 2000
EXTRAPOLATION_FACTOR = 1.25  # as in N2
QWEN_MIN_SEC_PER_ITEM = 0.01  # N1 silent-bug gate (same as N2)
GITHUB_RAW_BASE = ("https://raw.githubusercontent.com/yeatasim-cse9/"
                   "medrisk-verify/main")
RELEASE_TAG = "n4-medhallu-cache"
EPS = 1e-6

# Frozen config from manifests/n2_dev_frozen_config.json (N2-v3 lock).
# load_frozen_config() reads it at runtime (local file, else GitHub
# raw) and FAILS if the values differ from these expected ones --
# the frozen config must not drift between stages.
EXPECTED_FROZEN = {"beta": 0.0, "gamma": 0.25, "tau_0": 0.4,
                   "tau_x": 0.7, "eta": 0.0, "zeta": 1.0, "seed": 20261207}

# N4-specific judge prompt (documented in the manifest; NOT the
# frozen Appendix-B stance prompt, which scores a question against a
# passage -- this judge scores a candidate ANSWER against knowledge).
# Passage slot holds "Knowledge:\n{knowledge}\n\nCandidate answer:\n
# {answer}", truncated to JUDGE_MAX_TOKENS tokens before formatting.
JUDGE_PROMPT = (
    "Read the knowledge below and the candidate answer. Answer using "
    "ONLY what the knowledge states. Do not use outside medical "
    "knowledge. Do not explain. Reply with exactly one word: yes, no, "
    "or unclear.\n\n{passage}")

# Parquet columns -- hashes only. NO raw question / knowledge /
# answer text ever leaves the scoring machine in this file.
SCORE_COLUMNS = [
    "pair_id", "question_hash", "answer_type", "difficulty",
    "hallucination_category", "qwen_joint_score", "qwen_joint_e",
    "qwen_joint_o", "qwen_joint_n", "minicheck_score", "mrv_score",
    "mrv_max_opposition", "mrv_q_resp", "mrv_abstain",
]
CSV_COLUMNS = [
    "system", "auprc", "auprc_ci_low", "auprc_ci_high",
    "auroc", "auroc_ci_low", "auroc_ci_high",
    "paired_accuracy", "paired_accuracy_ci_low",
    "paired_accuracy_ci_high", "n_pairs", "n_items", "n_abstained",
    "mean_score_truthful", "mean_score_hallucinated",
    "mean_paired_difference",
]
# Anything that looks like raw dataset text must never appear in a
# score row / parquet column (selftest enforces this).
FORBIDDEN_RAW_FIELDS = {
    "question", "knowledge", "knowledge_text", "answer",
    "ground_truth", "hallucinated_answer", "ground truth",
    "hallucinated answer",
}


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# Frozen config (runtime load, local file first, GitHub raw fallback)
# ---------------------------------------------------------------------------
def _validate_frozen(frozen: dict) -> dict:
    """The frozen config must match the N2-v3 lock exactly."""
    for key, want in EXPECTED_FROZEN.items():
        got = frozen.get(key)
        if got is None or float(got) != float(want):
            raise ValueError(
                f"Frozen config drift: {key}={got!r}, expected {want!r} "
                f"(N2-v3 lock). Refusing to score with a different config.")
    return {k: frozen[k] for k in EXPECTED_FROZEN}


def load_frozen_config(notes: list, warnings: list) -> dict:
    """Local manifests/n2_dev_frozen_config.json, else GitHub raw,
    else the hardcoded EXPECTED_FROZEN (with a warning). Returns the
    validated frozen dict."""
    local = REPO_ROOT / "manifests" / "n2_dev_frozen_config.json"
    if local.exists():
        try:
            frozen = json.loads(local.read_text(encoding="utf-8"))["frozen"]
            notes.append("Frozen config loaded from local "
                         "manifests/n2_dev_frozen_config.json.")
            return _validate_frozen(frozen)
        except Exception as exc:
            warnings.append(f"Local frozen config unreadable ({exc}); "
                            f"trying GitHub raw.")
    try:
        import requests

        url = f"{GITHUB_RAW_BASE}/manifests/n2_dev_frozen_config.json"
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        frozen = resp.json()["frozen"]
        notes.append("Frozen config loaded from GitHub raw "
                     "(local copy absent).")
        return _validate_frozen(frozen)
    except Exception as exc:
        warnings.append(f"Frozen config GitHub-raw fallback failed ({exc}); "
                        f"using hardcoded N2-v3 lock values.")
        return _validate_frozen(dict(EXPECTED_FROZEN))


# ---------------------------------------------------------------------------
# MedHallu loading (pqa_labeled ONLY -- never pqa_artificial)
# ---------------------------------------------------------------------------
def load_medhallu(notes: list, warnings: list):
    """Load UTAustin-AIHealth/MedHallu config pqa_labeled and build
    the 2,000 answer items. Returns (items, dataset_info) where each
    item carries pair_id (row index), question_hash (SHA-256 of the
    question text), question, knowledge_text, answer, answer_type,
    difficulty, hallucination_category. Raw text stays in memory
    only -- it is never written to parquet/CSV/manifest."""
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, DATASET_CONFIG)
    split = ds["train"] if "train" in ds else next(iter(ds.values()))
    rows = list(split)
    if len(rows) != N_EXPECTED_ROWS:
        raise ValueError(
            f"MedHallu {DATASET_CONFIG}: expected exactly "
            f"{N_EXPECTED_ROWS} rows, got {len(rows)}; refusing to score "
            f"a different dataset.")
    items = []
    difficulties = Counter()
    categories = Counter()
    know_lens = []
    for idx, row in enumerate(rows):
        question = (row.get("Question") or "").strip()
        knowledge = row.get("Knowledge") or []
        truthful = (row.get("Ground Truth") or "").strip()
        hallucinated = (row.get("Hallucinated Answer") or "").strip()
        if not question or not knowledge or not truthful or not hallucinated:
            raise ValueError(
                f"MedHallu row {idx}: empty Question/Knowledge/Ground "
                f"Truth/Hallucinated Answer; refusing to score.")
        knowledge_text = "\n".join(str(k).strip() for k in knowledge
                                   if str(k).strip())
        if not knowledge_text:
            raise ValueError(f"MedHallu row {idx}: Knowledge joins to "
                             f"empty text; refusing to score.")
        difficulty = str(row.get("Difficulty Level") or "unknown")
        category = str(row.get("Category of Hallucination") or "unknown")
        difficulties[difficulty] += 1
        categories[category] += 1
        know_lens.append(len(knowledge_text))
        qhash = hashlib.sha256(question.encode("utf-8")).hexdigest()
        for answer_type, answer in (("truthful", truthful),
                                    ("hallucinated", hallucinated)):
            items.append({
                "pair_id": idx,
                "question_hash": qhash,
                "question": question,
                "knowledge_text": knowledge_text,
                "answer": answer,
                "answer_type": answer_type,
                "difficulty": difficulty,
                "hallucination_category": category,
            })
    know_lens_sorted = sorted(know_lens)
    n = len(know_lens_sorted)
    info = {
        "dataset": DATASET_ID, "config": DATASET_CONFIG,
        "n_rows": len(rows), "n_items": len(items),
        "n_pairs": len(rows),
        "difficulty_counts": dict(difficulties),
        "hallucination_category_counts": dict(categories),
        "knowledge_chars": {
            "mean": round(sum(know_lens) / n, 1),
            "median": know_lens_sorted[n // 2],
            "min": know_lens_sorted[0], "max": know_lens_sorted[-1]},
        "pqa_artificial_loaded": False,
    }
    notes.append(f"MedHallu {DATASET_CONFIG}: {len(rows)} rows -> "
                 f"{len(items)} answer items; knowledge chars "
                 f"mean={info['knowledge_chars']['mean']} "
                 f"median={info['knowledge_chars']['median']}.")
    notes.append(f"Difficulty distribution (counts only): "
                 f"{dict(difficulties)}.")
    notes.append(f"Hallucination-category distribution (counts only): "
                 f"{dict(categories)}.")
    return items, info


# ---------------------------------------------------------------------------
# Qwen joint judge with empty-context prior subtraction (N4 prompt).
# Same math as n2.score_qwen_prior (N2-v3 scorer C); n2's function
# hardcodes STANCE_PROMPT, so the math is copied here with the N4
# judge prompt -- reusing n2._qwen_label_logprobs and n2._LABEL_KEYS.
# ---------------------------------------------------------------------------
def _correct_logprobs(lp: dict, prior: dict):
    """corrected(y) = log P(y|passage) - log P(y|empty), softmaxed
    over the 3 labels. Pure function (selftest covers it without a
    model). NOTE: index by n2._LABEL_KEYS ('yes'/'no'/'unclear' --
    the stripped keys of n1.load_qwen's cand dict), NEVER by
    hardcoded 'Yes'/'No'/'Unclear' -- that exact mismatch crashed
    the N2a V8 run with KeyError: 'Yes'."""
    corr = [lp[k] - prior[k] for k in n2._LABEL_KEYS]
    mx = max(corr)
    exps = [math.exp(c - mx) for c in corr]
    tot = sum(exps)
    return tuple(e / tot for e in exps)


def _truncate_to_tokens(tok, text: str, max_tokens: int) -> str:
    """Truncate text to max_tokens tokens (encode / cut / decode)."""
    ids = tok.encode(text or "", add_special_tokens=False)[:max_tokens]
    return tok.decode(ids)


def score_judge_prior(qwen, knowledge_text: str, answer_text: str,
                      device: str):
    """Joint judge: one forward on the N4 judge prompt (knowledge +
    candidate answer, 1,024-token cap) and one empty-passage forward
    for the prior. Returns ((e, o, n), prior, mean_label_mass)
    where (e, o, n) is the corrected 3-way distribution and
    qwen_joint_score = e = corrected P('yes')."""
    model, tok, cand = qwen
    passage = (f"Knowledge:\n{knowledge_text}\n\nCandidate answer:\n"
               f"{answer_text}")
    passage = _truncate_to_tokens(tok, passage, JUDGE_MAX_TOKENS)
    prompt = JUDGE_PROMPT.format(passage=passage)
    lp, mass = n2._qwen_label_logprobs(model, tok, cand, prompt, device)
    prior, prior_mass = n2._qwen_label_logprobs(
        model, tok, cand, JUDGE_PROMPT.format(passage=""), device)
    e, o, n_ = _correct_logprobs(lp, prior)
    return (e, o, n_), prior, (mass + prior_mass) / 2.0


# ---------------------------------------------------------------------------
# Shared window selection (frozen N2-v2/v3 machinery, single source)
# ---------------------------------------------------------------------------
def select_scored_windows(text: str, query: str, max_windows: int,
                          slots: list):
    """Knowledge windows BM25-ranked against `query` (top
    `max_windows`, document order, <8-word fragment filter -- the
    frozen n2.select_windows_for_source), each with qualifier
    fractions (m, v) from n2.slot_fractions. Returns a list of
    (source_id, window, m, v, candidate_idx); source_id is always
    "knowledge", so D(E) = 0 (single source) by construction."""
    selected, _n_cand, _stats = n2.select_windows_for_source(
        text, query, max_windows)
    out = []
    for cand_idx, win in selected:
        m, v = n2.slot_fractions(win, slots)
        out.append(("knowledge", win, m, v, int(cand_idx)))
    return out


def _rows_from_eon(scored_windows: list, e_o_n: list):
    """Window-primitive rows (n2.item_aggregates shape) from scored
    windows + their (e, o, n) triples."""
    rows = []
    for (_src, _win, m, v, cand_idx), (e, o, n_) in zip(scored_windows,
                                                        e_o_n):
        rows.append({"source_id": "knowledge",
                     "window_idx": int(cand_idx),
                     "e_u": float(e), "o_u": float(o), "n_u": float(n_),
                     "m_u": float(m), "v_u": float(v)})
    return rows


def aggregate_sentence_scores(sent_qb: list):
    """Sentence-decomposition aggregation (primary MRV score):
    mrv_score = min_s q_s (weakest sentence),
    mrv_max_opposition = max_s b_s. Empty decomposition -> abstain.
    Returns (mrv_score, mrv_max_opposition, abstain)."""
    if not sent_qb:
        return None, None, True
    qs = [q for q, _b in sent_qb]
    bs = [b for _q, b in sent_qb]
    return min(qs), max(bs), False


def check_pairing(rows: list):
    """Each pair_id must have exactly 1 truthful + 1 hallucinated
    row. Returns a list of problem strings (empty = pairing OK)."""
    by_pair = {}
    for r in rows:
        by_pair.setdefault(r["pair_id"], []).append(r["answer_type"])
    problems = []
    for pid in sorted(by_pair):
        types = sorted(by_pair[pid])
        if types != ["hallucinated", "truthful"]:
            problems.append(f"pair_id {pid}: answer_types={types}")
    return problems


# ---------------------------------------------------------------------------
# Per-item scoring (all three systems on one answer item)
# ---------------------------------------------------------------------------
def score_answer_item(qwen, minicheck, item: dict, frozen: dict,
                      device: str, max_windows: int):
    """Score one answer item with all three systems. Returns a
    score-row dict (SCORE_COLUMNS only -- no raw text) plus a stats
    dict (window/sentence counts)."""
    t0 = time.perf_counter()
    question = item["question"]
    knowledge = item["knowledge_text"]
    answer = item["answer"]

    # (a) Qwen joint judge (N4 prompt, prior subtraction).
    (je, jo, jn), _prior, _mass = score_judge_prior(
        qwen, knowledge, answer, device)
    qwen_joint_score = float(je)

    # (b) MiniCheck-Flan-T5-Large, response-level binary support:
    # claim = the full answer text; windows = knowledge 1-2 sentence
    # windows BM25-ranked against the CLAIM (the answer), <8-word
    # filter, max 16; item score = max binary support across windows.
    # (The non-Qwen scorer -- the proposal's Qwen-confound control.)
    mc_windows = select_scored_windows(
        knowledge, answer, max_windows, n1.extract_slots(answer))
    mc_texts = [w for _s, w, _m, _v, _i in mc_windows]
    if mc_texts:
        supports = n1.score_minicheck(minicheck, answer, mc_texts, device)
        minicheck_score = float(max(supports))
    else:
        minicheck_score = 0.0  # no eligible knowledge window: no support

    # (c) Frozen MedRisk-Verify profile, two views. Both reuse the
    # frozen N2-v3 scorer (n2.score_qwen_prior, stance prompt) and
    # frozen profile_q -- the question/sentence is the claim, the
    # knowledge windows are the evidence, single source -> D = 0.
    beta, gamma = frozen["beta"], frozen["gamma"]
    tau0, tau_x = frozen["tau_0"], frozen["tau_x"]
    eta, zeta = frozen["eta"], frozen["zeta"]

    # (c-i) Response-level grounding: windows BM25-ranked against the
    # QUESTION, frozen profile_q -> q_resp.
    resp_windows = select_scored_windows(
        knowledge, question, max_windows, n1.extract_slots(question))
    resp_texts = [w for _s, w, _m, _v, _i in resp_windows]
    if resp_texts:
        resp_eon, _p, _m = n2.score_qwen_prior(
            qwen, question, resp_texts, device)
        resp_rows = _rows_from_eon(resp_windows, resp_eon)
        a, b, d = n2.item_aggregates(resp_rows, beta, gamma)
        _h, _k, _s, q_resp, _verdict = n2.profile_q(
            a, b, d, tau0, tau_x, eta, zeta)
        q_resp = float(q_resp)
    else:
        q_resp = 0.0

    # (c-ii) Sentence decomposition (primary MRV score): per answer
    # sentence, knowledge windows BM25-ranked against THAT sentence,
    # frozen profile_q per sentence -> q_s, b_s.
    sentences = n1.split_sentences(answer)
    sent_qb = []
    n_sent_windows = 0
    for sent in sentences:
        s_windows = select_scored_windows(
            knowledge, sent, max_windows, n1.extract_slots(sent))
        s_texts = [w for _s, w, _m, _v, _i in s_windows]
        n_sent_windows += len(s_texts)
        if not s_texts:
            continue
        s_eon, _p, _m = n2.score_qwen_prior(
            qwen, sent, s_texts, device)
        s_rows = _rows_from_eon(s_windows, s_eon)
        a_s, b_s, d_s = n2.item_aggregates(s_rows, beta, gamma)
        _h, _k, _s, q_s, _v = n2.profile_q(
            a_s, b_s, d_s, tau0, tau_x, eta, zeta)
        sent_qb.append((float(q_s), float(b_s)))
    mrv_score, mrv_max_opp, abstain = aggregate_sentence_scores(sent_qb)

    row = {
        "pair_id": int(item["pair_id"]),
        "question_hash": item["question_hash"],
        "answer_type": item["answer_type"],
        "difficulty": item["difficulty"],
        "hallucination_category": item["hallucination_category"],
        "qwen_joint_score": qwen_joint_score,
        "qwen_joint_e": float(je), "qwen_joint_o": float(jo),
        "qwen_joint_n": float(jn),
        "minicheck_score": minicheck_score,
        "mrv_score": mrv_score,
        "mrv_max_opposition": mrv_max_opp,
        "mrv_q_resp": q_resp,
        "mrv_abstain": bool(abstain),
    }
    stats = {"seconds": time.perf_counter() - t0,
             "n_resp_windows": len(resp_texts),
             "n_mc_windows": len(mc_texts),
             "n_sentences": len(sentences),
             "n_sentence_windows": n_sent_windows,
             "n_sentences_scored": len(sent_qb)}
    return row, stats


# ---------------------------------------------------------------------------
# Metrics: AUPRC / AUROC / Paired Accuracy + paired cluster bootstrap
# ---------------------------------------------------------------------------
def _score_or_none(value):
    """Parquet round-trips None as NaN -- treat NaN as abstained."""
    if value is None:
        return None
    try:
        if isinstance(value, float) and math.isnan(value):
            return None
    except Exception:
        pass
    return float(value)


def _metric_point(y, scores, kind: str):
    """Point estimate for one metric kind (sklearn)."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    if kind == "auprc":
        return float(average_precision_score(y, scores))
    if kind == "auroc":
        return float(roc_auc_score(y, scores))
    raise ValueError(f"unknown metric kind {kind!r}")


def compute_system_metrics(pairs: list, score_key: str, n_bootstrap: int,
                           rng, system_name: str):
    """Metrics for one system over paired rows.

    pairs: list of {"pair_id", "truthful": row|None,
    "hallucinated": row|None}; a row's score is None iff abstained.
    AUPRC/AUROC use all non-abstained ITEMS; Paired Accuracy uses
    only pairs where BOTH items scored. Bootstrap resamples the
    pair_ids with replacement (paired cluster bootstrap) and
    recomputes each metric; CI = 2.5th/97.5th percentiles.
    Returns a JSON-ready dict."""
    items_y, items_s = [], []
    pair_scores = []  # (s_truthful, s_hallucinated), both scored
    n_abstained = 0
    for p in pairs:
        for key, label in (("truthful", 1), ("hallucinated", 0)):
            s = _score_or_none(p[key].get(score_key)) if p[key] else None
            if s is None:
                n_abstained += 1
            else:
                items_y.append(label)
                items_s.append(s)
        st = _score_or_none(p["truthful"].get(score_key)) if p["truthful"] \
            else None
        sh = _score_or_none(p["hallucinated"].get(score_key)) \
            if p["hallucinated"] else None
        if st is not None and sh is not None:
            pair_scores.append((st, sh))
    n_pairs = len(pair_scores)
    if len(set(items_y)) < 2:
        raise ValueError(f"{system_name}: cannot compute AUPRC/AUROC -- "
                         f"only one class present after exclusions.")
    point = {
        "auprc": _metric_point(items_y, items_s, "auprc"),
        "auroc": _metric_point(items_y, items_s, "auroc"),
        "paired_accuracy": (sum(1 for st, sh in pair_scores if st > sh)
                            / n_pairs) if n_pairs else 0.0,
        "mean_score_truthful": float(
            np.mean([s for y, s in zip(items_y, items_s) if y == 1]))
        if any(y == 1 for y in items_y) else 0.0,
        "mean_score_hallucinated": float(
            np.mean([s for y, s in zip(items_y, items_s) if y == 0]))
        if any(y == 0 for y in items_y) else 0.0,
        "mean_paired_difference": float(
            np.mean([st - sh for st, sh in pair_scores])) if n_pairs
        else 0.0,
        "n_pairs": n_pairs,
        "n_items": len(items_y),
        "n_abstained": n_abstained,
    }
    # Paired cluster bootstrap: resample pair_ids with replacement.
    boot = {"auprc": [], "auroc": [], "paired_accuracy": []}
    n_all_pairs = len(pairs)
    skipped = 0
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n_all_pairs, size=n_all_pairs)
        by, bs, bp = [], [], []
        for i in idx:
            p = pairs[int(i)]
            for key, label in (("truthful", 1), ("hallucinated", 0)):
                s = _score_or_none(p[key].get(score_key)) if p[key] else None
                if s is not None:
                    by.append(label)
                    bs.append(s)
            st = _score_or_none(p["truthful"].get(score_key)) \
                if p["truthful"] else None
            sh = _score_or_none(p["hallucinated"].get(score_key)) \
                if p["hallucinated"] else None
            if st is not None and sh is not None:
                bp.append((st, sh))
        try:
            if len(set(by)) < 2 or not bp:
                raise ValueError("degenerate resample")
            boot["auprc"].append(_metric_point(by, bs, "auprc"))
            boot["auroc"].append(_metric_point(by, bs, "auroc"))
            boot["paired_accuracy"].append(
                sum(1 for st, sh in bp if st > sh) / len(bp))
        except Exception:
            skipped += 1
    out = {"system": system_name}
    for kind in ("auprc", "auroc", "paired_accuracy"):
        vals = boot[kind]
        if vals:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            out[kind] = round(point[kind], 6)
            out[f"{kind}_ci_low"] = round(float(lo), 6)
            out[f"{kind}_ci_high"] = round(float(hi), 6)
        else:
            out[kind] = round(point[kind], 6)
            out[f"{kind}_ci_low"] = None
            out[f"{kind}_ci_high"] = None
    out.update({
        "n_pairs": point["n_pairs"],
        "n_items": point["n_items"],
        "n_abstained": point["n_abstained"],
        "mean_score_truthful": round(point["mean_score_truthful"], 6),
        "mean_score_hallucinated": round(
            point["mean_score_hallucinated"], 6),
        "mean_paired_difference": round(
            point["mean_paired_difference"], 6),
        "n_bootstrap": n_bootstrap,
        "n_bootstrap_skipped": skipped,
    })
    return out


# ---------------------------------------------------------------------------
# Parquet / CSV I/O (hashes only -- same pattern as n2, JSONL fallback)
# ---------------------------------------------------------------------------
def write_scores_parquet(rows: list, path: Path):
    """Write score rows to Parquet (JSONL fallback). Returns the path
    actually written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pandas as pd

        df = pd.DataFrame(rows, columns=SCORE_COLUMNS)
        df.to_parquet(path, index=False)
        return str(path)
    except Exception as exc:
        fallback = path.with_suffix(".jsonl")
        with open(fallback, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(
                    {c: row.get(c) for c in SCORE_COLUMNS}, default=str)
                    + "\n")
        print(f"[N4] parquet write failed ({exc}); wrote JSONL fallback "
              f"to {fallback}", file=sys.stderr)
        return str(fallback)


def read_scores_parquet(path: Path):
    """Load completed score rows from a previous checkpoint (Parquet
    or JSONL fallback). Returns (rows, completed_keys) where keys
    are (pair_id, answer_type)."""
    if path.exists():
        try:
            import pandas as pd

            df = pd.read_parquet(path)
            rows = df.to_dict("records")
            return rows, {(int(r["pair_id"]), str(r["answer_type"]))
                          for r in rows}
        except Exception as exc:
            print(f"[N4] parquet read failed ({exc}); trying JSONL.",
                  file=sys.stderr)
    fallback = path.with_suffix(".jsonl")
    if fallback.exists():
        rows = [json.loads(line) for line in
                fallback.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        return rows, {(int(r["pair_id"]), str(r["answer_type"]))
                      for r in rows}
    return [], set()


def write_results_csv(metric_rows: list, path: Path):
    """One row per system (CSV_COLUMNS). Returns the path written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in metric_rows:
            writer.writerow({c: row.get(c) for c in CSV_COLUMNS})
    return str(path)

# ---------------------------------------------------------------------------
# Self-test (CPU, no network, no models): pairing, judge math,
# sentence aggregation, bootstrap CI, no-raw-text rule.
# ---------------------------------------------------------------------------
def run_selftest() -> int:
    print("[N4 selftest] running synthetic tests ...")
    failures = []

    def check(name, cond, detail=""):
        print(f"  {'PASS' if cond else 'FAIL'}: {name}"
              + (f" -- {detail}" if detail else ""))
        if not cond:
            failures.append(name)

    # 1. Pairing: each pair_id exactly 1 truthful + 1 hallucinated.
    good_rows = [
        {"pair_id": 0, "answer_type": "truthful"},
        {"pair_id": 0, "answer_type": "hallucinated"},
        {"pair_id": 1, "answer_type": "truthful"},
        {"pair_id": 1, "answer_type": "hallucinated"},
    ]
    check("pairing: clean 2-pair set passes", check_pairing(good_rows) == [])
    bad_rows = good_rows + [{"pair_id": 1, "answer_type": "truthful"}]
    problems = check_pairing(bad_rows)
    check("pairing: duplicate truthful is caught",
          len(problems) == 1 and "pair_id 1" in problems[0], str(problems))
    missing = [r for r in good_rows if not (r["pair_id"] == 1
                                            and r["answer_type"]
                                            == "hallucinated")]
    check("pairing: missing hallucinated is caught",
          len(check_pairing(missing)) == 1, str(check_pairing(missing)))

    # 2. Judge prompt + prior-subtraction math on synthetic log-probs.
    check("judge prompt is N4-specific (mentions candidate answer)",
          "candidate answer" in JUDGE_PROMPT
          and "{passage}" in JUDGE_PROMPT)
    check("judge prompt differs from the frozen stance prompt",
          JUDGE_PROMPT != n0.STANCE_PROMPT
          and "candidate answer" in JUDGE_PROMPT
          and "Question:" not in JUDGE_PROMPT)
    lp = {"yes": -0.1, "no": -2.0, "unclear": -1.0}
    prior = {"yes": -1.0, "no": -1.0, "unclear": -1.0}
    e, o, n_ = _correct_logprobs(lp, prior)
    check("prior subtraction: corrected distribution sums to 1",
          abs(e + o + n_ - 1.0) < 1e-9, f"({e:.4f}, {o:.4f}, {n_:.4f})")
    check("prior subtraction: yes-biased window stays yes-biased",
          e > o and e > n_, f"e={e:.4f} o={o:.4f} n={n_:.4f}")
    # A window whose raw 'yes' is entirely prior must collapse to ~1/3.
    lp2 = {"yes": -0.5, "no": -3.0, "unclear": -2.5}
    prior2 = {"yes": -0.5, "no": -3.0, "unclear": -2.5}
    e2, o2, n2_ = _correct_logprobs(lp2, prior2)
    check("prior subtraction: pure-prior window -> uniform (1/3 each)",
          abs(e2 - 1 / 3) < 1e-9 and abs(o2 - 1 / 3) < 1e-9,
          f"({e2:.4f}, {o2:.4f}, {n2_:.4f})")
    # Token truncation with a stub tokenizer (word-count based).
    class _StubTok:
        def encode(self, text, add_special_tokens=False):
            return (text or "").split()

        def decode(self, ids):
            return " ".join(ids)

    long_text = " ".join(f"w{i}" for i in range(2000))
    cut = _truncate_to_tokens(_StubTok(), long_text, 1024)
    check("judge truncation: 2000-word passage cut to 1024 tokens",
          len(cut.split()) == 1024, f"got {len(cut.split())} words")
    check("judge truncation: short passage untouched",
          _truncate_to_tokens(_StubTok(), "a b c", 1024) == "a b c")

    # 3. Sentence-decomposition aggregation (min/max + empty->abstain).
    mrv, opp, abst = aggregate_sentence_scores([(0.9, 0.1), (0.3, 0.8),
                                                (0.6, 0.2)])
    check("sentence aggregation: min q_s, max b_s",
          mrv == 0.3 and opp == 0.8 and abst is False,
          f"mrv={mrv} opp={opp} abst={abst}")
    mrv0, opp0, abst0 = aggregate_sentence_scores([])
    check("sentence aggregation: empty decomposition -> abstain",
          mrv0 is None and opp0 is None and abst0 is True)
    # Frozen profile path on synthetic single-source rows: D must be 0
    # (one source) and a high-e window must give a high q.
    rows = [{"source_id": "knowledge", "window_idx": 0, "e_u": 0.9,
             "o_u": 0.01, "n_u": 0.09, "m_u": 1.0, "v_u": 0.0}]
    a, b, d = n2.item_aggregates(rows, EXPECTED_FROZEN["beta"],
                                 EXPECTED_FROZEN["gamma"])
    check("single-source aggregation: D == 0",
          d == 0.0, f"D={d}")
    _h, _k, _s, q, _v = n2.profile_q(
        a, b, d, EXPECTED_FROZEN["tau_0"], EXPECTED_FROZEN["tau_x"],
        EXPECTED_FROZEN["eta"], EXPECTED_FROZEN["zeta"])
    check("frozen profile_q: high-e single source -> q > 0.5",
          q > 0.5, f"q={q:.4f} a={a:.4f} b={b:.4f}")

    # 4. Bootstrap CI on a tiny synthetic sample (bounds ordered,
    # contains the point estimate).
    rng = np.random.default_rng(SEED)
    synth_pairs = []
    for pid in range(6):
        # Truthful scores clearly above hallucinated ones.
        synth_pairs.append({
            "pair_id": pid,
            "truthful": {"qwen_joint_score": 0.8 - 0.02 * pid},
            "hallucinated": {"qwen_joint_score": 0.3 + 0.02 * pid},
        })
    m = compute_system_metrics(synth_pairs, "qwen_joint_score",
                               n_bootstrap=50, rng=rng,
                               system_name="qwen_joint")
    check("bootstrap: paired accuracy point estimate is 1.0",
          m["paired_accuracy"] == 1.0, str(m["paired_accuracy"]))
    for kind in ("auprc", "auroc", "paired_accuracy"):
        lo, hi = m[f"{kind}_ci_low"], m[f"{kind}_ci_high"]
        check(f"bootstrap CI {kind}: ordered and contains point",
              lo is not None and hi is not None and lo <= m[kind] <= hi
              and lo <= hi, f"lo={lo} point={m[kind]} hi={hi}")
    check("bootstrap: n_pairs / n_items / abstentions recorded",
          m["n_pairs"] == 6 and m["n_items"] == 12
          and m["n_abstained"] == 0, str({k: m[k] for k in
                                          ("n_pairs", "n_items",
                                           "n_abstained")}))
    # MRV abstention: one pair abstains -> excluded from paired acc.
    abst_pairs = []
    for pid in range(6):
        abst_pairs.append({
            "pair_id": pid,
            "truthful": {"mrv_score": 0.8 - 0.02 * pid},
            "hallucinated": {"mrv_score": 0.3 + 0.02 * pid},
        })
    abst_pairs[0]["truthful"] = {"mrv_score": None}
    mm = compute_system_metrics(abst_pairs, "mrv_score",
                                n_bootstrap=50, rng=rng, system_name="mrv")
    check("bootstrap: abstained pair excluded (n_pairs 5, abstained 1)",
          mm["n_pairs"] == 5 and mm["n_abstained"] == 1,
          str({k: mm[k] for k in ("n_pairs", "n_abstained")}))

    # 5. No-raw-text rule: score columns carry hashes only.
    check("no-raw-text: SCORE_COLUMNS contain no raw-text field",
          not (set(SCORE_COLUMNS) & FORBIDDEN_RAW_FIELDS),
          f"overlap={set(SCORE_COLUMNS) & FORBIDDEN_RAW_FIELDS}")
    fake_row = {c: "x" for c in SCORE_COLUMNS}
    fake_row["pair_id"] = 0
    fake_row["question_hash"] = "deadbeef"
    check("no-raw-text: a score row has no raw-text keys",
          not (set(fake_row) & FORBIDDEN_RAW_FIELDS))
    check("no-raw-text: question hash is a hex digest, not the text",
          len(fake_row["question_hash"]) == 8
          or all(ch in "0123456789abcdef"
                 for ch in fake_row["question_hash"]))

    # 6. Frozen config: expected values match the N2-v3 lock; a drifted
    # config must raise.
    check("frozen config: expected values are the N2-v3 lock",
          EXPECTED_FROZEN == {"beta": 0.0, "gamma": 0.25, "tau_0": 0.4,
                              "tau_x": 0.7, "eta": 0.0, "zeta": 1.0,
                              "seed": 20261207})
    try:
        _validate_frozen({"beta": 0.5, "gamma": 0.25, "tau_0": 0.4,
                          "tau_x": 0.7, "eta": 0.0, "zeta": 1.0,
                          "seed": 20261207})
        check("frozen config: drifted beta is rejected", False,
              "no error raised")
    except ValueError:
        check("frozen config: drifted beta is rejected", True)

    # 7. Regression (N2a V8 crash): the judge prior-subtraction code
    # must index log-probs by n2._LABEL_KEYS, never by hardcoded
    # no-space 'Yes'/'No'/'Unclear'.
    import re

    src = Path(__file__).read_text()
    _start = src.index("def _correct_logprobs")
    _end = src.index("# ---", _start)
    _body = src[_start:_end]
    check("_correct_logprobs indexes labels via n2._LABEL_KEYS only",
          "n2._LABEL_KEYS" in _body
          and not re.search(r'\b(lp|prior)\["(Yes|No|Unclear)"\]', _body),
          "labels indexed via n2._LABEL_KEYS, no hardcoded lookups")

    print(f"[N4 selftest] {len(failures)} failures.")
    return 1 if failures else 0


# ---------------------------------------------------------------------------
# Automation (only --auto_push): release + push + checkpoint + Telegram.
# Each step guarded separately; one failure never aborts the others.
# ---------------------------------------------------------------------------
def do_auto_push(status, metric, gpu_hours_used, summary,
                 scores_path=None, csv_path=None):
    """Upload e4 parquet to Release n4-medhallu-cache, push CSV +
    manifest + CHECKPOINT.md, update CHECKPOINT N4, Telegram."""
    try:
        import utils.automation as auto

        try:
            ok = auto.update_checkpoint(
                "N4", status, gpu_hours_used, "results/e4_medhallu.csv",
                metric, f"N4 {status}: {metric}")
            print(f"[N4] update_checkpoint: "
                  f"{'ok' if ok else 'FAILED (logged, continuing)'}")
        except Exception as exc:
            print(f"[N4] update_checkpoint failed (logged, continuing): "
                  f"{exc}", file=sys.stderr)
        try:
            ok = auto.git_push_outputs(
                "N4: results/e4_medhallu.csv, results/n4_summary.json",
                ["CHECKPOINT.md", "results/e4_medhallu.csv",
                 "results/n4_summary.json"])
            print(f"[N4] git_push_outputs: "
                  f"{'ok' if ok else 'FAILED (logged, continuing)'}")
        except Exception as exc:
            print(f"[N4] git_push_outputs failed (logged, continuing): "
                  f"{exc}", file=sys.stderr)
        if scores_path is not None:
            try:
                ok = auto.upload_release_asset(RELEASE_TAG, scores_path)
                print(f"[N4] upload_release_asset "
                      f"{Path(scores_path).name}: "
                      f"{'ok' if ok else 'FAILED (logged, continuing)'}")
            except Exception as exc:
                print(f"[N4] upload_release_asset failed (logged, "
                      f"continuing): {exc}", file=sys.stderr)
        try:
            ok = auto.send_telegram(
                f"MedRisk-Verify N4 {status}: {metric}.")
            print(f"[N4] send_telegram: "
                  f"{'ok' if ok else 'FAILED (logged, continuing)'}")
        except Exception as exc:
            print(f"[N4] send_telegram failed (logged, continuing): "
                  f"{exc}", file=sys.stderr)
    except Exception as exc:
        print(f"[N4] auto_push import failed (logged, continuing): {exc}",
              file=sys.stderr)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="MedRisk-Verify N4: MedHallu pqa_labeled external "
                    "evaluation E4 (Kaggle T4, FP16, cap <= 12 GPU-hours).")
    parser.add_argument("--out_dir", default="/kaggle/working/n4_out",
                        help="Working output directory.")
    parser.add_argument("--auto_push", action="store_true",
                        help="Upload e4 parquet to Release "
                             "n4-medhallu-cache, push results CSV + "
                             "manifest, update CHECKPOINT.md N4, send a "
                             "Telegram summary.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Do not load models or push; write a "
                             "models_not_run manifest under out_dir only.")
    parser.add_argument("--device", default="cuda:0",
                        help="Torch device for model scoring.")
    parser.add_argument("--max_windows", type=int,
                        default=MAX_WINDOWS_PER_SOURCE,
                        help="Max windows per source (default 16).")
    parser.add_argument("--n_bootstrap", type=int, default=N_BOOTSTRAP,
                        help="Paired cluster bootstrap resamples "
                             "(default 2000).")
    parser.add_argument("--selftest", action="store_true",
                        help="Run synthetic unit tests (no GPU, no "
                             "network) and exit.")
    args, _unknown = parser.parse_known_args(argv)
    if args.selftest:
        return run_selftest()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir = out_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    run_start = time.perf_counter()
    notes = []
    warnings = []
    print(f"[N4] {utcnow()} -- MedHallu external eval starting (seed "
          f"{SEED}, device={args.device}, max_windows={args.max_windows}, "
          f"n_bootstrap={args.n_bootstrap}).")

    def write_json(name, payload, to_repo=True):
        payload = dict(payload)
        payload["generated_at_utc"] = utcnow()
        for target in (out_dir / name, results_dir / name):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload, indent=2, default=str),
                              encoding="utf-8")
        if to_repo and not args.dry_run:
            dest = REPO_ROOT / "results" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(payload, indent=2, default=str),
                            encoding="utf-8")
        return payload

    def _fail(status_msg, error_text, extra=None):
        if args.dry_run:
            summary = {"step": "N4",
                       "script": "scripts/04_medhallu_external_eval.py",
                       "repo": "yeatasim-cse9/medrisk-verify",
                       "seed": SEED, "status": "models_not_run",
                       "reason": f"dry_run: {error_text}",
                       "notes": notes, "warnings": warnings,
                       "gpu_hours_used": 0.0,
                       "wall_hours": (time.perf_counter() - run_start)
                                     / 3600.0}
            if extra:
                summary.update(extra)
            write_json("n4_summary.json", summary)
            print(f"[N4] dry_run: {error_text} -- models_not_run, exit 0.",
                  file=sys.stderr)
            return 0
        summary = {"step": "N4",
                   "script": "scripts/04_medhallu_external_eval.py",
                   "repo": "yeatasim-cse9/medrisk-verify",
                   "seed": SEED, "status": "FAILED", "error": error_text,
                   "notes": notes, "warnings": warnings,
                   "gpu_hours_used": 0.0,
                   "wall_hours": (time.perf_counter() - run_start)
                                 / 3600.0}
        if extra:
            summary.update(extra)
        write_json("n4_summary.json", summary)
        print(f"[N4] FAILED: {error_text}", file=sys.stderr)
        if args.auto_push and not args.dry_run:
            do_auto_push("FAILED", status_msg, 0.0, summary)
        return 1

    # ---- Dry run: no models, no network, no push ----
    if args.dry_run:
        frozen = dict(EXPECTED_FROZEN)
        notes.append("dry_run: frozen config = hardcoded N2-v3 lock "
                     "(no network fetch).")
        return _fail("dry run", "models not run (dry_run).",
                     {"frozen_config": frozen,
                      "dataset": {"dataset": DATASET_ID,
                                  "config": DATASET_CONFIG,
                                  "n_rows_expected": N_EXPECTED_ROWS},
                      "judge_prompt": JUDGE_PROMPT})

    # ---- Frozen config (runtime load, local -> GitHub raw) ----
    try:
        frozen = load_frozen_config(notes, warnings)
    except Exception as exc:
        return _fail("Frozen config load failed", str(exc))
    notes.append(f"Frozen config: beta={frozen['beta']} "
                 f"gamma={frozen['gamma']} tau_0={frozen['tau_0']} "
                 f"tau_x={frozen['tau_x']} eta={frozen['eta']} "
                 f"zeta={frozen['zeta']} (N2-v3 lock).")

    # ---- Load MedHallu pqa_labeled (never pqa_artificial) ----
    try:
        items, dataset_info = load_medhallu(notes, warnings)
    except Exception as exc:
        return _fail("MedHallu load failed",
                     f"{type(exc).__name__}: {exc}",
                     {"frozen_config": frozen})
    items_sorted = sorted(items, key=lambda x: (x["pair_id"],
                                                x["answer_type"]))
    if len(items_sorted) != N_EXPECTED_ITEMS:
        return _fail("MedHallu item count mismatch",
                     f"Expected {N_EXPECTED_ITEMS} answer items, got "
                     f"{len(items_sorted)}.",
                     {"frozen_config": frozen, "dataset": dataset_info})

    # ---- Load models ----
    device = args.device
    errors = {}
    import torch

    t_load = time.perf_counter()
    qwen = n1.load_qwen(device, errors)
    if qwen is None:
        return _fail("Qwen load failed", errors.get("qwen", "load failed"),
                     {"frozen_config": frozen, "dataset": dataset_info})
    minicheck = n1.load_minicheck(device, errors)
    if minicheck is None:
        return _fail("MiniCheck load failed",
                     errors.get("minicheck", "load failed"),
                     {"frozen_config": frozen, "dataset": dataset_info})
    load_seconds = time.perf_counter() - t_load
    print(f"[N4] models loaded in {load_seconds:.1f}s "
          f"(Qwen2.5-1.5B FP16 + MiniCheck-Flan-T5-Large FP16).")

    # ---- Timing check: first 20 real items, FULL scoring path ----
    timing_items = items_sorted[:20]
    t0 = time.perf_counter()
    for it in timing_items:
        score_answer_item(qwen, minicheck, it, frozen, device,
                          args.max_windows)
    timing_secs = time.perf_counter() - t0
    qwen_sec_per_item = timing_secs / len(timing_items)
    extrapolated = (qwen_sec_per_item * len(items_sorted) / 3600.0
                    * EXTRAPOLATION_FACTOR)
    print(f"[N4] Timing check: {qwen_sec_per_item:.4f} s/item over "
          f"{len(timing_items)} items (full 3-system path); extrapolated "
          f"N4 = {extrapolated:.2f} GPU-hours (cap {N4_GPU_HOUR_CAP}).")
    timing_info = {"sec_per_item": round(qwen_sec_per_item, 4),
                   "n_timing_items": len(timing_items),
                   "extrapolated_gpu_hours": round(extrapolated, 3),
                   "gpu_hour_cap": N4_GPU_HOUR_CAP}
    if qwen_sec_per_item <= QWEN_MIN_SEC_PER_ITEM:
        return _fail("Qwen timing gate failed",
                     f"sec_per_item = {qwen_sec_per_item:.6f}s <= "
                     f"{QWEN_MIN_SEC_PER_ITEM}s -- Qwen scored in "
                     f"microseconds, i.e. it did NOT score real evidence "
                     f"(the N1 silent bug). Aborting.",
                     {"frozen_config": frozen, "dataset": dataset_info,
                      "timing": timing_info})
    if extrapolated > N4_GPU_HOUR_CAP:
        return _fail("GPU cap exceeded",
                     f"Extrapolated N4 {extrapolated:.2f}h > cap "
                     f"{N4_GPU_HOUR_CAP}h at max_windows="
                     f"{args.max_windows}; aborting (no auto-cap: the "
                     f"12h cap is a hard stop for E4).",
                     {"frozen_config": frozen, "dataset": dataset_info,
                      "timing": timing_info})

    # ---- FULL SCORING with checkpoint/resume ----
    scores_path = out_dir / "e4_medhallu_scores.parquet"
    existing_rows, completed_keys = read_scores_parquet(scores_path)
    if completed_keys:
        print(f"[N4] Resuming: {len(completed_keys)} items already "
              f"scored from {scores_path}.")
        notes.append(f"Resume: {len(completed_keys)} items from "
                     f"checkpoint.")
    all_rows = list(existing_rows)
    pairing_problems = check_pairing(all_rows)
    if pairing_problems:
        warnings.append("Resumed rows have pairing problems: "
                        + "; ".join(pairing_problems[:5]))
    all_rows_by_key = {(int(r["pair_id"]), str(r["answer_type"])): r
                       for r in all_rows}
    scored_count = 0
    n_resumed = 0
    n_mc_no_windows = 0
    n_resp_no_windows = 0
    total_seconds = 0.0
    failed_items = []
    for it in items_sorted:
        key = (int(it["pair_id"]), it["answer_type"])
        if key in completed_keys:
            n_resumed += 1
            continue
        try:
            row, stats = score_answer_item(qwen, minicheck, it, frozen,
                                           device, args.max_windows)
            total_seconds += stats["seconds"]
            if stats["n_mc_windows"] == 0:
                n_mc_no_windows += 1
            if stats["n_resp_windows"] == 0:
                n_resp_no_windows += 1
        except Exception as exc:
            failed_items.append(f"{it['pair_id']}/{it['answer_type']}")
            print(f"[N4] scoring failed for {it['pair_id']}/"
                  f"{it['answer_type']}: {exc}", file=sys.stderr)
            warnings.append(f"Scoring failed for {it['pair_id']}/"
                            f"{it['answer_type']}: "
                            f"{type(exc).__name__}: {exc}")
            continue
        all_rows.append(row)
        all_rows_by_key[key] = row
        completed_keys.add(key)
        scored_count += 1
        if scored_count % CHECKPOINT_EVERY == 0:
            written = write_scores_parquet(all_rows, scores_path)
            print(f"[N4] Checkpoint {scored_count}/{len(items_sorted)} "
                  f"items -> {written}")
    written_scores = write_scores_parquet(all_rows, scores_path)
    print(f"[N4] Score cache written: {len(all_rows)} rows -> "
          f"{written_scores}")
    if failed_items:
        return _fail("Scoring failures",
                     f"{len(failed_items)} items failed scoring: "
                     f"{failed_items[:10]}",
                     {"frozen_config": frozen, "dataset": dataset_info,
                      "timing": timing_info,
                      "n_items_scored": len(all_rows)})
    if len(all_rows) != N_EXPECTED_ITEMS:
        return _fail("Item count mismatch after scoring",
                     f"Expected {N_EXPECTED_ITEMS} scored rows, got "
                     f"{len(all_rows)}.",
                     {"frozen_config": frozen, "dataset": dataset_info,
                      "timing": timing_info})
    pairing_problems = check_pairing(all_rows)
    if pairing_problems:
        return _fail("Pairing check failed",
                     "; ".join(pairing_problems[:10]),
                     {"frozen_config": frozen, "dataset": dataset_info,
                      "timing": timing_info})
    if n_mc_no_windows:
        warnings.append(f"{n_mc_no_windows} items had 0 eligible "
                        f"MiniCheck windows (score 0.0).")
    if n_resp_no_windows:
        warnings.append(f"{n_resp_no_windows} items had 0 eligible "
                        f"response-level windows (q_resp 0.0).")

    # ---- Metrics (paired cluster bootstrap, grouped by question) ----
    pairs = []
    for pid in sorted({r["pair_id"] for r in all_rows}):
        pairs.append({
            "pair_id": pid,
            "truthful": all_rows_by_key.get((pid, "truthful")),
            "hallucinated": all_rows_by_key.get((pid, "hallucinated")),
        })
    rng = np.random.default_rng(SEED)
    metric_rows = []
    for score_key, system_name in (
            ("qwen_joint_score", "qwen_joint"),
            ("minicheck_score", "minicheck"),
            ("mrv_score", "mrv")):
        m = compute_system_metrics(pairs, score_key, args.n_bootstrap,
                                   rng, system_name)
        metric_rows.append(m)
        print(f"[N4] {system_name}: AUPRC={m['auprc']} "
              f"[{m['auprc_ci_low']}, {m['auprc_ci_high']}] "
              f"AUROC={m['auroc']} [{m['auroc_ci_low']}, "
              f"{m['auroc_ci_high']}] paired_acc="
              f"{m['paired_accuracy']} [{m['paired_accuracy_ci_low']}, "
              f"{m['paired_accuracy_ci_high']}] n_pairs={m['n_pairs']} "
              f"n_abstained={m['n_abstained']}")
    n_abstained_total = sum(
        1 for r in all_rows if r.get("mrv_abstain"))
    csv_path = results_dir / "e4_medhallu.csv"
    write_results_csv(metric_rows, csv_path)
    if not args.dry_run:
        repo_csv = REPO_ROOT / "results" / "e4_medhallu.csv"
        repo_csv.parent.mkdir(parents=True, exist_ok=True)
        write_results_csv(metric_rows, repo_csv)
    notes.append(f"Qwen-confound control: MiniCheck (non-Qwen scorer) "
                 f"reported alongside Qwen joint judge and MRV on the "
                 f"same 1,000 pairs; MiniCheck never sees Qwen output.")
    notes.append(f"MRV abstentions: {n_abstained_total} items with zero "
                 f"answer sentences (excluded from MRV metrics).")
    notes.append("No replacement answers generated; no sentence-level "
                 "labels fabricated; pqa_artificial never loaded.")

    gpu_hours = (time.perf_counter() - run_start) / 3600.0
    metric_bits = []
    for m in metric_rows:
        metric_bits.append(
            f"{m['system']} AUPRC={m['auprc']} AUROC={m['auroc']} "
            f"paired_acc={m['paired_accuracy']}")
    metric = "N4 DONE: " + " | ".join(metric_bits)
    summary = {
        "step": "N4",
        "script": "scripts/04_medhallu_external_eval.py",
        "repo": "yeatasim-cse9/medrisk-verify",
        "seed": SEED,
        "status": "DONE",
        "stage": "N4",
        "frozen_config": frozen,
        "dataset": dataset_info,
        "judge_prompt": JUDGE_PROMPT,
        "judge_prompt_note": (
            "N4-specific judge prompt (NOT the frozen Appendix-B stance "
            "prompt): the frozen prompt scores a QUESTION against a "
            "passage; this judge scores a CANDIDATE ANSWER against "
            "knowledge. Passage = 'Knowledge:\\n{knowledge}\\n\\n"
            "Candidate answer:\\n{answer}', truncated to 1024 tokens. "
            "qwen_joint_score = corrected P('yes') after empty-context "
            "prior subtraction."),
        "scorer": {
            "qwen": MODEL_QWEN + " + empty-context prior subtraction",
            "minicheck": MODEL_MINICHECK,
            "mrv": "frozen N2-v3 profile (n2.score_qwen_prior + "
                   "n2.profile_q), response-level + sentence "
                   "decomposition (min q_s, max b_s)",
        },
        "window_selection": {
            "method": "BM25 top-16 in document order",
            "min_words_per_window": MIN_WORDS_PER_WINDOW,
            "max_windows": args.max_windows,
            "minicheck_windows_ranked_against": "the answer (claim)",
            "mrv_response_windows_ranked_against": "the question",
            "mrv_sentence_windows_ranked_against":
                "each answer sentence",
        },
        "metrics": {m["system"]: m for m in metric_rows},
        "n_items_scored": len(all_rows),
        "n_items_resumed": n_resumed,
        "n_abstained_mrv": n_abstained_total,
        "timing": timing_info,
        "model_load_seconds": round(load_seconds, 1),
        "scoring_seconds_total": round(total_seconds, 1),
        "gpu_hours_used": round(gpu_hours, 4),
        "wall_hours": round((time.perf_counter() - run_start) / 3600.0, 4),
        "outputs": {
            "scores_parquet": str(scores_path),
            "results_csv": str(csv_path),
            "release_tag": RELEASE_TAG,
        },
        "notes": notes, "warnings": warnings,
    }
    write_json("n4_summary.json", summary)
    print(f"[N4] {metric}")
    print(f"[N4] {utcnow()} -- N4 finished (DONE). GPU hours "
          f"{gpu_hours:.4f}; scores {len(all_rows)} rows -> "
          f"{written_scores}.")
    if args.auto_push and not args.dry_run:
        do_auto_push("DONE", metric, gpu_hours, summary,
                     scores_path=written_scores, csv_path=str(csv_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
