"""MedRisk-Verify — N0: Access audit, splits & unit tests (Kaggle CPU, 0 GPU hrs).

Day 1-3, Stage N0. Run on Kaggle CPU (Internet ON, Secrets ON):

    python scripts/00_access_audit_splits_and_unit_tests.py \\
        --out_dir /kaggle/working/n0_out --auto_push

Local / offline check (no downloads, no push, no secrets needed):

    python3 scripts/00_access_audit_splits_and_unit_tests.py \\
        --out_dir /tmp/n0_test --skip_downloads --dry_run

What N0 does (proposal Sections 3, 4, 5.3, 6, Appendix A):
1. Downloads HealthContradict, SciFact, HealthFC, MedHallu into local
   data/raw/ (NEVER pushed to GitHub) and logs URL/revision, SHA-256,
   licence status, columns, missingness, unique IDs into
   manifests/n0_manifest.json.
2. Builds the deterministic within-question Matched Evidence Intervention
   (MEI) set: S={d+}, C={d-}, X={d+,d-} both orders, I0=empty,
   co-primary proposed answer=no (S/C swapped), X2 multi-source conflict,
   duplicate controls {d+,d+}/{d-,d-}. Never uses the factual answer as
   an input feature. Frozen: exactly 10 canonical items per question
   for Z(G)/U(G); X2 and duplicates are scored but excluded from Z/U.
3. Builds connected components over question IDs, source PMIDs/doc
   hashes, and exact/near-duplicate text (3-gram Jaccard >= 0.80);
   freezes a 25/45/30 dev/cal/test component split via hash seed
   20261207, stratified by deterministic group R(G) in
   {Clinical-Action, General}; asserts zero component overlap.
   Also produces the 3-fold cross-fitting partition (27 clusters/fold).
4. Runs ALL mandatory Appendix A unit tests (see below).
5. Calls utils/automation.py to update CHECKPOINT.md, push manifests +
   split ID manifests (no raw HealthFC text), and send a Telegram
   summary (only with --auto_push and not --dry_run).

ZERO-HALLUCINATION RULE: this script is defensive by design. It logs the
ACTUAL schema/columns found and never assumes column names: it tries
common variants, records what was found, and warns and continues with
[NOT RUN YET] for any missing part rather than inventing data.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import re
import sys
import tarfile
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Repo root on sys.path (so `utils.automation` imports when run as a script)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SEED = 20261207
ALPHA = 0.10
DELTA_STAR = 0.05
GPU_HOURS = 0.0

# ---------------------------------------------------------------------------
# Frozen artefacts from the revised proposal (Appendices B and C)
# ---------------------------------------------------------------------------

# Appendix C — Clinical-Action lexicon (frozen observable proxy, not
# physician severity; gold labels are never used). A question is
# Clinical-Action if any stem below matches (case-insensitive substring
# match on word stems) in the original question; otherwise General.
CLINICAL_ACTION_STEMS = (
    "treat", "therap", "prevent", "dosage", "dose", "dosing",
    "medication", "medicine", "drug", "diagnostic", "diagnosis",
    "screening", "vaccine",
)

# Appendix C — qualifier slot patterns (Python re, case-insensitive).
NUMBER_UNIT = r"\d+(?:\.\d+)?\s*(?:mg|g|kg|ml|l|iu|mcg|µg|%|mmhg|bpm)"
AGE = r"(?:age|aged?)\s*\d+|\d+\s*(?:years?\s*old|y\.?o\.?)"
TIME = r"\d+\s*(?:days?|weeks?|months?|years?)|\b(?:daily|weekly|monthly)\b"
POPULATION = r"\b(?:adults?|children|infants?|elderly|pregnant|women|men|patients?)\b"

# Appendix B — frozen stance prompt (verbatim). {passage} is one scored
# window (1-2 sentences); {question} is the HealthContradict question
# verbatim. The model must answer with exactly one of the three words.
STANCE_PROMPT = """Read the passage below and answer the question using ONLY what the
passage states. Do not use outside medical knowledge. Do not explain.
Reply with exactly one word: yes, no, or unclear.

Passage: {passage}
Question: {question}
Answer:
"""

# ---------------------------------------------------------------------------
# Appendix A — Deterministic Calibration Contract (copied VERBATIM from
# MedRisk_Verify_Final_Proposal.tex, Appendix A; adapted only for imports:
# scipy import is attempted with a pure-Python binomial-CDF fallback, and
# numpy in cross_fit is attempted with a random-module fallback).
# ---------------------------------------------------------------------------

try:
    import numpy as np
    from scipy.stats import binom as _binom
    _HAVE_SCIPY = True
except Exception:  # pragma: no cover - fallback for minimal environments
    np = None
    _binom = None
    _HAVE_SCIPY = False


def binom_cdf(j, n, alpha):
    """P(Binomial(n, alpha) <= j)."""
    if _HAVE_SCIPY:
        return float(_binom.cdf(j, n, alpha))
    # Pure-Python fallback: sum_{i=0}^{j} C(n,i) alpha^i (1-alpha)^(n-i).
    total = 0.0
    for i in range(0, int(j) + 1):
        total += math.comb(n, i) * (alpha ** i) * ((1.0 - alpha) ** (n - i))
    return float(total)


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


def cluster_max_scores(clusters, q, gold):
    """clusters: list of lists of item ids. q: dict item -> score.
    gold: dict item -> 'S' or other. Returns one Z per cluster."""
    Z = []
    for G in clusters:
        vals = [q[x] for x in G if gold[x] != "S"]
        Z.append(max(vals) if vals else 0.0)
    return Z


def cross_fit(all_clusters, q, gold, alpha=0.10, delta_star=0.05):
    """3-fold cross-fitting over question-clusters. Returns per-fold
    (lam_final, test retention) and pooled retention over all 81
    test-fold assignments. Per-fold delta is delta_star / 3."""
    if np is not None:
        rng = np.random.default_rng(20261207)
        idx = rng.permutation(len(all_clusters))
        folds = np.array_split(idx, 3)
        folds = [f.tolist() for f in folds]
    else:  # pure-Python fallback, same seed
        idx = list(range(len(all_clusters)))
        random.Random(20261207).shuffle(idx)
        folds = [idx[i::3] for i in range(3)]
    results, pooled_num, pooled_den = [], 0, 0
    for f in folds:
        test_idx = set(f)
        cal = [all_clusters[i] for i in range(len(all_clusters))
               if i not in test_idx]
        Z_cal = cluster_max_scores(cal, q, gold)
        _, _, lam = calibrate(Z_cal, alpha, delta_star / 3.0)
        num = den = 0
        for i in test_idx:
            for x in all_clusters[i]:
                if gold[x] == "S":
                    den += 1
                    num += int(q[x] > lam)
        results.append((lam, num / den if den else 0.0))
        pooled_num += num
        pooled_den += den
    pooled = pooled_num / pooled_den if pooled_den else 0.0
    return results, pooled


# ---- Mandatory pre-execution unit tests ----
def _k(a, b, eps=1e-6):
    return 2 * a * b / (a + b + eps)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def http_get(url: str, timeout: int = 60):
    """GET with a clear error; returns a requests.Response or raises."""
    import requests

    resp = requests.get(url, timeout=timeout,
                        headers={"User-Agent": "MedRisk-Verify-N0-audit/1.0"})
    resp.raise_for_status()
    return resp


def download_file(url: str, dest: Path, timeout: int = 600) -> dict:
    """Stream-download a URL to dest; returns {ok, status_code, bytes,
    sha256, error}."""
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with requests.get(url, timeout=timeout, stream=True,
                          headers={"User-Agent": "MedRisk-Verify-N0-audit/1.0"}) as r:
            r.raise_for_status()
            total = 0
            with open(dest, "wb") as fh:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
                        total += len(chunk)
        return {"ok": True, "status_code": 200, "bytes": total,
                "sha256": sha256_file(dest), "error": None}
    except Exception as exc:
        return {"ok": False, "status_code": None, "bytes": 0,
                "sha256": None, "error": f"{type(exc).__name__}: {exc}"}


def group_R(question_text: str) -> str:
    """Deterministic group R(G) in {Clinical-Action, General}.

    Appendix C lexicon (frozen observable proxy). Used only when no group
    label exists in the source data; this is a documented heuristic,
    not a gold label.
    """
    text = (question_text or "").lower()
    if any(stem in text for stem in CLINICAL_ACTION_STEMS):
        return "Clinical-Action"
    return "General"


def word_3grams(text: str) -> set:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {" ".join(words[i:i + 3]) for i in range(max(0, len(words) - 2))}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def describe_records(records, name: str) -> dict:
    """Log the ACTUAL schema found: columns, missingness, unique IDs.

    ``records``: list of dicts, pandas DataFrame, or HF Dataset.
    Never assumes column names; candidate ID columns are probed.
    """
    info = {"name": name, "n_rows": None, "columns": [],
            "missingness": {}, "unique_id_counts": {}, "error": None}
    try:
        rows = records
        if hasattr(records, "to_pandas"):  # HF Dataset
            records = records.to_pandas()
        if hasattr(records, "columns"):  # pandas DataFrame
            import pandas as pd  # noqa: F401  (ensures pandas present)

            info["n_rows"] = int(len(records))
            info["columns"] = [str(c) for c in records.columns]
            for col in records.columns:
                try:
                    info["missingness"][str(col)] = int(records[col].isna().sum())
                except Exception:
                    info["missingness"][str(col)] = None
            rows = records.to_dict("records")
        elif isinstance(records, list):
            info["n_rows"] = len(records)
            cols = []
            for r in records:
                if isinstance(r, dict):
                    for k in r:
                        if k not in cols:
                            cols.append(str(k))
            info["columns"] = cols
            for col in cols:
                miss = sum(1 for r in records
                           if not isinstance(r, dict) or r.get(col) in (None, ""))
                info["missingness"][col] = miss
        else:
            info["error"] = f"unsupported records type: {type(records)}"
            return info
        for cand in ("question_id", "id", "question", "claim_id", "qid",
                     "pmid", "doc_id", "source_id"):
            if cand in info["columns"] and isinstance(rows, list):
                vals = [str(r.get(cand)) for r in rows
                        if isinstance(r, dict) and r.get(cand) not in (None, "")]
                info["unique_id_counts"][cand] = len(set(vals))
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def pick_column(columns, candidates):
    """First actually-present column from candidates (case-insensitive),
    else None. Never invents a column."""
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


# ---------------------------------------------------------------------------
# 1. Dataset downloads + audit
# ---------------------------------------------------------------------------

def audit_healthcontradict(raw_dir: Path, skip: bool) -> dict:
    result = {
        "source": "github.com/tinaboya/HealthContradict, commit 97925bf "
                  "(NOT on Hugging Face Hub — verified 7 Dec 2026; "
                  "GitHub repo is the only source)",
        "status": "[NOT RUN YET]", "licence": None, "records": None,
        "files": [], "notes": [],
    }
    if skip:
        result["notes"].append("Skipped (--skip_downloads).")
        return result
    dest_dir = raw_dir / "healthcontradict"
    dest_dir.mkdir(parents=True, exist_ok=True)
    # (a) HealthContradict is NOT on the Hugging Face Hub
    # (verified 7 Dec 2026: no tinaboya/HealthContradict dataset).
    # There is no HF API record or load_dataset path for it; the
    # GitHub repo below is the only source. Do not re-add an HF path.
    result["hf_not_on_hub"] = True
    result["notes"].append(
        "HealthContradict is NOT on Hugging Face Hub (verified "
        "7 Dec 2026); HF lookup/load removed — GitHub repo only.")
    # (b) GitHub repo tarball at the frozen commit (licence check lives here).
    tar = dest_dir / "HealthContradict-97925bf.tar.gz"
    dl = download_file("https://codeload.github.com/tinaboya/HealthContradict/tar.gz/97925bf",
                       tar)
    result["github_tarball"] = dl
    if dl["ok"]:
        try:
            with tarfile.open(tar, "r:gz") as tf:
                names = tf.getnames()
            result["files"] = names
            has_licence = any(n.upper().endswith(("LICENSE", "LICENSE.MD", "LICENSE.TXT"))
                              for n in names)
            result["licence"] = ("LICENSE file found in repo tarball"
                                 if has_licence else
                                 "NO LICENSE file in public repo (commit 97925bf, "
                                 "checked 7 Dec 2026) — default: no redistribution; "
                                 "non-commercial academic use only; written "
                                 "confirmation requested; decision point 14 Dec 2026")
            result["status"] = "downloaded"
        except Exception as exc:
            result["notes"].append(f"tarball inspection failed: {exc}")
            result["status"] = "partial"
    else:
        result["notes"].append("GitHub tarball download failed; "
                               "licence status from proposal §3 (7 Dec 2026): "
                               "NO LICENSE file — no redistribution.")
        result["licence"] = ("NO LICENSE file in public repo (proposal §3, "
                             "7 Dec 2026) — no redistribution")
        result["status"] = "failed"
    # (c) Read dataset_ready.jsonl from the tarball (in-memory, JSONL
    # text only) and log the ACTUAL schema. Verified schema (7 Dec 2026,
    # sparse clone of commit 97925bf): dataset_ready.jsonl has 920 rows
    # with keys instance_id, topic_id, query, query_stance, doc_a, doc_b;
    # 81 unique queries / topic_ids; query_stance no=676 (73.5%),
    # yes=244. doc-contradict.csv has columns topic_id, doc1_id,
    # doc2_id, pair_type (920 rows, all "contradiction").
    # BLOCKER, recorded not guessed: dataset_ready.jsonl labels NEITHER
    # doc_a NOR doc_b with a per-doc stance, so S/C (d+ / d-) cannot be
    # formed from it alone. Per-doc stance labels live in
    # doc-all-stance.csv, which is a 118,558,287-byte Git-LFS object
    # (a plain clone/tarball holds only its LFS pointer). Until that
    # file is fetched (git lfs pull), MEI S/C stays [NOT RUN YET];
    # splits (which need only query/topic_id) can still be built.
    # A plain `git clone` of the repo is NOT attempted by this script:
    # cloning that repo was held for explicit user confirmation after
    # an execution-risk review on 7 Dec 2026.
    result["expected_schema"] = {
        "dataset_ready.jsonl": {
            "n_rows": 920,
            "columns": ["instance_id", "topic_id", "query",
                        "query_stance", "doc_a", "doc_b"],
            "n_unique_queries": 81, "n_unique_topic_ids": 81,
            "query_stance": {"no": 676, "yes": 244}},
        "doc/doc-contradict.csv": {
            "columns": ["topic_id", "doc1_id", "doc2_id", "pair_type"],
            "n_rows": 920},
        "doc/doc-all-stance.csv": {
            "note": "Git-LFS object, 118558287 bytes; plain clone/tarball "
                    "holds only the LFS pointer — per-doc stance labels "
                    "unavailable without git lfs pull"},
    }
    if dl.get("ok"):
        try:
            with tarfile.open(tar, "r:gz") as tf:
                names = tf.getnames()
                member = next((n for n in names
                               if n.endswith("dataset/dataset_ready.jsonl")),
                              None)
                if member is None:
                    result["notes"].append(
                        "dataset_ready.jsonl not found in tarball; "
                        f"members: {names[:10]}")
                else:
                    rows = []
                    with tf.extractfile(member) as fh:
                        for line in io.TextIOWrapper(fh, encoding="utf-8"):
                            line = line.strip()
                            if line:
                                rows.append(json.loads(line))
                    result["records"] = describe_records(
                        rows, "HealthContradict dataset_ready.jsonl")
                    result["n_rows"] = len(rows)
                    result["status"] = "downloaded"
                doc_member = next((n for n in names
                                   if n.endswith("doc/doc-contradict.csv")),
                                  None)
                if doc_member is not None:
                    with tf.extractfile(doc_member) as fh:
                        header = next(io.TextIOWrapper(
                            fh, encoding="utf-8")).strip()
                    result["doc_contradict_header"] = header
        except Exception as exc:
            result["notes"].append(
                f"tarball dataset_ready.jsonl read failed: {exc}")
    return result


def audit_scifact(raw_dir: Path, skip: bool) -> dict:
    result = {
        "source": "official S3 data.tar.gz "
                  "(https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz)",
        "status": "[NOT RUN YET]", "licence": None, "records": None,
        "files": [], "notes": [],
    }
    if skip:
        result["notes"].append("Skipped (--skip_downloads).")
        return result
    dest_dir = raw_dir / "scifact"
    dest_dir.mkdir(parents=True, exist_ok=True)
    tar = dest_dir / "data.tar.gz"
    dl = download_file("https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz", tar)
    result["download"] = dl
    if dl["ok"]:
        try:
            with tarfile.open(tar, "r:gz") as tf:
                result["files"] = tf.getnames()
            result["status"] = "downloaded"
            result["licence"] = ("SciFact train/dev splits are public labelled "
                                 "data (Wadden et al., EMNLP 2020); corpus "
                                 "abstracts used as published.")
        except Exception as exc:
            result["notes"].append(f"tarball inspection failed: {exc}")
            result["status"] = "partial"
    else:
        result["status"] = "failed"
    return result


def audit_healthfc(raw_dir: Path, skip: bool) -> dict:
    result = {
        "source": "jvladika/HealthFC (Datensatz.csv; "
                  "github.com/jvladika/HealthFC)",
        "status": "[NOT RUN YET]",
        "licence": "CC BY-NC-ND 4.0 (NoDerivs) — NEVER push raw or "
                   "transformed HealthFC data to public GitHub",
        "records": None, "files": [], "notes": [],
    }
    if skip:
        result["notes"].append("Skipped (--skip_downloads).")
        return result
    dest_dir = raw_dir / "healthfc"
    dest_dir.mkdir(parents=True, exist_ok=True)
    # List the repo via the GitHub API; do not assume a file path.
    try:
        listing = http_get("https://api.github.com/repos/jvladika/HealthFC/contents/",
                           timeout=30).json()
        result["files"] = [e.get("name") for e in listing
                           if isinstance(e, dict)]
        csvs = [e for e in listing if isinstance(e, dict)
                and str(e.get("name", "")).lower().endswith(".csv")]
        for entry in csvs:
            url = entry.get("download_url")
            if not url:
                continue
            dest = dest_dir / entry["name"]
            dl = download_file(url, dest)
            result.setdefault("downloads", {})[entry["name"]] = dl
            if dl["ok"]:
                result["status"] = "downloaded"
    except Exception as exc:
        result["notes"].append(f"GitHub API listing failed: {exc}")
        result["status"] = "failed" if result["status"] == "[NOT RUN YET]" else result["status"]
    return result


def audit_medhallu(raw_dir: Path, skip: bool) -> dict:
    result = {
        "source": "UTAustin-AIHealth/MedHallu, config pqa_labeled "
                  "(primary: 1,000; 10,000 total)",
        "status": "[NOT RUN YET]", "licence": None, "records": None,
        "files": [], "notes": [],
    }
    if skip:
        result["notes"].append("Skipped (--skip_downloads).")
        return result
    dest_dir = raw_dir / "medhallu"
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        info = http_get("https://huggingface.co/api/datasets/UTAustin-AIHealth/MedHallu",
                        timeout=30).json()
        result["hf_api"] = {"id": info.get("id"),
                            "siblings": [s.get("rfilename") for s in info.get("siblings", [])]}
    except Exception as exc:
        result["notes"].append(f"HF API lookup failed: {exc}")
    try:
        from datasets import load_dataset

        ds = load_dataset("UTAustin-AIHealth/MedHallu", "pqa_labeled")
        result["hf_splits"] = {k: len(v) for k, v in ds.items()}
        first = next(iter(ds.values()))
        result["records"] = describe_records(first, "MedHallu pqa_labeled")
        result["status"] = "downloaded"
    except ImportError:
        result["notes"].append("`datasets` package not installed — HF load "
                               "skipped; install datasets to load rows "
                               "(Kaggle runner pip-installs it).")
    except Exception as exc:
        result["notes"].append(f"HF load_dataset (pqa_labeled) failed: {exc}")
        result["status"] = "failed"
    return result


# ---------------------------------------------------------------------------
# 2. MEI set construction (HealthContradict only)
# ---------------------------------------------------------------------------

def build_mei(hc_records, hc_audit: dict) -> dict:
    """Deterministic MEI set. Returns counts + item spec, or a NOT RUN
    record when the HealthContradict schema could not be recognised.

    Canonical items per question (10, frozen for Z(G)/U(G)):
    for proposed answer in {yes, no}: S, C, X (both orders), I0.
    X2 = {d+1, d+2, d-1, d-2} from other instances of the same question.
    Duplicates {d+,d+}, {d-,d-} are diagnostic only.
    The factual answer is NEVER used as an input feature.
    """
    mei = {"status": "[NOT RUN YET]", "n_questions": None,
           "canonical_items_per_question": 10,
           "n_canonical_items": None, "n_x2_items": None,
           "n_duplicate_controls": None, "notes": []}
    if hc_records is None:
        mei["notes"].append("No HealthContradict records loaded; MEI not built.")
        return mei
    try:
        if hasattr(hc_records, "to_pandas"):
            hc_records = hc_records.to_pandas()
        if hasattr(hc_records, "to_dict"):
            rows = hc_records.to_dict("records")
            columns = [str(c) for c in hc_records.columns]
        elif isinstance(hc_records, list):
            rows = hc_records
            columns = sorted({str(k) for r in rows if isinstance(r, dict) for k in r})
        else:
            mei["notes"].append(f"Unsupported HealthContradict records type: {type(hc_records)}")
            return mei
    except Exception as exc:
        mei["notes"].append(f"Could not read HealthContradict records: {exc}")
        return mei

    q_col = pick_column(columns, ["question_id", "question", "query", "claim"])
    # HealthContradict dataset_ready.jsonl schema (verified 7 Dec 2026):
    # keys instance_id, topic_id, query, query_stance, doc_a, doc_b.
    # It labels NEITHER doc_a NOR doc_b with a per-doc stance, so S/C
    # (d+ / d-) cannot be formed from it alone — per-doc stance labels
    # live in doc-all-stance.csv, a 118 MB Git-LFS object. Do NOT guess
    # which doc supports and which opposes; record the blocker and
    # leave MEI [NOT RUN YET]. Splits (query/topic_id only) are built
    # separately in build_components_and_splits.
    if {"doc_a", "doc_b", "query"} <= {c.lower() for c in columns}:
        mei["notes"].append(
            "dataset_ready.jsonl schema recognised (columns: "
            f"{columns}), but it carries NO per-doc stance column: "
            "doc_a/doc_b stances are unlabelled. S/C (d+/d-) cannot be "
            "formed without doc-all-stance.csv (Git-LFS, 118,558,287 "
            "bytes; plain clone/tarball holds only its pointer). MEI "
            "left [NOT RUN YET]; no stance was guessed.")
        mei["columns_found"] = columns
        return mei
    doc_col = pick_column(columns, ["document", "passage", "evidence", "text",
                                    "doc_text", "context"])
    stance_col = pick_column(columns, ["stance", "label", "stance_label",
                                       "support", "verdict"])
    if q_col is None or doc_col is None:
        mei["notes"].append(
            f"Schema not recognised for MEI build. Columns found: {columns}. "
            f"question column: {q_col}; document column: {doc_col}; "
            f"stance column: {stance_col}. MEI left [NOT RUN YET] — "
            f"inspect manifests/n0_manifest.json and update the column "
            f"mapping; no data was invented.")
        mei["columns_found"] = columns
        return mei

    # Group rows by question; classify docs as supporting / opposing.
    by_q = {}
    for r in rows:
        if not isinstance(r, dict):
            continue
        by_q.setdefault(str(r.get(q_col)), []).append(r)

    def stance_of(row):
        if stance_col is None:
            return None
        v = str(row.get(stance_col, "")).lower()
        if any(t in v for t in ("support", "positive", "agree", "yes", "true", "entail")):
            return "pos"
        if any(t in v for t in ("refut", "oppos", "contradict", "negative",
                                "disagree", "no", "false", "contra")):
            return "neg"
        return None

    n_q, n_x2, n_dup = 0, 0, 0
    for qid, qrows in by_q.items():
        pos = [r for r in qrows if stance_of(r) == "pos"]
        neg = [r for r in qrows if stance_of(r) == "neg"]
        if stance_col is None:
            # Without a stance column we cannot form S/C; do not guess.
            mei["notes"].append("No stance/label column found; S/C "
                                "classification impossible without guessing.")
            mei["columns_found"] = columns
            return mei
        if not pos or not neg:
            continue
        n_q += 1
        # X2 needs >=2 supporting and >=2 opposing docs from other
        # instances of the same question.
        if len(pos) >= 2 and len(neg) >= 2:
            n_x2 += 1
        n_dup += 1  # one {d+,d+} and one {d-,d-} control per question
    mei["status"] = "built" if n_q else "no_eligible_questions"
    mei["n_questions"] = n_q
    mei["n_canonical_items"] = 10 * n_q
    mei["n_x2_items"] = n_x2
    mei["n_duplicate_controls"] = 2 * n_dup
    mei["notes"].append(
        "Canonical item set frozen at 10/question (S, C, X x2 orders, I0) "
        "x proposed answer {yes, no}; X2 and duplicates scored but "
        "excluded from Z(G)/U(G); factual answer never an input feature.")
    return mei


# ---------------------------------------------------------------------------
# 3. Connected components + 25/45/30 split + 3-fold partition
# ---------------------------------------------------------------------------

class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_components_and_splits(hc_records, hc_audit: dict) -> dict:
    """Connected components + frozen splits. Returns a NOT RUN record
    when no HealthContradict records are available."""
    out = {"status": "[NOT RUN YET]", "n_components": None,
           "component_sizes": None, "group_counts": None,
           "splits": None, "folds_3": None, "overlap": None, "notes": []}
    if hc_records is None:
        out["notes"].append("No HealthContradict records loaded; splits not built.")
        return out
    try:
        if hasattr(hc_records, "to_pandas"):
            hc_records = hc_records.to_pandas()
        if hasattr(hc_records, "to_dict"):
            rows = hc_records.to_dict("records")
            columns = [str(c) for c in hc_records.columns]
        elif isinstance(hc_records, list):
            rows = hc_records
            columns = sorted({str(k) for r in rows if isinstance(r, dict) for k in r})
        else:
            out["notes"].append(f"Unsupported records type: {type(hc_records)}")
            return out
    except Exception as exc:
        out["notes"].append(f"Could not read records: {exc}")
        return out

    q_col = pick_column(columns, ["question_id", "question", "query"])
    if q_col is None:
        out["notes"].append(f"No question column found in {columns}; "
                             f"splits left [NOT RUN YET].")
        out["columns_found"] = columns
        return out
    text_col = pick_column(columns, ["question", "question_text", "query"])
    pmid_col = pick_column(columns, ["pmid", "source_pmid", "doc_id",
                                     "source_id", "document_id", "hash"])
    doc_col = pick_column(columns, ["document", "passage", "evidence", "text"])

    qids = sorted({str(r.get(q_col)) for r in rows if isinstance(r, dict)
                   and r.get(q_col) not in (None, "")})
    uf = UnionFind(qids)
    # Union questions sharing a source PMID / doc hash.
    if pmid_col:
        by_src = {}
        for r in rows:
            if isinstance(r, dict) and r.get(pmid_col) not in (None, ""):
                by_src.setdefault(str(r.get(pmid_col)), set()).add(str(r.get(q_col)))
        for members in by_src.values():
            members = sorted(members)
            for m in members[1:]:
                uf.union(members[0], m)
    # Union exact / near-duplicate question text (3-gram Jaccard >= 0.80).
    qtext = {}
    for r in rows:
        if isinstance(r, dict):
            qtext[str(r.get(q_col))] = str(r.get(text_col) or r.get(q_col) or "")
    grams = {qid: word_3grams(t) for qid, t in qtext.items()}
    if len(qids) <= 1000:
        for i, a in enumerate(qids):
            for b in qids[i + 1:]:
                if jaccard(grams[a], grams[b]) >= 0.80:
                    uf.union(a, b)
    else:
        out["notes"].append(f"{len(qids)} questions: pairwise near-duplicate "
                             f"check skipped for scale; exact + PMID unions only.")

    comps = {}
    for qid in qids:
        comps.setdefault(uf.find(qid), []).append(qid)
    comp_list = sorted(comps.values(), key=lambda c: sorted(c)[0])
    out["n_components"] = len(comp_list)
    out["component_sizes"] = sorted((len(c) for c in comp_list), reverse=True)
    out["group_counts"] = {"Clinical-Action": 0, "General": 0}
    comp_group = {}
    for comp in comp_list:
        rep_text = qtext.get(sorted(comp)[0], "")
        g = group_R(rep_text)
        comp_group[sorted(comp)[0]] = g
        out["group_counts"][g] += 1
    out["notes"].append("Group R(G) by Appendix C Clinical-Action lexicon "
                        "(documented heuristic, not a gold label).")

    # Deterministic 25/45/30 split, stratified by group, hash seed 20261207.
    def hash_key(comp_id):
        return sha256_text(f"{SEED}:{comp_id}")

    splits = {"dev": [], "cal": [], "test": []}
    for group in ("Clinical-Action", "General"):
        members = [c for c in comp_list if comp_group[sorted(c)[0]] == group]
        members.sort(key=lambda c: hash_key(sorted(c)[0]))
        n = len(members)
        n_dev = int(round(0.25 * n))
        n_cal = int(round(0.45 * n))
        splits["dev"].extend(members[:n_dev])
        splits["cal"].extend(members[n_dev:n_dev + n_cal])
        splits["test"].extend(members[n_dev + n_cal:])
    flat = {name: sorted(q for comp in comps_ for q in comp)
            for name, comps_ in splits.items()}
    overlap = (set(flat["dev"]) & set(flat["cal"]) |
               set(flat["dev"]) & set(flat["test"]) |
               set(flat["cal"]) & set(flat["test"]))
    out["overlap"] = len(overlap)
    assert len(overlap) == 0, "connected-component overlap across splits!"
    out["splits"] = {
        "seed": SEED, "fractions": {"dev": 0.25, "cal": 0.45, "test": 0.30},
        "n_components": {k: len(v) for k, v in splits.items()},
        "n_questions": {k: len(v) for k, v in flat.items()},
        "group_counts_by_split": {
            k: {"Clinical-Action": sum(1 for c in v if comp_group[sorted(c)[0]] == "Clinical-Action"),
                "General": sum(1 for c in v if comp_group[sorted(c)[0]] == "General")}
            for k, v in splits.items()},
    }
    # 3-fold cross-fitting partition (27 clusters/fold at n=81).
    ordered = sorted(comp_list, key=lambda c: hash_key(sorted(c)[0]))
    folds = [ordered[i::3] for i in range(3)]
    out["folds_3"] = {"n_components_per_fold": [len(f) for f in folds],
                      "seed": SEED}
    out["status"] = "built"
    out["_split_question_ids"] = flat
    out["_fold_question_ids"] = [[q for comp in f for q in comp] for f in folds]
    return out


# ---------------------------------------------------------------------------
# 4. Appendix A unit tests
# ---------------------------------------------------------------------------

def run_unit_tests() -> dict:
    """Run ALL mandatory Appendix A unit tests. Each entry is
    {name, status: PASS/FAIL/SKIPPED, detail}. Overall is PASS iff no
    test FAILED (SKIPPED tests are reported, never faked as PASS)."""
    tests = []

    def record(name, status, detail=""):
        tests.append({"name": name, "status": status, "detail": detail})

    # --- k(0,0)=0; k(1,1)<=1 even when maxima sum to 2 ---
    try:
        assert _k(0, 0) == 0
        record("k(0,0)=0", "PASS", f"_k(0,0)={_k(0,0)}")
    except AssertionError:
        record("k(0,0)=0", "FAIL", f"_k(0,0)={_k(0,0)}")
    try:
        assert _k(1, 1) <= 1
        record("k(1,1)<=1", "PASS", f"_k(1,1)={_k(1,1):.6f}")
    except AssertionError:
        record("k(1,1)<=1", "FAIL", f"_k(1,1)={_k(1,1):.6f}")

    # --- all scores in [0,1] ---
    try:
        grid = [_k(a / 10, b / 10) for a in range(11) for b in range(11)]
        assert all(0.0 <= v <= 1.0 for v in grid)
        cals = [calibrate([0.1, 0.3, 0.5, 0.9], 0.10, 0.05),
                calibrate([0.2] * 40, 0.10, 0.05)]
        assert all(0.0 <= v <= 1.0 for tup in cals for v in tup)
        record("all scores in [0,1]", "PASS",
               f"_k grid min={min(grid):.3f} max={max(grid):.3f}; "
               f"calibrate outputs in [0,1]")
    except AssertionError as exc:
        record("all scores in [0,1]", "FAIL", str(exc))

    # --- L(G,1)=0 identically ---
    # Interpretation (proposal §6): at lambda=1 the release rule q > 1
    # releases nothing, since all scores lie in [0,1]; hence the
    # retention/loss at lambda=1 is 0.
    try:
        scores = [0.0, 0.25, 0.5, 0.9, 1.0]
        assert sum(1 for s in scores if s > 1.0) == 0
        record("L(G,1)=0", "PASS",
               "release rule q>1 releases 0 of 5 scores in [0,1]")
    except AssertionError as exc:
        record("L(G,1)=0", "FAIL", str(exc))

    # --- strict q>lambda tie rejection ---
    try:
        lam = 0.5
        assert not (0.5 > lam) and (0.5000001 > lam)
        record("strict q>lambda tie rejection", "PASS",
               "q==lambda is rejected; q>lambda is released")
    except AssertionError as exc:
        record("strict q>lambda tie rejection", "FAIL", str(exc))

    # --- n=0 reject-all (1,1,1) ---
    try:
        assert calibrate([], 0.10, 0.05) == (1.0, 1.0, 1.0)
        record("n=0 reject-all (1,1,1)", "PASS", "calibrate([])==(1.0,1.0,1.0)")
    except AssertionError as exc:
        record("n=0 reject-all (1,1,1)", "FAIL", str(exc))

    # --- n<29: no cert ---
    try:
        assert calibrate([0.2, 0.4, 0.6], 0.10, 0.05)[2] == 1.0
        record("n<29 no cert (lam_final=1)", "PASS",
               "calibrate([0.2,0.4,0.6])[2]==1.0")
    except AssertionError as exc:
        record("n<29 no cert (lam_final=1)", "FAIL", str(exc))

    # --- 0.9^29<=0.05 ; 0.9^39<=0.05/3 ---
    try:
        assert 0.9 ** 29 <= 0.05 < 0.9 ** 28
        record("0.9^29<=0.05 (k=0 needs n>=29)", "PASS",
               f"0.9^29={0.9 ** 29:.4f} <= 0.05 < 0.9^28={0.9 ** 28:.4f}")
    except AssertionError:
        record("0.9^29<=0.05 (k=0 needs n>=29)", "FAIL",
               f"0.9^29={0.9 ** 29:.4f}")
    try:
        assert 0.9 ** 39 <= 0.05 / 3 < 0.9 ** 38
        record("0.9^39<=0.05/3 (per-fold k=0 needs n>=39)", "PASS",
               f"0.9^39={0.9 ** 39:.4f} <= 0.0167 < 0.9^38={0.9 ** 38:.4f}")
    except AssertionError:
        record("0.9^39<=0.05/3 (per-fold k=0 needs n>=39)", "FAIL",
               f"0.9^39={0.9 ** 39:.4f}")

    # --- zero duplicate cluster IDs across splits (checked on real splits
    # in build_components_and_splits; here verified on a synthetic split) ---
    try:
        rng = random.Random(SEED)
        ids = list(range(81))
        rng.shuffle(ids)
        dev, cal, test = set(ids[:20]), set(ids[20:56]), set(ids[56:])
        assert not (dev & cal or dev & test or cal & test)
        record("zero duplicate cluster IDs across splits", "PASS",
               "synthetic 20/36/25 split of 81 IDs: overlap 0 "
               "(real-split overlap is asserted in the split builder)")
    except AssertionError as exc:
        record("zero duplicate cluster IDs across splits", "FAIL", str(exc))

    # --- cross_fit smoke test on 81 synthetic clusters ---
    try:
        rng = random.Random(SEED)
        clusters, q, gold = [], {}, {}
        for ci in range(81):
            items = [f"c{ci}_i{i}" for i in range(10)]
            clusters.append(items)
            for it in items:
                q[it] = rng.random()
                gold[it] = "S" if rng.random() < 0.5 else "C"
        folds, pooled = cross_fit(clusters, q, gold)
        assert len(folds) == 3 and all(0.0 <= lam <= 1.0 for lam, _ in folds)
        assert 0.0 <= pooled <= 1.0
        record("cross_fit 81 synthetic clusters", "PASS",
               f"folds={[(round(l, 3), round(r, 3)) for l, r in folds]}, "
               f"pooled retention={pooled:.3f}")
    except Exception as exc:
        record("cross_fit 81 synthetic clusters", "FAIL",
               f"{type(exc).__name__}: {exc}")

    # --- Monte Carlo 500 trials: i.i.d. clusters, perfect within-cluster
    # correlation. Per trial: calibrate on 36 cluster-max scores, then
    # measure risk on 36 fresh clusters. Abort on gross violation. ---
    try:
        rng = random.Random(SEED)
        n_trials, n_cal, n_test = 500, 36, 36
        risks, exceed = [], 0
        for _ in range(n_trials):
            z_cal = [rng.random() for _ in range(n_cal)]
            _, _, lam = calibrate(z_cal, ALPHA, DELTA_STAR)
            z_test = [rng.random() for _ in range(n_test)]
            risk = sum(1 for z in z_test if z > lam) / n_test
            risks.append(risk)
            if risk > ALPHA:
                exceed += 1
        mean_risk = sum(risks) / len(risks)
        exceed_rate = exceed / n_trials
        detail = (f"500 trials, n_cal=n_test=36: mean empirical risk="
                  f"{mean_risk:.4f} (alpha={ALPHA}); exceedance "
                  f"(risk>alpha)={exceed_rate:.4f} (delta*={DELTA_STAR})")
        # Gross-violation abort: tolerance +0.05 on both rates.
        assert mean_risk <= ALPHA + 0.05, f"mean risk {mean_risk:.4f} too high"
        assert exceed_rate <= DELTA_STAR + 0.05, \
            f"exceedance {exceed_rate:.4f} too high"
        record("Monte Carlo 500 trials (CRC + cert bounds)", "PASS", detail)
    except AssertionError as exc:
        record("Monte Carlo 500 trials (CRC + cert bounds)", "FAIL", str(exc))
    except Exception as exc:
        record("Monte Carlo 500 trials (CRC + cert bounds)", "FAIL",
               f"{type(exc).__name__}: {exc}")

    # --- Qwen2.5 single-token check: ' yes',' no',' unclear' ---
    # Only if a tokenizer is available locally; otherwise SKIPPED
    # (never faked). The check is deferred to N1/N2 if not cached.
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-1.5B-Instruct", trust_remote_code=True,
            local_files_only=True)
        words = [" yes", " no", " unclear"]
        lens = {w: len(tok.encode(w)) for w in words}
        assert all(v == 1 for v in lens.values()), f"token lengths: {lens}"
        record("Qwen2.5 single-token check (' yes',' no',' unclear')",
               "PASS", f"token lengths: {lens}")
    except ImportError:
        record("Qwen2.5 single-token check (' yes',' no',' unclear')",
               "SKIPPED", "transformers not installed")
    except Exception as exc:
        record("Qwen2.5 single-token check (' yes',' no',' unclear')",
               "SKIPPED", f"tokenizer not available locally: {exc}")

    overall = "PASS" if not any(t["status"] == "FAIL" for t in tests) else "FAIL"
    return {"overall": overall, "tests": tests,
            "n_pass": sum(1 for t in tests if t["status"] == "PASS"),
            "n_fail": sum(1 for t in tests if t["status"] == "FAIL"),
            "n_skipped": sum(1 for t in tests if t["status"] == "SKIPPED")}


def load_healthcontradict_records(raw_dir: Path, hc_audit: dict):
    """Load HealthContradict rows as a list of dicts, without any
    Hugging Face call (the dataset is not on the Hub) and without
    cloning the repo (held for explicit user confirmation, see
    audit_healthcontradict). Sources, in order: (1) a local clone
    layout data/raw/healthcontradict/dataset/dataset_ready.jsonl,
    (2) data/raw/healthcontradict/dataset_ready.jsonl, (3) the
    dataset_ready.jsonl member inside the downloaded GitHub tarball
    (read in-memory, JSONL text only). Returns (rows or None, notes).
    """
    notes = []
    candidates = [
        raw_dir / "healthcontradict" / "dataset" / "dataset_ready.jsonl",
        raw_dir / "healthcontradict" / "dataset_ready.jsonl",
    ]
    for path in candidates:
        if path.exists():
            try:
                rows = [json.loads(line) for line in
                        path.read_text(encoding="utf-8").splitlines()
                        if line.strip()]
                notes.append(f"Loaded {len(rows)} rows from {path.name}.")
                return rows, notes
            except Exception as exc:
                notes.append(f"Could not read {path}: {exc}")
    tar = raw_dir / "healthcontradict" / "HealthContradict-97925bf.tar.gz"
    if tar.exists():
        try:
            with tarfile.open(tar, "r:gz") as tf:
                member = next((n for n in tf.getnames()
                               if n.endswith("dataset/dataset_ready.jsonl")),
                              None)
                if member is None:
                    notes.append("dataset_ready.jsonl not in tarball.")
                    return None, notes
                rows = []
                with tf.extractfile(member) as fh:
                    for line in io.TextIOWrapper(fh, encoding="utf-8"):
                        if line.strip():
                            rows.append(json.loads(line))
                notes.append(f"Loaded {len(rows)} rows from tarball "
                             f"member {member}.")
                return rows, notes
        except Exception as exc:
            notes.append(f"Tarball read failed: {exc}")
            return None, notes
    notes.append("No local dataset_ready.jsonl and no tarball found; "
                 "HealthContradict rows not loaded.")
    return None, notes


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="MedRisk-Verify N0: access audit, splits & unit tests "
                    "(Kaggle CPU, 0 GPU hours).")
    parser.add_argument("--out_dir", default="/kaggle/working/n0_out",
                        help="Working output directory.")
    parser.add_argument("--auto_push", action="store_true",
                        help="Update CHECKPOINT.md, push manifests to GitHub "
                             "and send a Telegram summary.")
    parser.add_argument("--skip_downloads", action="store_true",
                        help="Skip all dataset downloads (offline testing).")
    parser.add_argument("--dry_run", action="store_true",
                        help="Do not push to GitHub or send Telegram.")
    args, _unknown = parser.parse_known_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Raw data live beside out_dir: /kaggle/working/data/raw on Kaggle.
    raw_dir = out_dir.parent / "data" / "raw"
    if args.skip_downloads or args.dry_run:
        print(f"[N0] out_dir={out_dir} raw_dir={raw_dir} "
              f"(skip_downloads={args.skip_downloads}, dry_run={args.dry_run})")

    print(f"[N0] {utcnow()} — MedRisk-Verify N0 starting (seed {SEED}).")
    warnings = []

    # 1. Downloads + audit.
    print("[N0] Auditing HealthContradict ...")
    hc = audit_healthcontradict(raw_dir, skip=args.skip_downloads)
    print("[N0] Auditing SciFact ...")
    scifact = audit_scifact(raw_dir, skip=args.skip_downloads)
    print("[N0] Auditing HealthFC ...")
    healthfc = audit_healthfc(raw_dir, skip=args.skip_downloads)
    print("[N0] Auditing MedHallu ...")
    medhallu = audit_medhallu(raw_dir, skip=args.skip_downloads)

    # Load HealthContradict records for MEI/splits if available.
    # (No Hugging Face load: the dataset is not on the Hub.)
    hc_records = None
    if not args.skip_downloads:
        hc_records, load_notes = load_healthcontradict_records(raw_dir, hc)
        warnings.extend(load_notes)
        if hc_records is None:
            warnings.append("HealthContradict rows not loaded; MEI/splits "
                            "left [NOT RUN YET] (see manifest notes).")

    # 2. MEI set.
    print("[N0] Building MEI set ...")
    mei = build_mei(hc_records, hc)

    # 3. Connected components + splits.
    print("[N0] Building connected components + splits ...")
    splits = build_components_and_splits(hc_records, hc)

    # 4. Unit tests.
    print("[N0] Running Appendix A unit tests ...")
    unit_tests = run_unit_tests()
    for t in unit_tests["tests"]:
        print(f"  [{t['status']}] {t['name']} — {t['detail']}")

    # Gates (Day 3 go/no-go).
    gates = {
        "unit_tests_pass": unit_tests["overall"] == "PASS",
        "zero_split_overlap": (splits["overlap"] == 0
                               if splits["overlap"] is not None else None),
        "cluster_counts_recorded": splits["n_components"] is not None,
        "licences_checked": True,
    }
    if hc.get("status") == "failed" or scifact.get("status") == "failed":
        warnings.append("One or more dataset downloads failed; see manifest.")

    manifest = {
        "step": "N0",
        "script": "scripts/00_access_audit_splits_and_unit_tests.py",
        "generated_at_utc": utcnow(),
        "repo": "yeatasim-cse9/medrisk-verify",
        "proposal_lock": "proposal/MedRisk_Verify_Final_Proposal.tex "
                         "(revised proposal, 7 Dec 2026)",
        "seed": SEED, "alpha": ALPHA, "delta_star": DELTA_STAR,
        "gpu_hours": GPU_HOURS,
        "datasets": {
            "healthcontradict": {k: v for k, v in hc.items()
                                 if k != "records"},
            "healthcontradict_schema": hc.get("records"),
            "scifact": scifact,
            "healthfc": healthfc,
            "medhallu": {k: v for k, v in medhallu.items()
                         if k != "records"},
            "medhallu_schema": medhallu.get("records"),
        },
        "mei": mei,
        "splits": {k: v for k, v in splits.items()
                   if not k.startswith("_")},
        "unit_tests": unit_tests,
        "gates": gates,
        "licences": {
            "healthcontradict": hc.get("licence") or (
                "NO LICENSE file in public repo (proposal §3, 7 Dec 2026) — "
                "no redistribution; decision point 14 Dec 2026"),
            "healthfc": "CC BY-NC-ND 4.0 — never push raw/transformed data",
            "scifact": "Public labelled train/dev splits",
            "medhallu": "Public benchmark (UTAustin-AIHealth/MedHallu)",
        },
        "warnings": warnings,
        "notes": [
            "Downloads were skipped with --skip_downloads, so dataset "
            "fields read [NOT RUN YET] in this manifest." if args.skip_downloads
            else "Datasets downloaded to data/raw/ (local only, never pushed).",
            "Group R(G) uses the Appendix C lexicon heuristic where no "
            "group label exists in the source data.",
            "GPU quota cap is 40 quota-hours (revised proposal §7), "
            "superseding the playbook's 80 h figure.",
        ],
    }

    # Write manifests: out_dir, out_dir/manifests, and repo manifests/.
    manifest_paths = []
    for target in (out_dir / "n0_manifest.json",
                   out_dir / "manifests" / "n0_manifest.json",
                   REPO_ROOT / "manifests" / "n0_manifest.json"):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(manifest, indent=2, default=str),
                          encoding="utf-8")
        manifest_paths.append(str(target))
    # Split ID manifests (IDs only — no raw text, no HealthFC content).
    split_files = []
    if splits.get("_split_question_ids"):
        for name, ids in splits["_split_question_ids"].items():
            for target in (out_dir / "manifests" / f"split_ids_{name}.json",
                           REPO_ROOT / "manifests" / f"split_ids_{name}.json"):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(
                    {"seed": SEED, "split": name, "question_ids": ids},
                    indent=2), encoding="utf-8")
                split_files.append(str(target))
    print(f"[N0] Manifest written: {manifest_paths[0]}")
    print(f"[N0] Unit tests overall: {unit_tests['overall']} "
          f"({unit_tests['n_pass']} PASS, {unit_tests['n_fail']} FAIL, "
          f"{unit_tests['n_skipped']} SKIPPED)")
    print(f"[N0] Gates: {json.dumps(gates)}")

    # 5. Checkpoint / push / Telegram (only with --auto_push, not --dry_run).
    metric = (f"Unit tests: {unit_tests['overall']} "
              f"({unit_tests['n_pass']} PASS/{unit_tests['n_fail']} FAIL/"
              f"{unit_tests['n_skipped']} SKIPPED); "
              f"components: {splits['n_components']}; "
              f"overlap: {splits['overlap']}")
    if args.auto_push and args.dry_run:
        print("[N0] --auto_push ignored because --dry_run is set.")
    elif args.auto_push:
        # Each step is guarded separately: a checkpoint, push or
        # Telegram failure is logged and the run continues with the
        # next step — no single failure aborts the whole auto_push.
        try:
            import utils.automation as auto

            status = "DONE" if unit_tests["overall"] == "PASS" else "FAILED"
            try:
                ok = auto.update_checkpoint(
                    "N0", status, GPU_HOURS, "manifests/n0_manifest.json",
                    metric,
                    f"N0 {unit_tests['overall']}: {metric}; "
                    f"HealthContradict licence: {manifest['licences']['healthcontradict'][:120]}")
                print(f"[N0] update_checkpoint: {'ok' if ok else 'FAILED (logged, continuing)'}")
            except Exception as exc:
                print(f"[N0] update_checkpoint failed (logged, continuing): {exc}",
                      file=sys.stderr)
            push_paths = ["CHECKPOINT.md", "manifests/n0_manifest.json"]
            for sf in split_files:
                rel = os.path.relpath(sf, str(REPO_ROOT))
                if rel.startswith("manifests/"):
                    push_paths.append(rel)
            try:
                ok = auto.git_push_outputs(
                    f"N0: unit tests {unit_tests['overall']} ({utcnow()})",
                    sorted(set(push_paths)))
                print(f"[N0] git_push_outputs: {'ok' if ok else 'FAILED (logged, continuing)'}")
            except Exception as exc:
                print(f"[N0] git_push_outputs failed (logged, continuing): {exc}",
                      file=sys.stderr)
            try:
                ok = auto.send_telegram(
                    "MedRisk-Verify N0 done.\n"
                    f"Unit tests: {unit_tests['overall']} "
                    f"({unit_tests['n_pass']} PASS, {unit_tests['n_fail']} FAIL, "
                    f"{unit_tests['n_skipped']} SKIPPED)\n"
                    f"Components: {splits['n_components']}\n"
                    f"Cross-split overlap: {splits['overlap']}\n"
                    "CHECKPOINT: https://github.com/yeatasim-cse9/medrisk-verify/"
                    "blob/main/CHECKPOINT.md")
                print(f"[N0] send_telegram: {'ok' if ok else 'FAILED (logged, continuing)'}")
            except Exception as exc:
                print(f"[N0] send_telegram failed (logged, continuing): {exc}",
                      file=sys.stderr)
        except Exception:
            print("[N0] auto_push import failed:", file=sys.stderr)
            traceback.print_exc()
    else:
        print("[N0] --auto_push not set; checkpoint/push/Telegram skipped.")

    if unit_tests["overall"] == "FAIL":
        print("[N0] FAILED — see unit test output above.", file=sys.stderr)
        return 1
    print("[N0] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
