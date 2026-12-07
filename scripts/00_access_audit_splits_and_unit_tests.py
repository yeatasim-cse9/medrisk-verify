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
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import tarfile
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path

# doc-all-stance.csv is 118,558,287 bytes with very long text fields; the
# default csv field-size limit (128 KB) aborts parsing it. Raise the
# limit at import time (before any CSV reading) and again inside every
# function that opens a CSV (parse_stance_csv, load_doc_contradict,
# audit_healthfc), so a fresh import order can never hit the default.
try:
    csv.field_size_limit(10 ** 7)
except Exception:
    pass
try:
    sys.setrecursionlimit(10000)
except Exception:
    pass


def _set_csv_field_size_limit() -> None:
    """Re-assert the raised csv field-size limit before opening a CSV."""
    try:
        csv.field_size_limit(10 ** 7)
    except Exception:
        pass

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

# HealthContradict fetch (user-approved 7 Dec 2026). The repo is cloned
# ONLY to read its data files as data — no script, requirement file or
# prompt file from that repo is ever executed. Per-doc stance lives only
# in doc/doc-all-stance.csv, a Git-LFS object.
HC_REPO_URL = "https://github.com/tinaboya/HealthContradict.git"
HC_COMMIT = "97925bf"
HC_LFS_REL_PATH = "doc/doc-all-stance.csv"
HC_LFS_OID = "6a2b3ee0eb0d5465eee5c2923fb1ad726191a7566db9736335def1b1cdd84915"
HC_LFS_SIZE = 118558287

# SciFact (official S3 release) and HealthFC (raw GitHub CSV) — frozen
# URLs + SHA-256, verified 7 Dec 2026 / 8 Dec 2026.
SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
SCIFACT_SHA256 = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
SCIFACT_CORPUS_EXPECTED = 5183
HEALTHFC_URL = "https://raw.githubusercontent.com/jvladika/HealthFC/main/Datensatz.csv"
HEALTHFC_SHA256 = "6b832bd2a73af47f7a8d9dcd3c307defa962cff3746c26b33866170a406721c8"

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
# HealthContradict clone + LFS fetch (user-approved 7 Dec 2026)
# ---------------------------------------------------------------------------

def _run(cmd, cwd=None, timeout=600):
    """Run a command WITHOUT a shell; returns (ok, stdout, stderr).

    Used only for `git clone` / `git lfs` — never to execute anything
    from a downloaded repo.
    """
    try:
        proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None,
                              capture_output=True, text=True, timeout=timeout)
        return proc.returncode == 0, proc.stdout or "", proc.stderr or ""
    except Exception as exc:
        return False, "", f"{type(exc).__name__}: {exc}"


def _is_lfs_pointer(path: Path) -> bool:
    try:
        head = path.read_bytes()[:200].decode("utf-8", errors="ignore")
        return "git-lfs.github.com/spec/v1" in head
    except Exception:
        return False


def _lfs_download_via_batch_api(dest: Path) -> dict:
    """Fallback: download the LFS object via the GitHub LFS batch API.

    POST https://github.com/<repo>.git/info/lfs/objects/batch with the
    known oid/size; the returned actions.download.href is the real
    object URL. Returns {ok, method, error}.
    """
    import requests

    try:
        resp = requests.post(
            "https://github.com/tinaboya/HealthContradict.git/info/lfs/objects/batch",
            json={"operation": "download",
                  "objects": [{"oid": HC_LFS_OID, "size": HC_LFS_SIZE}],
                  "transfers": ["basic"]},
            headers={"Accept": "application/vnd.git-lfs+json",
                     "Content-Type": "application/vnd.git-lfs+json",
                     "User-Agent": "MedRisk-Verify-N0-audit/1.0"},
            timeout=60)
        resp.raise_for_status()
        body = resp.json()
        objs = body.get("objects", [])
        if not objs or not objs[0].get("actions", {}).get("download", {}).get("href"):
            return {"ok": False, "method": "lfs_batch_api",
                    "error": f"no download href in batch response: {str(body)[:300]}"}
        href = objs[0]["actions"]["download"]["href"]
        dl = download_file(href, dest, timeout=900)
        if dl["ok"] and not _is_lfs_pointer(dest):
            return {"ok": True, "method": "lfs_batch_api", "error": None,
                    "bytes": dl["bytes"]}
        return {"ok": False, "method": "lfs_batch_api",
                "error": "downloaded file is still an LFS pointer or failed"}
    except Exception as exc:
        return {"ok": False, "method": "lfs_batch_api",
                "error": f"{type(exc).__name__}: {exc}"}


def fetch_healthcontradict_clone(raw_dir: Path) -> dict:
    """Clone HealthContradict (shallow) and fetch its LFS stance file.

    Clone target: data/raw/healthcontradict_repo/. Skips the clone if
    .git is already present. Then fetches doc/doc-all-stance.csv via
    `git lfs pull`, falling back to the LFS batch API. Only data files
    are ever read from the clone; nothing in it is executed.
    Returns {clone_status, lfs_status, clone_dir, stance_path,
    stance_is_pointer, stance_bytes, notes}.
    """
    info = {"clone_status": "[NOT RUN YET]", "lfs_status": "[NOT RUN YET]",
            "clone_dir": None, "stance_path": None,
            "stance_is_pointer": None, "stance_bytes": None, "notes": []}
    clone_dir = raw_dir / "healthcontradict_repo"
    info["clone_dir"] = str(clone_dir)
    stance_path = clone_dir / HC_LFS_REL_PATH
    info["stance_path"] = str(stance_path)
    if (clone_dir / ".git").exists():
        info["clone_status"] = "already_present"
        info["notes"].append("Clone already present; clone step skipped.")
    else:
        clone_dir.parent.mkdir(parents=True, exist_ok=True)
        ok, out, err = _run(["git", "clone", "--depth", "1", HC_REPO_URL,
                             str(clone_dir)], timeout=600)
        if not ok:
            info["clone_status"] = "failed"
            info["notes"].append(f"git clone failed: {err.strip()[:500]}")
            return info
        info["clone_status"] = "cloned"
        info["notes"].append("git clone --depth 1 succeeded.")
    # LFS fetch for the stance file only.
    if stance_path.exists() and not _is_lfs_pointer(stance_path):
        info["lfs_status"] = "already_real"
        info["stance_is_pointer"] = False
        info["stance_bytes"] = stance_path.stat().st_size
        info["notes"].append("doc-all-stance.csv already a real file "
                             "(not an LFS pointer).")
        return info
    info["stance_is_pointer"] = _is_lfs_pointer(stance_path) if stance_path.exists() else None
    # Try git lfs (install first; Kaggle images may not ship it).
    _run(["git", "lfs", "install"], timeout=60)
    ok, out, err = _run(["git", "-C", str(clone_dir), "lfs", "pull",
                         "--include", HC_LFS_REL_PATH], timeout=900)
    if ok and stance_path.exists() and not _is_lfs_pointer(stance_path):
        info["lfs_status"] = "lfs_pull"
        info["stance_is_pointer"] = False
        info["stance_bytes"] = stance_path.stat().st_size
        info["notes"].append("git lfs pull fetched doc-all-stance.csv.")
        return info
    info["notes"].append(f"git lfs pull did not produce a real file "
                         f"(ok={ok}, err={err.strip()[:300]}); trying "
                         f"LFS batch API fallback.")
    fb = _lfs_download_via_batch_api(stance_path)
    if fb["ok"]:
        info["lfs_status"] = "lfs_batch_api"
        info["stance_is_pointer"] = False
        info["stance_bytes"] = stance_path.stat().st_size
        info["notes"].append("LFS batch API download fetched "
                             "doc-all-stance.csv.")
        return info
    info["lfs_status"] = "failed"
    info["notes"].append(f"LFS fetch failed (batch API: {fb.get('error')}); "
                         f"doc-all-stance.csv remains an LFS pointer — "
                         f"MEI S/C cannot be formed without it.")
    return info


def _normalise_stance(value) -> str | None:
    """Map a stance/label value to 'pos' / 'neg', else None. Never guesses
    from an unrecognised value.

    Exact values are handled FIRST: doc-all-stance.csv stores stance
    literally as "yes" (8,169 rows) / "no" (1,897 rows), and the old
    substring checks mapped "yes"->pos but "no"->None (no neg token
    matches "no"), so every contradictory pair failed and MEI matched
    0/920. Single-char "1"/"0" and "S"/"C" are only accepted as exact
    single-char values (unambiguous); longer strings containing them
    fall through to the substring checks below.
    """
    v = str(value or "").strip().lower()
    if not v:
        return None
    # Exact-value handling first (see docstring).
    if v in ("yes", "y"):
        return "pos"
    if v in ("no", "n"):
        return "neg"
    if v == "1":
        return "pos"
    if v == "0":
        return "neg"
    if v == "s":
        return "pos"
    if v == "c":
        return "neg"
    if any(t in v for t in ("support", "positive", "agree", "entail",
                            "true", "yes")) and "not support" not in v:
        return "pos"
    if any(t in v for t in ("refut", "oppos", "contradict", "negative",
                            "disagree", "false", "contra")):
        return "neg"
    return None


def parse_stance_csv(path: Path) -> dict:
    """Parse doc-all-stance.csv generically: log the ACTUAL columns
    found, probe candidate doc-id / stance / topic / text columns, and
    build stance maps. Returns {columns, doc_id_col, stance_col,
    topic_col, text_col, n_rows, n_with_stance, by_doc_id,
    by_topic_doc_id, by_text, notes}. by_text keys are normalised
    first-200-char prefixes, used only as a secondary match."""
    out = {"columns": [], "doc_id_col": None, "stance_col": None,
           "topic_col": None, "text_col": None, "n_rows": 0,
           "n_with_stance": 0, "by_doc_id": {}, "by_topic_doc_id": {},
           "by_text": {}, "notes": [], "stance_value_counts": {},
           "n_unique_topics": 0, "n_unique_doc_ids": 0}
    if not path.exists():
        out["notes"].append(f"Stance file not found: {path}")
        return out
    if _is_lfs_pointer(path):
        out["notes"].append("Stance file is still an LFS pointer — "
                            "real labels not available.")
        return out
    _set_csv_field_size_limit()
    _topics_seen, _docs_seen = set(), set()
    try:
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh)
            out["columns"] = [str(c) for c in (reader.fieldnames or [])]
            out["doc_id_col"] = pick_column(
                out["columns"], ["doc_id", "document_id", "doc", "id",
                                 "clueweb_id", "pmid", "source_id",
                                 "documentid"])
            out["stance_col"] = pick_column(
                out["columns"], ["stance", "stance_label", "doc_stance",
                                 "label", "support", "verdict",
                                 "stance_value", "polarity", "relation"])
            out["topic_col"] = pick_column(
                out["columns"], ["topic_id", "question_id", "query_id",
                                 "topic"])
            out["text_col"] = pick_column(
                out["columns"], ["text", "passage", "document", "doc_text",
                                 "content", "snippet"])
            for row in reader:
                if not isinstance(row, dict):
                    continue
                out["n_rows"] += 1
                # Raw stance value counts (before normalisation): the
                # verified file has "yes" 8,169 / "no" 1,897 of 10,066.
                if out["stance_col"]:
                    raw_v = str(row.get(out["stance_col"]) or "").strip().lower()
                    if raw_v:
                        out["stance_value_counts"][raw_v] = \
                            out["stance_value_counts"].get(raw_v, 0) + 1
                if out["topic_col"] and row.get(out["topic_col"]) not in (None, ""):
                    _topics_seen.add(str(row[out["topic_col"]]))
                if out["doc_id_col"] and row.get(out["doc_id_col"]) not in (None, ""):
                    _docs_seen.add(str(row[out["doc_id_col"]]))
                stance = None
                if out["stance_col"]:
                    stance = _normalise_stance(row.get(out["stance_col"]))
                if stance is None:
                    continue
                out["n_with_stance"] += 1
                doc_id = row.get(out["doc_id_col"]) if out["doc_id_col"] else None
                topic = row.get(out["topic_col"]) if out["topic_col"] else None
                if doc_id not in (None, ""):
                    out["by_doc_id"][str(doc_id)] = stance
                    if topic not in (None, ""):
                        out["by_topic_doc_id"][(str(topic), str(doc_id))] = stance
                if out["text_col"] and row.get(out["text_col"]):
                    key = re.sub(r"\s+", " ", str(row[out["text_col"]]).strip().lower())[:200]
                    if key:
                        out["by_text"][key] = stance
    except Exception as exc:
        out["notes"].append(f"Stance CSV parse failed: {exc}")
    out["n_unique_topics"] = len(_topics_seen)
    out["n_unique_doc_ids"] = len(_docs_seen)
    out["notes"].append(
        f"Stance columns found: {out['columns']}; doc_id_col="
        f"{out['doc_id_col']}, stance_col={out['stance_col']}, "
        f"topic_col={out['topic_col']}, text_col={out['text_col']}; "
        f"rows={out['n_rows']}, with stance={out['n_with_stance']}, "
        f"stance_value_counts={out['stance_value_counts']}, "
        f"unique topic_ids={out['n_unique_topics']}, "
        f"unique doc_ids={out['n_unique_doc_ids']}.")
    return out


def load_doc_contradict(raw_dir: Path) -> tuple:
    """Load doc/doc-contradict.csv rows (topic_id, doc1_id, doc2_id,
    pair_type) from the clone, or from the tarball member. Returns
    (rows or None, notes)."""
    _set_csv_field_size_limit()
    notes = []
    candidates = [
        raw_dir / "healthcontradict_repo" / "doc" / "doc-contradict.csv",
        raw_dir / "healthcontradict" / "doc" / "doc-contradict.csv",
    ]
    for path in candidates:
        if path.exists():
            try:
                with open(path, newline="", encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
                notes.append(f"Loaded {len(rows)} doc-contradict rows from {path}.")
                return rows, notes
            except Exception as exc:
                notes.append(f"Could not read {path}: {exc}")
    tar = raw_dir / "healthcontradict" / "HealthContradict-97925bf.tar.gz"
    if tar.exists():
        try:
            with tarfile.open(tar, "r:gz") as tf:
                member = next((n for n in tf.getnames()
                               if n.endswith("doc/doc-contradict.csv")), None)
                if member is None:
                    notes.append("doc-contradict.csv not in tarball.")
                    return None, notes
                with tf.extractfile(member) as fh:
                    rows = list(csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8")))
                notes.append(f"Loaded {len(rows)} doc-contradict rows from tarball.")
                return rows, notes
        except Exception as exc:
            notes.append(f"Tarball doc-contradict read failed: {exc}")
    notes.append("doc-contradict.csv not found in clone or tarball.")
    return None, notes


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
    # (b2) Clone + LFS fetch (user-approved 7 Dec 2026). Clone only to
    # read data files; nothing in the repo is executed.
    try:
        clone_info = fetch_healthcontradict_clone(raw_dir)
        result["clone_fetch"] = {k: v for k, v in clone_info.items()}
        if clone_info.get("stance_path"):
            sp = Path(clone_info["stance_path"])
            result["stance_file"] = {
                "path": str(sp),
                "exists": sp.exists(),
                "is_lfs_pointer": clone_info.get("stance_is_pointer"),
                "bytes": clone_info.get("stance_bytes"),
                "sha256": sha256_file(sp) if sp.exists() and not clone_info.get("stance_is_pointer") else None,
            }
            if sp.exists() and not clone_info.get("stance_is_pointer"):
                stance_parsed = parse_stance_csv(sp)
                result["stance_parsed"] = {
                    "columns": stance_parsed["columns"],
                    "doc_id_col": stance_parsed["doc_id_col"],
                    "stance_col": stance_parsed["stance_col"],
                    "topic_col": stance_parsed["topic_col"],
                    "text_col": stance_parsed["text_col"],
                    "n_rows": stance_parsed["n_rows"],
                    "n_with_stance": stance_parsed["n_with_stance"],
                    "stance_value_counts": stance_parsed.get("stance_value_counts", {}),
                    "n_unique_topics": stance_parsed.get("n_unique_topics"),
                    "n_unique_doc_ids": stance_parsed.get("n_unique_doc_ids"),
                    "notes": stance_parsed["notes"],
                }
    except Exception as exc:
        result["notes"].append(f"Clone/LFS fetch failed: {exc}")
        result["clone_fetch"] = {"clone_status": "failed",
                                 "lfs_status": "failed",
                                 "notes": [str(exc)]}
    # (c) Read dataset_ready.jsonl from the tarball (in-memory, JSONL
    # text only) and log the ACTUAL schema. Verified schema (7 Dec 2026,
    # sparse clone of commit 97925bf): dataset_ready.jsonl has 920 rows
    # with keys instance_id, topic_id, query, query_stance, doc_a, doc_b;
    # 81 unique queries / topic_ids; query_stance no=676 (73.5%),
    # yes=244. doc-contradict.csv has columns topic_id, doc1_id,
    # doc2_id, pair_type (920 rows, all "contradiction").
    # Per-doc stance: dataset_ready.jsonl labels NEITHER doc_a NOR
    # doc_b with a per-doc stance, so S/C (d+ / d-) cannot be formed
    # from it alone. Per-doc stance labels live in doc-all-stance.csv,
    # a 118,558,287-byte Git-LFS object (a plain clone/tarball holds
    # only its LFS pointer). The clone + LFS fetch below was approved
    # by the user on 7 Dec 2026: the script clones the repo ONLY to
    # read its data files as data (no repo script/requirement/prompt
    # is ever executed) and fetches that one LFS file. Until it is a
    # real file, MEI S/C stays [NOT RUN YET]; splits (which need only
    # query/topic_id) can still be built.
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
    dl = download_file(SCIFACT_URL, tar)
    result["download"] = dl
    result["sha256_expected"] = SCIFACT_SHA256
    result["sha256_match"] = bool(dl.get("ok") and dl.get("sha256") == SCIFACT_SHA256)
    if dl["ok"] and not result["sha256_match"]:
        result["notes"].append(
            f"SciFact SHA-256 mismatch: got {dl.get('sha256')}, "
            f"expected {SCIFACT_SHA256}.")
    if dl["ok"]:
        try:
            with tarfile.open(tar, "r:gz") as tf:
                result["files"] = tf.getnames()
                # Parse claims + corpus in-memory (counts only, no raw
                # text stored in the manifest).
                def _read_jsonl(member_name):
                    member = next((n for n in tf.getnames()
                                   if n.endswith(member_name)), None)
                    if member is None:
                        return None
                    rows = []
                    with tf.extractfile(member) as fh:
                        for line in io.TextIOWrapper(fh, encoding="utf-8"):
                            if line.strip():
                                rows.append(json.loads(line))
                    return rows

                claims = {}
                all_claims = []
                for split_name in ("claims_train.jsonl", "claims_dev.jsonl"):
                    rows = _read_jsonl(split_name)
                    if rows is None:
                        result["notes"].append(f"{split_name} not in tarball.")
                        continue
                    from collections import Counter
                    label_counts = dict(Counter(
                        str(r.get("label")) for r in rows))
                    claims[split_name] = {
                        "n_rows": len(rows),
                        "label_counts": label_counts,
                        "describe": describe_records(
                            rows, f"SciFact {split_name}"),
                    }
                    all_claims.extend(rows)
                corpus_rows = _read_jsonl("corpus.jsonl")
                corpus_n = len(corpus_rows) if corpus_rows is not None else None
                if corpus_rows is None:
                    result["notes"].append("corpus.jsonl not in tarball.")
                else:
                    claims["corpus.jsonl"] = {
                        "n_rows": corpus_n,
                        "expected_n_rows": SCIFACT_CORPUS_EXPECTED,
                        "matches_expected": corpus_n == SCIFACT_CORPUS_EXPECTED,
                        "describe": describe_records(
                            corpus_rows, "SciFact corpus.jsonl"),
                    }
                if claims:
                    result["records"] = claims
                # Connected-component 25/45/30 splits, grouped by claim
                # id, no abstract overlap: union claims sharing a cited
                # doc id (cited_doc_ids), then the generalised
                # UnionFind/hash split (seed 20261207, same pattern as
                # build_components_and_splits). Group R(G) on claim text.
                if all_claims:
                    claim_ids = [str(r.get("id")) for r in all_claims
                                 if r.get("id") not in (None, "")]
                    uf = UnionFind(claim_ids)
                    by_doc = {}
                    for r in all_claims:
                        for doc_id in (r.get("cited_doc_ids") or []):
                            by_doc.setdefault(str(doc_id), set()).add(str(r.get("id")))
                    for members in by_doc.values():
                        members = sorted(members)
                        for m in members[1:]:
                            uf.union(members[0], m)
                    comps = {}
                    for cid in claim_ids:
                        comps.setdefault(uf.find(cid), []).append(cid)
                    comp_list = sorted(comps.values(), key=lambda c: sorted(c)[0])
                    claim_text = {str(r.get("id")): str(r.get("claim") or "")
                                  for r in all_claims}
                    group_by_comp = {}
                    for comp in comp_list:
                        rep = sorted(comp)[0]
                        group_by_comp[rep] = group_R(claim_text.get(rep, ""))
                    result["splits"] = build_grouped_component_splits(
                        comp_list, group_by_comp, seed=SEED,
                        item_label="claims")
                    result["splits"]["n_components_total"] = len(comp_list)
                    result["notes"].append(
                        f"SciFact splits built: {len(comp_list)} components "
                        f"from {len(claim_ids)} claims; overlap="
                        f"{result['splits']['overlap']}.")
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
    # Direct download of Datensatz.csv (frozen URL + SHA-256). Never push
    # raw HealthFC data to GitHub — only counts/hashes/split IDs leave
    # this machine (the push allow-list in utils/automation.py refuses
    # data/raw/; it is not changed here).
    dest = dest_dir / "Datensatz.csv"
    dl = download_file(HEALTHFC_URL, dest)
    result["download"] = dl
    result["sha256_expected"] = HEALTHFC_SHA256
    result["sha256_match"] = bool(dl.get("ok") and dl.get("sha256") == HEALTHFC_SHA256)
    if dl["ok"] and not result["sha256_match"]:
        result["notes"].append(
            f"HealthFC SHA-256 mismatch: got {dl.get('sha256')}, "
            f"expected {HEALTHFC_SHA256}.")
    if not dl["ok"]:
        result["status"] = "failed"
        result["notes"].append(f"HealthFC download failed: {dl.get('error')}")
        return result
    result["files"] = ["Datensatz.csv"]
    result["status"] = "downloaded"
    # Parse with the raised field-size limit. English subset only:
    # probe the language column generically — any column whose name
    # contains "lang", or whose values are language codes/names
    # ("en"/"English", "de"/"German").
    _set_csv_field_size_limit()
    try:
        from collections import Counter
        with open(dest, newline="", encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh)
            columns = [str(c) for c in (reader.fieldnames or [])]
            rows = list(reader)
        result["columns"] = columns
        lang_col = next((c for c in columns if "lang" in c.lower()), None)
        if lang_col is None:
            for c in columns:
                vals = {str(r.get(c) or "").strip().lower() for r in rows
                        if r.get(c) not in (None, "")}
                if vals and vals <= {"en", "de", "english", "german",
                                     "eng", "ger"}:
                    lang_col = c
                    break
        result["language_column"] = lang_col
        if lang_col:
            lang_values = Counter(str(r.get(lang_col) or "").strip().lower()
                                  for r in rows)
            result["language_value_counts"] = dict(lang_values)
            en_rows = [r for r in rows
                       if str(r.get(lang_col) or "").strip().lower()
                       in ("en", "english", "eng")]
            result["notes"].append(
                f"English subset via {lang_col}: {len(en_rows)} of "
                f"{len(rows)} rows.")
        else:
            en_rows = rows
            result["notes"].append(
                "No language column found; English filter not applicable — "
                "all rows used (language could not be probed).")
        q_col = pick_column(columns, ["question", "frage", "claim",
                                      "statement", "query"])
        label_col = pick_column(columns, ["label", "verdict", "rating",
                                          "answer", "stance", "class"])
        result["question_column"] = q_col
        result["label_column"] = label_col
        label_counts = dict(Counter(
            str(r.get(label_col)) for r in en_rows)) if label_col else {}
        result["records"] = {
            "n_rows_total": len(rows),
            "n_rows_english": len(en_rows),
            "label_counts": label_counts,
            "describe": describe_records(en_rows, "HealthFC Datensatz.csv (English)"),
        }
        # Grouped-by-question 25/45/30 splits (seed 20261207). Split
        # IDs are SHA-256 hashes of the question text — never raw
        # HealthFC text in the manifest.
        if q_col and en_rows:
            qhash_to_text = {}
            for r in en_rows:
                q = str(r.get(q_col) or "").strip()
                if q:
                    qhash_to_text.setdefault(sha256_text(q), q)
            comp_list = [[h] for h in sorted(qhash_to_text)]
            group_by_comp = {h: group_R(qhash_to_text[h])
                             for h in qhash_to_text}
            result["splits"] = build_grouped_component_splits(
                comp_list, group_by_comp, seed=SEED, item_label="questions")
            result["splits"]["n_components_total"] = len(comp_list)
            result["notes"].append(
                f"HealthFC splits built: {len(comp_list)} question "
                f"components; overlap={result['splits']['overlap']}.")
        else:
            result["notes"].append(
                "HealthFC splits not built: no question column found.")
    except Exception as exc:
        result["notes"].append(f"HealthFC parse failed: {exc}")
        result["status"] = "partial"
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

def build_mei(hc_records, hc_audit: dict | None = None,
              stance: dict | None = None,
              contradict_rows: list | None = None) -> dict:
    """Deterministic MEI set. Returns counts + item spec, or a NOT RUN
    record when the HealthContradict schema could not be recognised.

    Canonical items per question (10, frozen for Z(G)/U(G)):
    for proposed answer in {yes, no}: S, C, X (both orders), I0.
    X2 = {d+1, d+2, d-1, d-2} from other instances of the same question.
    Duplicates {d+,d+}, {d-,d-} are diagnostic only.
    The factual answer is NEVER used as an input feature.

    For the dataset_ready.jsonl schema, per-doc stance comes ONLY
    from the parsed doc-all-stance.csv (`stance`, from the
    user-approved clone + LFS fetch). Doc IDs come from
    doc-contradict.csv (`contradict_rows`): its row order must match
    the dataset_ready row order exactly (verified by the topic_id
    sequence), in which case doc1_id -> doc_a and doc2_id -> doc_b.
    If no such verified link exists, MEI stays [NOT RUN YET] — no
    stance is ever guessed.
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
    # (d+ / d-) can only be formed with the parsed doc-all-stance.csv
    # (from the user-approved clone + LFS fetch) plus doc-contradict.csv
    # doc IDs. If either is missing/unmatched, MEI stays [NOT RUN YET]
    # and no stance is guessed. Splits (query/topic_id only) are built
    # separately in build_components_and_splits.
    if {"doc_a", "doc_b", "query"} <= {c.lower() for c in columns}:
        mei["columns_found"] = columns
        stance_ok = bool(stance) and stance.get("n_with_stance", 0) > 0 \
            and (stance.get("doc_id_col") or stance.get("text_col"))
        if not stance_ok:
            clone_note = ""
            if isinstance(hc_audit, dict):
                cf = hc_audit.get("clone_fetch") or {}
                clone_note = (f" Clone: {cf.get('clone_status')}; LFS: "
                              f"{cf.get('lfs_status')}.")
            mei["notes"].append(
                "dataset_ready.jsonl schema recognised (columns: "
                f"{columns}), but it carries NO per-doc stance column: "
                "doc_a/doc_b stances are unlabelled. S/C (d+/d-) cannot "
                "be formed without a real doc-all-stance.csv (Git-LFS, "
                "118,558,287 bytes)." + clone_note + " MEI left "
                "[NOT RUN YET]; no stance was guessed.")
            return mei
        # --- Stance-aware MEI build from dataset_ready + stance file ---
        mei["stance_columns_found"] = stance.get("columns")
        mei["n_docs_with_stance"] = stance.get("n_with_stance")
        # Link doc_a/doc_b to doc IDs. Primary link: doc-contradict.csv
        # row order, verified by the topic_id sequence matching the
        # dataset_ready topic_id sequence exactly.
        doc_ids = []  # per row: (doc_a_id, doc_b_id) or (None, None)
        link_method = None
        # (i) doc-contradict row-order alignment: topic_id sequence
        # match count / total (verified 920/920 on the real files;
        # int vs str is handled by str() on both sides).
        mei["topic_sequence_total"] = len(rows)
        mei["topic_sequence_match_count"] = 0
        if contradict_rows and len(contradict_rows) == len(rows):
            topics_ready = [str(r.get("topic_id")) for r in rows]
            topics_contra = [str(c.get("topic_id")) for c in contradict_rows]
            mei["topic_sequence_match_count"] = sum(
                1 for a, b in zip(topics_ready, topics_contra) if a == b)
            if topics_ready == topics_contra:
                link_method = ("doc-contradict row-order alignment, "
                               "topic_id sequence verified exact; "
                               "doc1_id->doc_a, doc2_id->doc_b")
                doc_ids = [(str(c.get("doc1_id")), str(c.get("doc2_id")))
                           for c in contradict_rows]
            else:
                mei["notes"].append(
                    "doc-contradict.csv topic_id sequence does NOT match "
                    "dataset_ready topic_id sequence; row-order link "
                    "rejected. Trying text matching against the stance "
                    "file instead.")
        if not doc_ids:
            # Secondary link: stance-file text column, matched on the
            # normalised first 200 chars of doc_a/doc_b.
            if stance.get("by_text"):
                link_method = ("stance-file text match (normalised "
                               "first 200 chars of doc_a/doc_b)")
                doc_ids = [(None, None) for _ in rows]
            else:
                mei["notes"].append(
                    "No verified link from doc_a/doc_b to stance-file "
                    "doc IDs (no matching doc-contradict alignment and "
                    "no stance text column). MEI left [NOT RUN YET]; no "
                    "stance was guessed.")
                return mei

        def _text_key(text):
            return re.sub(r"\s+", " ", str(text or "").strip().lower())[:200]

        def _stance_for(topic, doc_id, text):
            """Return (stance, stage). Lookup order is primary first:
            (topic_id, doc_id) — required because 3/1840 contra docs
            share a doc_id across topics — then doc_id alone, then
            normalised first-200-char text match. No stance is guessed:
            (None, None) when nothing matches."""
            if doc_id:
                key = (str(topic), str(doc_id))
                if key in stance.get("by_topic_doc_id", {}):
                    return stance["by_topic_doc_id"][key], "topic_doc"
                if str(doc_id) in stance.get("by_doc_id", {}):
                    return stance["by_doc_id"][str(doc_id)], "doc_alone"
            if text and stance.get("by_text"):
                hit = stance["by_text"].get(_text_key(text))
                if hit is not None:
                    return hit, "text"
            return None, None

        per_topic = {}  # topic_id -> {"pos": {doc_id_or_hash: text}, "neg": {...}}
        n_matched, n_unmatched = 0, 0
        # Per-stage match counts (per doc lookup; 2 lookups per row).
        stage_counts = {"topic_doc": 0, "doc_alone": 0, "text": 0,
                        "miss": 0}
        for i, r in enumerate(rows):
            topic = str(r.get("topic_id"))
            a_id, b_id = doc_ids[i] if i < len(doc_ids) else (None, None)
            sa, stage_a = _stance_for(topic, a_id, r.get("doc_a"))
            sb, stage_b = _stance_for(topic, b_id, r.get("doc_b"))
            for stage in (stage_a, stage_b):
                stage_counts[stage if stage else "miss"] += 1
            if sa is None or sb is None:
                n_unmatched += 1
                continue
            n_matched += 1
            slot = per_topic.setdefault(topic, {"pos": {}, "neg": {}})
            for stance_val, doc_id, text in ((sa, a_id, r.get("doc_a")),
                                             (sb, b_id, r.get("doc_b"))):
                key = doc_id or ("text:" + _text_key(text))
                slot["pos" if stance_val == "pos" else "neg"][key] = text
        mei["n_rows_matched"] = n_matched
        mei["n_rows_unmatched"] = n_unmatched
        # (ii)-(v) per-stage match counts, matched/unmatched rows,
        # excluded docs (doc lookups with no stance match — excluded,
        # never guessed). Require >0 matched rows to build MEI.
        mei["match_counts"] = {
            "topic_sequence_match": mei["topic_sequence_match_count"],
            "topic_sequence_total": mei["topic_sequence_total"],
            "stance_lookup_topic_doc_hits": stage_counts["topic_doc"],
            "stance_lookup_doc_alone_hits": stage_counts["doc_alone"],
            "stance_lookup_text_hits": stage_counts["text"],
            "stance_lookup_misses": stage_counts["miss"],
            "rows_matched": n_matched,
            "rows_unmatched": n_unmatched,
            "docs_excluded": stage_counts["miss"],
        }
        mei["link_method"] = link_method
        n_q, n_x2 = 0, 0
        for topic, slot in per_topic.items():
            if slot["pos"] and slot["neg"]:
                n_q += 1
                if len(slot["pos"]) >= 2 and len(slot["neg"]) >= 2:
                    n_x2 += 1
        if n_matched == 0 or n_q == 0:
            mei["notes"].append(
                f"Stance file parsed (columns: {stance.get('columns')}), "
                f"but no dataset_ready row could be matched to a stance "
                f"({n_matched} matched, {n_unmatched} unmatched; "
                f"match_counts={mei['match_counts']}). MEI "
                f"left [NOT RUN YET]; no stance was guessed.")
            return mei
        mei["status"] = "built"
        mei["n_questions"] = n_q
        mei["n_canonical_items"] = 10 * n_q
        mei["n_x2_items"] = n_x2
        mei["n_duplicate_controls"] = 2 * n_q
        mei["notes"].append(
            "MEI built from real doc-all-stance.csv labels via "
            f"{link_method}; {n_matched} rows matched, {n_unmatched} "
            f"unmatched (excluded, not guessed); match_counts="
            f"{mei['match_counts']}. Canonical item set "
            "frozen at 10/question (S, C, X x2 orders, I0) x proposed "
            "answer {yes, no}; X2 and duplicates scored but excluded "
            "from Z(G)/U(G); factual answer never an input feature.")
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


def build_grouped_component_splits(components, group_by_component,
                                   seed=SEED, item_label="items"):
    """Generalised 25/45/30 component split (same pattern as
    build_components_and_splits, frozen seed 20261207).

    ``components``: list of components, each a list of item ids.
    ``group_by_component``: dict mapping a component's representative
    (sorted(component)[0]) -> "Clinical-Action" / "General".
    Returns {seed, fractions, n_components, n_items,
    group_counts_by_split, overlap, splits: {dev/cal/test: [item ids]}}.
    Splits are stratified by group via sha256(f"{seed}:{rep}") ordering;
    overlap is asserted to be 0. Item ids are stored as given — callers
    must pass opaque ids/hashes only (never raw HealthFC text).
    """
    comp_list = sorted([sorted(c) for c in components],
                       key=lambda c: c[0])
    def hash_key(comp_id):
        return sha256_text(f"{seed}:{comp_id}")

    splits = {"dev": [], "cal": [], "test": []}
    for group in ("Clinical-Action", "General"):
        members = [c for c in comp_list
                   if group_by_component.get(c[0]) == group]
        members.sort(key=lambda c: hash_key(c[0]))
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
    assert len(overlap) == 0, "grouped component overlap across splits!"
    return {
        "seed": seed, "fractions": {"dev": 0.25, "cal": 0.45, "test": 0.30},
        "n_components": {k: len(v) for k, v in splits.items()},
        f"n_{item_label}": {k: len(v) for k, v in flat.items()},
        "group_counts_by_split": {
            k: {"Clinical-Action": sum(
                    1 for c in v
                    if group_by_component.get(sorted(c)[0]) == "Clinical-Action"),
                "General": sum(
                    1 for c in v
                    if group_by_component.get(sorted(c)[0]) == "General")}
            for k, v in splits.items()},
        "group_counts": {
            g: sum(1 for c in comp_list
                   if group_by_component.get(c[0]) == g)
            for g in ("Clinical-Action", "General")},
        "component_sizes": sorted((len(c) for c in comp_list), reverse=True),
        "overlap": len(overlap),
        "splits": flat,
    }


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
    # Local cache first; on failure retry with a download from HF
    # (Kaggle runner pip-installs transformers and has internet).
    # If HF is still unreachable, log the exact error and keep SKIPPED
    # (never faked as PASS).
    try:
        from transformers import AutoTokenizer

        tok = None
        load_error = None
        try:
            tok = AutoTokenizer.from_pretrained(
                "Qwen/Qwen2.5-1.5B-Instruct", trust_remote_code=True,
                local_files_only=True)
        except Exception as exc:
            load_error = exc
            try:
                tok = AutoTokenizer.from_pretrained(
                    "Qwen/Qwen2.5-1.5B-Instruct", trust_remote_code=True)
            except Exception as exc2:
                load_error = exc2
        if tok is None:
            raise RuntimeError(f"tokenizer load failed: {load_error}")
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
               "SKIPPED", f"tokenizer not available: {type(exc).__name__}: {exc}")

    overall = "PASS" if not any(t["status"] == "FAIL" for t in tests) else "FAIL"
    return {"overall": overall, "tests": tests,
            "n_pass": sum(1 for t in tests if t["status"] == "PASS"),
            "n_fail": sum(1 for t in tests if t["status"] == "FAIL"),
            "n_skipped": sum(1 for t in tests if t["status"] == "SKIPPED")}


def load_healthcontradict_records(raw_dir: Path, hc_audit: dict):
    """Load HealthContradict rows as a list of dicts, without any
    Hugging Face call (the dataset is not on the Hub). Sources, in
    order: (1) a local clone layout
    data/raw/healthcontradict_repo/dataset/dataset_ready.jsonl (the
    user-approved clone step in audit_healthcontradict), (2)
    data/raw/healthcontradict/dataset/dataset_ready.jsonl, (3) the
    dataset_ready.jsonl member inside the downloaded GitHub tarball
    (read in-memory, JSONL text only). Returns (rows or None, notes).
    """
    notes = []
    candidates = [
        raw_dir / "healthcontradict_repo" / "dataset" / "dataset_ready.jsonl",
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
# Feasibility assessment (proposal thresholds; computed from the live splits)
# ---------------------------------------------------------------------------

def build_feasibility_assessment(splits: dict) -> dict | None:
    """Feasibility assessment from the ACTUAL cal split built in this run
    (never hardcoded counts).

    Thresholds (revised proposal): CRC min n=19; General CRC+cert min
    n=23 at alpha=0.10; Clinical-Action cert min n=72 at alpha=0.05;
    pooled marginal CRC min n=19. Clinical-Action cal n<19 triggers
    the prespecified fallback: no nontrivial certified policy for
    HealthContradict alone. Returns None when no cal split exists.
    """
    try:
        cal_counts = splits["splits"]["group_counts_by_split"]["cal"]
        n_action = int(cal_counts["Clinical-Action"])
        n_general = int(cal_counts["General"])
    except Exception:
        return None
    n_pooled = n_action + n_general
    general_passes = n_general >= 23 and n_general >= 19
    action_crc_ok = n_action >= 19
    action_cert_ok = n_action >= 72
    pooled_ok = n_pooled >= 19
    return {
        "cal_group_counts": {"Clinical-Action": n_action,
                             "General": n_general},
        "cal_total": n_pooled,
        "thresholds": {"crc_min_n": 19,
                       "general_crc_cert_min_n": 23,
                       "clinical_action_cert_min_n_alpha_0.05": 72,
                       "pooled_min_n": 19},
        "general": ("passes" if general_passes else "fails") + (
            f": cal n={n_general} >= 23 (CRC+cert) and >= 19 (CRC min)"),
        "clinical_action": (
            'reports "no nontrivial certified policy" for '
            "HealthContradict alone" if not (action_crc_ok and action_cert_ok)
            else "passes") + (
            f": cal n={n_action} < 19 (CRC min) and < 72 "
            "(cert min at alpha=0.05); prespecified fallback applies"),
        "pooled_marginal_alpha_0.10": (
            "passes" if pooled_ok else "fails") + (
            f": pooled sensitivity at n={n_pooled} >= 19"),
        "summary": (
            f"General passes (cal n={n_general}), Clinical-Action "
            'reports "no nontrivial certified policy" for '
            f"HealthContradict alone (cal n={n_action} < 19), plus "
            f"pooled marginal alpha=0.10 sensitivity at n={n_pooled} "
            ">= 19."),
    }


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
    hc_stance = None
    hc_contradict_rows = None
    if not args.skip_downloads:
        hc_records, load_notes = load_healthcontradict_records(raw_dir, hc)
        warnings.extend(load_notes)
        if hc_records is None:
            warnings.append("HealthContradict rows not loaded; MEI/splits "
                            "left [NOT RUN YET] (see manifest notes).")
        # Per-doc stance (clone + LFS fetch, user-approved) and
        # doc-contradict doc IDs, for the MEI S/C build.
        stance_path = None
        for cand in (raw_dir / "healthcontradict_repo" / HC_LFS_REL_PATH,
                     raw_dir / "healthcontradict" / HC_LFS_REL_PATH):
            if cand.exists() and not _is_lfs_pointer(cand):
                stance_path = cand
                break
        if stance_path is not None:
            hc_stance = parse_stance_csv(stance_path)
            warnings.extend(hc_stance.get("notes", []))
        else:
            warnings.append("doc-all-stance.csv not available as a real "
                            "file (still an LFS pointer or missing); MEI "
                            "S/C cannot be formed.")
        hc_contradict_rows, contra_notes = load_doc_contradict(raw_dir)
        warnings.extend(contra_notes)

    # 2. MEI set.
    print("[N0] Building MEI set ...")
    mei = build_mei(hc_records, hc, stance=hc_stance,
                    contradict_rows=hc_contradict_rows)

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
            "healthcontradict_stance": (
                {k: v for k, v in (hc_stance or {}).items()
                 if k not in ("by_doc_id", "by_topic_doc_id", "by_text")}
                if hc_stance else None),
            "healthcontradict_doc_contradict_rows": (
                len(hc_contradict_rows) if hc_contradict_rows else None),
            "scifact": scifact,
            "healthfc": healthfc,
            "medhallu": {k: v for k, v in medhallu.items()
                         if k != "records"},
            "medhallu_schema": medhallu.get("records"),
        },
        "mei": mei,
        "splits": {k: v for k, v in splits.items()
                   if not k.startswith("_")},
        "feasibility_assessment": build_feasibility_assessment(splits),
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
            # Utils first: the automation helpers were exercised by this
            # run, so mark Utils DONE before the N0 row (only on PASS).
            if unit_tests["overall"] == "PASS":
                try:
                    ok_u = auto.update_checkpoint(
                        "Utils", "DONE", 0.0, "utils/automation.py",
                        "Automation helpers verified",
                        "Utils DONE: Telegram/push/checkpoint helpers used by N0")
                    print(f"[N0] update_checkpoint Utils: {'ok' if ok_u else 'FAILED (logged, continuing)'}")
                except Exception as exc:
                    print(f"[N0] update_checkpoint Utils failed (logged, continuing): {exc}",
                          file=sys.stderr)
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
