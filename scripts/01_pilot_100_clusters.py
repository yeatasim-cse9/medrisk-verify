"""MedRisk-Verify — N1: 100-cluster GPU pilot (Kaggle T4 1x, FP16, <= 8 GPU hrs).

Day 4 (evening) - Day 5, Stage N1. Run on Kaggle GPU T4 (1x GPU,
``CUDA_VISIBLE_DEVICES=0``, Internet ON, Secrets ON):

    CUDA_VISIBLE_DEVICES=0 python scripts/01_pilot_100_clusters.py \\
        --out_dir /kaggle/working/n1_out --auto_push

Local / offline check (no GPU, no push, no secrets needed):

    python3 scripts/01_pilot_100_clusters.py --out_dir /tmp/n1_test --dry_run

What N1 does (Day_04_To_05_Execution_Guide.md Step 5.1; revised
proposal Sections 5, 6, 9; Appendices B and C):
1. Samples up to 100 representative DEV clusters only (never cal/test):
   all 20 HealthContradict MEI dev clusters + 40 SciFact dev clusters
   + 40 HealthFC dev clusters. Dev cluster IDs come from
   manifests/split_ids_dev.json and manifests/n0_manifest.json when
   present (local clone, else fetched from the public GitHub raw URL);
   otherwise they are rebuilt deterministically from
   data/raw/ with seed 20261207 using the split helpers imported from
   scripts/00_access_audit_splits_and_unit_tests.py (never duplicated
   here, never invented). A fresh notebook has no raw data, so BEFORE
   sampling the pilot bootstraps it itself (Internet ON) with the
   already-tested N0 audit downloads — HealthContradict tarball +
   clone/LFS, SciFact S3 tarball, HealthFC Datensatz.csv — into
   data/raw/ (local only, never pushed); sampling only starts after
   that, and a still-empty sample fails gracefully (see rule below).
2. Loads the core checkpoints in FP16: Qwen/Qwen2.5-1.5B-Instruct
   (QA stance over ' yes'/' no'/' unclear' with the frozen Appendix B
   prompt), MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (declarative
   claims), lytang/MiniCheck-Flan-T5-Large (binary support).
3. Applies 1-2 sentence overlapping windows (stride 1 sentence,
   256-512 tokens, max 6 scored windows per source, ranked by token
   overlap with the question), deterministic qualifier slot weights
   w(u) (Appendix C), the bounded profile (a, b, h, k with factor 2),
   verdict V, and source-deletion opposition persistence D(E).
4. Measures and logs into manifests/n1_pilot.json: exact seconds/item
   and peak GPU VRAM (GB) per model; window truncation rate (% of
   source text truncated past 6 windows); exact extrapolated
   GPU-device-hours for full N2+N3+N4 =
   (measured_sec_per_item * total_unique_items / 3600) * 1.25;
   Go/No-Go flag (PASS if extrapolated core hours <= 72.0, else
   OVER_CAP with an exact pruning recommendation from the measured
   bottleneck).
5. Checkpoints every 25 clusters to n1_pilot_cache.parquet, updates
   CHECKPOINT.md (N1 DONE/FAILED, exact GPU hours used), pushes
   manifests/n1_pilot.json to GitHub and sends a Telegram summary
   (only with --auto_push and not --dry_run; each step guarded
   individually).

ZERO-HALLUCINATION RULE: this script is defensive by design. If a
model fails to load, the exact error is logged and the run continues
with the remaining models. If torch/CUDA is unavailable (local test)
or --dry_run is set, no timings are faked: the manifest states
models_not_run and the script exits 0. No raw evidence text is ever
written to the manifest. Only DEV clusters are ever scored.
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
# Frozen constants (revised proposal Sections 5-7, Appendices B/C)
# ---------------------------------------------------------------------------
SEED = 20261207
MAX_CLUSTERS_DEFAULT = 100
HC_DEV_TARGET = 20
SCIFACT_DEV_TARGET = 40
HEALTHFC_DEV_TARGET = 40
MAX_WINDOWS_PER_SOURCE = 6
WINDOW_MIN_TOKENS = 256
WINDOW_MAX_TOKENS = 512
CHECKPOINT_EVERY = 25
EXTRAPOLATION_FACTOR = 1.25
GO_NOGO_CAP_HOURS = 72.0
PILOT_GPU_HOUR_CAP = 8.0
EPS = 1e-6

# Pilot defaults (logged in the manifest; grid values per proposal §5:
# tau0/tau_x in {0.25, 0.40, 0.55, 0.70}, beta/gamma in {0, 0.25, 0.5},
# eta/zeta in {0, 0.5, 1}).
TAU0 = 0.40
TAU_X = 0.40
BETA = 0.25
GAMMA = 0.25
ETA = 0.5
ZETA = 0.5

MODEL_QWEN = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_DEBERTA = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
MODEL_MINICHECK = "lytang/MiniCheck-Flan-T5-Large"

# Public GitHub raw base for the live N0 artefacts (Internet ON on
# Kaggle). Used ONLY when the local clone lacks them — e.g. a fresh
# notebook whose clone predates the split-ID files, or a shallow
# checkout without manifests/. Raw data is never fetched from here.
GITHUB_RAW_BASE = ("https://raw.githubusercontent.com/yeatasim-cse9/"
                   "medrisk-verify/main")

# ---------------------------------------------------------------------------
# Import the frozen N0 helpers via importlib (do NOT duplicate split code).
# The N0 file is named 00_... so a normal import is impossible; its
# __main__ guard means importing it runs no pipeline code.
# ---------------------------------------------------------------------------
_N0_PATH = REPO_ROOT / "scripts" / "00_access_audit_splits_and_unit_tests.py"
_n0_spec = importlib.util.spec_from_file_location("n0_module", _N0_PATH)
n0 = importlib.util.module_from_spec(_n0_spec)
_n0_spec.loader.exec_module(n0)

# Frozen artefacts, imported verbatim from the N0 script (proposal
# Appendices B and C). STANCE_PROMPT is the frozen Appendix B prompt;
# NUMBER_UNIT / AGE / TIME / POPULATION are the Appendix C qualifier
# slot patterns; _k is the bounded conflict factor.
STANCE_PROMPT = n0.STANCE_PROMPT
NUMBER_UNIT = n0.NUMBER_UNIT
AGE = n0.AGE
TIME = n0.TIME
POPULATION = n0.POPULATION
_k = n0._k
SEED = n0.SEED  # 20261207, frozen; must match the N0 manifest seed.

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "is", "are",
    "was", "were", "does", "do", "did", "can", "could", "should", "would",
    "will", "with", "without", "by", "on", "at", "from", "as", "it", "its",
    "this", "that", "these", "those", "what", "which", "who", "when",
    "where", "how", "than", "then", "there", "here", "not", "no", "yes",
    "if", "but", "so", "such", "into", "over", "under", "between", "among",
    "after", "before", "during", "while", "about", "against", "per",
}


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def hash_key(value: str) -> str:
    """Deterministic hash order key, same construction as N0 splits."""
    return hashlib.sha256(f"{SEED}:{value}".encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Bounded two-sided evidence profile (proposal Section 5.2, verbatim)
# ---------------------------------------------------------------------------
def profile(a: float, b: float, d: float,
            eta: float = ETA, zeta: float = ZETA):
    """Return (h, k, s, q, verdict) for a(E), b(E), D(E).

    a(E) = max_u w(u) e(u); b(E) = max_u w(u) o(u); h = max(a, b);
    k = 2ab / (a + b + eps), eps = 1e-6; V = I if h < tau0, else X if
    min(a, b) >= tau_x, else S if a > b, C if b > a (ties abstain as I);
    s(E) = a (1 - b) (1 - eta k) (1 - zeta D); q = s * I[V = S].
    """
    h = max(a, b)
    k = _k(a, b, EPS)
    if h < TAU0:
        verdict = "I"
    elif min(a, b) >= TAU_X:
        verdict = "X"
    elif a > b:
        verdict = "S"
    elif b > a:
        verdict = "C"
    else:
        verdict = "I"  # tie abstains as I
    s = a * (1.0 - b) * (1.0 - eta * k) * (1.0 - zeta * d)
    q = s if verdict == "S" else 0.0
    return h, k, s, q, verdict


def source_deletion_persistence(source_opposition: list) -> float:
    """D(E) = min_d b(E \\ d); 0 if fewer than two unique sources.

    Equivalent to the second-largest source-level opposition score.
    """
    if len(source_opposition) < 2:
        return 0.0
    return float(sorted(source_opposition, reverse=True)[1])


# ---------------------------------------------------------------------------
# Qualifier slot weights w(u) (proposal Section 5.1, Appendix C)
# ---------------------------------------------------------------------------
_SLOT_PATTERNS = (
    ("number_unit", NUMBER_UNIT),
    ("age", AGE),
    ("time", TIME),
    ("population", POPULATION),
)


def extract_slots(question: str) -> list:
    """Slots extracted from the question: (slot_type, value) pairs.

    Value slots come from the four Appendix C patterns; intervention
    slots are the question's non-stopword content tokens (a window
    matches an intervention slot if it contains the token or a
    case-insensitive substring of it).
    """
    q = question or ""
    slots = []
    for slot_type, pattern in _SLOT_PATTERNS:
        for value in re.findall(pattern, q, flags=re.IGNORECASE):
            value = str(value).strip().lower()
            if value:
                slots.append((slot_type, value))
    tokens = re.findall(r"[a-z0-9]+", q.lower())
    seen = set()
    for tok in tokens:
        if len(tok) >= 3 and tok not in STOPWORDS and tok not in seen:
            seen.add(tok)
            slots.append(("intervention", tok))
    return slots


def qualifier_weight(window: str, slots: list,
                     beta: float = BETA, gamma: float = GAMMA) -> float:
    """w(u) = clip(1 - beta*v(u) - gamma*(1 - m(u)), 0, 1).

    m(u) = matched-slot fraction; v(u) = explicitly incompatible-value
    fraction (a different number/unit, age band or time span in the
    window; missing is never contradiction, it only lowers m(u)).
    w = 1 when no slots exist.
    """
    if not slots:
        return 1.0
    win = (window or "").lower()
    n = len(slots)
    matched = 0
    incompatible = 0
    for slot_type, value in slots:
        if slot_type == "intervention":
            if value in win:
                matched += 1
            continue
        # Value slot: matched if the question value appears in the window.
        if value in win:
            matched += 1
            continue
        # Incompatible only if the window states a *different* value
        # for the same slot type (explicit value mismatch).
        pattern = dict(_SLOT_PATTERNS)[slot_type]
        win_values = {str(v).strip().lower()
                      for v in re.findall(pattern, win, flags=re.IGNORECASE)}
        q_values = {v for t, v in slots if t == slot_type}
        if win_values and not (win_values & q_values):
            incompatible += 1
    m = matched / n
    v = incompatible / n
    return float(min(1.0, max(0.0, 1.0 - beta * v - gamma * (1.0 - m))))


# ---------------------------------------------------------------------------
# Windows (proposal Section 5.1): 1-2 sentence sliding windows, stride 1
# ---------------------------------------------------------------------------
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\(\"\'])")
_WORD = re.compile(r"[a-z0-9]+")


def split_sentences(text: str) -> list:
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return []
    parts = _SENT_SPLIT.split(text)
    return [p.strip() for p in parts if p.strip()]


def build_windows(text: str, question: str, max_windows: int = MAX_WINDOWS_PER_SOURCE):
    """Return (scored_windows, n_candidate_windows).

    1-2 sentence windows, stride 1 sentence, ranked by token overlap
    with the question; top `max_windows` per source are scored.
    """
    sentences = split_sentences(text)
    if not sentences:
        return [], 0
    q_words = set(_WORD.findall(question.lower()))
    candidates = []
    for i in range(len(sentences)):
        for size in (1, 2):
            if i + size > len(sentences):
                break
            win = " ".join(sentences[i:i + size])
            overlap = len(set(_WORD.findall(win.lower())) & q_words)
            candidates.append((overlap, -i, win))
    # Rank by question-token overlap, then by earliest position.
    candidates.sort(key=lambda t: (-t[0], t[1]))
    scored = [win for _, _, win in candidates[:max_windows]]
    return scored, len(candidates)


# ---------------------------------------------------------------------------
# DEV cluster loading (DEV only, never cal/test)
# ---------------------------------------------------------------------------
def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[N1] could not read {path}: {exc}", file=sys.stderr)
        return None


def _fetch_remote_json(url: str):
    """GET a small public JSON file (GitHub raw); None on any failure."""
    try:
        import requests

        resp = requests.get(url, timeout=60,
                            headers={"User-Agent": "MedRisk-Verify-N1-pilot/1.0"})
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        print(f"[N1] remote fetch failed for {url}: {exc}", file=sys.stderr)
        return None


def _load_split_ids_dev(repo_root: Path):
    """manifests/split_ids_dev.json if present: {question_ids: [...]}.

    Local clone first; if absent, fetch the live file from the public
    GitHub raw URL and cache it under manifests/ (best effort) so a
    fresh notebook still gets the exact frozen N0 dev IDs.
    """
    path = repo_root / "manifests" / "split_ids_dev.json"
    data = _read_json(path) if path.exists() else None
    if data is None:
        print("[N1] split_ids_dev.json not in local clone; fetching "
              "from GitHub raw ...")
        data = _fetch_remote_json(
            f"{GITHUB_RAW_BASE}/manifests/split_ids_dev.json")
        if data is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data, indent=2),
                                encoding="utf-8")
            except Exception as exc:
                print(f"[N1] could not cache split_ids_dev.json: {exc}",
                      file=sys.stderr)
    if isinstance(data, dict) and data.get("question_ids"):
        return [str(x) for x in data["question_ids"]]
    if isinstance(data, list):
        return [str(x) for x in data]
    return None


def _load_n0_manifest():
    """Live N0 manifest: local clone, /tmp/n0_live.json, else the
    public GitHub raw URL (cached under manifests/ best effort)."""
    for cand in (REPO_ROOT / "manifests" / "n0_manifest.json",
                 Path("/tmp/n0_live.json")):
        data = _read_json(cand)
        if data:
            return data, str(cand)
    print("[N1] n0_manifest.json not local; fetching from GitHub raw ...")
    data = _fetch_remote_json(f"{GITHUB_RAW_BASE}/manifests/n0_manifest.json")
    if data is not None:
        try:
            dest = REPO_ROOT / "manifests" / "n0_manifest.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"[N1] could not cache n0_manifest.json: {exc}",
                  file=sys.stderr)
        return data, "GitHub raw (yeatasim-cse9/medrisk-verify/main)"
    return None, None


# ---------------------------------------------------------------------------
# Raw-data bootstrap (fresh-notebook fix, 7 Dec 2026)
# ---------------------------------------------------------------------------
def _hc_raw_present(raw_dir: Path) -> bool:
    cands = [
        raw_dir / "healthcontradict_repo" / "dataset" / "dataset_ready.jsonl",
        raw_dir / "healthcontradict" / "dataset" / "dataset_ready.jsonl",
        raw_dir / "healthcontradict" / "dataset_ready.jsonl",
        raw_dir / "healthcontradict" / "HealthContradict-97925bf.tar.gz",
    ]
    return any(p.exists() for p in cands)


def _scifact_raw_present(raw_dir: Path) -> bool:
    return (_find_scifact_dir(raw_dir) is not None
            or (raw_dir / "scifact" / "data.tar.gz").exists())


def _healthfc_raw_present(raw_dir: Path) -> bool:
    return any((raw_dir / "healthfc" / name).exists()
               for name in ("Datensatz.csv", "Datensatz.CSV"))


def bootstrap_raw_data(raw_dir: Path, notes: list, warnings: list,
                       dry_run: bool = False) -> dict:
    """Download any missing raw dataset into data/raw/ (local only,
    never pushed) using the already-tested N0 audit downloads, BEFORE
    sampling. Each dataset is guarded separately: one failed download
    is logged and the others still run. Returns
    {dataset: {present_before, downloaded, status, detail}}.

    Root cause of the 7 Dec 2026 N1 v1 failure: a fresh Kaggle
    notebook clones only the repo — no data/raw/ exists there — so
    every loader returned [] and 0/100 clusters were sampled.
    """
    info = {}
    if dry_run:
        notes.append("Bootstrap skipped (--dry_run): no downloads.")
        return info
    # HealthContradict: tarball + clone + LFS stance file (N0 audit).
    if _hc_raw_present(raw_dir):
        info["healthcontradict"] = {"present_before": True,
                                    "downloaded": False,
                                    "status": "already_present"}
        notes.append("Bootstrap: HealthContradict raw data already present.")
    else:
        try:
            res = n0.audit_healthcontradict(raw_dir, skip=False)
            ok = res.get("status") == "downloaded"
            clone = (res.get("clone_fetch") or {}).get("lfs_status")
            info["healthcontradict"] = {
                "present_before": False, "downloaded": bool(ok),
                "status": res.get("status"),
                "lfs_status": clone,
                "n_rows": res.get("n_rows"),
                "detail": "; ".join(res.get("notes", [])[:3])}
            notes.append(f"Bootstrap: HealthContradict download "
                         f"status={res.get('status')}, lfs={clone}, "
                         f"rows={res.get('n_rows')}.")
            if not ok:
                warnings.append("HealthContradict bootstrap failed; "
                                "HC clusters will be 0.")
        except Exception as exc:
            info["healthcontradict"] = {"present_before": False,
                                        "downloaded": False,
                                        "status": "failed",
                                        "detail": f"{type(exc).__name__}: {exc}"}
            notes.append(f"Bootstrap: HealthContradict raised {exc}.")
            warnings.append("HealthContradict bootstrap raised; "
                            "HC clusters will be 0.")
    # SciFact: official S3 tarball (N0 audit).
    if _scifact_raw_present(raw_dir):
        info["scifact"] = {"present_before": True, "downloaded": False,
                           "status": "already_present"}
        notes.append("Bootstrap: SciFact raw data already present.")
    else:
        try:
            res = n0.audit_scifact(raw_dir, skip=False)
            ok = res.get("status") == "downloaded"
            info["scifact"] = {"present_before": False,
                               "downloaded": bool(ok),
                               "status": res.get("status"),
                               "detail": "; ".join(res.get("notes", [])[:3])}
            notes.append(f"Bootstrap: SciFact download "
                         f"status={res.get('status')}.")
            if not ok:
                warnings.append("SciFact bootstrap failed; "
                                "SciFact clusters will be 0.")
        except Exception as exc:
            info["scifact"] = {"present_before": False, "downloaded": False,
                               "status": "failed",
                               "detail": f"{type(exc).__name__}: {exc}"}
            notes.append(f"Bootstrap: SciFact raised {exc}.")
            warnings.append("SciFact bootstrap raised; "
                            "SciFact clusters will be 0.")
    # HealthFC: Datensatz.csv (N0 audit). Its splits are built later
    # in load_healthfc_dev (the N0 manifest records no HealthFC splits
    # because its column probe misses "en_claim" — fixed there).
    if _healthfc_raw_present(raw_dir):
        info["healthfc"] = {"present_before": True, "downloaded": False,
                            "status": "already_present"}
        notes.append("Bootstrap: HealthFC raw data already present.")
    else:
        try:
            res = n0.audit_healthfc(raw_dir, skip=False)
            ok = res.get("status") in ("downloaded", "partial")
            info["healthfc"] = {"present_before": False,
                                "downloaded": bool(ok),
                                "status": res.get("status"),
                                "detail": "; ".join(res.get("notes", [])[:3])}
            notes.append(f"Bootstrap: HealthFC download "
                         f"status={res.get('status')}.")
            if not ok:
                warnings.append("HealthFC bootstrap failed; "
                                "HealthFC clusters will be 0.")
        except Exception as exc:
            info["healthfc"] = {"present_before": False, "downloaded": False,
                                "status": "failed",
                                "detail": f"{type(exc).__name__}: {exc}"}
            notes.append(f"Bootstrap: HealthFC raised {exc}.")
            warnings.append("HealthFC bootstrap raised; "
                            "HealthFC clusters will be 0.")
    return info


def _sample_by_hash(ids, n: int):
    """Deterministic hash-order sample (seed 20261207), first n IDs."""
    return sorted(set(str(x) for x in ids), key=hash_key)[:n]


def _find_scifact_dir(raw_dir: Path):
    """Locate the extracted SciFact data dir (or the tarball)."""
    for cand in (raw_dir / "scifact" / "data",
                 raw_dir / "scifact"):
        if (cand / "claims_dev.jsonl").exists():
            return cand
    return None


def _extract_scifact_tar(raw_dir: Path):
    """Extract claims_dev.jsonl + corpus.jsonl from the N0 tarball."""
    import tarfile

    tar = raw_dir / "scifact" / "data.tar.gz"
    dest = raw_dir / "scifact" / "data"
    if not tar.exists():
        return None
    try:
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar, "r:gz") as tf:
            for name in ("data/claims_dev.jsonl", "data/claims_train.jsonl",
                         "data/corpus.jsonl"):
                try:
                    member = tf.getmember(name)
                except KeyError:
                    continue
                with tf.extractfile(member) as fh:
                    (dest / Path(name).name).write_bytes(fh.read())
        return dest if (dest / "claims_dev.jsonl").exists() else None
    except Exception as exc:
        print(f"[N1] SciFact tarball extract failed: {exc}", file=sys.stderr)
        return None


def load_scifact_dev(raw_dir: Path, n_target: int):
    """SciFact dev clusters from the public dev split (claims_dev.jsonl).

    Returns (items, total_claims, notes) where items are dicts with
    cluster_id, question (claim text), sources=[abstract text], gold.
    Corpus = 5,183 abstracts in corpus.jsonl.
    """
    notes = []
    data_dir = _find_scifact_dir(raw_dir) or _extract_scifact_tar(raw_dir)
    if data_dir is None:
        notes.append("SciFact claims_dev.jsonl not found under data/raw/ "
                     "and no data.tar.gz to extract; SciFact skipped.")
        return [], 0, notes
    try:
        claims_dev = [json.loads(line) for line in
                      (data_dir / "claims_dev.jsonl").read_text(
                          encoding="utf-8").splitlines() if line.strip()]
        claims_train = []
        train_path = data_dir / "claims_train.jsonl"
        if train_path.exists():
            claims_train = [json.loads(line) for line in
                            train_path.read_text(encoding="utf-8").splitlines()
                            if line.strip()]
    except Exception as exc:
        notes.append(f"SciFact claims read failed: {exc}")
        return [], 0, notes
    corpus = {}
    corpus_path = data_dir / "corpus.jsonl"
    if corpus_path.exists():
        try:
            for line in corpus_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    abstract = rec.get("abstract") or []
                    corpus[str(rec.get("doc_id"))] = " ".join(
                        abstract if isinstance(abstract, list) else [str(abstract)])
        except Exception as exc:
            notes.append(f"SciFact corpus read failed: {exc}")
    total_claims = len(claims_train) + len(claims_dev)
    notes.append(f"SciFact: {len(claims_train)} train + {len(claims_dev)} "
                 f"dev claims; corpus {len(corpus)} abstracts; "
                 f"total_unique_claims={total_claims}.")
    sampled = _sample_by_hash([str(c.get("id")) for c in claims_dev
                               if c.get("id") is not None], n_target)
    by_id = {str(c.get("id")): c for c in claims_dev}
    items = []
    for cid in sampled:
        claim = by_id[cid]
        sources = []
        for doc_id in (claim.get("cited_doc_ids") or []):
            text = corpus.get(str(doc_id))
            if text:
                sources.append(text)
        items.append({
            "dataset": "scifact", "cluster_id": cid,
            "question": str(claim.get("claim") or ""),
            "gold": str(claim.get("label") or claim.get("evidence_label") or ""),
            "sources": sources,
            "primary_model": "deberta",
        })
    notes.append(f"SciFact dev clusters sampled: {len(items)} "
                 f"(target {n_target}).")
    return items, total_claims, notes


def _load_healthfc_rows(raw_dir: Path):
    """Datensatz.csv rows (local only; never pushed). Returns (rows, notes)."""
    csv.field_size_limit(10 ** 7)
    notes = []
    candidates = [raw_dir / "healthfc" / "Datensatz.csv",
                  raw_dir / "healthfc" / "Datensatz.CSV"]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        notes.append("HealthFC Datensatz.csv not found under data/raw/; "
                     "HealthFC skipped.")
        return None, notes
    try:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            # Normalise fieldnames: the file's first column is
            # "\ufeffen_claim" (BOM + en_claim); utf-8-sig strips the
            # BOM, and this strips any residual BOM/whitespace so the
            # "en_claim" column is actually found (the N0-Patch gap:
            # its probe looked for "question"/"claim" only, so
            # HealthFC splits were never built).
            reader.fieldnames = [str(c).lstrip("\ufeff").strip()
                                 for c in (reader.fieldnames or [])]
            columns = list(reader.fieldnames or [])
            rows = [r for r in reader]
        notes.append(f"HealthFC Datensatz.csv: {len(rows)} rows; "
                     f"columns={columns}.")
        return (rows, columns), notes
    except Exception as exc:
        notes.append(f"HealthFC Datensatz.csv read failed: {exc}")
        return None, notes


def load_healthfc_dev(raw_dir: Path, n_target: int):
    """HealthFC dev clusters: deterministic 25/45/30 connected-component
    split (seed 20261207) via the N0 split helper, grouped by question.

    Returns (items, total_rows, notes). Evidence is the row's evidence
    column when one is present; columns are logged, never assumed.
    """
    notes = []
    loaded = _load_healthfc_rows(raw_dir)
    if loaded[0] is None:
        return [], 0, loaded[1]
    (rows, columns), load_notes = loaded
    notes.extend(load_notes)
    # Pick columns defensively (log what was found, never assume names).
    # Actual HealthFC columns (live N0 manifest): en_claim,
    # en_explanation, en_top_sentences, de_claim, ..., label, ... —
    # English rows are the en_* columns, so all 750 rows are English.
    q_col = next((c for c in ("en_claim", "question", "Question",
                              "claim", "Claim", "frage", "Frage")
                  if c in columns), None)
    id_col = next((c for c in ("id", "ID", "question_id") if c in columns),
                  None)
    ev_col = next((c for c in ("en_explanation", "en_top_sentences",
                               "evidence", "Evidence", "answer", "Answer",
                               "text", "Text", "explanation", "Explanation",
                               "article", "Article") if c in columns), None)
    gold_col = next((c for c in ("label", "Label", "verdict", "Verdict",
                                 "rating", "Rating") if c in columns), None)
    if q_col is None:
        notes.append(f"HealthFC: no question column in {columns}; skipped.")
        return [], len(rows), notes
    records = []
    for i, r in enumerate(rows):
        q = (r.get(q_col) or "").strip()
        if not q:
            continue
        records.append({
            "question_id": n0.sha256_text(q),
            "question": q,
            "evidence": (r.get(ev_col) or "") if ev_col else "",
            "gold": (r.get(gold_col) or "") if gold_col else "",
        })
    notes.append(f"HealthFC columns used: question={q_col}, id={id_col}, "
                 f"evidence={ev_col}, gold={gold_col}.")
    # Grouped-by-question 25/45/30 split (seed 20261207, English only):
    # each distinct question is its own component; IDs are SHA-256
    # hashes of the question text (opaque — never raw HealthFC text
    # in any manifest). This is the split the N0 audit intended but
    # never built (its column probe missed "en_claim").
    qhash_to_text = {}
    for r in records:
        qhash_to_text.setdefault(r["question_id"], r["question"])
    comp_list = [[h] for h in sorted(qhash_to_text)]
    group_by_comp = {h: n0.group_R(qhash_to_text[h])
                     for h in qhash_to_text}
    try:
        splits = n0.build_grouped_component_splits(
            comp_list, group_by_comp, seed=SEED, item_label="questions")
    except Exception as exc:
        notes.append(f"HealthFC component split failed: {exc}; skipped.")
        return [], len(rows), notes
    dev_ids = set(splits["splits"]["dev"])
    overlap = splits.get("overlap")
    notes.append(f"HealthFC components: {len(comp_list)}; "
                 f"dev={splits['n_components']['dev']}, "
                 f"cal={splits['n_components']['cal']}, "
                 f"test={splits['n_components']['test']}; "
                 f"overlap={overlap}.")
    assert overlap == 0, "HealthFC split overlap must be 0"
    sampled_ids = _sample_by_hash(dev_ids, n_target)
    by_id = {r["question_id"]: r for r in records}
    items = []
    for cid in sampled_ids:
        rec = by_id[cid]
        items.append({
            "dataset": "healthfc", "cluster_id": cid,
            "question": rec["question"], "gold": rec["gold"],
            "sources": [rec["evidence"]] if rec["evidence"] else [],
            "primary_model": "deberta",
        })
    notes.append(f"HealthFC dev clusters sampled: {len(items)} "
                 f"(target {n_target}).")
    return items, len(rows), notes


def _load_hc_stance_text(raw_dir: Path):
    """doc_id -> passage text from doc-all-stance.csv (LFS-fetched file).

    Returns (mapping, notes). Empty mapping when the file is absent.
    """
    csv.field_size_limit(10 ** 7)
    notes = []
    for cand in (raw_dir / "healthcontradict_repo" / "doc" / "doc-all-stance.csv",
                 raw_dir / "healthcontradict" / "doc" / "doc-all-stance.csv"):
        if cand.exists() and cand.stat().st_size > 1000:
            try:
                mapping = {}
                with open(cand, encoding="utf-8", newline="") as fh:
                    reader = csv.DictReader(fh)
                    for row in reader:
                        doc_id = (row.get("doc_id") or "").strip()
                        text = (row.get("text") or "").strip()
                        if doc_id and text:
                            mapping[doc_id] = text
                notes.append(f"HealthContradict stance text: "
                             f"{len(mapping)} docs from {cand.name}.")
                return mapping, notes
            except Exception as exc:
                notes.append(f"doc-all-stance.csv parse failed: {exc}; "
                             f"continuing without stance text.")
                return {}, notes
    notes.append("doc-all-stance.csv not available as a real file; "
                 "HealthContradict evidence text unavailable (MEI is "
                 "[NOT RUN YET] in the live N0 manifest).")
    return {}, notes


def load_hc_dev(raw_dir: Path, n0_manifest: dict):
    """All HealthContradict dev clusters (target 20).

    Dev IDs from manifests/split_ids_dev.json if present, else from the
    N0 manifest splits, else rebuilt deterministically from data/raw/
    with the N0 split helper (seed 20261207). Returns
    (items, total_instances, notes).
    """
    notes = []
    dev_ids = _load_split_ids_dev(REPO_ROOT)
    source = "manifests/split_ids_dev.json"
    if dev_ids is None:
        splits = (n0_manifest or {}).get("splits") or {}
        n_dev = ((splits.get("splits") or {}).get("n_components") or {}).get("dev")
        notes.append("split_ids_dev.json absent; N0 manifest records "
                     f"dev={n_dev} components but no dev IDs.")
        source = "rebuilt from data/raw/ via N0 split helper"
    records, load_notes = n0.load_healthcontradict_records(raw_dir, {})
    notes.extend(load_notes)
    if records is None:
        notes.append("HealthContradict rows not loaded; HC skipped.")
        return [], 0, notes
    total_instances = len(records)
    if dev_ids is None:
        splits = n0.build_components_and_splits(records, {})
        if splits.get("status") != "built":
            notes.append("HealthContradict component split not built: "
                         f"{splits.get('notes')}; HC skipped.")
            return [], total_instances, notes
        dev_ids = splits["_split_question_ids"]["dev"]
        assert splits.get("overlap") == 0, "HC split overlap must be 0"
        notes.append(f"HealthContradict components rebuilt: "
                     f"{splits['n_components']} (dev="
                     f"{splits['splits']['n_components']['dev']}).")
    else:
        notes.append(f"HealthContradict dev IDs from {source}: "
                     f"{len(dev_ids)}.")
    # dataset_ready rows: q_col in N0 is "query" (columns are
    # instance_id, topic_id, query, query_stance, doc_a, doc_b), so dev
    # IDs are query strings; match rows on query, fall back to topic_id.
    dev_set = set(str(x) for x in dev_ids)
    stance_text, stance_notes = _load_hc_stance_text(raw_dir)
    notes.extend(stance_notes)
    by_query = {}
    for r in records:
        by_query.setdefault(str(r.get("query") or ""), []).append(r)
        by_query.setdefault(str(r.get("topic_id") or ""), []).append(r)
    items = []
    n_no_text = 0
    for cid in sorted(dev_set):
        rows = by_query.get(cid, [])
        if not rows:
            notes.append(f"HC dev cluster {cid!r}: no dataset_ready rows.")
            continue
        question = str(rows[0].get("query") or cid)
        sources = []
        seen_docs = set()
        for r in rows:
            for doc_key in ("doc_a", "doc_b"):
                doc_id = str(r.get(doc_key) or "")
                if doc_id and doc_id not in seen_docs:
                    seen_docs.add(doc_id)
                    if doc_id in stance_text:
                        sources.append(stance_text[doc_id])
        if not sources:
            n_no_text += 1
        items.append({
            "dataset": "healthcontradict", "cluster_id": cid,
            "question": question,
            "gold": str(rows[0].get("query_stance") or ""),
            "sources": sources,
            "primary_model": "qwen",
        })
    if n_no_text:
        notes.append(f"HC dev clusters with no evidence text available: "
                     f"{n_no_text} of {len(items)} (scored as empty "
                     f"evidence; no text invented).")
    notes.append(f"HealthContradict dev clusters loaded: {len(items)}; "
                 f"total_instances={total_instances}.")
    return items, total_instances, notes


# ---------------------------------------------------------------------------
# Model loading / scoring (FP16, single GPU; each model guarded)
# ---------------------------------------------------------------------------
def _peak_vram_gb(device: str) -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated(device)) / 1e9
    except Exception:
        pass
    return 0.0


def _reset_peak(device: str):
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
    except Exception:
        pass


def load_qwen(device: str, errors: dict):
    """Qwen2.5-1.5B-Instruct, FP16. Returns (model, tokenizer, cand_ids)
    or None. Aborts Qwen scoring unless ' yes'/' no'/' unclear' each
    tokenize to exactly one token (N0 unit test)."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL_QWEN)
        cand = {}
        for word in (" yes", " no", " unclear"):
            ids = tok.encode(word, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(
                    f"Qwen candidate {word!r} is not a single token: {ids}")
            cand[word.strip()] = ids[0]
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_QWEN, torch_dtype=torch.float16,
            device_map={"": device} if device.startswith("cuda") else "auto")
        model.eval()
        return model, tok, cand
    except Exception as exc:
        errors["qwen"] = f"{type(exc).__name__}: {exc}"
        print(f"[N1] Qwen load failed: {errors['qwen']}", file=sys.stderr)
        return None


def score_qwen(qwen, question: str, windows: list, device: str):
    """Per-window (e, o, n) from the frozen Appendix B prompt.

    Softmax over the three single-token continuations ' yes'/' no'/
    ' unclear' at the final position (single token, so the mean
    token log-likelihood is the log-probability).
    """
    import torch

    model, tok, cand = qwen
    out = []
    ids = torch.tensor([[cand["yes"], cand["no"], cand["unclear"]]],
                       device=device)
    with torch.no_grad():
        for win in windows:
            prompt = STANCE_PROMPT.format(passage=win, question=question)
            inputs = tok(prompt, return_tensors="pt").to(device)
            logits = model(**inputs).logits[0, -1, :]
            probs = torch.softmax(logits[ids], dim=-1).float()
            e, o, n = (float(v) for v in probs[0].tolist())
            out.append((e, o, n))
    return out


def load_deberta(device: str, errors: dict):
    """DeBERTa-v3-base-mnli-fever-anli, FP16. Returns
    (model, tokenizer, label_idx) or None."""
    try:
        import torch
        from transformers import (AutoModelForSequenceClassification,
                                  AutoTokenizer)

        tok = AutoTokenizer.from_pretrained(MODEL_DEBERTA)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_DEBERTA, torch_dtype=torch.float16,
            device_map={"": device} if device.startswith("cuda") else "auto")
        model.eval()
        id2label = {int(k): str(v).lower()
                    for k, v in model.config.id2label.items()}
        label_idx = {}
        for idx, label in id2label.items():
            if "entail" in label:
                label_idx["entailment"] = idx
            elif "contrad" in label:
                label_idx["contradiction"] = idx
            elif "neutral" in label:
                label_idx["neutral"] = idx
        if len(label_idx) != 3:
            raise ValueError(f"DeBERTa label map incomplete: {id2label}")
        return model, tok, label_idx
    except Exception as exc:
        errors["deberta"] = f"{type(exc).__name__}: {exc}"
        print(f"[N1] DeBERTa load failed: {errors['deberta']}",
              file=sys.stderr)
        return None


def score_deberta(deberta, claim: str, windows: list, device: str):
    """Per-window (e, o, n): entailment -> support, contradiction ->
    opposition, neutral -> neutral. Hypothesis is the declarative
    claim (SciFact/HealthFC) or the question (QA items)."""
    import torch

    model, tok, label_idx = deberta
    out = []
    order = [label_idx["entailment"], label_idx["contradiction"],
             label_idx["neutral"]]
    with torch.no_grad():
        for win in windows:
            inputs = tok(win, claim, return_tensors="pt",
                         truncation=True, max_length=512).to(device)
            logits = model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).float()
            e = float(probs[order[0]])
            o = float(probs[order[1]])
            n = float(probs[order[2]])
            out.append((e, o, n))
    return out


def load_minicheck(device: str, errors: dict):
    """MiniCheck-Flan-T5-Large, FP16. Returns (model, tokenizer,
    yes_id, no_id) or None."""
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL_MINICHECK)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_MINICHECK, torch_dtype=torch.float16,
            device_map={"": device} if device.startswith("cuda") else "auto")
        model.eval()
        yes_ids = tok.encode("Yes", add_special_tokens=False)
        no_ids = tok.encode("No", add_special_tokens=False)
        if len(yes_ids) != 1 or len(no_ids) != 1:
            raise ValueError(
                f"MiniCheck Yes/No not single tokens: {yes_ids}/{no_ids}")
        return model, tok, yes_ids[0], no_ids[0]
    except Exception as exc:
        errors["minicheck"] = f"{type(exc).__name__}: {exc}"
        print(f"[N1] MiniCheck load failed: {errors['minicheck']}",
              file=sys.stderr)
        return None


def score_minicheck(minicheck, claim: str, windows: list, device: str):
    """Per-window binary support probability P(Yes) vs P(No) at the
    first decoded token, input 'premise: {window} hypothesis: {claim}'.
    Returns a list of support probabilities (one per window)."""
    import torch

    model, tok, yes_id, no_id = minicheck
    out = []
    with torch.no_grad():
        for win in windows:
            text = f"premise: {win} hypothesis: {claim}"
            enc = tok(text, return_tensors="pt", truncation=True,
                      max_length=512).to(device)
            dec_start = torch.tensor(
                [[model.config.decoder_start_token_id]], device=device)
            logits = model(input_ids=enc["input_ids"],
                           attention_mask=enc.get("attention_mask"),
                           decoder_input_ids=dec_start).logits[0, -1, :]
            pair = torch.stack([logits[yes_id], logits[no_id]])
            probs = torch.softmax(pair.float(), dim=-1)
            out.append(float(probs[0]))
    return out


# ---------------------------------------------------------------------------
# Checkpoint cache
# ---------------------------------------------------------------------------
def write_cache(rows: list, cache_path: Path):
    """Checkpoint scored clusters to parquet (JSONL fallback if
    pandas/pyarrow is unavailable). Returns the path actually written."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pandas as pd

        pd.DataFrame(rows).to_parquet(cache_path, index=False)
        return str(cache_path)
    except Exception as exc:
        fallback = cache_path.with_suffix(".jsonl")
        with open(fallback, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, default=str) + "\n")
        print(f"[N1] parquet write failed ({exc}); wrote JSONL fallback "
              f"to {fallback}", file=sys.stderr)
        return str(fallback)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="MedRisk-Verify N1: 100-cluster GPU pilot "
                    "(Kaggle T4 1x, FP16, <= 8 GPU-device-hours; "
                    "DEV split only).")
    parser.add_argument("--out_dir", default="/kaggle/working/n1_out",
                        help="Working output directory.")
    parser.add_argument("--auto_push", action="store_true",
                        help="Update CHECKPOINT.md, push manifests/n1_pilot.json "
                             "to GitHub and send a Telegram summary.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Do not load models or push; write a "
                             "models_not_run manifest only.")
    parser.add_argument("--max_clusters", type=int, default=MAX_CLUSTERS_DEFAULT,
                        help="Maximum DEV clusters to score (default 100).")
    parser.add_argument("--device", default="cuda:0",
                        help="Torch device for model scoring (default cuda:0).")
    args, _unknown = parser.parse_known_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Cache path rule (Day 4-5 guide Step 5.1): the default out_dir
    # /kaggle/working/n1_out puts the cache beside it,
    # /kaggle/working/n1_pilot_cache.parquet; any other out_dir puts
    # the cache inside out_dir.
    if str(out_dir) == "/kaggle/working/n1_out":
        cache_path = Path(out_dir).parent / "n1_pilot_cache.parquet"
    else:
        cache_path = out_dir / "n1_pilot_cache.parquet"
    raw_dir = out_dir.parent / "data" / "raw"
    print(f"[N1] {utcnow()} — MedRisk-Verify N1 starting (seed {SEED}, "
          f"max_clusters={args.max_clusters}, device={args.device}).")
    print(f"[N1] out_dir={out_dir} raw_dir={raw_dir} "
          f"cache_path={cache_path}")

    run_start = time.perf_counter()
    notes = []
    warnings = []

    # ---- Load the live N0 manifest (structure/counts source) ----
    n0_manifest, n0_manifest_source = _load_n0_manifest()
    if n0_manifest is not None:
        notes.append(f"N0 manifest read from {n0_manifest_source}.")
    else:
        notes.append("No N0 manifest found (repo, /tmp/n0_live.json or "
                     "GitHub raw); counts fall back to data actually loaded.")
        warnings.append("N0 manifest unavailable.")

    # ---- Bootstrap raw data (fresh-notebook fix) BEFORE sampling ----
    bootstrap = bootstrap_raw_data(raw_dir, notes, warnings,
                                   dry_run=args.dry_run)

    # ---- Sample DEV clusters (DEV only, never cal/test) ----
    hc_items, hc_total, hc_notes = load_hc_dev(raw_dir, n0_manifest)
    notes.extend(hc_notes)
    scifact_items, scifact_total, scifact_notes = load_scifact_dev(
        raw_dir, SCIFACT_DEV_TARGET)
    notes.extend(scifact_notes)
    healthfc_items, healthfc_total, healthfc_notes = load_healthfc_dev(
        raw_dir, HEALTHFC_DEV_TARGET)
    notes.extend(healthfc_notes)

    items = hc_items + scifact_items + healthfc_items
    if len(items) > args.max_clusters:
        notes.append(f"Sampled {len(items)} DEV clusters, truncated to "
                     f"--max_clusters={args.max_clusters} in dataset "
                     f"order (HealthContradict, SciFact, HealthFC).")
        items = items[:args.max_clusters]
    sampled_counts = {
        "healthcontradict": len(hc_items),
        "scifact": len(scifact_items),
        "healthfc": len(healthfc_items),
        "total_sampled": len(items),
    }
    print(f"[N1] DEV clusters sampled: {sampled_counts}")

    # ---- Total unique items for the N2+N3+N4 extrapolation ----
    # Sourced from the N0 manifest counts where available, else the
    # exact counts actually loaded; the exact number used is logged.
    n0_datasets = (n0_manifest or {}).get("datasets") or {}
    hc_n = hc_total or (n0_datasets.get("healthcontradict") or {}).get("n_rows") or 0
    if not hc_n:
        hc_n = (n0_datasets.get("healthcontradict_schema") or {}).get("n_rows") or 0
    total_unique_items = int(hc_n) + int(scifact_total) + int(healthfc_total)
    totals_used = {
        "healthcontradict_instances": int(hc_n),
        "scifact_claims_train_plus_dev": int(scifact_total),
        "healthfc_rows": int(healthfc_total),
        "total_unique_items": total_unique_items,
    }
    print(f"[N1] Extrapolation totals: {totals_used}")

    manifest = {
        "step": "N1",
        "script": "scripts/01_pilot_100_clusters.py",
        "generated_at_utc": utcnow(),
        "repo": "yeatasim-cse9/medrisk-verify",
        "proposal_lock": "proposal/MedRisk_Verify_Final_Proposal.tex "
                         "(revised proposal, 7 Dec 2026)",
        "seed": SEED,
        "device": args.device,
        "max_clusters": args.max_clusters,
        "defaults": {"tau0": TAU0, "tau_x": TAU_X, "beta": BETA,
                     "gamma": GAMMA, "eta": ETA, "zeta": ZETA,
                     "max_windows_per_source": MAX_WINDOWS_PER_SOURCE,
                     "window_tokens": [WINDOW_MIN_TOKENS, WINDOW_MAX_TOKENS],
                     "extrapolation_factor": EXTRAPOLATION_FACTOR,
                     "go_nogo_cap_hours": GO_NOGO_CAP_HOURS,
                     "pilot_gpu_hour_cap": PILOT_GPU_HOUR_CAP},
        "models": {"qwen": MODEL_QWEN, "deberta": MODEL_DEBERTA,
                   "minicheck": MODEL_MINICHECK},
        "sampled_counts": sampled_counts,
        "bootstrap": bootstrap,
        "totals_used_for_extrapolation": totals_used,
        "cache_path": str(cache_path),
        "notes": notes,
        "warnings": warnings,
    }

    def write_manifest(extra: dict):
        manifest.update(extra)
        manifest["generated_at_utc"] = utcnow()
        for target in (out_dir / "n1_pilot.json",
                       out_dir / "manifests" / "n1_pilot.json",
                       REPO_ROOT / "manifests" / "n1_pilot.json"):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(manifest, indent=2, default=str),
                              encoding="utf-8")
        return manifest

    def _fmt_float(value, fmt, default="n/a"):
        # NEVER format None as a float: the 7 Dec 2026 v1 crash was
        # f"{extrapolated:.2f}" with extrapolated=None (0 items scored).
        return format(value, fmt) if value is not None else default

    def do_auto_push(status, go_nogo, metric, pruning, extrapolated,
                     measured_sec_per_item, truncation_rate,
                     gpu_hours_used, n_scored, model_errors):
        """Checkpoint / push / Telegram (only --auto_push, not
        --dry_run). Each step guarded separately; one failure never
        aborts the others. All numbers formatted via _fmt_float."""
        if args.auto_push and args.dry_run:
            print("[N1] --auto_push ignored because --dry_run is set.")
            return
        if not args.auto_push:
            return
        try:
            import utils.automation as auto

            try:
                ok = auto.update_checkpoint(
                    "N1", status, gpu_hours_used,
                    "manifests/n1_pilot.json", metric,
                    f"N1 {status}: {metric}; Go/No-Go {go_nogo}; "
                    f"pruning: {pruning}")
                print(f"[N1] update_checkpoint: "
                      f"{'ok' if ok else 'FAILED (logged, continuing)'}")
            except Exception as exc:
                print(f"[N1] update_checkpoint failed (logged, continuing): "
                      f"{exc}", file=sys.stderr)
            try:
                ok = auto.git_push_outputs(
                    "N1 pilot: manifests/n1_pilot.json",
                    ["CHECKPOINT.md", "manifests/n1_pilot.json"])
                print(f"[N1] git_push_outputs: "
                      f"{'ok' if ok else 'FAILED (logged, continuing)'}")
            except Exception as exc:
                print(f"[N1] git_push_outputs failed (logged, continuing): "
                      f"{exc}", file=sys.stderr)
            try:
                ok = auto.send_telegram(
                    f"MedRisk-Verify N1 pilot {status} ({go_nogo}): "
                    f"extrapolated {_fmt_float(extrapolated, '.2f')} "
                    f"GPU-device-hours (cap {GO_NOGO_CAP_HOURS}); sec/item "
                    f"{_fmt_float(measured_sec_per_item, '.3f')}; truncation "
                    f"{truncation_rate:.1f}%; GPU hours used "
                    f"{gpu_hours_used:.2f}; clusters scored {n_scored}. "
                    f"Pruning: {pruning}")
                print(f"[N1] send_telegram: "
                      f"{'ok' if ok else 'FAILED (logged, continuing)'}")
            except Exception as exc:
                print(f"[N1] send_telegram failed (logged, continuing): "
                      f"{exc}", file=sys.stderr)
        except Exception as exc:
            print(f"[N1] auto_push import failed (logged, continuing): {exc}",
                  file=sys.stderr)

    # ---- Pre-flight: 0 clusters sampled even after bootstrap ----
    # Fail gracefully (manifest + push + Telegram, exit 1) instead of
    # loading models, scoring nothing and crashing on extrapolated=None.
    # --dry_run keeps the old models_not_run exit-0 path (local check
    # has no data and no GPU by design).
    if sampled_counts["total_sampled"] == 0 and not args.dry_run:
        missing = []
        for ds in ("healthcontradict", "scifact", "healthfc"):
            if sampled_counts[ds] == 0:
                b = (bootstrap or {}).get(ds) or {}
                missing.append(
                    f"{ds}: 0 clusters (bootstrap status="
                    f"{b.get('status', 'not attempted')})")
        error_text = ("N1 sampled 0 DEV clusters after bootstrap: "
                      + "; ".join(missing)
                      + ". No raw data / split IDs could be used; "
                        "see manifest notes/bootstrap.")
        print(f"[N1] {error_text}", file=sys.stderr)
        metric_fail = (f"Extrapolated hrs: n/a (NOT_DETERMINED); "
                       f"sec/item: n/a; clusters sampled: 0")
        write_manifest({
            "status": "FAILED",
            "models_run": [],
            "model_errors": {"error": error_text},
            "per_model": {},
            "measured_sec_per_item": None,
            "window_truncation_rate_pct": 0.0,
            "n_candidate_windows": 0,
            "n_scored_windows": 0,
            "extrapolated_gpu_device_hours": None,
            "extrapolation_formula": ("(measured_sec_per_item * "
                                      "total_unique_items / 3600) * 1.25"),
            "go_nogo": "NOT_DETERMINED",
            "pruning_recommendation": ("No extrapolation possible: no "
                                       "clusters sampled; fix the data "
                                       "bootstrap and re-run."),
            "gpu_hours_used": 0.0,
            "pilot_wall_hours": (time.perf_counter() - run_start) / 3600.0,
            "items": [],
        })
        do_auto_push("FAILED", "NOT_DETERMINED", metric_fail,
                     "No extrapolation possible: no clusters sampled; "
                     "fix the data bootstrap and re-run.",
                     None, None, 0.0, 0.0, 0, {"error": error_text})
        print(f"[N1] {utcnow()} — N1 finished (FAILED, NOT_DETERMINED).")
        return 1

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
        print(f"[N1] {reason}; writing models_not_run manifest, exit 0.")
        manifest["status"] = "models_not_run"
        manifest["models_run"] = []
        manifest["model_errors"] = {
            "reason": reason,
            "torch_available": torch_ok,
            "cuda_available": cuda_ok,
        }
        manifest["per_model"] = {}
        manifest["extrapolated_gpu_device_hours"] = None
        manifest["go_nogo"] = None
        manifest["gpu_hours_used"] = 0.0
        manifest["items"] = []
        write_manifest({})
        return 0

    # ---- GPU run: load models defensively, one failure != abort ----
    import torch

    device = args.device
    errors = {}
    per_model = {}
    gpu_start = time.perf_counter()

    _reset_peak(device)
    qwen = load_qwen(device, errors)
    per_model["qwen"] = {"loaded": qwen is not None,
                         "peak_vram_gb": _peak_vram_gb(device),
                         "error": errors.get("qwen")}
    _reset_peak(device)
    deberta = load_deberta(device, errors)
    per_model["deberta"] = {"loaded": deberta is not None,
                            "peak_vram_gb": _peak_vram_gb(device),
                            "error": errors.get("deberta")}
    _reset_peak(device)
    minicheck = load_minicheck(device, errors)
    per_model["minicheck"] = {"loaded": minicheck is not None,
                              "peak_vram_gb": _peak_vram_gb(device),
                              "error": errors.get("minicheck")}
    models_run = [m for m in ("qwen", "deberta", "minicheck")
                  if per_model[m]["loaded"]]
    print(f"[N1] Models loaded: {models_run}; errors: {errors or 'none'}")
    if not models_run:
        manifest["status"] = "FAILED"
        manifest["models_run"] = []
        manifest["model_errors"] = errors
        manifest["per_model"] = per_model
        manifest["extrapolated_gpu_device_hours"] = None
        manifest["go_nogo"] = "FAILED"
        manifest["gpu_hours_used"] = 0.0
        manifest["items"] = []
        write_manifest({})
        return 0

    # ---- Score the pilot ----
    scored_rows = []
    timing = {m: {"seconds": 0.0, "items": 0} for m in models_run}
    n_candidate_windows = 0
    n_scored_windows = 0
    n_truncated_tokens = 0
    w_below_1 = 0
    w_total = 0
    d_gt_01_x2 = 0
    n_x2 = 0

    for idx, item in enumerate(items, start=1):
        question = item["question"]
        slots = extract_slots(question)
        # Windows per source (max 6), ranked by question-token overlap.
        all_windows = []  # (source_idx, window, w)
        for src_idx, source in enumerate(item["sources"]):
            wins, n_cand = build_windows(source, question,
                                         MAX_WINDOWS_PER_SOURCE)
            n_candidate_windows += n_cand
            n_scored_windows += len(wins)
            for win in wins:
                all_windows.append((src_idx, win,
                                    qualifier_weight(win, slots)))
        # Primary scorer per item type; MiniCheck is a binary-support
        # diagnostic scored alongside whenever it loaded.
        e_o_by_model = {}
        for name, loader in (("qwen", qwen), ("deberta", deberta)):
            if loader is None:
                continue
            if name == "qwen" and item["primary_model"] != "qwen":
                continue
            if name == "deberta" and item["primary_model"] != "deberta":
                continue
            wins = [w for _, w, _ in all_windows]
            t0 = time.perf_counter()
            try:
                if name == "qwen":
                    e_o_by_model[name] = score_qwen(loader, question, wins,
                                                    device)
                else:
                    e_o_by_model[name] = score_deberta(loader, question, wins,
                                                       device)
            except Exception as exc:
                errors.setdefault(name, f"scoring failed: {exc}")
                print(f"[N1] {name} scoring failed on "
                      f"{item['cluster_id']}: {exc}", file=sys.stderr)
                continue
            timing[name]["seconds"] += time.perf_counter() - t0
            timing[name]["items"] += 1
        minicheck_support = []
        if minicheck is not None and all_windows:
            wins = [w for _, w, _ in all_windows]
            t0 = time.perf_counter()
            try:
                minicheck_support = score_minicheck(minicheck, question,
                                                    wins, device)
            except Exception as exc:
                errors.setdefault("minicheck", f"scoring failed: {exc}")
                print(f"[N1] minicheck scoring failed on "
                      f"{item['cluster_id']}: {exc}", file=sys.stderr)
            timing.setdefault("minicheck", {"seconds": 0.0, "items": 0})
            timing["minicheck"]["seconds"] += time.perf_counter() - t0
            timing["minicheck"]["items"] += 1
        # Bounded profile from the primary scorer's weighted maxima.
        primary = e_o_by_model.get(item["primary_model"], [])
        a = b = 0.0
        src_opp = {}
        for (src_idx, _win, w), (e, o, _n) in zip(all_windows, primary):
            a = max(a, w * e)
            b = max(b, w * o)
            src_opp[src_idx] = max(src_opp.get(src_idx, 0.0), w * o)
            w_total += 1
            if w < 1.0:
                w_below_1 += 1
        d = source_deletion_persistence(list(src_opp.values()))
        if len(item["sources"]) >= 2 and item["dataset"] == "healthcontradict":
            n_x2 += 1
            if d > 0.1:
                d_gt_01_x2 += 1
        h, k, s, q, verdict = profile(a, b, d)
        scored_rows.append({
            "dataset": item["dataset"],
            "cluster_id": item["cluster_id"],
            "group": n0.group_R(question),
            "gold": item["gold"],
            "n_sources": len(item["sources"]),
            "n_windows_scored": len(all_windows),
            "a": round(a, 6), "b": round(b, 6), "h": round(h, 6),
            "k": round(k, 6), "D": round(d, 6), "s": round(s, 6),
            "q": round(q, 6), "V": verdict,
            "primary_model": item["primary_model"],
            "minicheck_mean_support": (
                round(sum(minicheck_support) / len(minicheck_support), 6)
                if minicheck_support else None),
        })
        if idx % CHECKPOINT_EVERY == 0 or idx == len(items):
            written = write_cache(scored_rows, cache_path)
            print(f"[N1] Checkpoint {idx}/{len(items)} clusters -> {written}")

    gpu_hours_used = (time.perf_counter() - gpu_start) / 3600.0

    # ---- Per-model timings, VRAM, truncation, extrapolation ----
    for name in models_run:
        secs = timing[name]["seconds"]
        n_it = timing[name]["items"]
        per_model[name]["seconds_per_item"] = secs / n_it if n_it else None
        per_model[name]["items_scored"] = n_it
        per_model[name]["total_seconds"] = secs
        # Peak VRAM recorded at load; refresh with the run peak.
        per_model[name]["peak_vram_gb"] = max(
            per_model[name]["peak_vram_gb"], _peak_vram_gb(device))
    measured_sec_per_item = sum(timing[m]["seconds"] for m in models_run)
    n_scored = len(scored_rows)
    measured_sec_per_item = (measured_sec_per_item / n_scored
                             if n_scored else None)
    truncation_rate = (100.0 * (n_candidate_windows - n_scored_windows)
                       / n_candidate_windows) if n_candidate_windows else 0.0
    extrapolated = None
    if measured_sec_per_item is not None and total_unique_items > 0:
        extrapolated = (measured_sec_per_item * total_unique_items / 3600.0
                        * EXTRAPOLATION_FACTOR)
    # extrapolated is None when nothing was scored (n_scored == 0):
    # that is a FAILED pilot with go/no-go NOT_DETERMINED, never an
    # OVER_CAP and never a formatting crash.
    if extrapolated is None:
        go_nogo = "NOT_DETERMINED"
        status = "FAILED"
        pruning = ("No extrapolation possible: no items were scored "
                   "(see notes/bootstrap); fix the data bootstrap and "
                   "re-run.")
    else:
        go_nogo = ("PASS" if extrapolated <= GO_NOGO_CAP_HOURS
                   else "OVER_CAP")
        status = "DONE"  # OVER_CAP is still a completed pilot.
    if extrapolated is not None and extrapolated > GO_NOGO_CAP_HOURS:
        shares = {m: (timing[m]["seconds"]
                      / max(sum(timing[x]["seconds"] for x in models_run), 1e-9))
                  for m in models_run}
        bottleneck = max(shares, key=shares.get)
        if bottleneck == "qwen":
            rec = ("Reduce windows per source from 6 to 4 (Qwen dominates "
                   f"{shares['qwen']:.0%} of measured scoring time); "
                   "re-measure before N2.")
        elif bottleneck == "minicheck":
            rec = ("Drop the MiniCheck binary-support pass from the N2 "
                   "cache (MiniCheck dominates "
                   f"{shares['minicheck']:.0%} of measured scoring time); "
                   "re-score only flagged items in N3.")
        else:
            rec = ("Reduce windows per source from 6 to 4 and score "
                   "DeBERTa on the top-3 windows only (DeBERTa dominates "
                   f"{shares['deberta']:.0%} of measured scoring time).")
        if _peak_vram_gb(device) > 14.0:
            rec += (" Also drop the 7B check (N6) from the plan: peak VRAM "
                    f"{_peak_vram_gb(device):.1f} GB leaves no headroom.")
        if truncation_rate > 25.0:
            rec += (" Cut the retrieval diagnostic: truncation rate is "
                    f"{truncation_rate:.1f}%.")
        pruning = rec
    elif extrapolated is not None:
        pruning = ("None required (extrapolated core hours within the "
                   f"{GO_NOGO_CAP_HOURS} h cap).")
    metric = (f"Extrapolated hrs: {_fmt_float(extrapolated, '.2f')} "
              f"({go_nogo}); sec/item: "
              f"{_fmt_float(measured_sec_per_item, '.3f')}; "
              f"peak VRAM: {max(per_model[m]['peak_vram_gb'] for m in models_run):.2f} GB; "
              f"truncation: {truncation_rate:.1f}%")
    write_manifest({
        "status": status,
        "models_run": models_run,
        "model_errors": errors,
        "per_model": per_model,
        "measured_sec_per_item": measured_sec_per_item,
        "window_truncation_rate_pct": round(truncation_rate, 2),
        "n_candidate_windows": n_candidate_windows,
        "n_scored_windows": n_scored_windows,
        "extrapolated_gpu_device_hours": extrapolated,
        "extrapolation_formula": ("(measured_sec_per_item * "
                                  "total_unique_items / 3600) * 1.25"),
        "go_nogo": go_nogo,
        "pruning_recommendation": pruning,
        "gpu_hours_used": gpu_hours_used,
        "pilot_wall_hours": (time.perf_counter() - run_start) / 3600.0,
        "prevalence_audit": {
            "fraction_items_w_lt_1": (w_below_1 / w_total if w_total else None),
            "n_windows_w_lt_1": w_below_1, "n_windows": w_total,
            "fraction_x2_D_gt_0.1": (d_gt_01_x2 / n_x2 if n_x2 else None),
            "n_x2": n_x2,
        },
        "items": scored_rows,
    })
    print(f"[N1] {metric}")
    print(f"[N1] Go/No-Go: {go_nogo}; pruning: {pruning}")
    print(f"[N1] GPU hours used (measured wall time on GPU): "
          f"{gpu_hours_used:.3f}")

    # ---- Checkpoint / push / Telegram (only --auto_push, not --dry_run) ----
    do_auto_push(status, go_nogo, metric, pruning, extrapolated,
                 measured_sec_per_item, truncation_rate, gpu_hours_used,
                 n_scored, errors)
    print(f"[N1] {utcnow()} — N1 finished ({status}, {go_nogo}).")
    # A pilot that scored nothing produced no extrapolation: exit
    # non-zero so Kaggle / the caller cannot mistake it for a pass.
    return 1 if extrapolated is None else 0


if __name__ == "__main__":
    raise SystemExit(main())
