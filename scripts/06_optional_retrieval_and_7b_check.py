"""MedRisk-Verify N6: final stress test (7B capacity check + source-excluded
PubMed/DailyMed retrieval diagnostic + continuous s(E) recovery).

Operative spec: DAY_19_TO_21_N6_EXECUTION_GUIDE.md (Step 1 prompt). Kaggle
T4 x2 with CUDA_VISIBLE_DEVICES=0, cap <= 8 GPU-device-hours, 50-item
Parquet checkpointing + resume. Three modules, one script:

  MODULE 1 — Qwen2.5-7B-Instruct (4-bit NF4) on the 25 held-out
    HealthContradict TEST clusters (250 canonical items: S 50 / C 50 /
    X 100 / I0 50), exact frozen DEV config, same BM25 top-16 windows
    (<8-word filter) as N2-v3 with empty-context prior subtraction.
    Compared against the cached 1.5B scores (Release n3-baselines-cache,
    e1_mei_scores.parquet, test split).
  MODULE 2 — Capped source-excluded PubMed + DailyMed retrieval on 100
    deterministically sampled MedHallu pqa_labeled pairs (200 items),
    stratified Clinical-Action vs General (N0 frozen group classifier).
    Originating PubMedQA PMIDs excluded prior to ranking; query string,
    snapshot date, PMIDs/SetIDs and SHA-256 frozen into
    manifests/n6_retrieval_manifest.json. Scored with frozen MRV
    (Qwen2.5-1.5B + prior subtraction) AND MiniCheck under (a) open
    retrieval and (b) original released knowledge (control). Harder
    open-retrieval diagnostic; NO formal risk transfer is claimed.
  MODULE 3 — MedHallu continuous ungated s(E) recovery on the same 100
    pairs: BOTH hard-gated q(E) and continuous s(E) (response-level AND
    min-sentence) with AUPRC / AUROC / paired accuracy / zero-tie
    fraction. This closes the single NOT RECOVERABLE footnote from N5's
    e4_tie_diagnostic.csv (per-sentence ungated s_s was never saved in
    the N4 Parquet; this script computes s_s itself, so both values are
    available here).

DESIGN NOTES (deviations from the revised proposal, logged in the
summary — same practice as N5's design_note):
  * Proposal Sec 5 says the 7B capacity check runs on a "development-only
    stratified subset" and "no test data is used for it". The Day 19-21
    guide (operative spec) explicitly puts it on the held-out TEST split
    (25 clusters / 250 items). The guide is implemented as written.
  * Proposal Table (Sec 7) lists N6 as full-programme only (9 GPU-h,
    outside the 30-day thesis scope). The guide's reduced N6 (~1-1.5
    GPU-h) is implemented instead.
  * MedCPT cross-encoder: proposal says full-programme only; the guide
    allows it only if VRAM/time clearly allows. Default is deterministic
    BM25 reranking; MedCPT is NOT used (logged).
  * The 1.5B comparison in Module 1 uses the cached N3 e1 scores
    (frozen, never re-scored); only the 7B arm is scored here.

SAFETY / PROVENANCE (lessons from N0-N5, enforced in code):
  * Labels are indexed by QWEN_LABELS (' yes'/' no'/' unclear') and by
    n2._LABEL_KEYS ('yes'/'no'/'unclear') — NEVER by hardcoded
    'Yes'/'No'/'Unclear'. That exact mismatch crashed the N2a V8 run
    with KeyError: 'Yes'. A selftest regression check covers it.
  * VRAM reset uses an INTEGER device index, never the string "cuda:0"
    (that was the N2a V1 crash: RuntimeError: Invalid device argument).
  * Models are loaded sequentially and freed between modules
    (del + gc + empty_cache). 7B 4-bit first, then 1.5B + MiniCheck.
  * git_push_outputs is preceded by fetch + reset CHECKPOINT +
    pull --rebase (the N4 'fetch first' lesson); aborts loudly without
    force-pushing on any failure (copied from N5).
  * No raw dataset text ever enters any output file (hashes/IDs only);
    asserted with the same raw-text guard 03/04/05 use.
  * NCBI contact uses the public GitHub noreply address
    (yeatasim-cse9@users.noreply.github.com, already the repo's git
    identity) — never the user's personal/university email.
  * Retrieval is best-effort per question: an API failure is logged and
    the run continues with the available candidates (or an empty
    evidence set for that pair). Results are never fabricated.

CPU --selftest runs synthetic unit tests only (no GPU, no network).
--dry_run writes models_not_run. Local validation modes (no GPU):
  --modules retrieval   real NCBI/DailyMed calls for a small sample,
                        writes the retrieval manifest only.
  --modules metrics     recompute M2/3-style metrics + tie stats from
                        the cached N4 Parquet (needs --parquet_dir).
  --modules m1cpu       MEI rebuild + frozen-window rebuild + cache
                        assertion on CPU (bootstrap raw data, no models).
7B scoring itself is Kaggle-only; no 7B numbers are ever faked.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import random
import re
import subprocess
import sys
import time
import traceback
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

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

_N2A_PATH = REPO_ROOT / "scripts" / "02a_dev_scorer_ablation.py"
_n2a_spec = importlib.util.spec_from_file_location("n2a_module", _N2A_PATH)
n2a = importlib.util.module_from_spec(_n2a_spec)
_n2a_spec.loader.exec_module(n2a)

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
MAX_WINDOWS = 16
MIN_WORDS_PER_WINDOW = 8  # fragment/title-only filter (N2-v3 rule)
GPU_HOUR_CAP = 8.0
EXTRAPOLATION_FACTOR = 1.25
CHECKPOINT_EVERY = 50
N_RETRIEVAL_PAIRS = 100
RETRIEVAL_TOP_K = 5
NCBI_SLEEP_S = 0.35  # 3 req/s unauthenticated rate limit
NCBI_TOOL = "medrisk-verify"
# Public GitHub noreply address (already the repo's git identity).
# NEVER the user's personal/university email.
NCBI_EMAIL = "yeatasim-cse9@users.noreply.github.com"
RELEASE_TAG_N6 = "n6-stress-cache"
RELEASE_TAG_N2 = "n2-profile-cache"
RELEASE_TAG_N3 = "n3-baselines-cache"
RELEASE_TAG_N4 = "n4-medhallu-cache"
GITHUB_RAW_BASE = ("https://raw.githubusercontent.com/yeatasim-cse9/"
                   "medrisk-verify/main")
RELEASE_DOWNLOAD_BASE = ("https://github.com/yeatasim-cse9/medrisk-verify"
                         "/releases/download")
MODEL_QWEN_7B = "Qwen/Qwen2.5-7B-Instruct"
MODEL_QWEN_15B = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_MINICHECK = "lytang/MiniCheck-Flan-T5-Large"
QWEN_MIN_SEC_PER_ITEM = 0.01  # N1 silent-bug gate (Qwen must take time)

# Frozen coefficients (verified against the manifest at runtime).
EXPECTED_FROZEN = {"beta": 0.0, "gamma": 0.25, "tau_0": 0.4,
                   "tau_x": 0.7, "eta": 0.0, "zeta": 1.0}

# Expected counts (asserted on load; fail loudly on drift).
EXPECTED = {
    "mei_questions": 81, "mei_items_total": 1106,
    "test_canonical_items": 250,
    "test_conditions": {"S": 50, "C": 50, "X": 100, "I0": 50},
    "e1_test_rows": 342, "e4_pairs": 1000, "e4_items": 2000,
}

M1_SCORE_COLUMNS = [
    "item_id", "cluster_id", "split", "group", "condition",
    "proposed_answer", "q_7b", "s_7b", "V_7b", "a_7b", "b_7b", "D_7b",
    "q_15b", "V_15b", "n_windows",
]
N6_SCORE_COLUMNS = [
    "pair_id", "question_hash", "answer_type", "difficulty",
    "hallucination_category", "group", "arm",
    "qwen_joint_score", "minicheck_score",
    "mrv_q_resp", "mrv_s_resp", "mrv_q_min_sent", "mrv_s_min_sent",
    "mrv_max_opposition", "mrv_abstain",
]
N6_CSV_COLUMNS = [
    "module", "system", "arm", "n_items", "n_pairs",
    "paired_objective", "paired_sx_rejection_q_frac",
    "paired_sx_rejection_verdict_frac", "macro_f1_x_vs_sc", "f1_x",
    "four_way_macro_f1", "auprc", "auprc_ci_low", "auprc_ci_high",
    "auroc", "auroc_ci_low", "auroc_ci_high",
    "paired_accuracy", "paired_accuracy_ci_low", "paired_accuracy_ci_high",
    "zero_tie_fraction", "paired_accuracy_excl_zero_ties",
    "sec_per_item", "peak_vram_gb", "note",
]
# Markers whose presence in an output file means raw dataset text leaked.
FORBIDDEN_RAW_MARKERS = (
    '"question":', '"knowledge":', '"answer":', '"ground_truth":',
    '"hallucinated_answer":', '"Question":', '"Knowledge":',
    '"Ground Truth":', '"Hallucinated Answer":',
)

# Small stopword set for DailyMed drug-term extraction (deterministic).
_DAILYMED_STOPWORDS = {
    "what", "which", "does", "doesn", "should", "there", "their",
    "about", "after", "before", "between", "during", "whether",
    "patients", "patient", "people", "person", "study", "studies",
    "effect", "effects", "risk", "risks", "benefit", "benefits",
    "treatment", "treatments", "disease", "diseases", "condition",
    "health", "medical", "clinical", "evidence", "review", "trial",
    "trials", "group", "groups", "compared", "compare", "increase",
    "decrease", "reduce", "reduces", "improve", "improves", "cause",
    "causes", "associated", "association", "among", "between", "using",
    "based", "results", "result", "significantly", "reported",
}


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# GPU helpers (integer device index ONLY — the N2a V1 crash was passing
# the string "cuda:0" to torch.cuda.reset_peak_memory_stats).
# ---------------------------------------------------------------------------
def _device_index(device: str) -> int:
    """'cuda:0' -> 0, 'cuda' -> 0, 'cpu' -> -1 (no CUDA device)."""
    if device is None:
        return -1
    dev = str(device).strip().lower()
    if dev.startswith("cuda:"):
        try:
            return int(dev.split(":", 1)[1])
        except ValueError:
            return 0
    if dev == "cuda":
        return 0
    return -1


def _reset_peak(device: str, warnings: list | None = None) -> None:
    """Reset peak VRAM stats using an INTEGER index. Never crashes."""
    try:
        import torch

        idx = _device_index(device)
        if idx >= 0 and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(idx)
    except Exception as exc:  # pragma: no cover - never fatal
        if warnings is not None:
            warnings.append(f"VRAM reset failed (non-fatal): {exc}")


def _peak_vram_gb(device: str) -> float:
    """Peak allocated VRAM in GB since the last reset (0.0 if no GPU)."""
    try:
        import torch

        idx = _device_index(device)
        if idx >= 0 and torch.cuda.is_available():
            return round(
                torch.cuda.max_memory_allocated(idx) / 1e9, 3)
    except Exception:
        pass
    return 0.0


def _free_model(obj):
    """Release a model: drop the reference + gc + empty_cache.
    Callers MUST reassign: `model = _free_model(model)` — a bare
    `del` inside this function cannot drop the caller's reference."""
    try:
        del obj
    except Exception:
        pass
    try:
        gc.collect()
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Frozen config (local manifest first, GitHub-raw fallback, hardcoded lock)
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
    else the hardcoded EXPECTED_FROZEN (with a warning)."""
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
# Release download + Parquet/CSV helpers (same pattern as N3/N5)
# ---------------------------------------------------------------------------
def download_release_asset(tag: str, name: str, dest: Path) -> Path:
    """Download one GitHub Release asset (follows the S3 redirect)."""
    url = f"{RELEASE_DOWNLOAD_BASE}/{tag}/{name}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url, headers={"User-Agent": "medrisk-verify-n6"})
    with urllib.request.urlopen(req, timeout=300) as resp, \
            open(dest, "wb") as fh:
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
        print(f"[N6] parquet write failed ({exc}); wrote JSONL fallback "
              f"to {fallback}", file=sys.stderr)
        return str(fallback)


def read_rows_parquet(path: Path):
    """Load rows from a Parquet checkpoint (or its JSONL fallback)."""
    if path.exists():
        try:
            import pandas as pd

            df = pd.read_parquet(path)
            return df.to_dict("records")
        except Exception as exc:
            print(f"[N6] parquet read failed ({exc}); trying JSONL.",
                  file=sys.stderr)
    fallback = path.with_suffix(".jsonl")
    if fallback.exists():
        return [json.loads(line) for line in
                fallback.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    return []


def write_csv_rows(rows: list, fieldnames: list, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return str(path)


def assert_no_raw_text(paths, forbidden_markers=FORBIDDEN_RAW_MARKERS):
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
        raise ValueError("[N6] RAW-TEXT GUARD FAILED: " + "; ".join(bad))
    print(f"[N6] raw-text guard OK ({len(paths)} files scanned)")


# ---------------------------------------------------------------------------
# Label correction (V8 regression guard). The correction indexes by
# QWEN_LABELS (' yes'/' no'/' unclear') — the keys of the dict returned
# by n2._qwen_label_logprobs via n2._LABEL_KEYS. NEVER by hardcoded
# 'Yes'/'No'/'Unclear': that exact mismatch crashed the N2a V8 run
# with KeyError: 'Yes' on scorer B's first item.
# ---------------------------------------------------------------------------
QWEN_LABELS = n2a.QWEN_LABELS  # (' yes', ' no', ' unclear')


def correct_logprobs(lp: dict, prior: dict):
    """corrected(y) = log P(y|passage) - log P(y|empty), softmaxed over
    the 3 labels. Pure function (selftest covers it without a model).
    lp/prior are keyed by n2._LABEL_KEYS ('yes'/'no'/'unclear')."""
    corr = [lp[k] - prior[k] for k in n2._LABEL_KEYS]
    mx = max(corr)
    exps = [math.exp(c - mx) for c in corr]
    tot = sum(exps)
    return tuple(e / tot for e in exps)


# ---------------------------------------------------------------------------
# PMID recovery from Knowledge text (MedHallu rows carry no PMID field)
# ---------------------------------------------------------------------------
_PMID_RE = re.compile(r"PMID[:\s#]*(\d{7,8})\b", re.IGNORECASE)
_PUBMED_URL_RE = re.compile(
    r"pubmed\.ncbi\.nlm\.nih\.gov/(\d{7,8})\b", re.IGNORECASE)
_PUBMED_PATH_RE = re.compile(r"pubmed/(\d{7,8})\b", re.IGNORECASE)


def extract_pmids(text: str) -> list:
    """All PMIDs mentioned in `text`, sorted unique. Empty list means
    unknown origin (logged, never guessed)."""
    found = set()
    for rx in (_PMID_RE, _PUBMED_URL_RE, _PUBMED_PATH_RE):
        found.update(rx.findall(text or ""))
    return sorted(found)


# ---------------------------------------------------------------------------
# Deterministic stratified sampling of MedHallu pairs
# ---------------------------------------------------------------------------
def sample_retrieval_pairs(pair_questions: dict, n_pairs: int,
                          seed: int = SEED):
    """pair_questions: {pair_id: question_text}. Stratify by the N0
    frozen group classifier (n0.group_R). Largest-remainder allocation
    across groups; within a group, sorted pair_ids sampled with a
    fixed-seed RNG. Returns (sampled_pair_ids, group_counts, info).
    Falls back to difficulty strata only if group_R is unavailable
    (logged explicitly); group_R is pure, so this should not happen."""
    try:
        groups = {pid: n0.group_R(q) for pid, q in pair_questions.items()}
        stratum_key = "group"
    except Exception as exc:  # pragma: no cover - defensive
        groups = {pid: "unknown" for pid in pair_questions}
        stratum_key = f"group_fallback_unknown ({exc})"
    by_group = defaultdict(list)
    for pid, grp in groups.items():
        by_group[grp].append(pid)
    for grp in by_group:
        by_group[grp].sort()
    total = len(pair_questions)
    # Largest-remainder proportional allocation.
    raw = {g: n_pairs * len(pids) / total for g, pids in by_group.items()}
    alloc = {g: int(v) for g, v in raw.items()}
    remainder = n_pairs - sum(alloc.values())
    order = sorted(by_group, key=lambda g: (-(raw[g] - alloc[g]), g))
    for g in order[:remainder]:
        alloc[g] += 1
    rng = random.Random(seed)
    sampled = []
    counts = {}
    for grp in sorted(by_group):
        k = min(alloc[grp], len(by_group[grp]))
        sampled.extend(rng.sample(by_group[grp], k))
        counts[grp] = k
    sampled.sort()
    info = {"stratum_key": stratum_key, "group_counts": counts,
            "group_totals": {g: len(p) for g, p in by_group.items()},
            "n_pairs_total": total, "n_pairs_sampled": len(sampled)}
    return sampled, counts, info


# ---------------------------------------------------------------------------
# NCBI E-utilities + DailyMed retrieval (best-effort, never crashes)
# ---------------------------------------------------------------------------
def _http_get_json(url: str, params: dict, timeout: int = 30):
    """GET with the NCBI rate-limit sleep BEFORE the request. Returns
    parsed JSON or raises (caller logs and continues)."""
    time.sleep(NCBI_SLEEP_S)
    query = urllib.parse.urlencode(params)
    req = urllib.request.Request(f"{url}?{query}", headers={
        "User-Agent": f"{NCBI_TOOL}/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_text(url: str, params: dict, timeout: int = 60):
    """GET with the NCBI rate-limit sleep BEFORE the request. Returns
    raw text or raises (caller logs and continues)."""
    time.sleep(NCBI_SLEEP_S)
    query = urllib.parse.urlencode(params)
    req = urllib.request.Request(f"{url}?{query}", headers={
        "User-Agent": f"{NCBI_TOOL}/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def ncbi_search(question: str):
    """esearch (top-5 PMIDs) + efetch (titles + abstracts) for one
    question. Returns (candidates, error_or_None) where candidates is
    a list of {pmid, title, text, source: 'pubmed'}. Any failure
    returns ([], error_string) — never raises."""
    term = (question or "").strip()
    if not term:
        return [], "empty question"
    try:
        esearch = _http_get_json(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            {"db": "pubmed", "term": term[:400], "retmax": RETRIEVAL_TOP_K,
             "retmode": "json", "tool": NCBI_TOOL, "email": NCBI_EMAIL})
        idlist = (esearch.get("esearchresult", {}) or {}).get("idlist", [])
    except Exception as exc:
        return [], f"esearch failed: {type(exc).__name__}: {exc}"
    if not idlist:
        return [], None  # no results is not an error
    try:
        xml_text = _http_get_text(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            {"db": "pubmed", "id": ",".join(idlist[:RETRIEVAL_TOP_K]),
             "rettype": "abstract", "retmode": "xml",
             "tool": NCBI_TOOL, "email": NCBI_EMAIL})
    except Exception as exc:
        return [], f"efetch failed: {type(exc).__name__}: {exc}"
    candidates = []
    try:
        root = ET.fromstring(xml_text)
    except Exception as exc:
        return [], f"efetch XML parse failed: {exc}"
    for article in root.findall(".//PubmedArticle"):
        pmid_el = article.find(".//PMID")
        pmid = (pmid_el.text or "").strip() if pmid_el is not None else ""
        title_el = article.find(".//ArticleTitle")
        title = "".join(title_el.itertext()).strip() if title_el is not None \
            else ""
        abstract_parts = []
        for abs_el in article.findall(".//AbstractText"):
            abstract_parts.append("".join(abs_el.itertext()).strip())
        abstract = " ".join(p for p in abstract_parts if p)
        if not pmid:
            continue
        text = (title + " " + abstract).strip()
        candidates.append({"pmid": pmid, "title": title, "text": text,
                           "source": "pubmed"})
    return candidates, None


def extract_drug_terms(question: str, max_terms: int = 2) -> list:
    """Candidate drug-name terms for a DailyMed query: the longest
    alphabetic words (len >= 5) not in the stopword set, deterministic
    order (length desc, then alphabetical). No external lexicon."""
    words = re.findall(r"[a-z]+", (question or "").lower())
    cands = sorted({w for w in words
                    if len(w) >= 5 and w not in _DAILYMED_STOPWORDS},
                   key=lambda w: (-len(w), w))
    return cands[:max_terms]


def dailymed_search(question: str, group: str):
    """DailyMed SPL lookup, Clinical-Action questions only. Returns
    (candidates, error_or_None, skipped_reason_or_None). Candidates
    carry {setid, title, text, source: 'dailymed'}; text is the SPL
    title (DailyMed serves full labels as XML; titles only are used
    here, logged explicitly). Any failure returns ([], error, None)."""
    if group != "Clinical-Action":
        return [], None, "skipped_not_action"
    terms = extract_drug_terms(question)
    if not terms:
        return [], None, "skipped_no_drug_term"
    candidates = []
    seen = set()
    for term in terms:
        try:
            data = _http_get_json(
                "https://dailymed.nlm.nih.gov/dailymed/services/v2/"
                "spls.json",
                {"drug_name": term})
        except Exception as exc:
            return candidates, (
                f"dailymed failed for term {term!r}: "
                f"{type(exc).__name__}: {exc}"), None
        for spl in (data or {}).get("data", [])[:RETRIEVAL_TOP_K]:
            setid = str(spl.get("setid", "")).strip()
            title = str(spl.get("title", "")).strip()
            if not setid or setid in seen:
                continue
            seen.add(setid)
            candidates.append({
                "setid": setid, "title": title,
                "text": f"DailyMed SPL {setid}: {title}",
                "source": "dailymed"})
    return candidates, None, None


def rerank_candidates(question: str, candidates: list):
    """Deterministic BM25 rerank of the candidate passages against the
    question (n2.rank_windows; MedCPT cross-encoder NOT used — see
    header design notes). Returns the candidates in reranked order."""
    if not candidates:
        return []
    ranked, _method = n2.rank_windows(
        question, [(i, c["text"]) for i, c in enumerate(candidates)])
    order = [idx for idx, _text, _score in ranked]
    return [candidates[i] for i in order]


def retrieve_for_pair(pair_id: int, question: str, knowledge_text: str,
                      group: str, snapshot_date: str):
    """Full retrieval for one MedHallu pair. Returns a manifest record
    (hashes/IDs/counts only — no raw question/knowledge text)."""
    origin_pmids = extract_pmids(knowledge_text)
    pubmed_cands, pubmed_err = ncbi_search(question)
    daily_cands, daily_err, daily_skip = dailymed_search(question, group)
    api_failures = []
    if pubmed_err:
        api_failures.append(pubmed_err)
    if daily_err:
        api_failures.append(daily_err)
    # Exclude originating PMIDs BEFORE ranking.
    excluded = []
    kept_pubmed = []
    for cand in pubmed_cands:
        if cand["pmid"] in origin_pmids:
            excluded.append(cand["pmid"])
        else:
            kept_pubmed.append(cand)
    all_cands = kept_pubmed + daily_cands
    reranked = rerank_candidates(question, all_cands)
    top = reranked[:RETRIEVAL_TOP_K]
    knowledge = "\n".join(c["text"] for c in top if c["text"].strip())
    pmids = [c.get("pmid") for c in top if c.get("pmid")]
    setids = [c.get("setid") for c in top if c.get("setid")]
    return {
        "pair_id": int(pair_id),
        "question_hash": sha256_text(question or ""),
        "group": group,
        # The guide says to freeze the query string; the project's
        # no-raw-text rule (hashes only) takes precedence, so the
        # query is frozen as its SHA-256 + length. The question is
        # recoverable from the public dataset by pair_id and the hash
        # verifies it exactly.
        "query_sha256": sha256_text(question or ""),
        "query_chars": len(question or ""),
        "snapshot_date": snapshot_date,
        "origin_pmids": origin_pmids,
        "unknown_origin": len(origin_pmids) == 0,
        "n_pubmed_candidates": len(pubmed_cands),
        "n_dailymed_candidates": len(daily_cands),
        "dailymed_skipped_reason": daily_skip,
        "excluded_pmids": sorted(set(excluded)),
        "n_excluded": len(set(excluded)),
        "retrieved_pmids": pmids,
        "retrieved_setids": setids,
        "n_retrieved": len(top),
        "rerank_method": "bm25 (MedCPT cross-encoder NOT used)",
        "retrieved_knowledge_sha256": sha256_text(knowledge),
        "retrieved_knowledge_chars": len(knowledge),
        "api_failures": api_failures,
    }, knowledge


# ---------------------------------------------------------------------------
# MODULE 1 — 7B capacity check on HealthContradict TEST split only
# ---------------------------------------------------------------------------
def build_test_items(raw_dir: Path, notes: list, warnings: list):
    """Bootstrap raw data + rebuild the MEI (same code path as N3).
    Returns (test_items, mei_report). test_items are the 250 canonical
    TEST items (S/C/X/I0 only); X2 and duplicates are excluded."""
    bootstrap = n1.bootstrap_raw_data(raw_dir, notes, warnings,
                                      dry_run=False)
    print(f"[N6] bootstrap: {bootstrap}")
    hc_records, load_notes = n0.load_healthcontradict_records(raw_dir, {})
    notes.extend(load_notes)
    if hc_records is None:
        raise ValueError("HealthContradict rows not loaded after "
                         "bootstrap.")
    stance_data, stance_notes = n2.load_stance_text_map(raw_dir)
    notes.extend(stance_notes)
    if stance_data["n_with_stance"] == 0:
        raise ValueError("doc-all-stance.csv has 0 rows with a recognised "
                         "stance; MEI cannot be built.")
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
            raise ValueError(f"MEI {key}={got}, expected {want}; refusing "
                             f"to score a different MEI set.")
    if mei_report["hc_empty_non_i0_count"] != 0:
        raise ValueError(
            f"{mei_report['hc_empty_non_i0_count']} non-I0 MEI items have "
            f"empty evidence (hard evidence-join assertion).")
    test_items = [it for it in items
                  if it["split"] == "test"
                  and it["condition"] in ("S", "C", "X", "I0")]
    counts = Counter(it["condition"] for it in test_items)
    if len(test_items) != EXPECTED["test_canonical_items"]:
        raise ValueError(
            f"TEST canonical items={len(test_items)}, expected "
            f"{EXPECTED['test_canonical_items']}.")
    for cond, want in EXPECTED["test_conditions"].items():
        if counts.get(cond, 0) != want:
            raise ValueError(
                f"TEST condition {cond}={counts.get(cond, 0)}, expected "
                f"{want}.")
    notes.append(f"MEI rebuilt: {mei_report['n_questions']} questions, "
                 f"{mei_report['n_items_total']} items; TEST canonical "
                 f"{len(test_items)} (S {counts['S']} / C {counts['C']} / "
                 f"X {counts['X']} / I0 {counts['I0']}).")
    return sorted(test_items, key=lambda it: it["item_id"]), mei_report


def assert_windows_match_cache(test_items: list, cached_windows: dict,
                               max_windows: int):
    """Rebuild the frozen windows on CPU (n2.windows_for_item — the
    SAME code path N3 used for its E1 rebuild) and assert the selection
    matches the cached N2-v3 rows exactly: same item_ids, same
    (source_id, candidate_idx) sets, same window counts. The cached
    parquet stores scores, not raw text, so the comparison is on
    (source_id, window_idx) only. Returns (windows_by_item, stats).
    Fails loudly on ANY mismatch."""
    windows_by_item = {}
    n_mismatch = 0
    mismatch_examples = []
    tot_sel = 0
    tot_cached = 0
    for it in test_items:
        scored, _n_cand, _sel = n2.windows_for_item(it, max_windows)
        windows_by_item[it["item_id"]] = scored
        tot_sel += len(scored)
        cached = cached_windows.get(it["item_id"], [])
        tot_cached += len(cached)
        rebuilt_set = {(src, int(idx)) for src, _w, _m, _v, idx in scored}
        cached_set = {(str(r["source_id"]), int(r["window_idx"]))
                      for r in cached}
        if rebuilt_set != cached_set:
            n_mismatch += 1
            if len(mismatch_examples) < 5:
                mismatch_examples.append({
                    "item_id": it["item_id"],
                    "rebuilt_only": sorted(rebuilt_set - cached_set)[:3],
                    "cached_only": sorted(cached_set - rebuilt_set)[:3]})
    stats = {"n_test_items": len(test_items), "n_windows_rebuilt": tot_sel,
             "n_windows_cached": tot_cached, "n_mismatched_items": n_mismatch,
             "mismatch_examples": mismatch_examples}
    if n_mismatch:
        raise ValueError(
            "Frozen-window rebuild does NOT match the N2-v3 cache: "
            f"{n_mismatch}/{len(test_items)} TEST items differ "
            f"(rebuilt {tot_sel} vs cached {tot_cached} windows); "
            f"examples: {mismatch_examples[:2]}. Refusing to score "
            f"7B on different windows than 1.5B.")
    print(f"[N6] window rebuild matches N2-v3 cache exactly: {tot_sel} "
          f"windows over {len(test_items)} TEST items.")
    return windows_by_item, stats


def score_m1_item(qwen7b, item: dict, scored_windows: list,
                  frozen: dict, device: str):
    """Score one TEST item with Qwen2.5-7B (4-bit) + prior subtraction
    (n2a.score_qwen_prior — the proven N2a path). Returns a score-row
    dict (M1_SCORE_COLUMNS, no raw text) plus per-item stats."""
    t0 = time.perf_counter()
    wins = [w for _s, w, _m, _v, _i in scored_windows]
    if wins:
        e_o_n, _prior, _mass = n2a.score_qwen_prior(
            qwen7b, item["question"], wins, device)
        rows = n2a.item_rows_from_scores(item, scored_windows, e_o_n)
        a, b, d = n2.item_aggregates(rows, frozen["beta"], frozen["gamma"])
        _h, _k, s, q, v = n2.profile_q(
            a, b, d, frozen["tau_0"], frozen["tau_x"], frozen["eta"],
            frozen["zeta"])
    else:  # I0: no sources, no windows -> q = s = 0, V = I
        a = b = d = s = q = 0.0
        v = "I"
    return {
        "item_id": item["item_id"], "cluster_id": item["cluster_id"],
        "split": item["split"], "group": item["group"],
        "condition": item["condition"],
        "proposed_answer": item["proposed_answer"],
        "q_7b": round(float(q), 6), "s_7b": round(float(s), 6),
        "V_7b": v, "a_7b": round(float(a), 6), "b_7b": round(float(b), 6),
        "D_7b": round(float(d), 6), "q_15b": None, "V_15b": None,
        "n_windows": len(scored_windows),
    }, {"seconds": time.perf_counter() - t0,
        "n_windows": len(scored_windows)}


def m1_comparison(m1_rows: list, e1_test_rows: list, test_items: list,
                  sec_per_item_7b: float, peak_vram_gb_7b: float,
                  sec_per_item_15b: float | None = None):
    """7B vs cached 1.5B on the TEST split. Returns a dict of metric
    rows (for the CSV) + the paired numbers. The 1.5B side is the
    frozen N3 e1 cache (never re-scored)."""
    cached_15 = {str(r["item_id"]): r for r in e1_test_rows}
    if len(cached_15) != EXPECTED["e1_test_rows"]:
        raise ValueError(f"Cached e1 TEST rows={len(cached_15)}, expected "
                         f"{EXPECTED['e1_test_rows']}.")
    q7 = {r["item_id"]: r["q_7b"] for r in m1_rows}
    q15 = {}
    v15 = {}
    for r in m1_rows:
        c = cached_15.get(r["item_id"])
        if c is None:
            raise ValueError(f"No cached 1.5B row for {r['item_id']}.")
        q15[r["item_id"]] = float(c["score_mrv"])
        v15[r["item_id"]] = str(c["verdict_mrv"])
        r["q_15b"] = round(float(c["score_mrv"]), 6)
        r["V_15b"] = str(c["verdict_mrv"])
    # n2.paired_objective / paired_sx_drop are split-agnostic paired
    # math (condition + cluster_id + proposed_answer); applied here to
    # TEST items (their docstrings say "dev" from the N2 origin).
    obj7, brier7, hinge7, _n7, npairs7 = n2.paired_objective(q7, test_items)
    obj15, brier15, hinge15, _n15, npairs15 = n2.paired_objective(
        q15, test_items)
    drop7, mean_drop7, _ = n2.paired_sx_drop(q7, test_items)
    drop15, mean_drop15, _ = n2.paired_sx_drop(q15, test_items)
    rec7 = [{"condition": r["condition"], "V": r["V_7b"]} for r in m1_rows]
    rec15 = [{"condition": r["condition"], "V": r["V_15b"]}
             for r in m1_rows]
    f1_7 = n3.macro_f1_x_vs_sc(rec7)
    f1_15 = n3.macro_f1_x_vs_sc(rec15)
    fw7 = n3.four_way_f1(rec7)
    fw15 = n3.four_way_f1(rec15)
    rej7 = n3.paired_rejection_verdict(rec7)
    rej15 = n3.paired_rejection_verdict(rec15)
    return {
        "7b": {
            "paired_objective": round(obj7, 6), "brier": round(brier7, 6),
            "hinge": round(hinge7, 6), "n_pairs": npairs7,
            "paired_sx_rejection_q_frac": round(drop7, 6),
            "mean_sx_drop": round(mean_drop7, 6),
            "paired_sx_rejection_verdict_frac":
                rej7["fraction_x_verdict_ne_S"],
            "macro_f1_x_vs_sc": f1_7["macro_f1"], "f1_x": f1_7["f1_x"],
            "four_way_macro_f1": fw7["macro_f1"],
            "sec_per_item": round(sec_per_item_7b, 4),
            "peak_vram_gb": peak_vram_gb_7b},
        "1.5b_cached": {
            "paired_objective": round(obj15, 6),
            "brier": round(brier15, 6), "hinge": round(hinge15, 6),
            "n_pairs": npairs15,
            "paired_sx_rejection_q_frac": round(drop15, 6),
            "mean_sx_drop": round(mean_drop15, 6),
            "paired_sx_rejection_verdict_frac":
                rej15["fraction_x_verdict_ne_S"],
            "macro_f1_x_vs_sc": f1_15["macro_f1"], "f1_x": f1_15["f1_x"],
            "four_way_macro_f1": fw15["macro_f1"],
            "sec_per_item": sec_per_item_15b},
        "n_items": len(m1_rows),
    }


# ---------------------------------------------------------------------------
# MODULES 2 + 3 — retrieval-arm / control-arm scoring with q(E) AND s(E)
# ---------------------------------------------------------------------------
def score_retrieval_item(qwen, minicheck, item: dict, knowledge_text: str,
                         frozen: dict, device: str, max_windows: int):
    """Score one MedHallu answer item under ONE evidence arm. Mirrors
    n4.score_answer_item exactly (same judge, same MiniCheck, same
    window selection, same frozen profile_q) but ALSO returns the
    continuous ungated s(E) at both levels — the N5 NOT RECOVERABLE
    footnote is closed here because this function computes s_s itself.
    Returns a score-row dict (N6_SCORE_COLUMNS) plus stats.
    NOTE (structural, cf. N5): q_resp/s_resp are question-level —
    identical within a pair for a given arm — so their paired accuracy
    is 0.0 by construction; the informative comparison is the
    min-sentence pair (q_min_sent vs s_min_sent) and the tie fractions.
    """
    t0 = time.perf_counter()
    question = item["question"]
    answer = item["answer"]
    beta, gamma = frozen["beta"], frozen["gamma"]
    tau0, tau_x = frozen["tau_0"], frozen["tau_x"]
    eta, zeta = frozen["eta"], frozen["zeta"]

    # (a) Qwen joint judge (N4 prompt, prior subtraction).
    (je, _jo, _jn), _prior, _mass = n4.score_judge_prior(
        qwen, knowledge_text, answer, device)
    qwen_joint_score = float(je)

    # (b) MiniCheck response-level binary support (claim = answer).
    mc_windows = n4.select_scored_windows(
        knowledge_text, answer, max_windows, n1.extract_slots(answer))
    mc_texts = [w for _s, w, _m, _v, _i in mc_windows]
    if mc_texts:
        supports = n1.score_minicheck(minicheck, answer, mc_texts, device)
        minicheck_score = float(max(supports))
    else:
        minicheck_score = 0.0

    # (c-i) Response-level grounding: windows vs QUESTION -> (s, q).
    resp_windows = n4.select_scored_windows(
        knowledge_text, question, max_windows, n1.extract_slots(question))
    resp_texts = [w for _s, w, _m, _v, _i in resp_windows]
    if resp_texts:
        resp_eon, _p, _m = n2.score_qwen_prior(
            qwen, question, resp_texts, device)
        resp_rows = n4._rows_from_eon(resp_windows, resp_eon)
        a, b, d = n2.item_aggregates(resp_rows, beta, gamma)
        _h, _k, s_resp, q_resp, _verdict = n2.profile_q(
            a, b, d, tau0, tau_x, eta, zeta)
        s_resp = float(s_resp)
        q_resp = float(q_resp)
    else:
        s_resp = 0.0
        q_resp = 0.0

    # (c-ii) Sentence decomposition: per answer sentence -> (s_s, q_s).
    sentences = n1.split_sentences(answer)
    sent_sq = []  # (s_s, q_s, b_s)
    n_sent_windows = 0
    for sent in sentences:
        s_windows = n4.select_scored_windows(
            knowledge_text, sent, max_windows, n1.extract_slots(sent))
        s_texts = [w for _s, w, _m, _v, _i in s_windows]
        n_sent_windows += len(s_texts)
        if not s_texts:
            continue
        s_eon, _p, _m = n2.score_qwen_prior(qwen, sent, s_texts, device)
        s_rows = n4._rows_from_eon(s_windows, s_eon)
        a_s, b_s, d_s = n2.item_aggregates(s_rows, beta, gamma)
        _h, _k, s_s, q_s, _v = n2.profile_q(
            a_s, b_s, d_s, tau0, tau_x, eta, zeta)
        sent_sq.append((float(s_s), float(q_s), float(b_s)))
    if sent_sq:
        s_min_sent = min(s for s, _q, _b in sent_sq)
        q_min_sent = min(q for _s, q, _b in sent_sq)
        max_opp = max(b for _s, _q, b in sent_sq)
        abstain = False
    else:
        s_min_sent = None
        q_min_sent = None
        max_opp = None
        abstain = True

    row = {
        "pair_id": int(item["pair_id"]),
        "question_hash": item["question_hash"],
        "answer_type": item["answer_type"],
        "difficulty": item["difficulty"],
        "hallucination_category": item["hallucination_category"],
        "group": item.get("group", "unknown"),
        "arm": item.get("arm", "unknown"),
        "qwen_joint_score": qwen_joint_score,
        "minicheck_score": minicheck_score,
        "mrv_q_resp": q_resp,
        "mrv_s_resp": s_resp,
        "mrv_q_min_sent": q_min_sent,
        "mrv_s_min_sent": s_min_sent,
        "mrv_max_opposition": max_opp,
        "mrv_abstain": bool(abstain),
    }
    stats = {"seconds": time.perf_counter() - t0,
             "n_resp_windows": len(resp_texts),
             "n_mc_windows": len(mc_texts),
             "n_sentences": len(sentences),
             "n_sentence_windows": n_sent_windows,
             "n_sentences_scored": len(sent_sq)}
    return row, stats


def tie_stats(pairs: list, score_key: str):
    """Zero-tie diagnostics for one score key over paired rows:
    fraction of pairs with score(T)==0 AND score(H)==0, and paired
    accuracy among the non-tied pairs (strict >)."""
    n_tied = 0
    n_non = 0
    n_win = 0
    for p in pairs:
        st = n4._score_or_none(
            p["truthful"].get(score_key)) if p["truthful"] else None
        sh = n4._score_or_none(
            p["hallucinated"].get(score_key)) if p["hallucinated"] else None
        if st is None or sh is None:
            continue
        if st == 0.0 and sh == 0.0:
            n_tied += 1
        else:
            n_non += 1
            if st > sh:
                n_win += 1
    n_pairs = n_tied + n_non
    return {
        "zero_tie_fraction": round(n_tied / n_pairs, 6) if n_pairs else None,
        "n_tied": n_tied, "n_non_tied": n_non,
        "paired_accuracy_excl_zero_ties":
            round(n_win / n_non, 6) if n_non else None,
        "n_pairs": n_pairs,
    }


# ---------------------------------------------------------------------------
# Auto-push (N4 race fix: fetch + reset CHECKPOINT + pull --rebase first,
# copied from N5)
# ---------------------------------------------------------------------------
def _run_git(*args):
    return subprocess.run(["git", *args], cwd=str(REPO_ROOT),
                          capture_output=True, text=True, timeout=300)


def git_pull_rebase_guarded():
    """Fetch + pull --rebase before pushing (fixes the N4 'fetch first'
    rejection). CHECKPOINT.md is reset to the remote tip FIRST, because
    the N6 update is re-applied by update_checkpoint afterwards — this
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
                       f"{pull.stderr[:300]}. Resolve manually; N6 "
                       f"outputs are local only.")
    head = _run_git("rev-parse", "HEAD")
    remote = _run_git("rev-parse", "origin/main")
    if head.stdout.strip() != remote.stdout.strip():
        return False, ("HEAD != origin/main after pull --rebase; "
                       "refusing to push.")
    return True, "git pull --rebase ok; HEAD == origin/main"


def do_auto_push(status, metric, gpu_hours_used, summary):
    """Pull --rebase, update CHECKPOINT N6, set the pipeline-complete
    stage line, push CSV + manifest + CHECKPOINT, upload release
    assets, send Telegram. Each step is guarded and logged; a failed
    pull --rebase aborts the push entirely (no force-push, ever).
    Returns a dict of step results. The summary JSON itself is pushed
    by the caller AFTER gate4 is finalised (see main)."""
    import utils.automation as auto

    results = {}
    ok, msg = git_pull_rebase_guarded()
    results["pull_rebase"] = ok
    print(f"[N6] pull --rebase: {msg}")
    if not ok:
        return results
    try:
        ok = auto.update_checkpoint(
            "N6", status, gpu_hours_used, "results/n6_stress.csv",
            metric, f"N6 {status}: {metric}")
        results["update_checkpoint"] = bool(ok)
        print(f"[N6] update_checkpoint: {'ok' if ok else 'FAILED'}")
    except Exception as exc:
        results["update_checkpoint"] = False
        print(f"[N6] update_checkpoint failed: {exc}", file=sys.stderr)
    if results.get("update_checkpoint"):
        # The guide's exact stage wording; utils.automation maps N6
        # DONE to "ALL STAGES COMPLETE" — same state, guide wording
        # is written over it and logged.
        try:
            cp = REPO_ROOT / "CHECKPOINT.md"
            text = cp.read_text(encoding="utf-8")
            text = re.sub(
                r"^- \*\*Current Stage:\*\* .*$",
                "- **Current Stage:** PIPELINE 100% COMPLETE — "
                "READY FOR MANUSCRIPT",
                text, count=1, flags=re.MULTILINE)
            cp.write_text(text, encoding="utf-8")
            results["stage_line"] = True
            print("[N6] Current Stage set to PIPELINE 100% COMPLETE — "
                  "READY FOR MANUSCRIPT")
        except Exception as exc:
            results["stage_line"] = False
            print(f"[N6] stage-line edit failed: {exc}", file=sys.stderr)
    try:
        ok = auto.git_push_outputs(
            "N6: results/n6_stress.csv, manifests/n6_retrieval_manifest.json",
            ["CHECKPOINT.md", "results/n6_stress.csv",
             "manifests/n6_retrieval_manifest.json"])
        results["git_push_outputs"] = bool(ok)
        print(f"[N6] git_push_outputs: {'ok' if ok else 'FAILED'}")
    except Exception as exc:
        results["git_push_outputs"] = False
        print(f"[N6] git_push_outputs failed: {exc}", file=sys.stderr)
    return results


def upload_release_files(files):
    """Upload parquet files to Release n6-stress-cache. Returns
    {filename: ok}."""
    import utils.automation as auto

    out = {}
    for path in files:
        try:
            ok = auto.upload_release_asset(RELEASE_TAG_N6, path)
            out[Path(path).name] = bool(ok)
            print(f"[N6] upload_release_asset {Path(path).name}: "
                  f"{'ok' if ok else 'FAILED'}")
        except Exception as exc:
            out[Path(path).name] = False
            print(f"[N6] upload_release_asset {Path(path).name} failed: "
                  f"{exc}", file=sys.stderr)
    return out


# ---------------------------------------------------------------------------
# Selftest (fast, no network, no models)
# ---------------------------------------------------------------------------
def run_selftest() -> list:
    failures = []

    def check(name, cond, extra=""):
        print(f"[selftest] {'PASS' if cond else 'FAIL'}: {name} {extra}")
        if not cond:
            failures.append(name)

    # Frozen config validation.
    check("_validate_frozen accepts the N2-v3 lock",
          _validate_frozen(dict(EXPECTED_FROZEN)) == EXPECTED_FROZEN)
    try:
        _validate_frozen({**EXPECTED_FROZEN, "gamma": 0.5})
        check("_validate_frozen rejects drift", False)
    except ValueError:
        check("_validate_frozen rejects drift", True)

    # Qwen label verification (fake tokenizer; no model).
    class _FakeTok:
        def encode(self, word, add_special_tokens=False):
            if word in (" yes", " no", " unclear"):
                return [1]
            if word == "Unclear":
                return [63718, 1547]  # the N2a V4 killer
            return [1]

    cand, alt = n2a._verify_qwen_labels(_FakeTok())
    check("_verify_qwen_labels passes leading-space labels",
          set(cand) == {" yes", " no", " unclear"})
    check("_verify_qwen_labels flags 'Unclear' as non-single-token",
          alt.get("Unclear") is False)

    class _BadTok:
        def encode(self, word, add_special_tokens=False):
            return [1, 2] if word == " no" else [1]

    try:
        n2a._verify_qwen_labels(_BadTok())
        check("_verify_qwen_labels rejects a split label", False)
    except ValueError:
        check("_verify_qwen_labels rejects a split label", True)

    # V8 regression: correction indexes by n2._LABEL_KEYS only.
    lp = {"yes": -0.5, "no": -2.0, "unclear": -1.0}
    prior = {"yes": -1.0, "no": -1.0, "unclear": -1.0}
    corr = correct_logprobs(lp, prior)
    check("correct_logprobs returns a valid distribution",
          abs(sum(corr) - 1.0) < 1e-9 and corr[0] > corr[2] > corr[1],
          str([round(c, 3) for c in corr]))
    try:
        correct_logprobs({"Yes": -0.5, "No": -2.0, "Unclear": -1.0}, prior)
        check("correct_logprobs rejects no-space keys", False)
    except KeyError:
        check("correct_logprobs rejects no-space keys", True)
    _src = Path(__file__).read_text(encoding="utf-8")
    # Source scans must exclude the selftest's own check literals.
    _src_code = _src.split("def run_selftest")[0]
    check("source indexes labels via _LABEL_KEYS (V8 guard)",
          "for k in n2._LABEL_KEYS" in _src_code)
    check("source has no hardcoded lp[\"Yes\"] lookup",
          'lp["Yes"]' not in _src_code and "lp['Yes']" not in _src_code)

    # VRAM reset uses an INTEGER index (N2a V1 guard).
    check("_device_index('cuda:0') == 0", _device_index("cuda:0") == 0)
    check("_device_index('cuda:1') == 1", _device_index("cuda:1") == 1)
    check("_device_index('cuda') == 0", _device_index("cuda") == 0)
    check("_device_index('cpu') == -1", _device_index("cpu") == -1)
    check("source resets peak stats via _device_index",
          "reset_peak_memory_stats(_device_index" in _src_code
          or "reset_peak_memory_stats(idx)" in _src_code)
    check("source never passes 'cuda:0' string to reset_peak",
          'reset_peak_memory_stats(device)' not in _src_code)

    # PMID extraction.
    check("extract_pmids finds PMID: form",
          extract_pmids("see PMID: 12345678 for details") == ["12345678"])
    check("extract_pmids finds PubMed URL",
          extract_pmids("https://pubmed.ncbi.nlm.nih.gov/98765432/")
          == ["98765432"])
    check("extract_pmids dedupes + sorts",
          extract_pmids("PMID: 22222222 and PMID: 11111111 and 22222222")
          == ["11111111", "22222222"])
    check("extract_pmids empty -> unknown origin",
          extract_pmids("no identifiers here") == [])

    # DailyMed term extraction (deterministic, no lexicon).
    terms = extract_drug_terms(
        "Does aspirin reduce the risk of heart attack in patients?")
    check("extract_drug_terms picks longest content words",
          terms == ["aspirin", "attack"] or "aspirin" in terms, str(terms))
    check("extract_drug_terms deterministic",
          extract_drug_terms("Does aspirin reduce risk?") ==
          extract_drug_terms("Does aspirin reduce risk?"))

    # Stratified sampling: deterministic, proportional, sums to n.
    qs = {i: ("Does aspirin prevent stroke?" if i % 5 == 0
              else "Is vitamin D linked to bone health?")
          for i in range(100)}
    s1, c1, info1 = sample_retrieval_pairs(qs, 20)
    s2, _c2, _i2 = sample_retrieval_pairs(qs, 20)
    check("sample_retrieval_pairs deterministic", s1 == s2)
    check("sample_retrieval_pairs sums to n", len(s1) == 20)
    check("sample_retrieval_pairs stratifies (Action 4 / General 16)",
          c1 == {"Clinical-Action": 4, "General": 16}, str(c1))
    check("sample_retrieval_pairs sorted", s1 == sorted(s1))

    # s/q aggregation (Module 3 core).
    sent_sq = [(0.8, 0.8, 0.1), (0.3, 0.0, 0.6), (0.9, 0.9, 0.0)]
    check("min-sentence s/q aggregation",
          min(s for s, _q, _b in sent_sq) == 0.3
          and min(q for _s, q, _b in sent_sq) == 0.0
          and max(b for _s, _q, b in sent_sq) == 0.6)
    rows = [{"source_id": "knowledge", "e_u": 1.0, "o_u": 0.0,
             "m_u": 1.0, "v_u": 0.0}]
    a, b, d = n2.item_aggregates(rows, 0.0, 0.25)
    h, k, s, q, v = n2.profile_q(a, b, d, 0.4, 0.7, 0.0, 1.0)
    check("profile_q perfect window -> q == s == 1, V=S",
          q == 1.0 and s == 1.0 and v == "S", f"q={q} s={s} V={v}")
    rows2 = [{"source_id": "knowledge", "e_u": 0.9, "o_u": 0.8,
              "m_u": 1.0, "v_u": 0.0}]
    a2, b2, d2 = n2.item_aggregates(rows2, 0.0, 0.25)
    _h, _k, s2, q2, v2 = n2.profile_q(a2, b2, d2, 0.4, 0.7, 0.0, 1.0)
    check("profile_q gated: q=0 when V!=S but s>0",
          q2 == 0.0 and s2 > 0.0 and v2 == "X",
          f"q={q2} s={s2:.3f} V={v2}")

    # Tie stats + metrics on synthetic pairs (via n4, no models).
    pairs = []
    for i in range(10):
        pairs.append({"pair_id": i,
                      "truthful": {"mrv_q_min_sent": 0.0 if i < 6 else 0.8,
                                   "mrv_s_min_sent": 0.1 if i < 6 else 0.8},
                      "hallucinated": {"mrv_q_min_sent": 0.0,
                                       "mrv_s_min_sent": 0.05}})
    ts = tie_stats(pairs, "mrv_q_min_sent")
    check("tie_stats zero-tie fraction 0.6",
          ts["zero_tie_fraction"] == 0.6, str(ts))
    check("tie_stats paired acc excl ties 1.0",
          ts["paired_accuracy_excl_zero_ties"] == 1.0, str(ts))
    # compute_system_metrics needs sklearn (pip-installed on Kaggle).
    # Under a bare system python it is skipped, never a crash.
    try:
        __import__("sklearn")
        _have_sklearn = True
    except ImportError:
        _have_sklearn = False
        print("[selftest] SKIP: compute_system_metrics check (sklearn "
              "unavailable in this python)")
    if _have_sklearn:
        rng = __import__("numpy").random.default_rng(SEED)
        m = n4.compute_system_metrics(pairs, "mrv_s_min_sent", 200, rng,
                                      "mrv_s_test")
        check("compute_system_metrics on s-key (no NaN)",
              0.0 < m["auprc"] <= 1.0 and m["paired_accuracy"] == 1.0, str(m))

    # BM25 rerank determinism.
    cands = [{"text": "aspirin prevents stroke in patients"},
             {"text": "vitamin D and bone health outcomes"},
             {"text": "aspirin dose and bleeding risk"}]
    r1 = rerank_candidates("Does aspirin prevent stroke?", cands)
    r2 = rerank_candidates("Does aspirin prevent stroke?", cands)
    check("rerank_candidates deterministic",
          [c["text"] for c in r1] == [c["text"] for c in r2])
    check("rerank_candidates puts aspirin first",
          r1[0]["text"].startswith("aspirin"), r1[0]["text"][:40])

    # Retrieval manifest hashing.
    check("sha256_text deterministic",
          sha256_text("abc") == sha256_text("abc")
          and len(sha256_text("abc")) == 64)

    # Raw-text guard.
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        good = Path(td) / "good.csv"
        good.write_text("system,auprc\nmrv,0.5\n", encoding="utf-8")
        bad = Path(td) / "bad.csv"
        bad.write_text('{"question": "what is aspirin?"}', encoding="utf-8")
        try:
            assert_no_raw_text([good])
            check("raw-text guard accepts clean", True)
        except ValueError:
            check("raw-text guard accepts clean", False)
        try:
            assert_no_raw_text([bad])
            check("raw-text guard rejects marker", False)
        except ValueError:
            check("raw-text guard rejects marker", True)
        # JSONL fallback round-trip (no pandas needed).
        rows = [{"pair_id": 1, "arm": "control", "mrv_q_min_sent": 0.5}]
        fb = Path(td) / "rows.jsonl"
        with open(fb, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        back = read_rows_parquet(Path(td) / "rows.parquet")
        check("read_rows_parquet JSONL fallback",
              back == rows, str(back))

    # NCBI contact must be the public noreply address, never personal.
    check("NCBI email is the public noreply address",
          NCBI_EMAIL == "yeatasim-cse9@users.noreply.github.com")
    check("NCBI email is not the university address",
          "bu.ac.bd" not in NCBI_EMAIL)

    # Timing extrapolation math: (0.5*250 + 4.0*400) * 1.25 = 2156.25 s.
    total_sec = (0.5 * 250 + 4.0 * 400) * EXTRAPOLATION_FACTOR
    check("extrapolation math (0.5*250+4.0*400)*1.25",
          abs(total_sec / 3600 - 0.5990) < 0.001,
          f"{total_sec / 3600:.4f}h")

    print(f"[selftest] {len(failures)} failures")
    return failures


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="MedRisk-Verify N6: 7B capacity check + source-excluded "
                    "PubMed/DailyMed retrieval + continuous s(E) recovery "
                    "(Kaggle T4, cap <= 8 GPU-hours).")
    parser.add_argument("--out_dir", default="/kaggle/working/n6_out",
                        help="Working output directory.")
    parser.add_argument("--auto_push", action="store_true",
                        help="Pull --rebase, push CSV + manifest + "
                             "CHECKPOINT, upload release assets, Telegram.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Do not load models or push; write a "
                             "models_not_run manifest under out_dir only.")
    parser.add_argument("--selftest", action="store_true",
                        help="Run synthetic unit tests (no GPU, no "
                             "network) and exit.")
    parser.add_argument("--device", default="cuda:0",
                        help="Torch device for model scoring.")
    parser.add_argument("--max_windows", type=int, default=MAX_WINDOWS,
                        help="Max windows per source (default 16).")
    parser.add_argument("--n_bootstrap", type=int, default=N_BOOTSTRAP,
                        help="Paired cluster bootstrap resamples.")
    parser.add_argument("--modules", default="m1,m2m3",
                        help="Comma-separated modules: m1 (7B test check), "
                             "m2m3 (retrieval + scoring), retrieval "
                             "(fetch only, no models), metrics (recompute "
                             "metrics from cached N4 parquet, no models), "
                             "m1cpu (MEI + window-rebuild assertion, no "
                             "models). Default m1,m2m3.")
    parser.add_argument("--n_pairs_sample", type=int,
                        default=N_RETRIEVAL_PAIRS,
                        help="MedHallu pairs to sample (default 100).")
    parser.add_argument("--parquet_dir", default=None,
                        help="Local directory holding release Parquets "
                             "(skips downloads; for local runs).")
    args, _unknown = parser.parse_known_args(argv)

    if args.selftest:
        failures = run_selftest()
        return 1 if failures else 0

    run_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir = out_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir = out_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    notes, warnings = [], []
    modules = {m.strip() for m in args.modules.split(",") if m.strip()}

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
        summary = {"step": "N6", "stage": "N6",
                   "script": "scripts/06_optional_retrieval_and_7b_check.py",
                   "repo": "yeatasim-cse9/medrisk-verify", "seed": SEED,
                   "status": "FAILED",
                   "error": error_text, "notes": notes,
                   "warnings": warnings,
                   "gpu_hours_used": 0.0,
                   "wall_hours": (time.perf_counter() - run_start) / 3600.0}
        if extra:
            summary.update(extra)
        write_json("n6_summary.json", summary)
        print(f"[N6] FAILED: {error_text}", file=sys.stderr)
        if args.auto_push and not args.dry_run:
            try:
                import utils.automation as auto

                auto.send_telegram(
                    f"MedRisk-Verify N6 FAILED: {status_msg}: {error_text}")
            except Exception as exc:
                print(f"[N6] failure Telegram failed: {exc}",
                      file=sys.stderr)
        return 1

    if args.dry_run:
        return _dry_run_ok(out_dir, run_start)

    # ---- Frozen config (runtime load, local -> GitHub raw) ----
    try:
        frozen = load_frozen_config(notes, warnings)
    except Exception as exc:
        return _fail("Frozen config load failed", str(exc))
    notes.append(f"Frozen config: beta={frozen['beta']} "
                 f"gamma={frozen['gamma']} tau_0={frozen['tau_0']} "
                 f"tau_x={frozen['tau_x']} eta={frozen['eta']} "
                 f"zeta={frozen['zeta']} (N2-v3 lock).")
    print(f"[N6] {utcnow()} -- N6 starting (seed {SEED}, "
          f"device={args.device}, modules={sorted(modules)}, "
          f"max_windows={args.max_windows}, "
          f"n_bootstrap={args.n_bootstrap}).")

    def _get_parquet(tag, name):
        """Local --parquet_dir first, else download from the Release."""
        if args.parquet_dir:
            local = Path(args.parquet_dir) / name
            if local.exists():
                print(f"[N6] using local parquet {local}")
                return local
        return download_release_asset(tag, name, cache_dir / name)

    # ---- Local validation modes (no GPU, no models) ----
    if modules == {"retrieval"}:
        return _run_retrieval_only(args, out_dir, manifests_dir, notes,
                                   warnings, run_start, _fail)
    if modules == {"metrics"}:
        return _run_metrics_from_cache(args, out_dir, results_dir, notes,
                                       warnings, run_start, _fail,
                                       _get_parquet)
    if modules == {"m1cpu"}:
        return _run_m1cpu(args, out_dir, notes, warnings, run_start, _fail,
                          _get_parquet)

    # ---- Kaggle path: modules m1 and/or m2m3 ----
    raw_dir = out_dir.parent / "data" / "raw"
    device = args.device
    errors = {}
    gpu_hours_used = 0.0

    # ---- Prep Module 1: MEI + frozen windows + cache assertion ----
    test_items = []
    windows_by_item = {}
    e1_test_rows = []
    if "m1" in modules:
        try:
            test_items, _mei_report = build_test_items(
                raw_dir, notes, warnings)
            win_path = _get_parquet(RELEASE_TAG_N2,
                                    "hc_window_scores.parquet")
            prof_path = _get_parquet(RELEASE_TAG_N2,
                                     "hc_item_profiles.parquet")
            e1_path = _get_parquet(RELEASE_TAG_N3, "e1_mei_scores.parquet")
            win_rows = read_rows_parquet(win_path)
            _prof_rows = read_rows_parquet(prof_path)
            e1_rows_all = read_rows_parquet(e1_path)
            e1_test_rows = [r for r in e1_rows_all
                            if str(r.get("split")) == "test"]
            if len(e1_test_rows) != EXPECTED["e1_test_rows"]:
                return _fail("Cached e1 TEST count mismatch",
                             f"e1 TEST rows={len(e1_test_rows)}, expected "
                             f"{EXPECTED['e1_test_rows']}.",
                             {"frozen_config": frozen})
            cached_windows = defaultdict(list)
            for r in win_rows:
                cached_windows[str(r["item_id"])].append(r)
            windows_by_item, win_stats = assert_windows_match_cache(
                test_items, cached_windows, args.max_windows)
            notes.append(f"Window rebuild assertion: {win_stats}.")
        except Exception as exc:
            return _fail("Module 1 prep failed",
                         f"{type(exc).__name__}: {exc}",
                         {"frozen_config": frozen,
                          "traceback": traceback.format_exc()})

    # ---- Prep Modules 2/3: MedHallu + sampling + retrieval ----
    sampled_pairs = []
    pair_items = {}  # pair_id -> {"question", "knowledge_text", ...}
    retrieval_manifest = None
    retrieved_knowledge = {}  # pair_id -> retrieved knowledge text
    if "m2m3" in modules:
        try:
            items, dataset_info = n4.load_medhallu(notes, warnings)
        except Exception as exc:
            return _fail("MedHallu load failed",
                         f"{type(exc).__name__}: {exc}",
                         {"frozen_config": frozen})
        if len(items) != EXPECTED["e4_items"]:
            return _fail("MedHallu item count mismatch",
                         f"Expected {EXPECTED['e4_items']} answer items, "
                         f"got {len(items)}.",
                         {"frozen_config": frozen,
                          "dataset": dataset_info})
        pair_questions = {}
        pair_knowledge = {}
        pair_meta = {}
        for it in items:
            pid = int(it["pair_id"])
            pair_questions.setdefault(pid, it["question"])
            pair_knowledge.setdefault(pid, it["knowledge_text"])
            pair_meta.setdefault(pid, {
                "difficulty": it["difficulty"],
                "hallucination_category": it["hallucination_category"]})
        sampled_pairs, group_counts, samp_info = sample_retrieval_pairs(
            pair_questions, args.n_pairs_sample)
        notes.append(f"Retrieval sampling: {samp_info}.")
        print(f"[N6] sampled {len(sampled_pairs)} pairs "
              f"(groups {group_counts}).")
        snapshot_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        records = []
        n_failures = 0
        for pid in sampled_pairs:
            question = pair_questions[pid]
            group = n0.group_R(question)
            record, knowledge = retrieve_for_pair(
                pid, question, pair_knowledge[pid], group, snapshot_date)
            record["difficulty"] = pair_meta[pid]["difficulty"]
            record["hallucination_category"] = (
                pair_meta[pid]["hallucination_category"])
            records.append(record)
            retrieved_knowledge[pid] = knowledge
            if record["api_failures"]:
                n_failures += 1
            if len(records) % 25 == 0:
                print(f"[N6] retrieval {len(records)}/"
                      f"{len(sampled_pairs)} pairs.")
        retrieval_manifest = {
            "step": "N6", "module": "retrieval",
            "seed": SEED, "snapshot_date": snapshot_date,
            "n_pairs": len(records),
            "group_counts": group_counts,
            "sampling": samp_info,
            "rerank_method": "bm25 (MedCPT cross-encoder NOT used)",
            "totals": {
                "n_pmids_excluded": sum(r["n_excluded"] for r in records),
                "n_unknown_origin": sum(
                    1 for r in records if r["unknown_origin"]),
                "n_api_failures": n_failures,
                "n_pairs_with_retrieved_knowledge": sum(
                    1 for r in records if r["retrieved_knowledge_chars"] > 0),
                "n_dailymed_candidates": sum(
                    r["n_dailymed_candidates"] for r in records),
            },
            "notes": [
                "Originating PubMedQA PMIDs excluded BEFORE BM25 ranking.",
                "Query strings frozen as SHA-256 (no raw question text "
                "in this manifest).",
                "Retrieval is a harder open-retrieval diagnostic; NO "
                "formal risk transfer is claimed.",
            ],
            "pairs": records,
        }
        manifest_path = manifests_dir / "n6_retrieval_manifest.json"
        manifest_path.write_text(
            json.dumps(retrieval_manifest, indent=2, default=str),
            encoding="utf-8")
        repo_manifest = REPO_ROOT / "manifests" / "n6_retrieval_manifest.json"
        repo_manifest.parent.mkdir(parents=True, exist_ok=True)
        repo_manifest.write_text(
            json.dumps(retrieval_manifest, indent=2, default=str),
            encoding="utf-8")
        print(f"[N6] retrieval manifest: {len(records)} pairs, "
              f"{retrieval_manifest['totals']['n_pmids_excluded']} PMIDs "
              f"excluded, {retrieval_manifest['totals']['n_unknown_origin']} "
              f"unknown-origin, {n_failures} API failures.")
        # Answer items for scoring (both arms share pair/question).
        for it in items:
            if int(it["pair_id"]) in set(sampled_pairs):
                pair_items.setdefault(int(it["pair_id"]), []).append(it)
        for pid, plist in pair_items.items():
            for it in plist:
                it["group"] = n0.group_R(it["question"])

    # ---- Timing check (20 timed scoring units) + scoring ----
    m1_path = out_dir / "m1_7b_scores.parquet"
    n6_path = out_dir / "n6_scores.parquet"
    m1_rows = read_rows_parquet(m1_path)
    n6_rows = read_rows_parquet(n6_path)
    m1_done = {str(r["item_id"]) for r in m1_rows}
    n6_done = {(int(r["pair_id"]), str(r["answer_type"]), str(r["arm"]))
               for r in n6_rows}
    if m1_done or n6_done:
        notes.append(f"Resume: {len(m1_done)} M1 items, {len(n6_done)} "
                     f"M2/3 rows already scored.")
        print(f"[N6] resuming: {len(m1_done)} M1 + {len(n6_done)} M2/3.")
    total_sec_m1 = 0.0
    total_sec_m23 = 0.0
    m1_rate = None
    m23_rate = None
    peak_vram_7b = 0.0
    peak_vram_15b = 0.0

    # --- Module 1 timing: first 10 un-scored TEST items (7B) ---
    if "m1" in modules:
        timing_m1 = [it for it in test_items
                     if it["item_id"] not in m1_done][:10]
        if timing_m1:
            qwen7b = n2a.load_qwen_model(MODEL_QWEN_7B, device, True, errors)
            if qwen7b is None:
                return _fail("Qwen-7B load failed",
                             errors.get(MODEL_QWEN_7B, "load failed"),
                             {"frozen_config": frozen})
            print("[N6] Qwen2.5-7B-Instruct 4-bit loaded.")
            _reset_peak(device, warnings)
            t0 = time.perf_counter()
            for it in timing_m1:
                row, stats = score_m1_item(
                    qwen7b, it, windows_by_item[it["item_id"]], frozen,
                    device)
                m1_rows.append(row)
                m1_done.add(it["item_id"])
                total_sec_m1 += stats["seconds"]
            m1_rate = total_sec_m1 / len(timing_m1)
            peak_vram_7b = max(peak_vram_7b, _peak_vram_gb(device))
            print(f"[N6] M1 timing: {m1_rate:.4f} s/item over "
                  f"{len(timing_m1)} items; peak VRAM {peak_vram_7b} GB.")
            write_rows_parquet(m1_rows, m1_path, M1_SCORE_COLUMNS)
            qwen7b = _free_model(qwen7b)
        else:
            print("[N6] M1 timing skipped: all 10 timing items already "
                  "scored (resume).")

    # --- Modules 2/3 timing: first 10 un-scored (pair, answer, arm)
    # triples in deterministic order (any arm — same code path). If
    # all are already scored (resume after a completed run) the
    # sample is empty and the rate stays None with 0 remaining work.
    if "m2m3" in modules:
        timing_m23 = []
        for pid in sampled_pairs:
            if len(timing_m23) >= 10:
                break
            for it in sorted(pair_items[pid],
                             key=lambda x: x["answer_type"]):
                for arm in ("retrieval", "control"):
                    if len(timing_m23) >= 10:
                        break
                    key = (pid, it["answer_type"], arm)
                    if key not in n6_done:
                        timing_m23.append((it, arm))
        n_timing_m23 = len(timing_m23)
        if timing_m23:
            qwen15, minicheck = _load_15b_stack(device, errors, frozen)
            if qwen15 is None or minicheck is None:
                return _fail("1.5B/MiniCheck load failed",
                             str(errors), {"frozen_config": frozen})
            _reset_peak(device, warnings)
            t0 = time.perf_counter()
            for it, arm in timing_m23:
                know = (retrieved_knowledge[it["pair_id"]]
                        if arm == "retrieval"
                        else pair_knowledge[it["pair_id"]])
                row, stats = score_retrieval_item(
                    qwen15, minicheck, dict(it, arm=arm), know, frozen,
                    device, args.max_windows)
                n6_rows.append(row)
                n6_done.add((row["pair_id"], row["answer_type"], arm))
                total_sec_m23 += stats["seconds"]
            m23_rate = total_sec_m23 / len(timing_m23)
            peak_vram_15b = max(peak_vram_15b, _peak_vram_gb(device))
            print(f"[N6] M2/3 timing: {m23_rate:.4f} s/item over "
                  f"{len(timing_m23)} items; peak VRAM {peak_vram_15b} GB.")
            write_rows_parquet(n6_rows, n6_path, N6_SCORE_COLUMNS)
            # Keep the 1.5B stack loaded for the bulk M2/3 pass below.
            _stack_15b = (qwen15, minicheck)
        else:
            print("[N6] M2/3 timing skipped: timing items already scored "
                  "(resume).")
            _stack_15b = None

    # --- Extrapolation + cap abort ---
    remaining_m1 = (len(test_items) - len(m1_done)) if "m1" in modules else 0
    remaining_m23 = 0
    if "m2m3" in modules:
        remaining_m23 = (len(sampled_pairs) * 2 * 2 - len(n6_done))
    if m1_rate is not None and m1_rate <= QWEN_MIN_SEC_PER_ITEM:
        return _fail("Qwen-7B timing gate failed",
                     f"7B sec/item = {m1_rate:.6f}s <= "
                     f"{QWEN_MIN_SEC_PER_ITEM}s — Qwen scored in "
                     f"microseconds, i.e. it did NOT score real evidence "
                     f"(the N1 silent bug). Aborting.",
                     {"frozen_config": frozen})
    if m23_rate is not None and m23_rate <= QWEN_MIN_SEC_PER_ITEM:
        return _fail("Qwen-1.5B timing gate failed",
                     f"1.5B sec/item = {m23_rate:.6f}s <= "
                     f"{QWEN_MIN_SEC_PER_ITEM}s — silent-bug gate.",
                     {"frozen_config": frozen})
    elapsed = time.perf_counter() - run_start
    projected = elapsed
    if m1_rate is not None:
        projected += m1_rate * remaining_m1
    if m23_rate is not None:
        projected += m23_rate * remaining_m23
    projected *= EXTRAPOLATION_FACTOR
    print(f"[N6] Timing: elapsed {elapsed:.0f}s; projected total "
          f"{projected / 3600:.2f} GPU-hours (cap {GPU_HOUR_CAP}h).")
    timing_info = {
        "m1_sec_per_item": round(m1_rate, 4) if m1_rate else None,
        "m23_sec_per_item": round(m23_rate, 4) if m23_rate else None,
        "projected_gpu_hours": round(projected / 3600, 3),
        "gpu_hour_cap": GPU_HOUR_CAP,
        "n_timing_items_m1": len(timing_m1) if "m1" in modules else 0,
        "n_timing_items_m23": n_timing_m23 if "m2m3" in modules else 0}
    if projected / 3600 > GPU_HOUR_CAP:
        return _fail("GPU cap exceeded",
                     f"Projected N6 {projected / 3600:.2f}h > cap "
                     f"{GPU_HOUR_CAP}h; aborting (no auto-cap).",
                     {"frozen_config": frozen, "timing": timing_info})

    # --- Bulk Modules 2/3 (1.5B stack still loaded) ---
    if "m2m3" in modules:
        if _stack_15b is None:
            qwen15, minicheck = _load_15b_stack(device, errors, frozen)
            if qwen15 is None or minicheck is None:
                return _fail("1.5B/MiniCheck load failed",
                             str(errors), {"frozen_config": frozen})
            _stack_15b = (qwen15, minicheck)
        qwen15, minicheck = _stack_15b
        scored = 0
        for pid in sampled_pairs:
            for it in sorted(pair_items[pid],
                             key=lambda x: x["answer_type"]):
                for arm in ("retrieval", "control"):
                    key = (pid, it["answer_type"], arm)
                    if key in n6_done:
                        continue
                    know = (retrieved_knowledge[pid] if arm == "retrieval"
                            else pair_knowledge[pid])
                    try:
                        row, stats = score_retrieval_item(
                            qwen15, minicheck, dict(it, arm=arm), know,
                            frozen, device, args.max_windows)
                    except Exception as exc:
                        return _fail("M2/3 scoring failed",
                                     f"pair {pid}/{it['answer_type']}/{arm}: "
                                     f"{type(exc).__name__}: {exc}",
                                     {"frozen_config": frozen,
                                      "timing": timing_info})
                    total_sec_m23 += stats["seconds"]
                    n6_rows.append(row)
                    n6_done.add(key)
                    scored += 1
                    if scored % CHECKPOINT_EVERY == 0:
                        write_rows_parquet(n6_rows, n6_path,
                                           N6_SCORE_COLUMNS)
                        print(f"[N6] M2/3 checkpoint {len(n6_done)}/"
                              f"{len(sampled_pairs) * 4} rows.")
        write_rows_parquet(n6_rows, n6_path, N6_SCORE_COLUMNS)
        peak_vram_15b = max(peak_vram_15b, _peak_vram_gb(device))
        print(f"[N6] M2/3 done: {len(n6_rows)} rows; "
              f"peak VRAM {peak_vram_15b} GB.")
        _stack_15b = _free_model(_stack_15b)

    # --- Bulk Module 1 (reload 7B) ---
    if "m1" in modules:
        qwen7b = n2a.load_qwen_model(MODEL_QWEN_7B, device, True, errors)
        if qwen7b is None:
            return _fail("Qwen-7B reload failed",
                         errors.get(MODEL_QWEN_7B, "load failed"),
                         {"frozen_config": frozen, "timing": timing_info})
        _reset_peak(device, warnings)
        scored = 0
        for it in test_items:
            if it["item_id"] in m1_done:
                continue
            try:
                row, stats = score_m1_item(
                    qwen7b, it, windows_by_item[it["item_id"]], frozen,
                    device)
            except Exception as exc:
                return _fail("M1 scoring failed",
                             f"{it['item_id']}: {type(exc).__name__}: {exc}",
                             {"frozen_config": frozen,
                              "timing": timing_info})
            total_sec_m1 += stats["seconds"]
            m1_rows.append(row)
            m1_done.add(it["item_id"])
            scored += 1
            if scored % CHECKPOINT_EVERY == 0:
                write_rows_parquet(m1_rows, m1_path, M1_SCORE_COLUMNS)
                print(f"[N6] M1 checkpoint {len(m1_done)}/"
                      f"{len(test_items)} items.")
        write_rows_parquet(m1_rows, m1_path, M1_SCORE_COLUMNS)
        peak_vram_7b = max(peak_vram_7b, _peak_vram_gb(device))
        print(f"[N6] M1 done: {len(m1_rows)} items; "
              f"peak VRAM {peak_vram_7b} GB.")
        qwen7b = _free_model(qwen7b)

    if "m1" in modules and len(m1_rows) != len(test_items):
        return _fail("M1 item count mismatch",
                     f"Expected {len(test_items)} M1 rows, got "
                     f"{len(m1_rows)}.",
                     {"frozen_config": frozen, "timing": timing_info})
    if "m2m3" in modules and len(n6_rows) != len(sampled_pairs) * 4:
        return _fail("M2/3 row count mismatch",
                     f"Expected {len(sampled_pairs) * 4} M2/3 rows, got "
                     f"{len(n6_rows)}.",
                     {"frozen_config": frozen, "timing": timing_info})

    # ---- Metrics ----
    csv_rows = []
    m1_comp = None
    m23_metrics = {}
    if "m1" in modules:
        sec_m1 = total_sec_m1 / max(len(m1_rows), 1)
        m1_comp = m1_comparison(m1_rows, e1_test_rows, test_items,
                                sec_m1, peak_vram_7b)
        for system, vals in (("7b", m1_comp["7b"]),
                             ("1.5b_cached", m1_comp["1.5b_cached"])):
            csv_rows.append({
                "module": "m1", "system": system, "arm": "hc_test",
                "n_items": m1_comp["n_items"],
                "n_pairs": vals.get("n_pairs", ""),
                "paired_objective": vals["paired_objective"],
                "paired_sx_rejection_q_frac":
                    vals["paired_sx_rejection_q_frac"],
                "paired_sx_rejection_verdict_frac":
                    vals["paired_sx_rejection_verdict_frac"],
                "macro_f1_x_vs_sc": vals["macro_f1_x_vs_sc"],
                "f1_x": vals["f1_x"],
                "four_way_macro_f1": vals["four_way_macro_f1"],
                "sec_per_item": vals.get("sec_per_item", ""),
                "peak_vram_gb": vals.get("peak_vram_gb", ""),
                "note": "7B scored here; 1.5B from frozen N3 e1 cache."})
        print(f"[N6] M1: 7B obj={m1_comp['7b']['paired_objective']} vs "
              f"1.5B obj={m1_comp['1.5b_cached']['paired_objective']}; "
              f"7B F1={m1_comp['7b']['macro_f1_x_vs_sc']} vs 1.5B "
              f"F1={m1_comp['1.5b_cached']['macro_f1_x_vs_sc']}.")
    if "m2m3" in modules:
        sec_m23 = total_sec_m23 / max(len(n6_rows), 1)
        by_arm = defaultdict(list)
        for r in n6_rows:
            by_arm[str(r["arm"])].append(r)
        score_keys = ["qwen_joint_score", "minicheck_score",
                      "mrv_q_min_sent", "mrv_s_min_sent",
                      "mrv_q_resp", "mrv_s_resp"]
        for arm in ("retrieval", "control"):
            rows_arm = by_arm[arm]
            by_key = {(int(r["pair_id"]), str(r["answer_type"])): r
                      for r in rows_arm}
            pairs = [{"pair_id": pid,
                      "truthful": by_key.get((pid, "truthful")),
                      "hallucinated": by_key.get((pid, "hallucinated"))}
                     for pid in sorted({r["pair_id"] for r in rows_arm})]
            rng = __import__("numpy").random.default_rng(SEED)
            arm_metrics = {}
            for key in score_keys:
                m = n4.compute_system_metrics(pairs, key,
                                              args.n_bootstrap, rng, key)
                ts = tie_stats(pairs, key)
                arm_metrics[key] = {**m, **ts}
                note = ""
                if key in ("mrv_q_resp", "mrv_s_resp"):
                    note = ("STRUCTURAL: response-level scores are "
                            "question-level (identical within a pair), so "
                            "paired accuracy 0.0 by construction; the "
                            "informative comparison is the min-sentence "
                            "pair and the tie fractions.")
                csv_rows.append({
                    "module": "m2m3", "system": key, "arm": arm,
                    "n_items": m["n_items"], "n_pairs": m["n_pairs"],
                    "auprc": m["auprc"], "auprc_ci_low": m["auprc_ci_low"],
                    "auprc_ci_high": m["auprc_ci_high"],
                    "auroc": m["auroc"], "auroc_ci_low": m["auroc_ci_low"],
                    "auroc_ci_high": m["auroc_ci_high"],
                    "paired_accuracy": m["paired_accuracy"],
                    "paired_accuracy_ci_low": m["paired_accuracy_ci_low"],
                    "paired_accuracy_ci_high": m["paired_accuracy_ci_high"],
                    "zero_tie_fraction": ts["zero_tie_fraction"],
                    "paired_accuracy_excl_zero_ties":
                        ts["paired_accuracy_excl_zero_ties"],
                    "sec_per_item": round(sec_m23, 4),
                    "peak_vram_gb": peak_vram_15b, "note": note})
                print(f"[N6] {arm} {key}: AUPRC={m['auprc']} "
                      f"paired_acc={m['paired_accuracy']} "
                      f"zero_tie={ts['zero_tie_fraction']}.")
            m23_metrics[arm] = arm_metrics

    # ---- Outputs ----
    csv_path = results_dir / "n6_stress.csv"
    write_csv_rows(csv_rows, N6_CSV_COLUMNS, csv_path)
    repo_csv = REPO_ROOT / "results" / "n6_stress.csv"
    repo_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv_rows(csv_rows, N6_CSV_COLUMNS, repo_csv)

    gates = {}
    if "m1" in modules:
        gates["gate1_7b_check"] = {
            "pass": len(m1_rows) == len(test_items) and not errors,
            "n_items": len(m1_rows),
            "n_expected": len(test_items),
            "oom_errors": [e for e in errors.values()
                           if "memory" in str(e).lower()
                           or "OOM" in str(e)],
            "note": "7B vs 1.5B on all 250 TEST items, zero OOM."}
    else:
        gates["gate1_7b_check"] = {"pass": None,
                                   "note": "module m1 not selected"}
    if "m2m3" in modules:
        gates["gate2_retrieval_manifest"] = {
            "pass": bool(retrieval_manifest)
            and retrieval_manifest["n_pairs"] == len(sampled_pairs)
            and bool(retrieval_manifest["snapshot_date"])
            and all("retrieved_knowledge_sha256" in r
                    for r in retrieval_manifest["pairs"]),
            "n_pairs": len(sampled_pairs),
            "n_pmids_excluded":
                retrieval_manifest["totals"]["n_pmids_excluded"],
            "n_unknown_origin":
                retrieval_manifest["totals"]["n_unknown_origin"],
            "note": "Snapshot date, excluded PMIDs, SHA-256 per pair."}
        ctrl = (m23_metrics.get("control", {}).get("mrv_s_min_sent") or {})
        retr = (m23_metrics.get("retrieval", {}).get("mrv_s_min_sent") or {})
        gates["gate3_continuous_s"] = {
            "pass": bool(ctrl.get("auprc") is not None)
            and ctrl.get("n_pairs") == len(sampled_pairs)
            and retr.get("n_pairs", 0) >= 0.9 * len(sampled_pairs),
            "control_n_pairs": ctrl.get("n_pairs"),
            "retrieval_n_pairs": retr.get("n_pairs"),
            "control_s_auprc": ctrl.get("auprc"),
            "retrieval_s_auprc": retr.get("auprc"),
            "note": "Ungated s(E) AUPRC + paired accuracy on 100 pairs."}
    else:
        gates["gate2_retrieval_manifest"] = {
            "pass": None, "note": "module m2m3 not selected"}
        gates["gate3_continuous_s"] = {
            "pass": None, "note": "module m2m3 not selected"}
    gates["gate4_pipeline_complete"] = {
        "pass": False,
        "note": "pending auto_push (set after push + release upload)"}
    # gate4 is finalised after auto_push; gates_pass here covers the
    # analysis gates only (1-3).
    gates_wo_gate4 = [g for k, g in gates.items()
                      if k != "gate4_pipeline_complete"
                      and g.get("pass") is not None]
    gates_pass = bool(gates_wo_gate4) and all(
        g["pass"] for g in gates_wo_gate4)
    gpu_hours_used = (time.perf_counter() - run_start) / 3600.0
    metric_bits = []
    if m1_comp:
        metric_bits.append(
            f"7B obj={m1_comp['7b']['paired_objective']} vs 1.5B "
            f"obj={m1_comp['1.5b_cached']['paired_objective']} (test)")
    if m23_metrics:
        c = m23_metrics["control"]["mrv_s_min_sent"]
        r = m23_metrics["retrieval"]["mrv_s_min_sent"]
        metric_bits.append(
            f"s(E) AUPRC control={c['auprc']} retrieval={r['auprc']}")
    metric = "N6 DONE: " + " | ".join(metric_bits) if metric_bits \
        else "N6 DONE"
    summary = {
        "step": "N6", "stage": "N6",
        "script": "scripts/06_optional_retrieval_and_7b_check.py",
        "repo": "yeatasim-cse9/medrisk-verify", "seed": SEED,
        "status": "DONE",
        "frozen_config": frozen,
        "design_note": {
            "operative_spec": "DAY_19_TO_21_N6_EXECUTION_GUIDE.md "
                              "(guide implemented as written)",
            "proposal_section5_7b": "Proposal Sec 5: the 7B capacity "
                "check runs on a 'development-only stratified subset'; "
                "'no test data is used for it'. The guide puts it on "
                "the held-out TEST split (25 clusters / 250 items). "
                "Guide implemented as written; deviation logged here.",
            "proposal_n6_scope": "Proposal Sec 7 Table: N6 is "
                "full-programme only (9 GPU-h, outside the 30-day "
                "thesis scope). The guide's reduced N6 (~1-1.5 GPU-h) "
                "is implemented instead.",
            "medcpt": "MedCPT cross-encoder NOT used (proposal: full "
                      "programme only; guide: only if VRAM/time clearly "
                      "allows). Deterministic BM25 reranking used.",
            "retrieval_scope": "Harder open-retrieval diagnostic; NO "
                               "formal risk transfer is claimed.",
            "query_freeze": "Query strings frozen as SHA-256 + length "
                            "(no raw question text in the manifest), "
                            "per the project's no-raw-text rule.",
            "response_level_structural": "mrv_q_resp / mrv_s_resp are "
                "question-level (identical within a pair for a given "
                "arm); their paired accuracy is 0.0 by construction. "
                "The informative comparison is the min-sentence pair "
                "and the tie fractions (cf. N5).",
        },
        "modules": {
            "m1_7b_check": m1_comp,
            "m2m3_retrieval_scoring": m23_metrics,
        },
        "retrieval_manifest_totals":
            (retrieval_manifest or {}).get("totals"),
        "timing": timing_info,
        "model_load_seconds": {},
        "n_items_scored": len(m1_rows) + len(n6_rows),
        "gates": gates,
        "gates_pass": gates_pass,
        "notes": notes, "warnings": warnings,
        "gpu_hours_used": round(gpu_hours_used, 4),
        "wall_hours": round((time.perf_counter() - run_start) / 3600.0, 4),
    }
    write_json("n6_summary.json", summary)
    assert_no_raw_text([csv_path,
                        manifests_dir / "n6_retrieval_manifest.json",
                        results_dir / "n6_summary.json"])
    print(f"[N6] DONE: {metric}; gates "
          f"{sum(1 for g in gates_wo_gate4 if g['pass'])}/"
          f"{len(gates_wo_gate4)} "
          f"(+ gate4 pending auto_push).")

    # ---- Auto-push ----
    if args.auto_push:
        import utils.automation as auto

        push_res = do_auto_push("DONE", metric, gpu_hours_used, summary)
        release_files = []
        if m1_rows:
            release_files.append(str(m1_path))
        if n6_rows:
            release_files.append(str(n6_path))
        uploads = upload_release_files(release_files) \
            if release_files else {}
        gate4 = bool(push_res.get("pull_rebase")
                     and push_res.get("update_checkpoint")
                     and push_res.get("git_push_outputs")
                     and (not uploads or all(uploads.values())))
        summary["gates"]["gate4_pipeline_complete"] = {
            "pass": gate4,
            "pull_rebase": push_res.get("pull_rebase"),
            "update_checkpoint": push_res.get("update_checkpoint"),
            "git_push_outputs": push_res.get("git_push_outputs"),
            "release_uploads": uploads,
            "note": "CHECKPOINT N6 DONE + CSV/manifest pushed + "
                    "release assets uploaded."}
        applicable2 = [g for g in summary["gates"].values()
                       if g.get("pass") is not None]
        summary["gates_pass"] = bool(applicable2) and all(
            g["pass"] for g in applicable2)
        write_json("n6_summary.json", summary)
        try:
            ok = auto.git_push_outputs(
                "N6: results/n6_summary.json", ["results/n6_summary.json"])
            print(f"[N6] git_push_outputs (summary): "
                  f"{'ok' if ok else 'FAILED (logged, continuing)'}")
        except Exception as exc:
            print(f"[N6] git_push_outputs (summary) failed: {exc}",
                  file=sys.stderr)
        try:
            ok = auto.send_telegram(
                f"MedRisk-Verify N6 DONE: {metric}. "
                f"Gates {sum(1 for g in applicable2 if g['pass'])}/"
                f"{len(applicable2)}. CHECKPOINT: PIPELINE 100% COMPLETE.")
            print(f"[N6] send_telegram: {'ok' if ok else 'FAILED'}")
        except Exception as exc:
            print(f"[N6] send_telegram failed: {exc}", file=sys.stderr)
    return 0


def _dry_run_ok(out_dir: Path, run_start: float) -> int:
    summary = {"step": "N6", "stage": "N6",
               "script": "scripts/06_optional_retrieval_and_7b_check.py",
               "repo": "yeatasim-cse9/medrisk-verify", "seed": SEED,
               "status": "models_not_run",
               "reason": "dry_run: no downloads, no models, no push",
               "gpu_hours_used": 0.0,
               "wall_hours": (time.perf_counter() - run_start) / 3600.0}
    (out_dir / "n6_summary_dry_run.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print("[N6] dry_run: models_not_run, no fake timings, exit 0.")
    return 0


def _load_15b_stack(device: str, errors: dict, frozen: dict):
    """Load Qwen2.5-1.5B (FP16) + MiniCheck (FP16) sequentially.
    Returns (qwen, minicheck) with Nones on failure."""
    qwen = n1.load_qwen(device, errors)
    if qwen is None:
        print(f"[N6] Qwen-1.5B load failed: {errors.get('qwen')}",
              file=sys.stderr)
        return None, None
    minicheck = n1.load_minicheck(device, errors)
    if minicheck is None:
        print(f"[N6] MiniCheck load failed: {errors.get('minicheck')}",
              file=sys.stderr)
        qwen = _free_model(qwen)
        return None, None
    print("[N6] models loaded: Qwen2.5-1.5B FP16 + MiniCheck-Flan-T5-Large "
          "FP16.")
    return qwen, minicheck


# ---------------------------------------------------------------------------
# Local validation modes (no GPU, no models)
# ---------------------------------------------------------------------------
def _run_retrieval_only(args, out_dir, manifests_dir, notes, warnings,
                        run_start, _fail):
    """Fetch-only validation: sample pairs, run real NCBI/DailyMed
    calls, write the retrieval manifest. No models, no scoring."""
    try:
        items, dataset_info = n4.load_medhallu(notes, warnings)
    except Exception as exc:
        return _fail("MedHallu load failed",
                     f"{type(exc).__name__}: {exc}")
    pair_questions = {}
    pair_knowledge = {}
    for it in items:
        pid = int(it["pair_id"])
        pair_questions.setdefault(pid, it["question"])
        pair_knowledge.setdefault(pid, it["knowledge_text"])
    sampled, counts, samp_info = sample_retrieval_pairs(
        pair_questions, args.n_pairs_sample)
    snapshot_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    records = []
    for pid in sampled:
        group = n0.group_R(pair_questions[pid])
        record, _know = retrieve_for_pair(
            pid, pair_questions[pid], pair_knowledge[pid], group,
            snapshot_date)
        records.append(record)
        print(f"[N6] retrieval {len(records)}/{len(sampled)} pairs.")
    manifest = {
        "step": "N6", "module": "retrieval_local_validation",
        "seed": SEED, "snapshot_date": snapshot_date,
        "n_pairs": len(records), "group_counts": counts,
        "sampling": samp_info,
        "totals": {
            "n_pmids_excluded": sum(r["n_excluded"] for r in records),
            "n_unknown_origin": sum(
                1 for r in records if r["unknown_origin"]),
            "n_api_failures": sum(
                1 for r in records if r["api_failures"]),
            "n_pairs_with_retrieved_knowledge": sum(
                1 for r in records if r["retrieved_knowledge_chars"] > 0),
        },
        "pairs": records,
    }
    path = manifests_dir / "n6_retrieval_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, default=str),
                    encoding="utf-8")
    print(f"[N6] retrieval-only validation DONE: {len(records)} pairs, "
          f"{manifest['totals']['n_pmids_excluded']} PMIDs excluded, "
          f"{manifest['totals']['n_unknown_origin']} unknown-origin, "
          f"{manifest['totals']['n_api_failures']} API failures; "
          f"manifest -> {path}")
    return 0


def _run_metrics_from_cache(args, out_dir, results_dir, notes, warnings,
                            run_start, _fail, _get_parquet):
    """Recompute M2/3-style metrics + tie stats from the cached N4
    Parquet (real data, CPU only). Validates compute_system_metrics /
    tie_stats and cross-checks the N4 point estimates exactly."""
    e4_path = _get_parquet(RELEASE_TAG_N4, "e4_medhallu_scores.parquet")
    rows = read_rows_parquet(e4_path)
    if len(rows) != EXPECTED["e4_items"]:
        return _fail("Cached e4 row count mismatch",
                     f"e4 rows={len(rows)}, expected "
                     f"{EXPECTED['e4_items']}.")
    by_key = {(int(r["pair_id"]), str(r["answer_type"])): r for r in rows}
    pairs = [{"pair_id": pid,
              "truthful": by_key.get((pid, "truthful")),
              "hallucinated": by_key.get((pid, "hallucinated"))}
             for pid in sorted({r["pair_id"] for r in rows})]
    rng = __import__("numpy").random.default_rng(SEED)
    out_rows = []
    expected_points = {
        "qwen_joint_score": (0.571527, 0.597853, 0.6),
        "minicheck_score": (0.624328, 0.650698, 0.659),
        "mrv_score": (0.564583, 0.576678, 0.253),
    }
    for key in ("qwen_joint_score", "minicheck_score", "mrv_score"):
        m = n4.compute_system_metrics(pairs, key, args.n_bootstrap, rng,
                                      key)
        ts = tie_stats(pairs, key)
        got = (m["auprc"], m["auroc"], m["paired_accuracy"])
        want = expected_points[key]
        match = all(abs(a - b) < 1e-6 for a, b in zip(got, want))
        print(f"[N6] metrics-from-cache {key}: AUPRC={m['auprc']} "
              f"AUROC={m['auroc']} paired_acc={m['paired_accuracy']} "
              f"zero_tie={ts['zero_tie_fraction']} "
              f"(matches N4 log: {match})")
        if not match:
            return _fail("Metrics cross-check failed",
                         f"{key}: got {got}, expected N4 log {want}.")
        out_rows.append({"system": key, "auprc": m["auprc"],
                         "auroc": m["auroc"],
                         "paired_accuracy": m["paired_accuracy"],
                         "zero_tie_fraction": ts["zero_tie_fraction"],
                         "paired_accuracy_excl_zero_ties":
                             ts["paired_accuracy_excl_zero_ties"],
                         "n_pairs": m["n_pairs"]})
    write_csv_rows(out_rows,
                   ["system", "auprc", "auroc", "paired_accuracy",
                    "zero_tie_fraction", "paired_accuracy_excl_zero_ties",
                    "n_pairs"],
                   results_dir / "n6_metrics_from_cache.csv")
    print("[N6] metrics-from-cache validation DONE: all 3 N4 point "
          "estimates reproduced exactly.")
    return 0


def _run_m1cpu(args, out_dir, notes, warnings, run_start, _fail,
               _get_parquet):
    """CPU validation of the Module 1 data path: MEI rebuild +
    frozen-window rebuild + cache assertion. No models, no scoring."""
    raw_dir = out_dir.parent / "data" / "raw"
    try:
        test_items, mei_report = build_test_items(raw_dir, notes, warnings)
        win_path = _get_parquet(RELEASE_TAG_N2, "hc_window_scores.parquet")
        win_rows = read_rows_parquet(win_path)
        cached_windows = defaultdict(list)
        for r in win_rows:
            cached_windows[str(r["item_id"])].append(r)
        _windows, stats = assert_windows_match_cache(
            test_items, cached_windows, args.max_windows)
    except Exception as exc:
        return _fail("M1 CPU validation failed",
                     f"{type(exc).__name__}: {exc}",
                     {"traceback": traceback.format_exc()})
    report = {"step": "N6", "module": "m1cpu_local_validation",
              "seed": SEED, "status": "m1cpu_validated",
              "n_test_items": len(test_items),
              "window_assertion": stats,
              "wall_hours": (time.perf_counter() - run_start) / 3600.0}
    (out_dir / "m1cpu_validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(f"[N6] m1cpu validation DONE: {len(test_items)} TEST items, "
          f"{stats['n_windows_rebuilt']} windows match the N2-v3 cache "
          f"exactly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
