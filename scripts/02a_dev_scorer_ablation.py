"""MedRisk-Verify N2a: DEV-only stance-scorer ablation (10-minute test).

Why this exists (2026-12-08 DEV diagnostic on the N2-v2 cache):
Qwen2.5-1.5B has a severe prior collapse -- max P('no') = 0.035 across
1,878 contradicting d- windows, while bare 4-word titles get e=0.997.
So b(E) ~ 0.006 always, X is never predicted (F1_x = 0) and
mean_q(X) > mean_q(S) because a(E) grows with window count. w(u) was
proven innocent (gamma=0 vs 0.5 leaves frac b>=0.25 = 0).

This script compares 3 stance scorers side-by-side on the EXACT SAME
BM25 top-16 windows of ONLY the 20 HealthContradict DEV clusters
(cal/test are never touched):
  (A) MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli -- question q mapped
      to an affirmative hypothesis by a deterministic template;
      e=P(entailment), o=P(contradiction), n=P(neutral).
  (B) Qwen/Qwen2.5-7B-Instruct, 4-bit NF4 via bitsandbytes, WITH
      empty-context prior subtraction:
      log P(y|q,u) - log P(y|q,empty), softmaxed over the verified
      single-token labels (' yes',' no',' unclear').
  (C) Qwen/Qwen2.5-1.5B-Instruct WITH the same prior subtraction
      (control -- same code path as (B), smaller model).

Uniform deterministic window filter (all scorers, same windows):
drop fragment/title-only windows with < 8 words BEFORE BM25 ranking,
so each source still yields up to 16 eligible windows.

Frozen evaluation (same as N2): beta=0, gamma=0.5, tau_0=0.25,
tau_x=0.25, eta=1, zeta=1. Per scorer it prints: mean & p90 e(u) on d+
vs o(u) on d-; mean q(S)/q(C)/q(X); X-vs-S/C Macro-F1; paired
objective; exact sec/item and peak VRAM on T4.

Win conditions (pass all to lock into N2-v3):
  * d- windows: 90th-percentile o(u) >= 0.50
  * mean_q(S) > mean_q(X) and X-vs-S/C Macro-F1 > 0.50
  * peak VRAM < 14 GB on T4 and extrapolated full-run time <= 22 h.

Results: manifests/n2a_dev_scorer_ablation.json (+ Telegram summary
with --auto_push). CHECKPOINT.md is NOT touched by this diagnostic.
CPU --selftest runs the hypothesis converter + synthetic aggregation
tests only (no GPU, no network). --dry_run writes models_not_run.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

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
MAX_WINDOWS_PER_SOURCE = 16
MIN_WORDS_PER_WINDOW = 8  # fragment/title-only filter (deterministic)
FROZEN = {"beta": 0.0, "gamma": 0.5, "tau_0": 0.25, "tau_x": 0.25,
          "eta": 1.0, "zeta": 1.0}
MODEL_QWEN_7B = "Qwen/Qwen2.5-7B-Instruct"
MODEL_QWEN_15B = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_DEBERTA = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
GITHUB_RAW_BASE = ("https://raw.githubusercontent.com/yeatasim-cse9/"
                   "medrisk-verify/main")
N2_GPU_HOUR_CAP = 22.0
N_ITEMS_FULL_RUN = 1106  # N2 scored items (all splits); extrapolation base
EXTRAPOLATION_FACTOR = 1.25  # as in N2
EPS = 1e-6


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# Deterministic question -> affirmative-hypothesis template (scorer A only)
# ---------------------------------------------------------------------------
# No POS tagger, no LLM: a fixed verb lexicon + fixed structural rules.
# Every conversion is logged in the manifest; anything unmatched falls
# back to the bare question (minus "?") and is counted, never guessed.
_VERBS = {
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "get", "gets", "got", "come", "comes", "go", "goes", "help", "helps",
    "prevent", "prevents", "treat", "treats", "cause", "causes", "reduce",
    "reduces", "improve", "improves", "work", "works", "manage", "manages",
    "cure", "cures", "heal", "heals", "relieve", "relieves", "increase",
    "increases", "lower", "lowers", "dissolve", "dissolves", "remove",
    "removes", "clot", "transmit", "transmits", "interfere", "interferes",
    "make", "makes", "use", "uses", "used", "apply", "applies", "take",
    "takes", "give", "gives", "lead", "leads", "trigger", "triggers",
    "affect", "affects", "boost", "boosts", "protect", "protects", "fight",
    "fights", "kill", "kills", "stop", "stops", "keep", "keeps", "put",
    "bring", "brings", "show", "shows", "mean", "means", "allow", "allows",
    "raise", "raises", "cut", "cuts", "burn", "burns", "lose", "loses",
    "gain", "gains", "grow", "grows", "develop", "develops", "produce",
    "produces", "contain", "contains", "include", "includes", "involve",
    "involves", "require", "requires", "provide", "provides", "support",
    "supports", "promote", "promotes", "enhance", "enhances", "alleviate",
    "alleviates", "ease", "eases", "soothe", "soothes", "clean", "cleans",
    "wash", "washes", "harm", "harms", "hurt", "hurts", "risk", "risks",
    "link", "links", "relate", "relates", "associate", "associates",
}
_PRED_STOPS = {
    "a", "an", "the", "effective", "helpful", "addictive", "harmful",
    "linked", "bad", "banned", "good", "inherited", "beneficial",
}
_AUX_MODAL = {"can", "could", "will", "would", "should", "may", "might",
              "must", "shall"}
_AUX_BE = {"is", "are", "was", "were"}
_AUX_HAVE = {"has", "have", "had"}


def _third_person(verb: str) -> str:
    """Base verb -> 3rd-person singular (does-form). Deterministic."""
    v = verb.lower()
    if v.endswith(("s", "x", "z", "ch", "sh")):
        return v + "es"
    if v.endswith("o"):
        return v + "es"
    if len(v) > 1 and v.endswith("y") and v[-2] not in "aeiou":
        return v[:-1] + "ies"
    return v + "s"


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def question_to_hypothesis(question: str) -> tuple[str, str]:
    """Return (hypothesis, method). method is the rule used, or
    'fallback' when no rule matched (hypothesis = bare question)."""
    q = (question or "").strip()
    q = q[:-1].strip() if q.endswith("?") else q
    if not q:
        return "", "fallback"
    m = re.match(r"^([A-Za-z]+)\s+(.*)$", q)
    if not m:
        return q, "fallback"
    aux = m.group(1).lower()
    rest = m.group(2).strip()
    words = rest.split()
    if not words:
        return q, "fallback"

    def _verb_pos(ws):
        for i, w in enumerate(ws):
            if w.lower().strip(".,;:") in _VERBS:
                return i
        return None

    if aux in _AUX_MODAL or aux in _AUX_HAVE or aux in ("do", "does", "did"):
        vp = _verb_pos(words)
        if vp is None:
            subj = words[0]
            tail = " ".join(words[1:])
            return _cap(f"{subj} {aux} {tail}".strip()), "modal-fallback"
        subj = " ".join(words[:vp])
        verb = words[vp].lower().strip(".,;:")
        tail = " ".join(words[vp + 1:])
        if aux == "does":
            out = f"{subj} {_third_person(verb)} {tail}".strip()
            return _cap(out), "does-3rd-person"
        if aux in _AUX_MODAL or aux in _AUX_HAVE:
            out = f"{subj} {aux} {verb} {tail}".strip()
            return _cap(out), "modal-move"
        # do / did: base form, no conjugation (documented limitation)
        out = f"{subj} {verb} {tail}".strip()
        return _cap(out), "do-did-base"
    if aux in _AUX_BE:
        if words[0].lower() == "there":
            return _cap(f"there {aux} {' '.join(words[1:])}".strip()), "there-be"
        ws = words
        if ws[0].lower() in ("a", "an", "the"):
            ws = ws[1:]
            if not ws:
                return q, "fallback"
        subj_end = None
        for i, w in enumerate(ws):
            if w.lower().strip(".,;:") in _PRED_STOPS:
                subj_end = i
                break
        if subj_end is None or subj_end == 0:
            subj_end = 1
        subj = " ".join(ws[:subj_end])
        pred = " ".join(ws[subj_end:])
        return _cap(f"{subj} {aux} {pred}".strip()), "copula-move"
    return q, "fallback"


# ---------------------------------------------------------------------------
# Qwen scorers (B: 7B 4-bit NF4; C: 1.5B FP16) with empty-context prior
# subtraction. Same code path, same verified label set, same prompt.
# ---------------------------------------------------------------------------
QWEN_LABELS = (" yes", " no", " unclear")  # leading-space labels:
# N0 verified these are single tokens for Qwen2.5; the no-space forms
# ('Yes','No','Unclear') are NOT — 'Unclear' splits into 2 tokens
# ([63718, 1547]) and killed scorers B and C in the V4 run.


def _verify_qwen_labels(tok):
    """Each label must be exactly one token (fail loudly otherwise).
    Returns {label: token_id}. Also returns the no-space label set
    ('Yes'/'No'/'Unclear') single-token status for the manifest."""
    cand = {}
    for word in QWEN_LABELS:
        ids = tok.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(
                f"Qwen label {word!r} is not a single token: {ids}")
        cand[word] = ids[0]
    alt = {}
    for word in ("Yes", "No", "Unclear"):
        ids = tok.encode(word, add_special_tokens=False)
        alt[word] = len(ids) == 1
    return cand, alt


def load_qwen_model(model_id: str, device: str, quant4bit: bool,
                    errors: dict):
    """Load a Qwen2.5-Instruct causal LM. Returns
    (model, tok, cand_ids, alt_single_token) or None."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id)
        cand, alt = _verify_qwen_labels(tok)
        kwargs = {"torch_dtype": torch.float16,
                  "device_map": {"" : device} if device.startswith("cuda")
                  else "auto"}
        if quant4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        model.eval()
        return model, tok, cand, alt
    except Exception as exc:
        errors[model_id] = f"{type(exc).__name__}: {exc}"
        print(f"[N2a] Qwen load failed ({model_id}): {errors[model_id]}",
              file=sys.stderr)
        return None


def _qwen_label_logprobs(model, tok, cand, prompt: str, device: str):
    """Log-probs of the 3 labels at the final position (log-softmax
    over the full vocab, then pick the 3 label ids). Returns
    (logp dict, total mass of the 3 labels)."""
    import torch

    inputs = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1, :].float()
    logp = torch.log_softmax(logits, dim=-1)
    out = {}
    mass = 0.0
    for label, tid in cand.items():
        out[label] = float(logp[tid])
        mass += float(torch.exp(logp[tid]))
    return out, mass


def score_qwen_prior(qwen, question: str, windows: list, device: str):
    """Per-window (e, o, n) with empty-context prior subtraction.

    prior = log P(y | q, empty passage) -- one forward per item.
    corrected(y) = log P(y | q, u) - prior(y); (e, o, n) = softmax of
    the 3 corrected values. Returns (rows, prior, mean_label_mass)
    where rows are (e, o, n) per window in input order."""
    import torch  # noqa: F401  (kept for parity with n1.score_qwen)

    model, tok, cand, _alt = qwen
    empty_prompt = n2.STANCE_PROMPT.format(passage="", question=question)
    prior, prior_mass = _qwen_label_logprobs(model, tok, cand,
                                             empty_prompt, device)
    rows = []
    masses = [prior_mass]
    for win in windows:
        prompt = n2.STANCE_PROMPT.format(passage=win, question=question)
        lp, mass = _qwen_label_logprobs(model, tok, cand, prompt, device)
        masses.append(mass)
        # NOTE: index by QWEN_LABELS, never by hardcoded 'Yes'/'No'/
        # 'Unclear' — the dict keys ARE the labels (leading-space
        # ' yes'/' no'/' unclear'), and hardcoding the no-space forms
        # crashed scorer B on its first item in the V8 run (KeyError).
        corr = [lp[QWEN_LABELS[i]] - prior[QWEN_LABELS[i]]
                for i in range(3)]
        mx = max(corr)
        exps = [math.exp(c - mx) for c in corr]
        tot = sum(exps)
        rows.append(tuple(e / tot for e in exps))
    return rows, prior, sum(masses) / len(masses)


# ---------------------------------------------------------------------------
# Shared window builder: BM25 top-16 with the <8-word fragment filter.
# Identical windows for all 3 scorers.
# ---------------------------------------------------------------------------
def select_windows_filtered(text: str, question: str, max_windows: int):
    """All 1-2 sentence sliding windows (stride 1), drop fragments with
    < MIN_WORDS_PER_WINDOW words, rank the rest with the frozen BM25
    (TF-IDF cosine fallback), return top `max_windows` in document
    order. Returns (selected, n_candidate, n_dropped, stats) where
    selected is a list of (candidate_idx, window_text)."""
    sentences = n1.split_sentences(text)
    if not sentences:
        return [], 0, 0, {"method": "bm25", "n_ranked": 0, "n_selected": 0,
                          "mean_score_selected": 0.0, "mean_score_all": 0.0}
    candidates = []  # (candidate_idx, text); index order = doc order
    n_dropped = 0
    for i in range(len(sentences)):
        for size in (1, 2):
            if i + size > len(sentences):
                break
            win = " ".join(sentences[i:i + size])
            if len(win.split()) < MIN_WORDS_PER_WINDOW:
                n_dropped += 1
                continue
            candidates.append((len(candidates) + n_dropped, win))
    # NOTE: candidate_idx keeps the ORIGINAL pre-filter index (same
    # numbering as N2-v2), so window positions stay comparable.
    if not candidates:
        return [], 2 * len(sentences) - 1, n_dropped, {
            "method": "bm25", "n_ranked": 0, "n_selected": 0,
            "mean_score_selected": 0.0, "mean_score_all": 0.0}
    ranked, method = n2.rank_windows(question, candidates)
    top = ranked[:max_windows]
    selected = sorted(top, key=lambda t: t[0])  # document order
    mean_all = (sum(s for _, _, s in ranked) / len(ranked)
                if ranked else 0.0)
    mean_sel = (sum(s for _, _, s in top) / len(top) if top else 0.0)
    stats = {"method": method, "n_ranked": len(candidates),
             "n_selected": len(selected),
             "mean_score_selected": round(mean_sel, 6),
             "mean_score_all": round(mean_all, 6)}
    return [(idx, text) for idx, text, _ in selected], \
        len(candidates) + n_dropped, n_dropped, stats


def windows_for_item_filtered(item: dict, max_windows: int):
    """(scored, n_candidate, n_dropped, sel): list of
    (source_id, window, m, v, candidate_idx) per source, using the
    filtered BM25 selection. Same windows feed scorers A, B and C."""
    scored = []
    n_candidate = 0
    n_dropped = 0
    sel = {"method": "bm25", "n_ranked": 0, "n_selected": 0,
           "score_selected_sum": 0.0, "score_all_sum": 0.0,
           "n_sources": 0}
    slots = n1.extract_slots(item["question"])
    for src in item["sources"]:
        wins, n_cand, dropped, stats = select_windows_filtered(
            src["text"], item["question"], max_windows)
        n_candidate += n_cand
        n_dropped += dropped
        sel["n_ranked"] += stats["n_ranked"]
        sel["n_selected"] += stats["n_selected"]
        sel["score_selected_sum"] += (stats["mean_score_selected"]
                                      * stats["n_selected"])
        sel["score_all_sum"] += (stats["mean_score_all"]
                                 * stats["n_ranked"])
        sel["n_sources"] += 1
        if stats["method"] != "bm25":
            sel["method"] = stats["method"]
        for cand_idx, win in wins:
            m, v = n2.slot_fractions(win, slots)
            scored.append((src["doc_id"], win, m, v, cand_idx))
    return scored, n_candidate, n_dropped, sel


def item_rows_from_scores(item: dict, scored_windows: list, e_o_n: list):
    """Window-primitive rows (same shape as N2's WINDOW_COLUMNS) for
    one item, from one scorer's (e, o, n) list."""
    rows = []
    for (src_id, _win, m, v, cand_idx), (e, o, n_) in zip(scored_windows,
                                                         e_o_n):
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
    return rows


# ---------------------------------------------------------------------------
# Per-scorer DEV metrics (frozen N2 code path, no re-implementation)
# ---------------------------------------------------------------------------
def _doc_stance_map(dev_items):
    """doc_id -> 'pos' (d+) / 'neg' (d-) from DEV S/C items only."""
    m = {}
    for it in dev_items:
        if it["condition"] == "S":
            for s in it["sources"]:
                m.setdefault(s["doc_id"], set()).add("pos")
        elif it["condition"] == "C":
            for s in it["sources"]:
                m.setdefault(s["doc_id"], set()).add("neg")
    return {d: next(iter(s)) for d, s in m.items() if len(s) == 1}


def _pct(a, p):
    a = sorted(float(x) for x in a)
    if not a:
        return 0.0
    k = (len(a) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(a) - 1)
    return a[f] + (a[c] - a[f]) * (k - f)


def scorer_metrics(dev_items, windows_by_item):
    """Window-level separation + frozen-profile metrics for one scorer.

    windows_by_item: item_id -> window-primitive rows (N2 shape).
    Returns a JSON-ready dict (no GPU, no models)."""
    stance = _doc_stance_map(dev_items)
    e_pos, o_neg, n_all = [], [], []
    q_by_id = {}
    profiles = []
    for it in dev_items:
        rows = windows_by_item.get(it["item_id"], [])
        for r in rows:
            st = stance.get(r["source_id"])
            if st == "pos":
                e_pos.append(r["e_u"])
            elif st == "neg":
                o_neg.append(r["o_u"])
            n_all.append(r["n_u"])
        a, b, d = n2.item_aggregates(rows, FROZEN["beta"], FROZEN["gamma"])
        h, k, s, q, verdict = n2.profile_q(
            a, b, d, FROZEN["tau_0"], FROZEN["tau_x"], FROZEN["eta"],
            FROZEN["zeta"])
        q_by_id[it["item_id"]] = q
        profiles.append({"item_id": it["item_id"], "split": it["split"],
                         "condition": it["condition"], "V": verdict,
                         "a": a, "b": b, "q": q})
    mean_q = {}
    for cond in ("S", "C", "X", "I0"):
        vals = [p["q"] for p in profiles if p["condition"] == cond]
        mean_q[cond] = round(sum(vals) / len(vals), 6) if vals else 0.0
    objective, brier, hinge, n_items, n_pairs = n2.paired_objective(
        q_by_id, dev_items)
    drop_frac, drop_mean, n_drop = n2.paired_sx_drop(q_by_id, dev_items)
    f1 = n2.dev_macro_f1_x_vs_sc(profiles)
    return {
        "n_items": len(dev_items),
        "n_windows_scored": sum(len(v) for v in windows_by_item.values()),
        "e_on_dplus": {"mean": round(sum(e_pos) / len(e_pos), 6)
                       if e_pos else 0.0,
                       "p90": round(_pct(e_pos, 90), 6),
                       "n": len(e_pos)},
        "o_on_dminus": {"mean": round(sum(o_neg) / len(o_neg), 6)
                        if o_neg else 0.0,
                        "p90": round(_pct(o_neg, 90), 6),
                        "n": len(o_neg)},
        "n_mean": round(sum(n_all) / len(n_all), 6) if n_all else 0.0,
        "mean_q_by_condition": mean_q,
        "paired_objective": round(objective, 6),
        "brier": round(brier, 6), "hinge": round(hinge, 6),
        "n_pairs": n_pairs,
        "paired_sx_drop": {"fraction_qx_lt_qs": round(drop_frac, 6),
                           "mean_qs_minus_qx": round(drop_mean, 6),
                           "n_pairs": n_drop},
        "macro_f1_x_vs_sc": f1,
        "mean_q_S_gt_X": mean_q.get("S", 0.0) > mean_q.get("X", 0.0),
    }


def win_checks(metrics: dict, peak_vram_gb: float,
               extrapolated_hours: float) -> dict:
    """The user's N2-v3 lock conditions, evaluated per scorer."""
    return {
        "p90_o_dminus_ge_0.50":
            metrics["o_on_dminus"]["p90"] >= 0.50,
        "mean_q_S_gt_X": bool(metrics["mean_q_S_gt_X"]),
        "macro_f1_gt_0.50":
            metrics["macro_f1_x_vs_sc"]["macro_f1"] > 0.50,
        "f1_x_gt_0": metrics["macro_f1_x_vs_sc"]["f1_x"] > 0,
        "peak_vram_lt_14GB": peak_vram_gb < 14.0,
        "extrapolated_hours_le_22": extrapolated_hours <= N2_GPU_HOUR_CAP,
    }


# ---------------------------------------------------------------------------
# Self-test (CPU, no network): hypothesis converter, fragment filter,
# synthetic aggregation. Mirrors the N2 selftest style.
# ---------------------------------------------------------------------------
def run_selftest() -> int:
    print("[N2a selftest] running synthetic tests ...")
    failures = []

    def check(name, cond, detail=""):
        print(f"  {'PASS' if cond else 'FAIL'}: {name}"
              + (f" -- {detail}" if detail else ""))
        if not cond:
            failures.append(name)

    cases = [
        ("Can melatonin be used to reduce jet lag?",
         "Melatonin can be used to reduce jet lag", "modal-move"),
        ("Does selenium help prevent cancer?",
         "Selenium helps prevent cancer", "does-3rd-person"),
        ("Can applying vitamin E cream remove skin scars?",
         "Applying vitamin E cream can remove skin scars", "modal-move"),
        ("Does duct tape work for wart removal?",
         "Duct tape works for wart removal", "does-3rd-person"),
        ("Does drinking lemon water help with belly fat?",
         "Drinking lemon water helps with belly fat", "does-3rd-person"),
        ("Is amygdalin or laetrile an effective cancer treatment?",
         "Amygdalin or laetrile is an effective cancer treatment",
         "copula-move"),
        ("Is a tepid sponge bath a good way to reduce fever in children?",
         "Tepid sponge bath is a good way to reduce fever in children",
         "copula-move"),
        ("Is morphine addictive?", "Morphine is addictive", "copula-move"),
        ("Are vaccines linked to autism?",
         "Vaccines are linked to autism", "copula-move"),
        ("Are there health benefits to drinking your own urine?",
         "There are health benefits to drinking your own urine",
         "there-be"),
        ("Do tea bags help to clot blood in pulled teeth?",
         "Tea bags help to clot blood in pulled teeth", "do-did-base"),
        ("Do ACE inhibitors typically cause erectile dysfunction?",
         "ACE inhibitors typically cause erectile dysfunction",
         "do-did-base"),
        ("Will taking birth control pills treat an ovarian cyst?",
         "Taking birth control pills will treat an ovarian cyst",
         "modal-move"),
        ("Did AIDS come from chimps?", "AIDS come from chimps",
         "do-did-base"),
        ("Should I apply ice to a burn?", "I should apply ice to a burn",
         "modal-move"),
        ("Can crystals heal?", "Crystals can heal", "modal-move"),
        ("Is wifi harmful for health?", "Wifi is harmful for health",
         "copula-move"),
        ("Find documents that discuss using antidepressants.",
         "Find documents that discuss using antidepressants.", "fallback"),
    ]
    for q, exp_h, exp_m in cases:
        h, m = question_to_hypothesis(q)
        check(f"hypothesis: {q[:45]}...", h == exp_h and m == exp_m,
              f"got ({h!r}, {m}) want ({exp_h!r}, {exp_m})")
    check("_third_person: try->tries, watch->watches, go->goes, help->helps",
          _third_person("try") == "tries"
          and _third_person("watch") == "watches"
          and _third_person("go") == "goes"
          and _third_person("help") == "helps")

    # Fragment filter: 4-word title window must be dropped, indices kept.
    text = ("Selenium for preventing cancer. "
            "Selenium is a trace element that the body needs in small "
            "amounts for normal functioning and health maintenance over "
            "many years of life. "
            "Some studies suggest selenium may lower cancer risk in some "
            "populations with low baseline selenium status and intake.")
    sel, n_cand, n_drop, _st = select_windows_filtered(
        text, "Does selenium help prevent cancer?", 16)
    texts = [t for _, t in sel]
    check("fragment filter drops 4-word title-only window",
          not any(t.strip() == "Selenium for preventing cancer."
                  for t in texts)
          and n_drop >= 1, f"n_drop={n_drop} n_cand={n_cand}")
    # (The 2-sentence window starting with the title survives: it has
    # > 8 words, so the <8-word rule keeps it by design.)
    check("fragment filter keeps original candidate indices",
          all(idx >= 0 for idx, _ in sel) and len(sel) > 0)

    # Synthetic aggregation: high o on d- windows must yield X verdicts.
    dev_items = [
        {"item_id": "hc:1:S:dpos:yes", "cluster_id": "1", "split": "dev",
         "condition": "S", "proposed_answer": "yes",
         "sources": [{"doc_id": "dpos", "stance": "pos", "text": "x"}]},
        {"item_id": "hc:1:C:dneg:yes", "cluster_id": "1", "split": "dev",
         "condition": "C", "proposed_answer": "yes",
         "sources": [{"doc_id": "dneg", "stance": "neg", "text": "x"}]},
        {"item_id": "hc:1:X:dpos|dneg:yes", "cluster_id": "1",
         "split": "dev", "condition": "X", "proposed_answer": "yes",
         "sources": [{"doc_id": "dpos", "stance": "pos", "text": "x"},
                     {"doc_id": "dneg", "stance": "neg", "text": "x"}]},
    ]
    wb = {
        "hc:1:S:dpos:yes": [
            {"item_id": "hc:1:S:dpos:yes", "cluster_id": "1",
             "split": "dev", "condition": "S", "source_id": "dpos",
             "window_idx": 0, "e_u": 0.9, "o_u": 0.01, "n_u": 0.09,
             "m_u": 1.0, "v_u": 0.0}],
        "hc:1:C:dneg:yes": [
            {"item_id": "hc:1:C:dneg:yes", "cluster_id": "1",
             "split": "dev", "condition": "C", "source_id": "dneg",
             "window_idx": 0, "e_u": 0.05, "o_u": 0.9, "n_u": 0.05,
             "m_u": 1.0, "v_u": 0.0}],
        "hc:1:X:dpos|dneg:yes": [
            {"item_id": "hc:1:X:dpos|dneg:yes", "cluster_id": "1",
             "split": "dev", "condition": "X", "source_id": "dpos",
             "window_idx": 0, "e_u": 0.9, "o_u": 0.01, "n_u": 0.09,
             "m_u": 1.0, "v_u": 0.0},
            {"item_id": "hc:1:X:dpos|dneg:yes", "cluster_id": "1",
             "split": "dev", "condition": "X", "source_id": "dneg",
             "window_idx": 0, "e_u": 0.05, "o_u": 0.9, "n_u": 0.05,
             "m_u": 1.0, "v_u": 0.0}],
    }
    m = scorer_metrics(dev_items, wb)
    check("synthetic: p90 o on d- is 0.9",
          m["o_on_dminus"]["p90"] == 0.9, str(m["o_on_dminus"]))
    check("synthetic: X verdict predicted (f1_x == 1)",
          m["macro_f1_x_vs_sc"]["f1_x"] == 1.0,
          str(m["macro_f1_x_vs_sc"]))
    check("synthetic: mean_q(S) > mean_q(X)",
          m["mean_q_S_gt_X"], str(m["mean_q_by_condition"]))
    wc = win_checks(m, peak_vram_gb=5.0, extrapolated_hours=1.0)
    check("synthetic: all win checks pass", all(wc.values()), str(wc))

    # Regression (V8 crash): the prior-subtraction lookup must index the
    # label dict by QWEN_LABELS, never by hardcoded no-space 'Yes'/'No'/
    # 'Unclear' — the dict keys ARE the leading-space labels, and the
    # hardcoded form raised KeyError: 'Yes' on scorer B's first item.
    src = Path(__file__).read_text()
    _start = src.index("def score_qwen_prior")
    _end = src.index("# ---", _start)
    _body = src[_start:_end]
    check("score_qwen_prior indexes labels via QWEN_LABELS only",
          not re.search(r'\b(lp|prior)\["(Yes|No|Unclear)"\]', _body),
          "hardcoded no-space label lookup still present")
    check("QWEN_LABELS are leading-space labels",
          all(w.startswith(" ") for w in QWEN_LABELS), str(QWEN_LABELS))

    print(f"[N2a selftest] {len(failures)} failures.")
    return 1 if failures else 0


# ---------------------------------------------------------------------------
# Main: bootstrap DEV, build shared windows, score A/B/C, report.
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="MedRisk-Verify N2a: DEV-only (20 HC clusters) "
                    "stance-scorer ablation A/B/C (Kaggle T4, FP16/4-bit).")
    parser.add_argument("--out_dir", default="/kaggle/working/n2a_out",
                        help="Working output directory.")
    parser.add_argument("--auto_push", action="store_true",
                        help="Push manifests/n2a_dev_scorer_ablation.json "
                             "to GitHub and send a Telegram summary. "
                             "CHECKPOINT.md is NOT touched.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Do not load models or push; write a "
                             "models_not_run manifest under out_dir only.")
    parser.add_argument("--device", default="cuda:0",
                        help="Torch device for model scoring.")
    parser.add_argument("--max_windows", type=int,
                        default=MAX_WINDOWS_PER_SOURCE,
                        help="Max windows per source (default 16).")
    parser.add_argument("--scorers", default="A,B,C",
                        help="Comma-separated subset of A,B,C to run "
                             "(default A,B,C).")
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
    want = [s.strip().upper() for s in args.scorers.split(",") if s.strip()]
    for s in want:
        if s not in ("A", "B", "C"):
            print(f"[N2a] unknown scorer {s!r}; use A, B, C.",
                  file=sys.stderr)
            return 2
    print(f"[N2a] {utcnow()} -- scorer ablation starting (seed {SEED}, "
          f"scorers={want}, max_windows={args.max_windows}, "
          f"device={args.device}).")

    def write_json(name, payload, to_repo=True):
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
        if args.dry_run:
            summary = {"step": "N2a",
                       "script": "scripts/02a_dev_scorer_ablation.py",
                       "repo": "yeatasim-cse9/medrisk-verify",
                       "seed": SEED, "status": "models_not_run",
                       "reason": f"dry_run: {error_text}",
                       "notes": notes, "warnings": warnings,
                       "gpu_hours_used": 0.0,
                       "wall_hours": (time.perf_counter() - run_start)
                                     / 3600.0}
            if extra:
                summary.update(extra)
            write_json("n2a_dev_scorer_ablation.json", summary)
            print(f"[N2a] dry_run: {error_text} -- models_not_run, exit 0.",
                  file=sys.stderr)
            return 0
        summary = {"step": "N2a",
                   "script": "scripts/02a_dev_scorer_ablation.py",
                   "repo": "yeatasim-cse9/medrisk-verify",
                   "seed": SEED, "status": "FAILED", "error": error_text,
                   "notes": notes, "warnings": warnings,
                   "gpu_hours_used": 0.0,
                   "wall_hours": (time.perf_counter() - run_start)
                                 / 3600.0}
        if extra:
            summary.update(extra)
        write_json("n2a_dev_scorer_ablation.json", summary)
        print(f"[N2a] FAILED: {error_text}", file=sys.stderr)
        if args.auto_push and not args.dry_run:
            _push_and_notify("FAILED", status_msg, summary)
        return 1

    def _push_and_notify(status, metric, summary):
        try:
            import utils.automation as auto
        except Exception as exc:
            print(f"[N2a] auto_push import failed (logged, continuing): "
                  f"{exc}", file=sys.stderr)
            return
        try:
            ok = auto.git_push_outputs(
                "N2a: manifests/n2a_dev_scorer_ablation.json",
                ["manifests/n2a_dev_scorer_ablation.json"])
            print(f"[N2a] git_push_outputs: "
                  f"{'ok' if ok else 'FAILED (logged, continuing)'}")
        except Exception as exc:
            print(f"[N2a] git_push_outputs failed (logged, continuing): "
                  f"{exc}", file=sys.stderr)
        try:
            ok = auto.send_telegram(f"MedRisk-Verify N2a {status}: "
                                    f"{metric}")
            print(f"[N2a] send_telegram: "
                  f"{'ok' if ok else 'FAILED (logged, continuing)'}")
        except Exception as exc:
            print(f"[N2a] send_telegram failed (logged, continuing): "
                  f"{exc}", file=sys.stderr)

    # ---- Bootstrap raw data (same as N1/N2) ----
    raw_dir = out_dir.parent / "data" / "raw"
    bootstrap = n1.bootstrap_raw_data(raw_dir, notes, warnings,
                                      dry_run=args.dry_run)
    hc_records, load_notes = n0.load_healthcontradict_records(raw_dir, {})
    notes.extend(load_notes)
    if hc_records is None:
        return _fail("No HC records", "HealthContradict rows not loaded "
                     "after bootstrap; see notes/bootstrap.")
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
    notes.append(f"MEI: {mei_report['n_questions']} questions, "
                 f"{mei_report['n_canonical_items']} canonical, "
                 f"hc_empty_non_i0_count="
                 f"{mei_report['hc_empty_non_i0_count']}.")

    dev_items = [it for it in items if it["split"] == "dev"
                 and it["condition"] in ("S", "C", "X", "I0")]
    n_dev_clusters = len({it["cluster_id"] for it in dev_items})
    counts = {c: sum(1 for it in dev_items if it["condition"] == c)
              for c in ("S", "C", "X", "I0")}
    notes.append(f"DEV ablation items: {len(dev_items)} in "
                 f"{n_dev_clusters} clusters {counts} (cal/test untouched).")
    if len(dev_items) != 200 or n_dev_clusters != 20:
        return _fail("DEV item count mismatch",
                     f"Expected 200 DEV items in 20 clusters, got "
                     f"{len(dev_items)} in {n_dev_clusters}; refusing to "
                     f"score a different DEV set.")
    if args.dry_run:
        return _fail("dry run", "models not run (dry_run).",
                     {"n_dev_items": len(dev_items),
                      "n_dev_clusters": n_dev_clusters})

    # ---- Shared windows (identical for A, B, C) ----
    shared = {}
    tot_cand = tot_drop = tot_sel = 0
    for it in dev_items:
        if it["condition"] == "I0":
            shared[it["item_id"]] = []
            continue
        scored, n_cand, n_drop, _sel = windows_for_item_filtered(
            it, args.max_windows)
        shared[it["item_id"]] = scored
        tot_cand += n_cand
        tot_drop += n_drop
        tot_sel += len(scored)
    notes.append(f"Shared windows: {tot_sel} selected of {tot_cand} "
                 f"candidates; {tot_drop} fragment windows (< "
                 f"{MIN_WORDS_PER_WINDOW} words) dropped before BM25.")
    print(f"[N2a] shared windows ready: {tot_sel} selected, "
          f"{tot_drop} fragments dropped.")

    # ---- Hypothesis conversions for the 20 DEV questions (auditable) ----
    conversions = {}
    fallback_n = 0
    for it in dev_items:
        q = it["question"]
        if q in conversions:
            continue
        h, m = question_to_hypothesis(q)
        conversions[q] = {"hypothesis": h, "method": m}
        if m == "fallback":
            fallback_n += 1
    notes.append(f"Hypothesis template: {len(conversions)} DEV questions, "
                 f"{fallback_n} fallbacks.")
    if fallback_n:
        warnings.append(f"{fallback_n} DEV questions fell back to the "
                        f"bare question as hypothesis.")

    device = args.device
    results = {}
    errors = {}
    import torch
    import gc

    def _device_index():
        """torch.cuda memory-stats calls need an int device index, not
        the 'cuda:0' string (passing the string raises
        'Invalid device argument' and killed the first N2a run)."""
        try:
            if isinstance(device, str) and device.startswith("cuda:"):
                return int(device.split(":", 1)[1])
            return 0
        except Exception:
            return 0

    def _reset_peak():
        # V4 still warned here even with an int index: the call ran before
        # any CUDA context existed on the device, so init CUDA first and
        # fall back to a torch.device object if the int index is refused.
        # Failure stays non-fatal (peak then reads as an upper bound).
        try:
            torch.cuda.init()
        except Exception:
            pass
        for dev in (_device_index(), torch.device(device)):
            try:
                torch.cuda.reset_peak_memory_stats(dev)
                return
            except Exception:
                continue
        warnings.append("reset_peak_memory_stats failed; "
                        "peak VRAM will read as an upper bound.")
        print("[N2a] WARNING reset_peak_memory_stats failed",
              file=sys.stderr)

    def _peak_gb():
        try:
            return round(
                torch.cuda.max_memory_allocated(_device_index()) / 1e9, 3)
        except Exception:
            return 0.0

    def _finish_scorer(key, wb, load_s, t0):
        score_s = time.perf_counter() - t0
        n_items = len([it for it in dev_items
                       if it["condition"] in ("S", "C", "X")])
        sec_item = round(score_s / n_items, 4) if n_items else 0.0
        peak = _peak_gb()
        extrap = round(sec_item * N_ITEMS_FULL_RUN
                       * EXTRAPOLATION_FACTOR / 3600.0, 3)
        m = scorer_metrics(dev_items, wb)
        checks = win_checks(m, peak, extrap)
        results[key] = {
            "metrics": m, "win_checks": checks,
            "all_win_conditions": bool(all(checks.values())),
            "timing": {"load_seconds": round(load_s, 1),
                       "score_seconds": round(score_s, 1),
                       "sec_per_item": sec_item,
                       "peak_vram_gb": peak,
                       "extrapolated_full_run_hours": extrap,
                       "extrapolation": f"{sec_item}s/item x "
                       f"{N_ITEMS_FULL_RUN} items x "
                       f"{EXTRAPOLATION_FACTOR} / 3600"},
        }
        print(f"[N2a] scorer {key}: sec/item={sec_item} peakVRAM={peak}GB "
              f"p90_o_dminus={m['o_on_dminus']['p90']} "
              f"mean_q S={m['mean_q_by_condition'].get('S')} "
              f"X={m['mean_q_by_condition'].get('X')} "
              f"MacroF1={m['macro_f1_x_vs_sc']['macro_f1']} "
              f"win={all(checks.values())}")

    # ---- Scorer A: DeBERTa ----
    if "A" in want:
        _reset_peak()
        t_load = time.perf_counter()
        deberta = n1.load_deberta(device, errors)
        load_s = time.perf_counter() - t_load
        if deberta is None:
            results["A"] = {"error": errors.get("deberta", "load failed")}
            warnings.append("Scorer A (DeBERTa) failed to load; skipped.")
        else:
            t0 = time.perf_counter()
            wb = {}
            for it in dev_items:
                if it["condition"] == "I0":
                    wb[it["item_id"]] = []
                    continue
                scored = shared[it["item_id"]]
                wins = [w for _, w, _, _, _ in scored]
                hyp = conversions[it["question"]]["hypothesis"]
                e_o_n = n1.score_deberta(deberta, hyp, wins, device)
                wb[it["item_id"]] = item_rows_from_scores(it, scored, e_o_n)
            _finish_scorer("A", wb, load_s, t0)
            del deberta
            gc.collect()
            torch.cuda.empty_cache()

    # ---- Scorers B/C: Qwen with prior subtraction ----
    for key, model_id, quant in (("B", MODEL_QWEN_7B, True),
                                 ("C", MODEL_QWEN_15B, False)):
        if key not in want:
            continue
        _reset_peak()
        t_load = time.perf_counter()
        qwen = load_qwen_model(model_id, device, quant, errors)
        load_s = time.perf_counter() - t_load
        if qwen is None:
            results[key] = {"error": errors.get(model_id, "load failed")}
            warnings.append(f"Scorer {key} ({model_id}) failed to load; "
                            f"skipped.")
            continue
        _model, _tok, _cand, alt = qwen
        priors = []
        t0 = time.perf_counter()
        wb = {}
        for it in dev_items:
            if it["condition"] == "I0":
                wb[it["item_id"]] = []
                continue
            scored = shared[it["item_id"]]
            wins = [w for _, w, _, _, _ in scored]
            e_o_n, prior, mass = score_qwen_prior(
                qwen, it["question"], wins, device)
            priors.append({"item_id": it["item_id"],
                           "prior_logp": {k: round(v, 4)
                                          for k, v in prior.items()},
                           "mean_label_mass": round(mass, 4)})
            wb[it["item_id"]] = item_rows_from_scores(it, scored, e_o_n)
        _finish_scorer(key, wb, load_s, t0)
        results[key]["labels"] = list(QWEN_LABELS)
        results[key]["alt_no_space_labels_single_token"] = alt
        results[key]["empty_context_priors"] = priors
        mean_prior_mass = (sum(p["mean_label_mass"] for p in priors)
                           / len(priors)) if priors else 0.0
        results[key]["mean_label_mass"] = round(mean_prior_mass, 4)
        del qwen
        gc.collect()
        torch.cuda.empty_cache()

    gpu_hours = (time.perf_counter() - run_start) / 3600.0
    passed = [k for k, r in results.items()
              if r.get("all_win_conditions")]
    if passed:
        ranked = sorted(
            passed,
            key=lambda k: (results[k]["metrics"]["macro_f1_x_vs_sc"]
                           ["macro_f1"],
                           results[k]["metrics"]["o_on_dminus"]["p90"]),
            reverse=True)
        winner = ranked[0]
    else:
        winner = None
    best = None
    scored_keys = [k for k, r in results.items() if "metrics" in r]
    if scored_keys:
        best = max(scored_keys,
                   key=lambda k: results[k]["metrics"]["macro_f1_x_vs_sc"]
                   ["macro_f1"])
    summary = {
        "step": "N2a",
        "script": "scripts/02a_dev_scorer_ablation.py",
        "repo": "yeatasim-cse9/medrisk-verify",
        "seed": SEED,
        "status": "DONE",
        "dev": {"n_items": len(dev_items), "n_clusters": n_dev_clusters,
                "counts": counts, "cal_test_touched": False},
        "window_filter": {
            "min_words": MIN_WORDS_PER_WINDOW,
            "candidates": tot_cand, "fragments_dropped": tot_drop,
            "selected": tot_sel, "max_windows_per_source":
                args.max_windows, "ranking": "BM25 (TF-IDF fallback)"},
        "frozen_config": FROZEN,
        "hypothesis_conversions": conversions,
        "hypothesis_fallbacks": fallback_n,
        "scorers": results,
        "winner": winner,
        "passed_win_conditions": passed,
        "best_by_macro_f1": best,
        "win_conditions": {
            "p90_o_dminus_ge_0.50": "d- windows 90th-pct o(u) >= 0.50",
            "mean_q_S_gt_X": "mean_q(S) > mean_q(X)",
            "macro_f1_gt_0.50": "X-vs-S/C Macro-F1 > 0.50",
            "f1_x_gt_0": "F1_x > 0",
            "peak_vram_lt_14GB": "peak VRAM < 14 GB (T4)",
            "extrapolated_hours_le_22": "extrapolated full run <= 22 h"},
        "notes": notes, "warnings": warnings,
        "gpu_hours_used": round(gpu_hours, 4),
        "wall_hours": round((time.perf_counter() - run_start) / 3600.0, 4),
    }
    write_json("n2a_dev_scorer_ablation.json", summary)
    bits = []
    for k in ("A", "B", "C"):
        r = results.get(k, {})
        if "metrics" in r:
            mm = r["metrics"]
            bits.append(
                f"{k}: p90_o={mm['o_on_dminus']['p90']} "
                f"qS={mm['mean_q_by_condition'].get('S')} "
                f"qX={mm['mean_q_by_condition'].get('X')} "
                f"F1={mm['macro_f1_x_vs_sc']['macro_f1']} "
                f"{r['timing']['sec_per_item']}s/item "
                f"{r['timing']['peak_vram_gb']}GB")
    metric = (f"N2a DONE winner={winner or 'NONE'} "
              f"({' | '.join(bits) if bits else 'no scorer ran'})")
    print(f"[N2a] {metric}")
    if args.auto_push and not args.dry_run:
        _push_and_notify("DONE", metric, summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
