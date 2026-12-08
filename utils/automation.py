"""MedRisk-Verify automation helpers.

Four functions, shared by every pipeline script (N0-N6):

1. send_telegram(text, image_path=None)
2. update_checkpoint(step_id, status, gpu_hrs, artifact, metric_summary, log_line)
3. git_push_outputs(commit_msg, paths)
4. upload_release_asset(tag_name, file_path)

Secrets are read from environment variables first
(GITHUB_TOKEN, GITHUB_REPO, TG_BOT_TOKEN, TG_CHAT_ID), falling back to
``kaggle_secrets.UserSecretsClient`` when running inside Kaggle.
No token is ever hardcoded or printed. Every function degrades
gracefully (logs a warning, returns False) when its secrets are absent,
so ``--dry_run`` and local smoke checks never crash.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Secrets
# ---------------------------------------------------------------------------

_SECRET_NAMES = ("GITHUB_TOKEN", "GITHUB_REPO", "TG_BOT_TOKEN", "TG_CHAT_ID")


def get_secret(name: str):
    """Return a secret value, or None if unavailable.

    Order: environment variable, then Kaggle Secrets (if importable).
    Never raises on missing secrets.
    """
    value = os.environ.get(name)
    if value:
        return value
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret(name)
    except Exception:
        return None


def secrets_status() -> dict:
    """Presence (never values) of each secret, for smoke checks."""
    return {name: bool(get_secret(name)) for name in _SECRET_NAMES}


def repo_root() -> Path:
    """Repo root: parent of the ``utils/`` directory holding this file."""
    return Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Telegram
# ---------------------------------------------------------------------------

def send_telegram(text: str, image_path=None) -> bool:
    """Send a status/metrics message (and optional PNG plot) via Telegram.

    Returns True on HTTP 200, False otherwise (including missing secrets).
    """
    import requests

    token = get_secret("TG_BOT_TOKEN")
    chat_id = get_secret("TG_CHAT_ID")
    if not token or not chat_id:
        print("[automation] send_telegram: TG_BOT_TOKEN/TG_CHAT_ID missing; skipping.",
              file=sys.stderr)
        return False
    try:
        if image_path:
            path = Path(image_path)
            if not path.exists():
                print(f"[automation] send_telegram: image not found: {path}",
                      file=sys.stderr)
                return False
            with open(path, "rb") as fh:
                resp = requests.post(
                    f"https://api.telegram.org/bot{token}/sendPhoto",
                    data={"chat_id": chat_id,
                          "caption": text[:1024]},
                    files={"photo": fh},
                    timeout=60,
                )
        else:
            resp = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": text},
                timeout=30,
            )
        if resp.status_code != 200:
            print(f"[automation] send_telegram: HTTP {resp.status_code}: "
                  f"{resp.text[:300]}", file=sys.stderr)
            return False
        return True
    except Exception as exc:  # network failure etc. — never crash the run
        print(f"[automation] send_telegram failed: {exc}", file=sys.stderr)
        return False


# ---------------------------------------------------------------------------
# 2. CHECKPOINT.md updater
# ---------------------------------------------------------------------------

# step_id -> (script filename shown in CHECKPOINT.md, default status token)
_STEP_ROWS = {
    "Utils": "utils/automation.py",
    "N0": "00_access_audit_splits_and_unit_tests.py",
    "N1": "01_pilot_100_clusters.py",
    "N2": "02_stance_and_profile_cache.py",
    "N3": "03_baselines_and_native_eval.py",
    "N4": "04_medhallu_external_eval.py",
    "N5": "05_cluster_crc_cert_and_stats.py",
    "N6": "06_optional_retrieval_and_7b_check.py",
}

_CHECKPOINT_TEMPLATE = """# MedRisk-Verify — Live Execution Checkpoint

- **Repo:** `https://github.com/yeatasim-cse9/medrisk-verify`
- **Proposal Lock:** `proposal/MedRisk_Verify_Final_Proposal.tex` (revised proposal, 7 Dec 2026)
- **Last Updated:** {date}
- **Total Kaggle GPU-Quota-Hours Used:** 0.0 / 40.0 hr
- **Current Stage:** READY FOR N0 (`00_access_audit_splits_and_unit_tests.py`)
- **Next Action Required:** Run N0 on Kaggle CPU (`Save & Run All (Commit)`).

> **Budget note:** the revised proposal (7 Dec 2026, §7, Table 5) caps
> GPU use at **40 quota-hours**. This supersedes the 80-hour figure in
> `MEDRISK_VERIFY_MASTER_PLAYBOOK.md` §4/§5.

## Pipeline Status

| Step | Script | Status | GPU Hrs | Release Asset / Artifact | Key Verified Metric |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Utils | `utils/automation.py` | [ ] PENDING | 0.0 | — | — |
| N0 | `00_access_audit_splits_and_unit_tests.py` | [ ] PENDING | 0.0 | `manifests/n0_manifest.json` | Unit tests: NOT RUN |
| N1 | `01_pilot_100_clusters.py` | [ ] PENDING | 0.0 | `manifests/n1_pilot.json` | Extrapolated hrs: NOT RUN |
| N2 | `02_stance_and_profile_cache.py` | [ ] PENDING | 0.0 | Release `n2-profile-cache` | Dev paired loss: NOT RUN |
| N3 | `03_baselines_and_native_eval.py` | [ ] PENDING | 0.0 | `results/e1_e3_metrics.csv` | X vs S/C F1: NOT RUN |
| N4 | `04_medhallu_external_eval.py` | [ ] PENDING | 0.0 | `results/e4_medhallu.csv` | MedHallu AUPRC: NOT RUN |
| N5 | `05_cluster_crc_cert_and_stats.py` | [ ] PENDING | 0.0 | `results/e2_e5_final.csv` | Retention delta: NOT RUN |
| N6 | `06_optional_retrieval_and_7b_check.py` | [ ] PENDING | 0.0 | `results/n6_stress.csv` | 7B / Retrieval check: NOT RUN |

## Verified Run Log
- *(Scripts automatically append verified logs, dataset checksums, and any gate failures here.)*
"""


def update_checkpoint(step_id: str, status: str, gpu_hrs: float,
                      artifact: str, metric_summary: str,
                      log_line: str, checkpoint_path=None) -> bool:
    """Update CHECKPOINT.md: set one step's row, refresh the timestamp
    and the total GPU-hours (sum of the table rows), and append a
    timestamped log line.

    ``status`` is one of DONE / RUNNING / FAILED / PENDING. Returns True
    on success, False on I/O failure.
    """
    path = Path(checkpoint_path) if checkpoint_path else repo_root() / "CHECKPOINT.md"
    try:
        if path.exists():
            text = path.read_text(encoding="utf-8")
        else:
            text = _CHECKPOINT_TEMPLATE.format(
                date=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"))
        now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        # Last Updated line.
        text = re.sub(r"^- \*\*Last Updated:\*\* .*$",
                      f"- **Last Updated:** {now}",
                      text, count=1, flags=re.MULTILINE)

        # Header stage lines: when a step finishes, advance the
        # "Current Stage" / "Next Action Required" lines so the file
        # never still says READY FOR a step that is DONE. (The N1 run
        # updated only its table row and left the header saying READY
        # FOR N1 / 0.0 GPU hrs — this map covers every step.)
        _NEXT_STAGE = {
            "N0": ("READY FOR N1 (`01_pilot_100_clusters.py`)",
                   "Run N1 on Kaggle T4 (1x GPU) (`Save & Run All (Commit)`)"),
            "N1": ("READY FOR N2 (`02_stance_and_profile_cache.py`)",
                   "Run N2 on Kaggle T4 (1x GPU) (`Save & Run All (Commit)`)"),
            "N2": ("READY FOR N3 (`03_baselines_and_native_eval.py`)",
                   "Run N3 on Kaggle T4 (1x GPU) (`Save & Run All (Commit)`)"),
            "N3": ("READY FOR N4 (`04_medhallu_external_eval.py`)",
                   "Run N4 on Kaggle T4 (1x GPU) (`Save & Run All (Commit)`)"),
            "N4": ("READY FOR N5 (`05_cluster_crc_cert_and_stats.py`)",
                   "Run N5 on Kaggle CPU (`Save & Run All (Commit)`)"),
            "N5": ("READY FOR N6 (`06_optional_retrieval_and_7b_check.py`)",
                   "Run N6 on Kaggle T4 (1x GPU) (`Save & Run All (Commit)`)"),
            "N6": ("ALL STAGES COMPLETE",
                   "Thesis pipeline complete — write up results."),
        }
        if str(status).upper() == "DONE" and step_id in _NEXT_STAGE:
            stage, nxt = _NEXT_STAGE[step_id]
            text = re.sub(
                r"^- \*\*Current Stage:\*\* .*$",
                f"- **Current Stage:** {stage}",
                text, count=1, flags=re.MULTILINE)
            text = re.sub(
                r"^- \*\*Next Action Required:\*\* .*$",
                f"- **Next Action Required:** {nxt}",
                text, count=1, flags=re.MULTILINE)

        # Status table row for this step.
        token = {"DONE": "[x] DONE", "RUNNING": "[~] RUNNING",
                 "FAILED": "[!] FAILED", "PENDING": "[ ] PENDING"}.get(
                     str(status).upper(), f"[ ] {status}")
        script = _STEP_ROWS.get(step_id, "")
        lines = text.splitlines()
        new_lines, replaced = [], False
        for line in lines:
            if line.startswith(f"| {step_id} |") or (
                    step_id in _STEP_ROWS and script
                    and line.startswith("| ") and f"`{script}`" in line):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                # cells: Step | Script | Status | GPU Hrs | Artifact | Metric
                while len(cells) < 6:
                    cells.append("")
                cells[0] = step_id
                cells[1] = f"`{script}`" if script else cells[1]
                cells[2] = token
                # 3 decimals: 0.039 GPU-hours must not round to 0.0
                # (the N1 header stayed "0.0 / 40.0 hr" for that reason).
                cells[3] = f"{float(gpu_hrs):.3f}"
                cells[4] = artifact or cells[4]
                cells[5] = metric_summary or cells[5]
                line = "| " + " | ".join(cells) + " |"
                replaced = True
            new_lines.append(line)
        text = "\n".join(new_lines) + "\n"
        if not replaced:
            print(f"[automation] update_checkpoint: no table row for step "
                  f"'{step_id}'; log appended only.", file=sys.stderr)

        # Total GPU-hours = sum of the table rows.
        total = 0.0
        for line in text.splitlines():
            m = re.match(r"\| (?:Utils|N[0-6]) \| `[^`]+` \| \[[ x~!]\] [A-Z]+ \| "
                         r"([0-9.]+) \|", line)
            if m:
                total += float(m.group(1))
        text = re.sub(
            r"^- \*\*Total Kaggle GPU-Quota-Hours Used:\*\* [0-9.]+ / 40\.0 hr$",
            f"- **Total Kaggle GPU-Quota-Hours Used:** {total:.3f} / 40.0 hr",
            text, count=1, flags=re.MULTILINE)

        # Append timestamped log entry under "## Verified Run Log".
        entry = f"- {now}: [{step_id}] {log_line}"
        if "## Verified Run Log" in text:
            text = text.rstrip("\n") + "\n" + entry + "\n"
        else:
            text = text.rstrip("\n") + "\n\n## Verified Run Log\n" + entry + "\n"

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return True
    except Exception as exc:
        print(f"[automation] update_checkpoint failed: {exc}", file=sys.stderr)
        return False


def test_update_checkpoint() -> bool:
    """Direct test of update_checkpoint (temp CHECKPOINT.md, no repo
    file touched): Utils DONE marks the Utils row [x] DONE, N0 DONE
    marks the N0 row DONE and advances the Current Stage / Next Action
    header lines to N1, N1 DONE advances them to N2, N2 DONE advances
    them to N3, and GPU hours are recorded to 3 decimals (0.039 must
    not round to 0.0). Returns True iff all assertions hold. Used by
    smoke_check()."""
    import tempfile

    ok = True
    try:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "CHECKPOINT.md"
            path.write_text(_CHECKPOINT_TEMPLATE.format(date="2026-12-07"),
                            encoding="utf-8")
            assert update_checkpoint("Utils", "DONE", 0.0,
                                     "utils/automation.py",
                                     "Automation helpers verified",
                                     "Utils DONE test",
                                     checkpoint_path=path)
            text = path.read_text(encoding="utf-8")
            assert "| Utils | `utils/automation.py` | [x] DONE | 0.000 |" in text, \
                "Utils row not marked [x] DONE (3-decimal GPU hours)"
            assert "READY FOR N0" in text, \
                "Utils DONE must not advance the stage header"
            assert update_checkpoint("N0", "DONE", 0.0,
                                     "manifests/n0_manifest.json",
                                     "Unit tests: PASS",
                                     "N0 DONE test",
                                     checkpoint_path=path)
            text = path.read_text(encoding="utf-8")
            assert "| N0 | `00_access_audit_splits_and_unit_tests.py` | [x] DONE | 0.000 |" in text, \
                "N0 row not marked [x] DONE"
            assert "READY FOR N1 (`01_pilot_100_clusters.py`)" in text, \
                "Current Stage not advanced to N1 on N0 DONE"
            assert "Run N1 on Kaggle T4 (1x GPU) (`Save & Run All (Commit)`)" in text, \
                "Next Action not advanced to N1 on N0 DONE"
            assert update_checkpoint("N1", "DONE", 0.039,
                                     "manifests/n1_pilot.json",
                                     "Extrapolated hrs: 0.63 (PASS)",
                                     "N1 DONE test",
                                     checkpoint_path=path)
            text = path.read_text(encoding="utf-8")
            assert "| N1 | `01_pilot_100_clusters.py` | [x] DONE | 0.039 |" in text, \
                "N1 row GPU hours must read 0.039, not 0.0"
            assert "Total Kaggle GPU-Quota-Hours Used:** 0.039 / 40.0 hr" in text, \
                "Total GPU hours must be 0.039, not 0.0"
            assert "READY FOR N2 (`02_stance_and_profile_cache.py`)" in text, \
                "Current Stage not advanced to N2 on N1 DONE"
            assert update_checkpoint("N2", "DONE", 0.5,
                                     "manifests/n2_summary.json",
                                     "Qwen sec/item: 0.500",
                                     "N2 DONE test",
                                     checkpoint_path=path)
            text = path.read_text(encoding="utf-8")
            assert "| N2 | `02_stance_and_profile_cache.py` | [x] DONE | 0.500 |" in text, \
                "N2 row not marked [x] DONE"
            assert "READY FOR N3 (`03_baselines_and_native_eval.py`)" in text, \
                "Current Stage not advanced to N3 on N2 DONE"
            assert "Total Kaggle GPU-Quota-Hours Used:** 0.539 / 40.0 hr" in text, \
                "Total GPU hours must sum rows (0.039 + 0.500 = 0.539)"
    except AssertionError as exc:
        print(f"  update_checkpoint test FAILED: {exc}", file=sys.stderr)
        return False
    except Exception as exc:
        print(f"  update_checkpoint test FAILED: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return False
    print("  update_checkpoint test: Utils/N0/N1/N2 DONE rows + header "
          "advance + 3-decimal GPU hours: PASS")
    return ok


# ---------------------------------------------------------------------------
# 3. Git push (allow-listed paths only; refuses data/raw/ and >50 MB)
# ---------------------------------------------------------------------------

_ALLOWED_PREFIXES = ("manifests/", "results/", "figures/", "scripts/",
                     "utils/", "proposal/")
_ALLOWED_FILES = ("CHECKPOINT.md", "README.md",
                   "MEDRISK_VERIFY_MASTER_PLAYBOOK.md",
                   "DAY_01_TO_03_EXECUTION_GUIDE.md", "KAGGLE_SETUP.md",
                   ".gitignore")
_MAX_PUSH_BYTES = 50 * 1024 * 1024  # 50 MB


def _is_push_allowed(path: Path):
    """Return (allowed, reason). Refuses data/raw/, oversize files, and
    anything outside the allow-list."""
    rel = str(path.as_posix())
    if rel.startswith("data/raw/") or "/data/raw/" in rel:
        return False, "refused: data/raw/ is never pushed (HealthFC CC BY-NC-ND 4.0; HealthContradict no-licence)"
    if not path.exists():
        return False, f"refused: file does not exist: {rel}"
    if path.stat().st_size > _MAX_PUSH_BYTES:
        return False, (f"refused: {rel} is "
                       f"{path.stat().st_size / 1024 / 1024:.1f} MB > 50 MB; "
                       f"use upload_release_asset() instead")
    if rel in _ALLOWED_FILES:
        return True, ""
    if any(rel.startswith(p) for p in _ALLOWED_PREFIXES):
        return True, ""
    return False, f"refused: {rel} is outside the push allow-list"


def git_push_outputs(commit_msg: str, paths, repo_dir=None) -> bool:
    """Commit and push only allow-listed files.

    ``paths``: iterable of paths (relative to the repo root, or absolute).
    Uses GITHUB_TOKEN / GITHUB_REPO for the remote URL; the token is
    never printed. Returns False (no crash) when not in a git repo,
    when secrets are missing, or when any path is refused — in the
    refusal case nothing is staged at all.
    """
    root = Path(repo_dir) if repo_dir else repo_root()
    resolved = []
    for p in paths:
        p = Path(p)
        full = p if p.is_absolute() else root / p
        ok, reason = _is_push_allowed(full.relative_to(root)
                                       if str(full).startswith(str(root))
                                       else full)
        if not ok:
            print(f"[automation] git_push_outputs {reason}", file=sys.stderr)
            return False
        resolved.append(str(full.relative_to(root)))
    if not resolved:
        print("[automation] git_push_outputs: no paths given.", file=sys.stderr)
        return False

    token = get_secret("GITHUB_TOKEN")
    repo = get_secret("GITHUB_REPO") or "yeatasim-cse9/medrisk-verify"
    if not token:
        print("[automation] git_push_outputs: GITHUB_TOKEN missing; skipping.",
              file=sys.stderr)
        return False
    if not (root / ".git").exists():
        print("[automation] git_push_outputs: not a git repo (no .git/); "
              "clone the repo first.", file=sys.stderr)
        return False

    def run(*args, **kwargs):
        return subprocess.run(args, cwd=str(root), capture_output=True,
                              text=True, **kwargs)

    try:
        # Kaggle (and fresh clones) have no git identity configured, so
        # `git commit` fails with "Author identity unknown". Set a local
        # (repo-only, not global) identity before committing. The email
        # is the GitHub noreply address for this account, NOT the user's
        # personal email.
        cfg_name = run("git", "config", "user.name", "yeatasim-cse9")
        cfg_email = run("git", "config", "user.email",
                        "yeatasim-cse9@users.noreply.github.com")
        if cfg_name.returncode != 0 or cfg_email.returncode != 0:
            print("[automation] git config identity failed: "
                  f"{cfg_name.stderr[:200]} {cfg_email.stderr[:200]}",
                  file=sys.stderr)
            return False
        run("git", "add", "--", *resolved)
        staged = run("git", "diff", "--cached", "--name-only")
        if not staged.stdout.strip():
            print("[automation] git_push_outputs: nothing staged; skipping commit.")
            return True
        commit = run("git", "commit", "-m", commit_msg)
        if commit.returncode != 0:
            print(f"[automation] git commit failed: {commit.stderr[:500]}",
                  file=sys.stderr)
            return False
        remote_url = f"https://x-access-token:{token}@github.com/{repo}.git"
        branch = run("git", "rev-parse", "--abbrev-ref", "HEAD")
        branch_name = branch.stdout.strip() or "main"
        push = run("git", "push", remote_url, f"HEAD:{branch_name}")
        if push.returncode != 0:
            print(f"[automation] git push failed: {push.stderr[:500]}",
                  file=sys.stderr)
            return False
        return True
    except Exception as exc:
        print(f"[automation] git_push_outputs failed: {exc}", file=sys.stderr)
        return False


# ---------------------------------------------------------------------------
# 4. GitHub Release asset upload (large files, up to 2 GB)
# ---------------------------------------------------------------------------

def upload_release_asset(tag_name: str, file_path, repo=None) -> bool:
    """Upload a large file (>50 MB, up to 2 GB) to a GitHub Release.

    Creates the release (named after the tag) if it does not exist yet.
    If an asset with the same name already exists on the release, it
    is deleted first (GitHub rejects duplicate asset names with 422),
    so re-runs / resumes overwrite cleanly. Returns True on HTTP 201,
    False otherwise.
    """
    import requests

    path = Path(file_path)
    if not path.exists():
        print(f"[automation] upload_release_asset: not found: {path}",
              file=sys.stderr)
        return False
    if path.stat().st_size > 2 * 1024 * 1024 * 1024:
        print(f"[automation] upload_release_asset: {path} exceeds 2 GB.",
              file=sys.stderr)
        return False
    token = get_secret("GITHUB_TOKEN")
    repo = repo or get_secret("GITHUB_REPO") or "yeatasim-cse9/medrisk-verify"
    if not token:
        print("[automation] upload_release_asset: GITHUB_TOKEN missing.",
              file=sys.stderr)
        return False
    headers = {"Authorization": f"Bearer {token}",
               "Accept": "application/vnd.github+json"}
    api = f"https://api.github.com/repos/{repo}"
    try:
        resp = requests.get(f"{api}/releases/tags/{tag_name}",
                            headers=headers, timeout=30)
        if resp.status_code == 200:
            release = resp.json()
        elif resp.status_code == 404:
            created = requests.post(f"{api}/releases",
                                    headers=headers, timeout=30,
                                    json={"tag_name": tag_name,
                                          "name": tag_name,
                                          "body": f"MedRisk-Verify assets for {tag_name}."})
            if created.status_code not in (200, 201):
                print(f"[automation] release creation failed: "
                      f"{created.status_code} {created.text[:300]}",
                      file=sys.stderr)
                return False
            release = created.json()
        else:
            print(f"[automation] release lookup failed: {resp.status_code} "
                  f"{resp.text[:300]}", file=sys.stderr)
            return False
        upload_url = release["upload_url"].split("{")[0]
        # Delete a same-name asset first: GitHub rejects duplicates
        # with 422, and N2 resumes/re-runs must overwrite cleanly.
        try:
            assets = requests.get(f"{api}/releases/{release['id']}/assets",
                                  headers=headers, timeout=30)
            if assets.status_code == 200:
                for asset in assets.json():
                    if asset.get("name") == path.name:
                        deleted = requests.delete(
                            f"{api}/releases/assets/{asset['id']}",
                            headers=headers, timeout=30)
                        print(f"[automation] deleted existing release "
                              f"asset {path.name} (id {asset['id']}): "
                              f"{deleted.status_code}")
                        break
        except Exception as exc:
            print(f"[automation] existing-asset check failed (continuing): "
                  f"{exc}", file=sys.stderr)
        with open(path, "rb") as fh:
            up = requests.post(
                upload_url,
                params={"name": path.name},
                headers={**headers,
                         "Content-Type": "application/octet-stream"},
                data=fh, timeout=600)
        if up.status_code not in (200, 201):
            print(f"[automation] asset upload failed: {up.status_code} "
                  f"{up.text[:300]}", file=sys.stderr)
            return False
        return True
    except Exception as exc:
        print(f"[automation] upload_release_asset failed: {exc}",
              file=sys.stderr)
        return False


# ---------------------------------------------------------------------------
# Smoke test (safe without secrets: reports, never crashes)
# ---------------------------------------------------------------------------

def smoke_check() -> int:
    print("MedRisk-Verify automation smoke check")
    print(f"repo_root: {repo_root()}")
    for name, present in secrets_status().items():
        print(f"  secret {name}: {'set' if present else 'MISSING (expected outside Kaggle)'}")
    print(f"  checkpoint exists: {(repo_root() / 'CHECKPOINT.md').exists()}")
    print(f"  git repo: {(repo_root() / '.git').exists()}")
    # Refusal rules must hold even with no secrets:
    print(f"  push refusal data/raw/x.csv: {_is_push_allowed(Path('data/raw/x.csv'))}")
    print(f"  push refusal oversize: simulated via allow-list check only")
    print(f"  telegram without secrets returns False (no crash): "
          f"{send_telegram('smoke test — should not send') is False}")
    print("  update_checkpoint direct test:")
    test_update_checkpoint()
    print("smoke check done (no secrets required).")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="MedRisk-Verify automation helpers.")
    parser.add_argument("--smoke", action="store_true",
                        help="Safe smoke check: reports secret presence (not values) and refusal rules.")
    parser.add_argument("--telegram-test", metavar="TEXT",
                        help="Send a Telegram message (requires TG secrets).")
    args = parser.parse_args(argv)
    if args.telegram_test:
        ok = send_telegram(args.telegram_test)
        print(f"telegram sent: {ok}")
        return 0 if ok else 1
    return smoke_check()


if __name__ == "__main__":
    raise SystemExit(main())
