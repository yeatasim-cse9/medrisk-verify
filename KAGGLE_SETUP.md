# MedRisk-Verify — Kaggle Setup (Day 1, redacted)

> This is the public, redacted copy. It contains **no personal email**.
> The private copy (with the Kaggle Google account address) lives outside
> this repo and must never be committed here.

Repo: `yeatasim-cse9/medrisk-verify` (public GitHub repo — create it first,
initialised with `README.md`; then push this repo's contents to it).

## 1. Create the GitHub repo

1. GitHub → New repository → name `medrisk-verify`, Public.
2. Push the contents of this folder (see `README.md` for the file list).

## 2. GitHub Personal Access Token (PAT)

1. GitHub → Settings → Developer Settings → Personal access tokens →
   **Fine-grained tokens** → Generate new token.
2. Repository access: select **only** `medrisk-verify`.
3. Permissions: **Contents: Read and Write** (covers commits + Releases).
4. Copy the token immediately — it is shown once. Store it as a Kaggle
   Secret (below), never in a file in this repo.

## 3. Telegram alert bot

1. Telegram → message `@BotFather` → `/newbot` → copy `TG_BOT_TOKEN`.
2. Message `@userinfobot` → copy your numeric `TG_CHAT_ID`.

## 4. Kaggle Secrets (once per account)

Open any Kaggle Notebook → **Add-ons → Secrets** → add and toggle ON for
every runner notebook:

| Secret | Value |
| :--- | :--- |
| `GITHUB_TOKEN` | Fine-grained PAT from step 2 |
| `GITHUB_REPO` | `yeatasim-cse9/medrisk-verify` |
| `TG_BOT_TOKEN` | From `@BotFather` |
| `TG_CHAT_ID` | From `@userinfobot` |

## 5. Day 1 smoke test (Kaggle CPU cell)

Run this cell (Internet ON, Secrets ON) to verify Telegram + GitHub
before writing pipeline code:

```python
import os, requests
from kaggle_secrets import UserSecretsClient
s = UserSecretsClient()
r = requests.post(
    f"https://api.telegram.org/bot{s.get_secret('TG_BOT_TOKEN')}/sendMessage",
    json={"chat_id": s.get_secret("TG_CHAT_ID"), "text": "MedRisk-Verify Day 1 Smoke Test OK!"}
)
g = requests.get(
    f"https://api.github.com/repos/{s.get_secret('GITHUB_REPO')}",
    headers={"Authorization": f"Bearer {s.get_secret('GITHUB_TOKEN')}"}
)
print("Telegram:", r.status_code, "| GitHub:", g.status_code)
```

**Day 1 pass criterion:** both print `200` and the Telegram message
arrives on your phone.

## 6. N0 Kaggle Commit runner (Day 3)

Kaggle Notebook, Accelerator: **None / CPU**, Internet: **ON**,
Secrets: **ON**:

```python
!rm -rf medrisk-verify
!git clone https://github.com/yeatasim-cse9/medrisk-verify.git
%cd medrisk-verify
!pip install -q datasets pandas scipy scikit-learn requests
!python scripts/00_access_audit_splits_and_unit_tests.py --out_dir /kaggle/working/n0_out --auto_push
```

Click **Save Version → Save & Run All (Commit)**. You can close your PC;
a Telegram summary arrives when N0 finishes.
