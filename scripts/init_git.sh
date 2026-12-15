#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_URL="https://github.com/SaraswatiSystems/llm-training.git"

cd "$ROOT_DIR"

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git init -b main
fi

git config --local user.name "Abhinav Priyadarshi"
git config --local user.email "rajanpan97@gmail.com"

if git remote get-url origin >/dev/null 2>&1; then
    CURRENT_REMOTE="$(git remote get-url origin)"
    if [[ "$CURRENT_REMOTE" != "$REMOTE_URL" ]]; then
        printf 'origin already points to %s\n' "$CURRENT_REMOTE" >&2
        printf 'Expected %s; refusing to change it automatically.\n' "$REMOTE_URL" >&2
        exit 1
    fi
else
    git remote add origin "$REMOTE_URL"
fi

CURRENT_BRANCH="$(git branch --show-current)"
if [[ "$CURRENT_BRANCH" == "master" ]] && ! git show-ref --verify --quiet refs/heads/main; then
    git branch -m main
fi

git add -A
if git diff --cached --quiet; then
    printf 'Git is initialized; there are no new staged changes to commit.\n'
    exit 0
fi

printf 'Review the files to be committed:\n'
git diff --cached --stat
read -r -p 'Create a commit with message "Custom training GPT"? [y/N] ' ANSWER
if [[ "$ANSWER" != "y" && "$ANSWER" != "Y" ]]; then
    printf 'Stopped. Changes remain staged.\n'
    exit 0
fi

git commit -m "Custom training GPT"
