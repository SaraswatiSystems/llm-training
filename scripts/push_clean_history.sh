#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_URL="https://github.com/SaraswatiSystems/llm-training.git"

cd "$ROOT_DIR"
git rev-parse --is-inside-work-tree >/dev/null 2>&1 || {
    printf 'Run scripts/init_git.sh first.\n' >&2
    exit 1
}

CURRENT_REMOTE="$(git remote get-url origin 2>/dev/null || true)"
if [[ "$CURRENT_REMOTE" != "$REMOTE_URL" ]]; then
    printf 'origin must point to %s (currently: %s)\n' "$REMOTE_URL" "$CURRENT_REMOTE" >&2
    exit 1
fi

if ! git rev-parse --verify HEAD >/dev/null 2>&1; then
    printf 'Create the initial commit with scripts/init_git.sh first.\n' >&2
    exit 1
fi

if [[ -n "$(git status --porcelain)" ]]; then
    printf 'Commit or discard local changes before pushing.\n' >&2
    exit 1
fi

printf 'Fetching origin/main so the lease check protects newer remote work...\n'
git fetch origin main --tags

printf '\nThis replaces origin/main history and retargets the v1.0.0 tag.\n'
printf 'Type REPLACE to continue: '
read -r ANSWER
if [[ "$ANSWER" != "REPLACE" ]]; then
    printf 'Stopped; no remote changes made.\n'
    exit 0
fi

git push --force-with-lease origin HEAD:refs/heads/main
git tag -f -a v1.0.0 -m "Release 1.0.0" HEAD
git push --force origin refs/tags/v1.0.0

printf 'Updated origin/main and origin/v1.0.0.\n'
