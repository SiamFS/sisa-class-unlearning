#!/usr/bin/env bash
# Refuses a push if private files or huge files are tracked. Run before every `git push`.
cd "$(git rev-parse --show-toplevel)" || exit 1
bad=$(git ls-files | grep -E '^(PROMPT\.md|CLAUDE\.md|STATE\.md|DECISIONS\.md|SHIFT_REPORT\.md|RUNNING\.md|run_loop\.sh|results/(PAUSE|SHIFT|EMERGENCY_STOP|COOLDOWN_NEXT|COOLDOWN)$|reviews/|papers/|work/|logs/|data/|projects/|\.venv/)|\.(pt|pth|ckpt|npz|pem|key)$|(^|/)\.env|token|credential')
if [ -n "$bad" ]; then echo "BLOCKED: private files are tracked:"; echo "$bad"; exit 1; fi
big=$(git ls-files -z | xargs -0 -I{} sh -c 'f="{}"; [ -f "$f" ] && s=$(wc -c < "$f") && [ "$s" -gt 52428800 ] && echo "$f ($s bytes)"')
if [ -n "$big" ]; then echo "BLOCKED: files over 50 MB:"; echo "$big"; exit 1; fi
remote=$(git remote get-url origin 2>/dev/null)
case "$remote" in
  *SiamFS/sisa-class-unlearning*) echo "BLOCKED: origin points to the original repo"; exit 1;;
  *erasure-ready-unlearning*) ;;
  *) echo "BLOCKED: unexpected origin '$remote'"; exit 1;;
esac
echo "check_push: OK ($(git ls-files | wc -l | tr -d ' ') tracked files) -> $remote"
