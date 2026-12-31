#!/bin/bash
# Runs the quick checks when Claude finishes a turn.
# Exit 0 lets Claude stop. Exit 2 sends it back with the error.

input=$(cat)
cd "$CLAUDE_PROJECT_DIR" || exit 1

# Windows can have a "python3" that only opens the Microsoft Store, so test each one
for candidate in python3 python py; do
  if "$candidate" -c "" >/dev/null 2>&1; then
    python=$candidate
    break
  fi
done
if [ -z "$python" ]; then
  echo '{"systemMessage": "Checks skipped: Python was not found."}'
  exit 0
fi

output=$("$python" scripts/check.py 2>&1) && exit 0

# Claude was already sent back once this turn, so stop here and tell the person
if printf '%s' "$input" | grep -Eq '"stop_hook_active": *true'; then
  echo '{"systemMessage": "scripts/check.py is still failing. Run it to see why."}'
  exit 0
fi

echo "$output" >&2
echo "Checks failed"
exit 2
