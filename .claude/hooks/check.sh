#!/bin/bash
# Stop hook. ruff, then only the tests that an edit affects. Exit 2 sends the errors
# back to Claude; exit 1 only shows them to the user, so a failure is retried once.
cd "$CLAUDE_PROJECT_DIR" || exit 1
fail=2
[[ $(jq -r .stop_hook_active) == true ]] && fail=1

contents() { git ls-files -co --exclude-standard -- "$@" | tr '\n' '\0' | xargs -0 shasum 2>/dev/null | shasum; }
python=$(contents '*.py' '*.ipynb')
other=$(contents '*.yml' '*.yaml' '*.sh' '*.sbatch' pyproject.toml uv.lock)
passed=$(git rev-parse --git-path claude-check-passed) # what the last pass saw
[[ $(cat "$passed" 2>/dev/null) == "$python$other" ]] && exit 0

tests=(--testmon)
# testmon only tracks Python, so any other change runs everything
[[ $(cat "$passed" 2>/dev/null) == *"$other" ]] || tests=(--testmon-noselect -n 4)

status=0
uv run ruff check -q . >&2 || status=$fail
uv run ruff format --check -q . >&2 || status=$fail
uv run pytest -q --no-cov "${tests[@]}" >&2
code=$?
[[ $code == 0 || $code == 5 ]] || status=$fail # 5 means no test is affected
[[ $status == 0 ]] && echo "$python$other" > "$passed"
exit $status
