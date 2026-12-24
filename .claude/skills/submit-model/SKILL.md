---
name: submit-model
description: Submit a benchmarked model to ScoringBench with the GitHub CLI as two linked pull requests, the wrapper on ScoringBench and the results on ScoringBenchOutput, without bumping the output submodule. Use after run-model, or whenever the user asks to submit, publish, contribute or open a PR for a new model or its results.
argument-hint: <model_name>
user-invocable: true
---

# Submit a model to ScoringBench

A submission is two pull requests, both against `master`:

| PR | Repository | Contents |
|---|---|---|
| Wrapper | `jonaslandsgesell/ScoringBench` | wrapper, registration, dependency, tests |
| Results | `jonaslandsgesell/ScoringBenchOutput` (the `output` submodule) | `<model_name>.parquet` and the regenerated `cd_data_*.json` |

**Never commit the `output` submodule pointer in the wrapper PR.** Maintainers bump it after both
PRs are merged. This keeps code review separate from results, and avoids conflicts between open
submissions. After a run, `git status` shows `output` as modified. That is expected; leave it
unstaged. Do not use `git add -A`, `git add .` or `git commit -a` in ScoringBench.

**Never commit `raw/` folders.** The `.gitignore` of the output repository excludes them. Respect it:
do not use `git add -f`. Only the aggregated parquet and the ranking JSONs belong in the results PR.

**Never commit `.sbatch` files that were changed for the user's own cluster**, or other settings of
their environment.

Start only when `run-model` reports all datasets with 5 good folds each, and
`autorank_leaderboard.py` has run. Results are never committed without the ranking.

**Never submit without the user's explicit permission.** Forking, pushing and opening or editing a PR
are public. Prepare both branches and both descriptions locally, show them to the user, and ask. A
request to run this skill, or an earlier permission for another submission, is not permission. If the
answer is missing or unclear, do not submit. If the content changes after the permission, ask again.

Use the GitHub CLI (`gh`) for all GitHub steps.

```bash
MODEL=<model_name>
BRANCH=add-<model-name>
RESULTS=output_univariate_scoringbench_d1_n3000
```

## 1. Check access

```bash
gh auth status
git lfs version && git lfs install
git submodule update --init     # checks out output; run it before you create the results branch
gh repo view jonaslandsgesell/ScoringBench --json viewerPermission -q .viewerPermission
gh repo view jonaslandsgesell/ScoringBenchOutput --json viewerPermission -q .viewerPermission
```

Git LFS is required: without it, the ranking reads pointer files, and the commit stores the parquet
as a plain file. If it is missing, ask the user to install it.

If `gh` is not logged in, ask the user to run `gh auth login`.

With `WRITE`, `MAINTAIN` or `ADMIN`, push to `origin`: set `REMOTE=origin` and `HEAD_REF=$BRANCH`.
Otherwise push to forks: set `REMOTE=fork` and `HEAD_REF=<github-login>:$BRANCH`. The forks are
created in step 5, after the user confirms.

## 2. Prepare the wrapper branch

```bash
git fetch origin
git switch -c "$BRANCH" origin/master     # or, on an existing branch: git rebase origin/master
git add <each wrapper, registration, requirements and test file by name>
git commit -m "Add <Model> ($MODEL)"
git diff --stat origin/master...HEAD
```

The diff must contain only this model's files, and must **not** list `output` or any
`.sbatch` file. If an earlier commit
bumped it, restore the pointer and commit that:

```bash
git restore --source=origin/master --staged -- output
```

Run `python -m pytest tests/univariate/wrapper tests/univariate/test_categorical_support.py`.

## 3. Prepare the results branch

The submodule is normally on a detached commit, and other models may have been merged since the run.
Branch from the current `master`, then rank again against the current pool:

```bash
git -C output fetch origin
git -C output status --short
git -C output restore "$RESULTS/figures/leaderboard"   # drops only the JSONs, which are regenerated below
git -C output switch -c "$BRANCH" origin/master
git -C output lfs pull
python autorank_leaderboard.py --output_dir "output/$RESULTS"

git -C output add "$RESULTS/$MODEL.parquet" "$RESULTS"/figures/leaderboard/cd_data_*.json
git -C output diff --cached --name-status      # must not list any raw/ path
git -C output lfs status
git -C output commit -m "Add $MODEL results"
```

Expect one added parquet and modified JSON files. If another model's parquet is modified, stop and
find out why. If autorank failed or wrote no JSON files, do not commit. All files must be Git LFS
objects.

## 4. Write the descriptions

Write each body to a file outside the repository. Take every number from the files, never from
memory. Read the ranks from the regenerated JSONs:

```bash
python - "output/$RESULTS/figures/leaderboard" "$MODEL" <<'PY'
import json, sys
for metric in ["crps", "rmse", "mae", "interval_score_90", "cde_loss", "train_time", "predict_time"]:
    models = json.load(open(f"{sys.argv[1]}/cd_data_{metric}.json"))["autorank"]["models"]
    row = next((m for m in models if m["name"] == sys.argv[2]), None)
    print(f"| `{metric}` | {row['rank']} of {len(models)} | {row['meanrank']:.3f} |" if row
          else f"| `{metric}` | not ranked | |")
PY
```

**Wrapper PR**, title `Add <Model> (<model_name>)`:
- what the model is, with links to code, weights and paper, the pinned versions and the licenses,
- how the wrapper gets the predictive distribution from the model,
- the run: hardware, package versions, wrapper commit, datasets and folds, failed folds,
- the rank table,
- the exact commands to reproduce the run,
- known problems, such as unstable folds, gated weights or dependency conflicts,
- a link to the results PR.

**Results PR**, title `Add <model_name> results`:
- the added parquet with its coverage, and that the leaderboard JSONs were regenerated,
- that no other model's parquet changed,
- the hardware,
- a link to the wrapper PR.

## 5. Confirm, push and open

Show the user both diff stats, both titles and bodies, and the push targets. Then ask explicitly, for
example: "May I push these two branches and open the two public pull requests?" Stop here until the
user says yes.

Only if step 1 chose forks:

```bash
gh repo fork --remote --remote-name fork
(cd output && gh repo fork --remote --remote-name fork)
```

Open the wrapper PR first, then the results PR, then link the results PR from the wrapper PR:

```bash
git push -u "$REMOTE" "$BRANCH"
git -C output push -u "$REMOTE" "$BRANCH"

gh pr create -R jonaslandsgesell/ScoringBench --base master --head "$HEAD_REF" \
    --title "Add <Model> ($MODEL)" --body-file <wrapper body file>
# put the wrapper PR URL into the results body
gh pr create -R jonaslandsgesell/ScoringBenchOutput --base master --head "$HEAD_REF" \
    --title "Add $MODEL results" --body-file <results body file>
# put the results PR URL into the wrapper body
gh pr edit <wrapper PR number> -R jonaslandsgesell/ScoringBench --body-file <wrapper body file>
```

## 6. Verify and report

```bash
gh pr view <wrapper PR number> -R jonaslandsgesell/ScoringBench --json url,files -q '.url, .files[].path'
gh pr view <results PR number> -R jonaslandsgesell/ScoringBenchOutput --json url,files -q '.url, .files[].path'
```

Confirm that the wrapper PR does not list `output` and that both links work. Give the user both URLs.
Tell them that the maintainers review both PRs, merge them and then bump the submodule. Do not merge
the PRs or bump the submodule.

## If the remote changed in the meantime

Prefer a rebase to a merge, so the PRs contain only this model's commits. After a rebase of a branch
that is already pushed, use `git push --force-with-lease`, and only on the submission branch.

**ScoringBench**: `git pull --rebase origin master` on the wrapper branch. Registration files can
conflict when another model was added; keep both entries. Then run the tests again.

**ScoringBenchOutput**: do not resolve conflicts in the `cd_data_*.json` files by hand. They are
computed from all parquets. Take the remote state, put the new parquet back, and rank again:

```bash
TMP=$(mktemp -d)
cp "output/$RESULTS/$MODEL.parquet" "$TMP/"
git -C output fetch origin
git -C output status --short                           # only this submission's files may be listed
git -C output restore "$RESULTS/figures/leaderboard"
git -C output switch -C "$BRANCH" origin/master        # replaces the local submission branch
git -C output lfs pull
cp "$TMP/$MODEL.parquet" "output/$RESULTS/"
python autorank_leaderboard.py --output_dir "output/$RESULTS"
```

Then stage, check and commit as in step 3. Ask the user for permission again, then push with
`--force-with-lease`. The ranks have
changed, so update the rank table and the number of models in both PR descriptions.
