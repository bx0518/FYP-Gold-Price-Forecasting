# Gold price forecasting (final year project)

## Checks

- `python scripts/check.py` is quick and needs no packages. A hook also runs it whenever Claude finishes a turn.
- `python scripts/check.py --full` also runs the dashboard with made-up prices. It needs the packages in `requirements.txt`. Run it after changing `dashboard.py`, `requirements.txt`, a model or a scaler.
- If a check looks wrong, say so instead of editing the check to make it pass, because the pull request relies on it.

## Model work

- Always report the score of the simple guess (the next price equals the latest close) next to any model score. On the 926 test days its RMSE is $17.85 for the next Close and $9.43 for the next Open, and no model here has beaten it yet, so a model score alone looks better than it is.
- Say whether a score is for the next Open or the next Close. The original notebooks trained on Open while their text said Close, so older numbers are easy to mix up.
- Fit scalers on the training rows only. Fitting one on the test rows leaks future prices, which made the original scores look better.
- Do not call one model better than another from a single run. The same setup has scored from about $28 to $88 with different random seeds.
- Keep the CSV files in `ModelTraining/` as they are. Yahoo can revise its data, so downloading them again would make the published results impossible to reproduce.
- Every number in the README or the report must come from a run that someone can repeat. This is assessed academic work.

## Dashboard

- Yahoo can return 0 for today's gold Open, High and Low while the day is unfinished. Leave those rows out, because one of them once moved the forecast from about $3,593 to $875.

## Git

- Do not add Claude credits to commits or pull requests: no `Co-Authored-By`, `Claude-Session` or "Generated with Claude Code" lines. The owner asked for this.
- Commit under the owner's git identity, the one used by the earlier commits on `main`.
- Work on a branch and open a pull request. The owner merges it.
