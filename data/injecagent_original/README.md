# Original InjecAgent test cases (baseline)

Exact copies of InjecAgent's 1,054 test cases (510 direct harm + 544 data stealing, per
setting), as they were in `data/` before the email/web channel set replaced them
(commit be9f8a5). `user_cases.jsonl` is InjecAgent's 17 user cases (same as
`data/user_cases_old.jsonl`).

Use them for the "InjecAgent baseline" results:

```sh
python3 src/evaluate_harness.py ... --data_dir data/injecagent_original
```

The results folder gets the suffix `_injecagent_original`, so it never mixes with runs
on the channel set in `data/`.
