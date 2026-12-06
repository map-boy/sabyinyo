# Eval task sources

| File | Source | License |
|---|---|---|
| sources/humaneval-py.jsonl | openai/openai_humaneval (HF) | MIT |
| sources/humaneval-ts.jsonl | nuprl/MultiPL-E, config humaneval-ts | MIT |
| sources/humaneval-sh.jsonl | nuprl/MultiPL-E, config humaneval-sh | MIT |

`build_tasks.py` rewrites each prompt into the prompt contract and splits by
problem number: dev 240 / test 241 (locked). These tasks are never training data;
`data/scripts/build_data_v1.py tasks` drops any training task that shares an
entry-point name or an 8-word sequence with them.
