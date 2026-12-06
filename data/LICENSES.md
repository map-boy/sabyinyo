# Training data sources (Data v1)

| Source | Used for | License |
|---|---|---|
| google-research-datasets/mbpp (full: train, validation, test, prompt) | Python task text + hidden tests | CC-BY-4.0 (attribution: Austin et al., 2021, "Program Synthesis with Large Language Models") |
| nuprl/MultiPL-E mbpp-ts, mbpp-sh | TypeScript and Bash task text + tests (translated from MBPP) | MIT (derived from MBPP, CC-BY-4.0) |
| Qwen/Qwen2.5-Coder-7B-Instruct | generated candidate solutions; only those that pass the hidden tests and break no hard rule are kept | Apache-2.0 |
| Qwen/Qwen2.5-Coder-1.5B + sabyinyo adapters | self-generated, test-verified samples (Phase 4) | Apache-2.0 |

No output of a closed model (Claude/Opus or others) is used as training data
(ROADMAP, "Decision for the owner"). Opus wrote the scripts, rules and tests only.
