"""Test-time verification (ROADMAP Phase 4 / docs/PROMPTING.md).

Sample n candidates, run each against the examples/tests the request itself
provides, return the first that passes and breaks no hard rule. If none pass,
return None plus the failures, so the caller can escalate (Phase 6 router).

    from inference.verify import best_of_n
    code, report = best_of_n(task, model="Qwen/Qwen2.5-Coder-1.5B", adapter="path", n=8)

`task` uses the eval task shape: {"id", "lang", "prompt", "tests", "context"}.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_rules as br

from eval.execute import extract_code, run_candidate
from inference.batch_generate import generate_many
from inference.prompt import render


def best_of_n(task, *, model, adapter=None, n=8, temperature=0.8):
    rules = br.active_rules(br.load_rules(br.load_index()))
    gens = generate_many([{"key": task["id"], "text": render(task["prompt"])}], model=model,
                         adapter=adapter, n=n, temperature=temperature, greedy=True)
    g = gens[task["id"]]
    failures = []
    for text in [g["greedy"], *g["samples"]]:
        code = extract_code(text)
        hard = [r["id"] for r in br.violations(rules, task["lang"], code) if r["severity"] == "hard"]
        if hard:
            failures.append({"code": code, "error": f"hard rule: {hard}"})
            continue
        ok, err = run_candidate(task, code)
        if ok:
            return code, {"tried": len(failures) + 1, "failures": failures}
        failures.append({"code": code, "error": err})
    return None, {"tried": len(failures), "failures": failures}
