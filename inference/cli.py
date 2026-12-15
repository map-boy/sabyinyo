"""Use the model: one request in the prompt contract, best-of-n checked against your examples.

    python -m inference.cli --lang python \
        --task "Return the n-th Fibonacci number (fib(0) = 0)." \
        --signature "def fib(n: int) -> int" \
        --example "fib(10) == 55" --example "fib(1) == 1"

    # base + adapter (defaults: Qwen/Qwen2.5-Coder-1.5B + artifacts/sft_v2)
    python -m inference.cli --adapter artifacts/sft_v1 --lang bash --task "..." --signature "f()" \
        --example '[[ "$(f 3)" = 6 ]]'

Examples are executable checks in the target language (a Python expression that
must be truthy, a TypeScript expression that must be true, a Bash test command).
With examples, up to --n candidates are sampled and the first that passes all of
them (and breaks no hard rule) is printed; without examples the greedy answer is
printed. Exit code 0 = verified (or no examples given), 2 = nothing passed:
escalate (ROADMAP Phase 6).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_rules as br

from eval.execute import extract_code, run_candidate
from inference.batch_generate import generate_many
from inference.prompt import build_prompt, render


def checks_program(lang, examples):
    if lang == "python":
        return "\n".join(f"assert ({e})" for e in examples) + "\n"
    if lang == "typescript":
        return ("declare var require: any;\nconst assert = require('node:assert');\n"
                + "\n".join(f"assert.ok({e});" for e in examples) + "\n")
    return "set -e\n" + "\n".join(examples) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["python", "typescript", "bash"])
    ap.add_argument("--task", required=True)
    ap.add_argument("--signature", default="")
    ap.add_argument("--constraints", default=None)
    ap.add_argument("--example", action="append", default=[],
                    help="executable check, repeatable")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B")
    ap.add_argument("--adapter", default=str(ROOT / "artifacts" / "sft_v2"))
    ap.add_argument("--load-in-4bit", action="store_true", help="for the 7B base")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    a = ap.parse_args()

    prompt = build_prompt(a.lang, a.task, signature=a.signature, constraints=a.constraints,
                          examples="\n".join(a.example))
    adapter = a.adapter if a.adapter and Path(a.adapter).exists() else None
    if a.adapter and not adapter:
        print(f"[warn] adapter {a.adapter} not found; using the base model", file=sys.stderr)
    n = a.n if a.example else 0
    g = generate_many([{"key": "q", "text": render(prompt)}], model=a.model, adapter=adapter,
                      n=n, temperature=a.temperature, greedy=True,
                      load_in_4bit=a.load_in_4bit)["q"]
    rules = br.active_rules(br.load_rules(br.load_index()))
    task = {"lang": a.lang, "context": "", "tests": checks_program(a.lang, a.example)}
    tried = 0
    for text in [g["greedy"], *g["samples"]]:
        code = extract_code(text).strip()
        tried += 1
        hard = [r["id"] for r in br.violations(rules, a.lang, code) if r["severity"] == "hard"]
        if hard:
            continue
        if not a.example:
            print(code)
            return 0
        ok, _ = run_candidate(task, code)
        if ok:
            print(code)
            print(f"[verified] candidate {tried} of {1 + len(g['samples'])} passed all examples",
                  file=sys.stderr)
            return 0
    print(extract_code(g["greedy"]).strip())
    print(f"[unverified] none of {tried} candidates passed the examples: escalate", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
