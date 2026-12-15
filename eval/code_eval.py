"""Execution-based eval on the Phase 1 task suite (eval/tasks/{dev,test}.jsonl).

    python -m eval.code_eval --split dev --model Qwen/Qwen2.5-Coder-1.5B \
        [--adapter path/to/lora] [--n 5] --out results/baseline_dev.json

Reports, per language and overall:
  pass@1 (greedy), pass@1 (mean over n samples), pass@n (any sample passes),
  best-of-n@1 (pick the first sample that passes the examples visible in the
  prompt, then score it on the hidden tests -- test-time verification),
  Python parse rate and hard/soft rule violations from rules/_compiled.
"""

import argparse
import ast
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_rules as br

from eval.execute import extract_code, run_candidate
from inference.prompt import render

LANGS = ("python", "typescript", "bash")


def load_tasks(split, langs=LANGS, limit=None):
    path = ROOT / "eval" / "tasks" / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["lang"] in langs]
    if limit:
        per = defaultdict(list)
        for r in rows:
            per[r["lang"]].append(r)
        rows = [r for lang in langs for r in per[lang][:limit]]
    return rows


# ---- visible examples (the >>> lines in the prompt), for best-of-n ---------

def visible_tests(task):
    """Turn the prompt's own examples into a test program (no hidden tests)."""
    lines = task["prompt"].split("\n")
    pairs = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith(">>>") and i + 1 < len(lines):
            call, want = s[3:].strip(), lines[i + 1].strip()
            if want and not want.startswith(">>>"):
                pairs.append((call, want))
    if not pairs:
        return None
    lang = task["lang"]
    if lang == "python":
        body = "\n".join(f"assert ({c}) == ({w})" for c, w in pairs)
        return {**task, "tests": body + "\n"}
    if lang == "typescript":
        body = "\n".join(f"assert.deepEqual({c}, {w});" for c, w in pairs)
        return {**task, "tests": "declare var require: any;\nconst assert = require('node:assert');\n" + body + "\n"}
    if lang == "bash":
        out = ["set -e"]
        for c, w in pairs:
            m = re.match(r"^\$\((.*)\)$", c)
            if not m:
                continue
            out.append(f"[[ \"$({m.group(1)})\" = {w} ]]")
        return {**task, "tests": "\n".join(out) + "\n"} if len(out) > 1 else None
    return None


def check_rules(rules, lang, code):
    v = br.violations(rules, lang, code)
    return [r["id"] for r in v if r["severity"] == "hard"], [r["id"] for r in v if r["severity"] != "hard"]


def parses(code):
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def score(tasks, gens, rules, workers=8):
    """Execute every output and attach results to per-task records."""
    jobs = []
    for t in tasks:
        g = gens[t["id"]]
        outs = ([("greedy", g["greedy"])] if g["greedy"] is not None else []) + \
            [(f"s{i}", s) for i, s in enumerate(g["samples"])]
        vt = visible_tests(t)
        for name, text in outs:
            jobs.append((t, vt, name, text))

    def run(job):
        t, vt, name, text = job
        code = extract_code(text)
        passed, err = run_candidate(t, code)
        vis = run_candidate(vt, code)[0] if (vt and name != "greedy") else None
        hard, soft = check_rules(rules, t["lang"], code)
        return t["id"], name, {"text": text, "pass": passed, "visible_pass": vis,
                               "err": "" if passed else err[-300:], "hard": hard, "soft": soft,
                               "parses": parses(code) if t["lang"] == "python" else None}

    recs = defaultdict(dict)
    with ThreadPoolExecutor(workers) as ex:
        for tid, name, r in ex.map(run, jobs):
            recs[tid][name] = r
    return recs


def summarize(tasks, recs):
    by = defaultdict(lambda: defaultdict(list))
    for t in tasks:
        r = recs[t["id"]]
        samples = [v for k, v in r.items() if k != "greedy"]
        row = by[t["lang"]]
        if "greedy" in r:
            row["greedy"].append(r["greedy"]["pass"])
            if t["lang"] == "python":
                row["parse"].append(r["greedy"]["parses"])
            row["hard_greedy"].append(len(r["greedy"]["hard"]))
            row["soft_greedy"].append(len(r["greedy"]["soft"]))
        if samples:
            row["sample_mean"].append(sum(s["pass"] for s in samples) / len(samples))
            row["any"].append(any(s["pass"] for s in samples))
            pick = next((s for s in samples if s["visible_pass"]), None)
            if pick is None and "greedy" in r:
                pick = r["greedy"]
            pick = pick or samples[0]
            row["best_of_n"].append(pick["pass"])
            row["hard_samples"].append(sum(len(s["hard"]) for s in samples))

    def agg(rows):
        def mean(k):
            vals = [x for row in rows for x in row.get(k, [])]
            return round(sum(vals) / len(vals), 4) if vals else None

        def total(k):
            return sum(x for row in rows for x in row.get(k, []))

        return {"tasks": sum(len(row.get("greedy", row.get("any", []))) for row in rows),
                "pass@1_greedy": mean("greedy"), "pass@1_sampled": mean("sample_mean"),
                "pass@n": mean("any"), "best_of_n@1": mean("best_of_n"),
                "python_parse_rate": mean("parse"),
                "hard_violations_greedy": total("hard_greedy"),
                "hard_violations_samples": total("hard_samples"),
                "soft_violations_greedy": total("soft_greedy")}

    out = {lang: agg([by[lang]]) for lang in LANGS if lang in by}
    out["all"] = agg([by[lang] for lang in by])
    return out


def print_table(summary, title):
    cols = ["tasks", "pass@1_greedy", "pass@1_sampled", "pass@n", "best_of_n@1",
            "python_parse_rate", "hard_violations_greedy", "hard_violations_samples",
            "soft_violations_greedy"]
    print(f"\n== {title}")
    print("| lang | " + " | ".join(cols) + " |")
    print("|" + "---|" * (len(cols) + 1))
    for lang, row in summary.items():
        print(f"| {lang} | " + " | ".join(str(row[c]) for c in cols) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-seqs", type=int, default=48)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="tasks per language")
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--bake-system", action="store_true",
                    help="prepend rules/_compiled/system_prompt.txt (only if trained that way)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default=None)
    a = ap.parse_args()

    rules = br.active_rules(br.load_rules(br.load_index()))
    tasks = load_tasks(a.split, tuple(a.langs.split(",")), a.limit)
    system = ""
    if a.bake_system:
        system = (ROOT / "rules" / "_compiled" / "system_prompt.txt").read_text(encoding="utf-8").strip() + "\n\n"
    items = [{"key": t["id"], "text": render(system + t["prompt"])} for t in tasks]

    from inference.batch_generate import generate_many
    t0 = time.time()
    gens = generate_many(items, model=a.model, adapter=a.adapter, n=a.n,
                         temperature=a.temperature, max_new_tokens=a.max_new_tokens,
                         batch_seqs=a.batch_seqs, load_in_4bit=a.load_in_4bit)
    t1 = time.time()
    recs = score(tasks, gens, rules)
    summary = summarize(tasks, recs)
    title = a.title or f"{a.model} adapter={a.adapter} split={a.split} n={a.n}"
    print_table(summary, title)
    print(f"[time] generation {t1 - t0:.0f}s, execution {time.time() - t1:.0f}s")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    Path(a.out).write_text(json.dumps({"title": title, "args": vars(a), "summary": summary,
                                       "records": recs}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
