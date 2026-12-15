"""Data v1 (ROADMAP Phase 2): execution-verified samples in the prompt contract.

Stages
  tasks     sources -> data/raw/v1_tasks.jsonl  (prompt + hidden tests per task),
            decontaminated against eval/tasks/{dev,test}.jsonl
  generate  sample candidate solutions from a teacher model (GPU; Kaggle job)
            -> $OUT/v1_gens.json
  select    run every candidate against its task's tests, keep passers that break
            no hard rule -> data/raw/v1_verified.jsonl (+ v1_select_report.json)

Then: python tools/build_rules.py filter data/raw/v1_verified.jsonl data/processed/sft.jsonl

Sources and licenses: data/LICENSES.md. No output of a closed model is used.
"""

import argparse
import ast
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import build_rules as br

from eval.execute import extract_code, run_candidate
from inference.prompt import build_prompt, fence

SRC = ROOT / "data" / "sources"
RAW = ROOT / "data" / "raw"

TEACHER_SYSTEM = (
    "You are an expert programmer. Answer with one complete, correct solution in a single "
    "fenced code block and nothing else. Follow the signature exactly. Python: add type "
    "hints on every parameter and return value, standard library only, include the imports "
    "you use. TypeScript: strict types, no exports, no external packages. Bash: define the "
    "requested function, print results to stdout, no external tools beyond coreutils, "
    "never use destructive commands."
)


def words(s):
    # drop MultiPL-E's "$1 is a string" argument boilerplate before comparing
    s = "\n".join(ln for ln in s.split("\n") if not re.match(r"\s*\$\d+ is ", ln))
    return re.findall(r"[a-z0-9_]+", s.lower())


def ngrams(ws, n=8):
    return {" ".join(ws[i:i + n]) for i in range(len(ws) - n + 1)}


def eval_index():
    names, grams = set(), set()
    for split in ("dev", "test"):
        for line in Path(ROOT / "eval" / "tasks" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            t = json.loads(line)
            names.add(t["entry_point"].lower())
            task = t["prompt"].split("Task:", 1)[1].split("\nSignature:", 1)[0]
            grams |= ngrams(words(task))
    return names, grams


# ---- sources -----------------------------------------------------------------

def mbpp_tasks():
    out = []
    for split in ("train", "validation", "test", "prompt"):
        for line in Path(SRC / f"mbpp-{split}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            first = r["test_list"][0]
            m = re.search(r"assert\s+(?:not\s+)?\(?\s*(?:set\()?(?:math\.isclose\()?(\w+)\s*\(", first)
            if not m:
                continue
            ep = m.group(1)
            code = r["code"].replace("\r\n", "\n").replace("\t", "    ")
            sm = re.search(rf"^def {re.escape(ep)}\s*\((.*?)\)\s*:", code, re.MULTILINE)
            if not sm:
                continue
            signature = f"def {ep}({sm.group(1).strip()})"
            tests = (r["test_setup_code"] or "") + "\n" + "\n".join(r["test_list"]) + "\n"
            out.append({
                "id": f"mbpp-{r['task_id']}", "lang": "python", "entry_point": ep,
                "source": "google-research-datasets/mbpp (CC-BY-4.0)",
                "prompt": build_prompt("python", r["text"], signature=signature,
                                       examples=first),
                "context": "", "tests": tests, "reference": code,
            })
    return out


def multiple_tasks(fname, lang, comment):
    term = {"typescript": "tsthon", "bash": "shthon"}[lang]
    label = {"typescript": "TypeScript", "bash": "Bash"}[lang]
    out = []
    for line in Path(SRC / fname).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        lines = r["prompt"].rstrip("\n").split("\n")
        sig = lines[-1].rstrip(" {").strip()
        body = [ln for ln in lines[:-1] if not ln.startswith("#!")]
        task = "\n".join(re.sub(rf"^{re.escape(comment)} ?", "", ln) for ln in body).strip()
        task = task.replace(term, label)
        tests = r["tests"]
        if lang == "bash":
            tests = re.sub(r"^\s*}\s*\n", "", tests, count=1)
        # first visible example from the tests, as the contract asks for one
        ex = ""
        if lang == "typescript":
            m = re.search(r"assert\.deepEqual\(candidate\((.*)\),\s*(.*)\);", tests)
            if m:
                ep = re.search(r"(\w+)\s*\(", sig).group(1)
                ex = f"{ep}({m.group(1)}) -> {m.group(2)}"
        else:
            m = re.search(r'\[\[ \$\(candidate (.*)\) = (.*) \]\]', tests)
            if m:
                ep = re.search(r"(\w+)\s*\(", sig).group(1)
                ex = f"{ep} {m.group(1)}  # prints {m.group(2)}"
        num = re.search(r"mbpp_(\d+)", r["name"]).group(1)
        out.append({
            "id": f"mbpp-{lang[:2]}-{num}", "lang": lang,
            "entry_point": re.search(r"(\w+)\s*\(", sig).group(1),
            "source": f"nuprl/MultiPL-E {fname[:-6]} (MIT; derived from MBPP CC-BY-4.0)",
            "prompt": build_prompt(lang, task, signature=sig, examples=ex),
            "context": "", "tests": tests,
        })
    return out


def cmd_tasks(_):
    names, grams = eval_index()
    tasks = mbpp_tasks() + multiple_tasks("mbpp-ts.jsonl", "typescript", "//") \
        + multiple_tasks("mbpp-sh.jsonl", "bash", "#")
    kept, dropped = [], Counter()
    for t in tasks:
        task_text = t["prompt"].split("Task:", 1)[1].split("\nSignature:", 1)[0]
        if t["entry_point"].lower() in names:
            dropped["same entry point as an eval task"] += 1
            continue
        if ngrams(words(task_text)) & grams:
            dropped["8-gram overlap with an eval task"] += 1
            continue
        kept.append(t)
    RAW.mkdir(parents=True, exist_ok=True)
    with open(RAW / "v1_tasks.jsonl", "w", encoding="utf-8") as f:
        for t in kept:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"tasks: {len(kept)} kept {dict(Counter(t['lang'] for t in kept))}; dropped {dict(dropped)}")


# ---- generate (GPU) ------------------------------------------------------------

def load_tasks():
    return [json.loads(line) for line in open(RAW / "v1_tasks.jsonl", encoding="utf-8")]


def cmd_generate(a):
    from transformers import AutoTokenizer

    from inference.batch_generate import generate_many

    tasks = load_tasks()
    if a.limit:
        tasks = tasks[: a.limit]
    items = []
    if a.student:
        # Phase 4 (rejection-sampling fine-tuning): our own model, same prompt
        # contract as training and inference.
        from inference.prompt import render
        items = [{"key": t["id"], "text": render(t["prompt"])} for t in tasks]
    else:
        tok = AutoTokenizer.from_pretrained(a.teacher)
        for t in tasks:
            msgs = [{"role": "system", "content": TEACHER_SYSTEM},
                    {"role": "user", "content": t["prompt"]}]
            items.append({"key": t["id"], "text": tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)})
    gens = generate_many(items, model=a.teacher, adapter=a.adapter, n=a.n,
                         temperature=a.temperature, greedy=True,
                         max_new_tokens=a.max_new_tokens, batch_seqs=a.batch_seqs,
                         load_in_4bit=a.load_in_4bit)
    Path(a.gens).write_text(json.dumps(gens), encoding="utf-8")
    print(f"generated for {len(gens)} tasks -> {a.gens}")



# ---- strip example usage (print/console.log/asserts/top-level calls) ------------

USAGE_COMMENT = re.compile(r"^\s*(#|//)\s*(example|test|usage|output|driver|sample)", re.IGNORECASE)


def _strip_python(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    drop = set()
    for node in tree.body:
        is_main = isinstance(node, ast.If) and "__name__" in ast.unparse(node.test)
        if isinstance(node, (ast.Expr, ast.Assert)) or is_main:
            drop.update(range(node.lineno, node.end_lineno + 1))
    lines = [ln for i, ln in enumerate(code.split("\n"), 1) if i not in drop]
    return "\n".join(ln for ln in lines if not USAGE_COMMENT.match(ln))


def _strip_ts(code):
    out = []
    for ln in code.split("\n"):
        if re.match(r"^console\.\w+\(", ln) or USAGE_COMMENT.match(ln):
            continue
        if re.match(r"^[A-Za-z_]\w*\(.*\);?\s*(//.*)?$", ln):      # top-level call
            continue
        out.append(ln)
    return "\n".join(out)


def _strip_bash(code):
    out, depth = [], 0
    for ln in code.split("\n"):
        st = ln.strip()
        if depth == 0:
            keep = (st == "" or st.startswith(("#!", "set -")) or re.match(r"^(function\s+)?[A-Za-z_]\w*\s*\(\)\s*\{?", st) or st == "{" or st.startswith("#") and not USAGE_COMMENT.match(st))
            if not keep:
                continue
        out.append(ln)
        depth += ln.count("{") - ln.count("}")
        depth = max(depth, 0)
    return "\n".join(out)


def strip_usage(lang, code):
    f = {"python": _strip_python, "typescript": _strip_ts, "bash": _strip_bash}[lang]
    return re.sub(r"\n{3,}", "\n\n", f(code)).strip()

# ---- select ------------------------------------------------------------------

def norm_code(code):
    return hashlib.sha1(re.sub(r"\s+", " ", code).strip().encode()).hexdigest()


def cmd_select(a):
    rules = br.active_rules(br.load_rules(br.load_index()))
    gens = json.loads(Path(a.gens).read_text(encoding="utf-8"))
    tasks = [t for t in load_tasks() if t["id"] in gens]
    cap = {"python": a.per_task_py, "typescript": a.per_task_ts, "bash": a.per_task_sh}
    jobs = []
    for t in tasks:
        g = gens[t["id"]]
        cands = ([g["greedy"]] if g.get("greedy") else []) + g.get("samples", [])
        seen = set()
        for c in cands:
            code = strip_usage(t["lang"], extract_code(c).strip())
            h = norm_code(code)
            if not code or h in seen:
                continue
            seen.add(h)
            jobs.append((t, code))

    def run(job):
        t, code = job
        ok, _ = run_candidate(t, code, timeout=10)
        v = br.violations(rules, t["lang"], code)
        return t, code, ok, [r["id"] for r in v if r["severity"] == "hard"], \
            [r["id"] for r in v if r["severity"] != "hard"]

    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(run, jobs))

    per = defaultdict(list)
    stats = Counter()
    fails = defaultdict(list)
    for t, code, ok, hard, soft in results:
        stats[f"{t['lang']}:candidates"] += 1
        if not ok:
            fails[t["id"]].append(code)
            continue
        stats[f"{t['lang']}:passing"] += 1
        if hard:
            stats[f"{t['lang']}:passing_but_hard_violation"] += 1
            continue
        per[t["id"]].append((len(soft), len(code), code, t))

    rows = []
    for tid, lst in per.items():
        lst.sort(key=lambda x: (x[0], x[1]))       # rule-clean first, then shortest
        t = lst[0][3]
        for nsoft, _, code, _ in lst[: cap[t["lang"]]]:
            rows.append({"prompt": t["prompt"], "response": fence(t["lang"], code),
                         "lang": t["lang"], "task_id": tid, "source": t["source"]})
    solved = Counter(lst[0][3]["lang"] for lst in per.values())
    total = Counter(t["lang"] for t in tasks)
    report = {"tasks": dict(total), "tasks_solved": dict(solved), "rows": dict(Counter(r["lang"] for r in rows)),
              "stats": dict(stats)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    out.with_name(out.stem + "_report.json").write_text(json.dumps(report, indent=1))
    if a.pairs_out:
        # preference pairs for training/dpo.py: a passing vs a failing answer to the same prompt
        n_pairs = 0
        with open(a.pairs_out, "w", encoding="utf-8") as f:
            for tid, lst in per.items():
                t = lst[0][3]
                for bad in fails.get(tid, [])[:2]:
                    f.write(json.dumps({"prompt": t["prompt"], "chosen": fence(t["lang"], lst[0][2]),
                                        "rejected": fence(t["lang"], bad), "lang": t["lang"],
                                        "task_id": tid}, ensure_ascii=False) + "\n")
                    n_pairs += 1
        print(f"pairs: {n_pairs} -> {a.pairs_out}")
    print(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tasks")
    g = sub.add_parser("generate")
    g.add_argument("--teacher", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    g.add_argument("--load-in-4bit", action="store_true")
    g.add_argument("--student", action="store_true",
                   help="sample our own model with the prompt contract (Phase 4) instead of a chat teacher")
    g.add_argument("--adapter", default=None)
    g.add_argument("--n", type=int, default=4)
    g.add_argument("--temperature", type=float, default=0.7)
    g.add_argument("--max-new-tokens", type=int, default=512)
    g.add_argument("--batch-seqs", type=int, default=32)
    g.add_argument("--limit", type=int, default=None)
    g.add_argument("--gens", default=os.path.join(os.environ.get("OUT", "."), "v1_gens.json"))
    s = sub.add_parser("select")
    s.add_argument("--gens", required=True)
    s.add_argument("--out", default=str(RAW / "v1_verified.jsonl"))
    s.add_argument("--per-task-py", type=int, default=1)
    s.add_argument("--per-task-ts", type=int, default=2)
    s.add_argument("--per-task-sh", type=int, default=3)
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--pairs-out", default=None)
    a = ap.parse_args()
    {"tasks": cmd_tasks, "generate": cmd_generate, "select": cmd_select}[a.cmd](a)


if __name__ == "__main__":
    main()
