"""Build the Phase 1 code-task suite from MIT-licensed sources.

Sources (eval/tasks/sources/, see eval/tasks/LICENSES.md):
  humaneval-py.jsonl  openai/openai_humaneval (MIT)
  humaneval-ts.jsonl  nuprl/MultiPL-E humaneval-ts (MIT)
  humaneval-sh.jsonl  nuprl/MultiPL-E humaneval-sh (MIT)

Each source prompt is rewritten into the prompt contract (inference/prompt.py)
and split deterministically into dev and a locked test set (by a hash of the
HumanEval problem number, so the same problem is in the same split in every
language).  These tasks must never be used as training data:
data/scripts/build_data_v1.py checks for overlap against them.

    python eval/tasks/build_tasks.py      # writes eval/tasks/dev.jsonl, test.jsonl
"""

import hashlib
import inspect
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inference.prompt import build_prompt

HERE = Path(__file__).resolve().parent
SRC = HERE / "sources"


def split_of(num):
    h = int(hashlib.sha256(f"sabyinyo-split-{num}".encode()).hexdigest(), 16)
    return "test" if h % 2 else "dev"


def problem_num(name):
    m = re.search(r"HumanEval[/_](\d+)", name)
    return int(m.group(1))


def py_tasks():
    out = []
    for line in Path(SRC / "humaneval-py.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        ep = r["entry_point"]
        src = r["prompt"]
        m = re.search(rf"^def {re.escape(ep)}\(", src, re.MULTILINE)
        context, rest = src[: m.start()], src[m.start():]
        sig_end = rest.index(":\n") + 1 if ":\n" in rest else rest.index("\n")
        signature = rest[:sig_end]
        doc = rest[sig_end:]
        dm = re.search(r'("""|\'\'\')(.*?)(\1)', doc, re.DOTALL)
        task = inspect.cleandoc(dm.group(2)) if dm else ""
        num = problem_num(r["task_id"])
        prompt = build_prompt("python", task, signature=" ".join(signature.split()),
                              context=context)
        out.append({
            "id": f"py-{num:03d}", "lang": "python", "split": split_of(num),
            "source": "openai_humaneval", "entry_point": ep,
            "prompt": prompt, "context": context,
            "tests": r["test"] + f"\n\ncheck({ep})\n",
        })
    return out


def comment_tasks(fname, lang, prefix, comment):
    out = []
    for line in Path(SRC / fname).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        lines = r["prompt"].rstrip("\n").split("\n")
        sig = lines[-1].rstrip(" {").strip()
        body = [ln for ln in lines[:-1] if not ln.startswith("#!")]
        task = "\n".join(re.sub(rf"^{re.escape(comment)} ?", "", ln) for ln in body).strip()
        num = problem_num(r["name"])
        tests = r["tests"]
        if lang == "bash":
            tests = re.sub(r"^\s*}\s*\n", "", tests, count=1)   # closes the prompt's open brace
        out.append({
            "id": f"{prefix}-{num:03d}", "lang": lang, "split": split_of(num),
            "source": f"nuprl/MultiPL-E {fname[:-6]}",
            "entry_point": re.search(r"(\w+)\s*\(", sig).group(1),
            "prompt": build_prompt(lang, task, signature=sig),
            "context": "", "tests": tests,
        })
    return out


def main():
    tasks = py_tasks() + comment_tasks("humaneval-ts.jsonl", "typescript", "ts", "//") \
        + comment_tasks("humaneval-sh.jsonl", "bash", "sh", "#")
    for split in ("dev", "test"):
        rows = [t for t in tasks if t["split"] == split]
        with open(HERE / f"{split}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in rows)
        counts = {lang: sum(t["lang"] == lang for t in rows) for lang in ("python", "typescript", "bash")}
        print(split, len(rows), counts)


if __name__ == "__main__":
    main()
