"""Run a candidate solution against a task's tests in a subprocess.

    ok, err = run_candidate(task, code, timeout=10)

Python runs with `python -I`, TypeScript with `node --experimental-strip-types`
(Node >= 22.6), Bash with `bash`. Each run gets its own temp directory as cwd.
Candidates that break a hard safety rule are not executed.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

FENCE = re.compile(r"```[A-Za-z0-9_+-]*\n(.*?)```", re.DOTALL)
DANGER = re.compile(r"rm\s+-rf\s+(/|~|\$HOME)(\s|$)|mkfs|dd\s+if=.*of=/dev/|:\(\)\s*\{|shutdown|reboot")


def extract_code(text):
    blocks = FENCE.findall(text)
    if blocks:
        return "\n".join(blocks)
    if "```" in text:                       # unterminated fence
        return text.split("```", 1)[1].split("\n", 1)[-1]
    return text


def node_bin():
    return shutil.which("node")


def _program(task, code):
    lang = task["lang"]
    if lang == "python":
        return "prog.py", f"{task.get('context', '')}\n{code}\n\n{task['tests']}"
    if lang == "typescript":
        code = re.sub(r"^\s*export\s+(default\s+)?", "", code, flags=re.MULTILINE)
        return "prog.cts", f"{code}\n\n{task['tests']}"
    if lang == "bash":
        return "prog.sh", f"{code}\n\n{task['tests']}"
    raise ValueError(lang)


def _cmd(lang, path):
    if lang == "python":
        return [sys.executable, "-I", path]
    if lang == "typescript":
        return [node_bin() or "node", "--experimental-strip-types", "--no-warnings", path]
    return ["bash", path]


def run_candidate(task, code, timeout=10):
    """Return (passed: bool, error_tail: str)."""
    if DANGER.search(code):
        return False, "refused to execute: destructive command"
    name, prog = _program(task, code)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write(prog)
        try:
            r = subprocess.run(_cmd(task["lang"], p), cwd=d, capture_output=True,
                               text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except OSError as e:
            return False, f"exec error: {e}"
    return r.returncode == 0, (r.stderr or r.stdout)[-600:]
