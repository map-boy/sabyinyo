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


MEM_LIMIT = 1 << 30          # 1 GiB address space for python/bash candidates
OUT_LIMIT = 8 << 20          # 8 MiB per output file; a print loop cannot fill RAM or disk


NPROC_LIMIT = 256            # processes for the sandbox user (fork bombs stop here)


def _limited(cmd, cap_address_space):
    """Wrap cmd in ulimits (thread-safe, unlike preexec_fn): output file size
    always, address space where the runtime tolerates it, and -- when we are root
    and setpriv exists -- run as `nobody` with a process cap, because root
    ignores RLIMIT_NPROC (a recursive Bash candidate once forked ~2800 copies)."""
    lim = f"ulimit -f {OUT_LIMIT // 1024}"
    if cap_address_space:
        lim += f"; ulimit -v {MEM_LIMIT // 1024}"
    wrapped = ["bash", "-c", lim + '; exec "$@"', "sandbox", *cmd]
    if os.geteuid() == 0 and shutil.which("setpriv"):
        wrapped = ["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups",
                   "bash", "-c", f"ulimit -u {NPROC_LIMIT}; " + lim + '; exec "$@"', "sandbox", *cmd]
    return wrapped


def _cmd(lang, path):
    if lang == "python":
        return [sys.executable, "-I", path]
    if lang == "typescript":
        return [node_bin() or "node", "--experimental-strip-types", "--no-warnings",
                "--max-old-space-size=512", path]
    return ["bash", path]


def _tail(path, n=600):
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - n))
        return f.read().decode("utf-8", errors="replace")


def run_candidate(task, code, timeout=10):
    """Return (passed: bool, error_tail: str)."""
    if DANGER.search(code):
        return False, "refused to execute: destructive command"
    name, prog = _program(task, code)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write(prog)
        os.chmod(d, 0o777)              # the sandbox user runs here and may write scratch files
        os.chmod(p, 0o644)
        out_p, err_p = os.path.join(d, ".stdout"), os.path.join(d, ".stderr")
        # V8 reserves far more address space than it uses, so node gets a heap cap instead
        cmd = _cmd(task["lang"], p)
        if os.name == "posix":
            cmd = _limited(cmd, cap_address_space=task["lang"] != "typescript")
        with open(out_p, "wb") as out, open(err_p, "wb") as err:
            try:
                proc = subprocess.Popen(cmd, cwd=d, stdout=out, stderr=err,
                                        stdin=subprocess.DEVNULL, start_new_session=True)
            except OSError as e:
                return False, f"exec error: {e}"
            timed_out = False
            try:
                code_ = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
            # always kill the whole group: background children must not outlive the test
            try:
                os.killpg(proc.pid, 9)
            except OSError:
                proc.kill()
            proc.wait()
            if timed_out:
                return False, "timeout"
        msg = _tail(err_p) or _tail(out_p)
    return code_ == 0, msg
