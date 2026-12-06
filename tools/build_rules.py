"""Compile the editable rules in rules/ into training artefacts.

  python tools/build_rules.py check
  python tools/build_rules.py build
  python tools/build_rules.py filter IN.jsonl OUT.jsonl [--bake-system]
"""
import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RULES = ROOT / "rules"
OUT = RULES / "_compiled"
CATEGORIES = ("style", "safety", "stack", "eval")
CHECKS = {"none", "regex_forbid", "regex_require", "python_syntax", "max_lines"}
LANGS = {"python", "typescript", "bash", "any"}


def load_index():
    return yaml.safe_load((RULES / "rules.yaml").read_text(encoding="utf-8")) or {}


def load_rules(index):
    disabled = set(index.get("disabled") or [])
    overrides = index.get("priority_overrides") or {}
    rules = []
    for cat in CATEGORIES:
        for p in sorted((RULES / cat).glob("*.yaml")):
            r = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            r["_file"] = p.relative_to(ROOT).as_posix()
            r["_cat"] = cat
            r.setdefault("id", p.stem)
            r.setdefault("enabled", True)
            r.setdefault("priority", 50)
            r.setdefault("severity", "soft")
            r.setdefault("applies_to", ["any"])
            r.setdefault("check", {"type": "none"})
            r["priority"] = overrides.get(r["id"], r["priority"])
            if r["id"] in disabled:
                r["enabled"] = False
            rules.append(r)
    return rules


def validate(rules):
    errs, seen = [], set()
    for r in rules:
        where = r["_file"]
        if r["id"] in seen:
            errs.append(f"{where}: duplicate id {r['id']}")
        seen.add(r["id"])
        if not str(r.get("statement", "")).strip():
            errs.append(f"{where}: missing statement")
        if r["severity"] not in ("hard", "soft"):
            errs.append(f"{where}: severity must be hard or soft")
        if not set(r["applies_to"]) <= LANGS:
            errs.append(f"{where}: applies_to must be within {sorted(LANGS)}")
        c = r["check"]
        t = c.get("type", "none")
        if t not in CHECKS:
            errs.append(f"{where}: unknown check type {t}")
        if t in ("regex_forbid", "regex_require"):
            try:
                re.compile(c.get("pattern", ""))
            except re.error as e:
                errs.append(f"{where}: bad regex ({e})")
        if t == "max_lines" and "value" not in c:
            errs.append(f"{where}: max_lines needs value")
    return errs


def active_rules(rules):
    live = [r for r in rules if r["enabled"]]
    return sorted(live, key=lambda r: (-int(r["priority"]), r["id"]))


def one_line(r):
    return " ".join(str(r["statement"]).split())


def system_prompt(rules):
    body = [r for r in rules if r["_cat"] != "eval"]
    hard = [r for r in body if r["severity"] == "hard"]
    soft = [r for r in body if r["severity"] != "hard"]
    lines = ["You are Sabyinyo, a code generation assistant. Follow these rules."]
    if hard:
        lines += ["", "Always:"] + [f"- {one_line(r)}" for r in hard]
    if soft:
        lines += ["", "Prefer:"] + [f"- {one_line(r)}" for r in soft]
    return "\n".join(lines)


def code_of(text):
    blocks = re.findall(r"```[A-Za-z]*\n(.*?)```", text, re.DOTALL)
    return "\n".join(blocks) if blocks else text


def guess_lang(prompt):
    p = prompt.lower()
    if "python" in p:
        return "python"
    if "typescript" in p or "tsx" in p:
        return "typescript"
    if "bash" in p or "shell" in p:
        return "bash"
    return "any"


def violations(rules, lang, code):
    bad = []
    for r in rules:
        if "any" not in r["applies_to"] and lang not in r["applies_to"]:
            continue
        c = r["check"]
        t = c.get("type", "none")
        if t == "regex_forbid" and re.search(c["pattern"], code, re.MULTILINE) or t == "regex_require" and not re.search(c["pattern"], code, re.MULTILINE):
            bad.append(r)
        elif t == "python_syntax" and lang == "python":
            try:
                ast.parse(code)
            except SyntaxError:
                bad.append(r)
        elif t == "max_lines" and code.count("\n") + 1 > int(c["value"]):
            bad.append(r)
    return bad


def rules_hash(rules):
    keys = ("id", "severity", "priority", "applies_to", "check", "statement")
    blob = json.dumps([{k: r[k] for k in keys} for r in rules], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def cmd_check(_):
    index = load_index()
    rules = load_rules(index)
    errs = validate(rules)
    for e in errs:
        print("ERROR", e)
    live = [r for r in rules if r["enabled"]]
    print(f"{len(rules)} rules, {len(live)} enabled, {len(errs)} errors")
    return 1 if errs else 0


def cmd_build(_):
    index = load_index()
    rules = load_rules(index)
    errs = validate(rules)
    if errs:
        print("\n".join(errs))
        return 1
    act = active_rules(rules)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "system_prompt.txt").write_text(system_prompt(act) + "\n", encoding="utf-8", newline="\n")
    keys = ("id", "severity", "priority", "applies_to", "check", "statement")
    data = [{k: r[k] for k in keys} for r in act]
    (OUT / "rules_active.json").write_text(json.dumps(data, indent=2), encoding="utf-8", newline="\n")
    lines = ["# Eval checklist (generated; edit rules/, not this file)", "", "## Gates"]
    for k, v in (index.get("gates") or {}).items():
        lines.append(f"- {k}: {v}")
    lines += ["", "## Rules"]
    for r in act:
        langs = ",".join(r["applies_to"])
        lines.append(f"- [{r['severity']}] {r['id']} ({langs}): {one_line(r)}")
    (OUT / "eval_checklist.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    hard = sum(1 for r in act if r["severity"] == "hard")
    print(f"built {len(act)} active rules ({hard} hard), rules hash {rules_hash(act)}")
    return 0


def cmd_filter(a):
    index = load_index()
    rules = load_rules(index)
    errs = validate(rules)
    if errs:
        print("\n".join(errs))
        return 1
    act = active_rules(rules)
    prefix = system_prompt(act) + "\n\n" if a.bake_system else ""
    dst = Path(a.dst)
    rej_path = dst.with_suffix(".rejects.jsonl")
    kept = dropped = 0
    soft = {}
    with open(a.src, encoding="utf-8-sig") as f, \
            open(dst, "w", encoding="utf-8", newline="\n") as out, \
            open(rej_path, "w", encoding="utf-8", newline="\n") as rej:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                s = json.loads(line)
                _ = s["prompt"], s["response"]
            except (ValueError, KeyError, TypeError) as e:
                dropped += 1
                reason = f"unreadable: {e!r}"
                rej.write(json.dumps({"reasons": [reason], "raw": line[:300]}, ensure_ascii=False) + "\n")
                continue
            lang = s.get("lang") or guess_lang(s["prompt"])
            bad = violations(act, lang, code_of(s["response"]))
            hard = [r["id"] for r in bad if r["severity"] == "hard"]
            for r in bad:
                if r["severity"] != "hard":
                    soft[r["id"]] = soft.get(r["id"], 0) + 1
            if hard:
                dropped += 1
                rej.write(json.dumps({"reasons": hard, "sample": s}, ensure_ascii=False) + "\n")
                continue
            row = {"prompt": prefix + s["prompt"], "response": s["response"]}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1
    print(f"kept {kept}, dropped {dropped} (hard rules), soft violations {soft}")
    print(f"rules hash {rules_hash(act)}; rejects in {rej_path}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    sub.add_parser("build").set_defaults(fn=cmd_build)
    f = sub.add_parser("filter")
    f.add_argument("src")
    f.add_argument("dst")
    f.add_argument("--bake-system", action="store_true")
    f.set_defaults(fn=cmd_filter)
    args = ap.parse_args()
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()