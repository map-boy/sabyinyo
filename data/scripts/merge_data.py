"""Merge verified JSONL files into one training file, dropping exact duplicates.

    python data/scripts/merge_data.py OUT.jsonl IN1.jsonl IN2.jsonl ...

Duplicates are rows with the same prompt and the same code after whitespace
normalisation. Rows keep only prompt/response/lang. Prints per-language counts.
"""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path


def key(r):
    code = re.sub(r"\s+", " ", r["response"]).strip()
    return hashlib.sha1((r["prompt"] + "\x00" + code).encode()).hexdigest()


def main():
    out, *ins = sys.argv[1:]
    seen, rows = set(), []
    for p in ins:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            k = key(r)
            if k in seen:
                continue
            seen.add(k)
            rows.append({"prompt": r["prompt"], "response": r["response"], "lang": r.get("lang", "any")})
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{len(rows)} rows -> {out} {dict(Counter(r['lang'] for r in rows))}")


if __name__ == "__main__":
    main()
