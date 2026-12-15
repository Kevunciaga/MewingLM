"""Rule filter for teacher rows: out/train.jsonl -> out/train_rules.jsonl.

Drops rows that are cut off, too long, have markdown, or where the teacher admits it does not know.
The judge pass (fact retention) comes after this and is not part of this script.
"""

import json
import re
import sys
from collections import Counter

MAX_SHORT_WORDS = 25
MIN_SHORT_WORDS = 3
UNSURE = re.compile(r"no (specific|record|widely|known|information)|not (aware|familiar)|I don't (know|have)|cannot (find|verify)", re.I)


def reason(r):
    short = r["short"].strip()
    n = len(short.split())
    if r["full_truncated"] or r["short_truncated"]:
        return "truncated"
    if n < MIN_SHORT_WORDS:
        return "too_short"
    if n > MAX_SHORT_WORDS:
        return "too_long"
    if re.search(r"[*#`]", short) or "\n" in short:
        return "markdown"
    if UNSURE.search(r["full"]):
        return "teacher_unsure"
    return None


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "out/train.jsonl"
    dst = sys.argv[2] if len(sys.argv) > 2 else "out/train_rules.jsonl"
    rows = [json.loads(line) for line in open(src)]
    drops = Counter()
    kept = 0
    with open(dst, "w") as f:
        for r in rows:
            why = reason(r)
            if why:
                drops[why] += 1
            else:
                f.write(json.dumps(r) + "\n")
                kept += 1
    print(f"kept {kept} of {len(rows)}; dropped {dict(drops)}")
