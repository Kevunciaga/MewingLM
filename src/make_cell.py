"""Build one self-contained Kaggle cell (the repo is private, so no git clone): out/kaggle_cell.sh.

Paste its text into a Kaggle notebook cell (Accelerator: GPU, Internet: on) and run.
test.jsonl is rebuilt on Kaggle from the seed; the cell checks it against the committed copy by hash.
"""

import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
FILES = ["prompts/few_shot.jsonl", "src/make_split.py", "src/kaggle_teacher.py"]


def build(args):
    test_hash = hashlib.sha256(open(os.path.join(ROOT, "prompts/test.jsonl"), "rb").read()).hexdigest()
    parts = ["%%bash", "set -e", "mkdir -p /kaggle/working/mew/prompts /kaggle/working/mew/src", "cd /kaggle/working/mew"]
    for rel in FILES:
        text = open(os.path.join(ROOT, rel)).read()
        assert "\nEOF\n" not in text
        parts.append(f"cat > {rel} <<'EOF'\n{text}EOF")
    parts += [
        "pip install -q transformers==5.27.1 accelerate bitsandbytes datasets",
        "python src/make_split.py",
        f'echo "{test_hash}  prompts/test.jsonl" | sha256sum -c -',
        f"python src/kaggle_teacher.py {args}",
    ]
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    args = " ".join(sys.argv[1:]) or "sample 20"
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    path = os.path.join(ROOT, "out", "kaggle_cell.sh")
    open(path, "w").write(build(args))
    print(path)
