"""Build one self-contained Kaggle cell (the repo is private, so no git clone): out/kaggle_cell.py.

Paste its text into a Kaggle notebook cell (Accelerator: GPU, Internet: on) and run.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
FILES = ["prompts/few_shot.jsonl", "prompts/test.jsonl", "src/make_split.py", "src/kaggle_teacher.py"]


def build(args):
    lines = ["import os, subprocess, sys", "os.makedirs('/kaggle/working/mew/prompts', exist_ok=True)",
             "os.makedirs('/kaggle/working/mew/src', exist_ok=True)", "files = {}"]
    for rel in FILES:
        lines.append(f"files[{rel!r}] = {open(os.path.join(ROOT, rel)).read()!r}")
    lines += [
        "for rel, text in files.items(): open('/kaggle/working/mew/' + rel, 'w').write(text)",
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==5.27.1', 'accelerate', 'bitsandbytes', 'datasets'], check=True)",
        f"subprocess.run([sys.executable, '/kaggle/working/mew/src/kaggle_teacher.py'] + {args!r}.split(), check=True)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    args = " ".join(sys.argv[1:]) or "sample 20"
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    path = os.path.join(ROOT, "out", "kaggle_cell.py")
    open(path, "w").write(build(args))
    print(path)
