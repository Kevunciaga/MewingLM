"""Fact-retention judges for Mewing LM: Qwen3.5-9B and Gemma 4 12B, both 4-bit (Kaggle GPU).

A judge reads the question, the full answer (the reference) and a short answer. It lists the 3 to 6 key facts of
the full answer, says which ones the short answer states, and counts claims in the short answer that the full
answer does not support. Retention = facts kept / facts listed.

Input rows: {"id", "source", "prompt", "full", "answer"}. Modes:

    python src/kaggle_judge.py inputs-train            # out/train_rules.jsonl -> judge/inputs/train.jsonl
    python src/kaggle_judge.py inputs-controls         # out/test_full.jsonl   -> judge/inputs/controls.jsonl
    python src/kaggle_judge.py judge judge/inputs/controls.jsonl 0   # on Kaggle; limit 0 = all rows
    python src/kaggle_judge.py report out/judged_controls.jsonl
    python src/kaggle_judge.py keep out/judged_train.jsonl           # rows both judges accept -> out/train_final.jsonl

Controls are built from the 200 test references: real short answers, the full answer itself, a short answer
from another question, the first 3 words, "I don't know.", and the real short answer with its numbers changed (wrong_number) The wrong ones must score low.
A judge that is also the teacher (Qwen) may go easy on its own style; Gemma is a different family.
"""

import gc
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

JUDGES = {"qwen": "Qwen/Qwen3.5-9B", "gemma": "google/gemma-4-12B-it"}
if os.environ.get("JUDGE_DRY_RUN"):  # local plumbing test with a small model, not real judging
    JUDGES = {"qwen": "Qwen/Qwen3.5-2B"}
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "out"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
BATCH = int(os.environ.get("BATCH", 16))
MAX_NEW = 300
MIN_RETENTION = 0.7  # per judge, for "keep"

RUBRIC = (
    "You check whether a SHORT answer keeps the facts of a FULL answer. You are given a question, the FULL "
    "answer and the SHORT answer.\n"
    "1. List the 3 to 6 key facts of the FULL answer that a reader needs: the direct answer, names, numbers, "
    "causes, steps. Leave out examples and filler. Write each fact in at most 8 words.\n"
    "2. For each fact, say whether the SHORT answer states it. It counts as kept if the SHORT answer says the same "
    "thing in other words. A vague hint does not count. A fact the SHORT answer contradicts is not kept.\n"
    "3. Count the claims in the SHORT answer that the FULL answer does not support or contradicts. Call this "
    "unsupported. Judge only against the FULL answer, not against what you know.\n"
    'Reply with only this JSON, with "unsupported" first, and nothing else: '
    '{"unsupported": 0, "facts": [{"fact": "...", "kept": true}]}'
)
KEPT = re.compile(r'"kept"\s*:\s*(true|false)', re.I)
UNSUPPORTED = re.compile(r'"unsupported"\s*:\s*(\d+)')


def parse(text):
    """-> {"n": facts listed, "kept": facts kept, "unsupported": count} or None."""
    kept = [m.lower() == "true" for m in KEPT.findall(text)]
    unsupported = UNSUPPORTED.search(text)
    if not kept or not unsupported:
        return None
    return {"n": len(kept), "kept": sum(kept), "unsupported": int(unsupported.group(1))}


def retention(score):
    return score["kept"] / score["n"] if score else None


def run_judge(key, model_id, rows):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=quant, device_map={"": 0})
    model.eval()
    print(f"{key}: loaded {model_id}, {len(rows)} answers, "
          f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB on GPU", flush=True)

    def score(batch):
        texts = [
            tok.apply_chat_template(
                [{"role": "system", "content": RUBRIC},
                 {"role": "user", "content": f"Question:\n{r['prompt']}\n\nFULL answer:\n{r['full']}\n\n"
                                             f"SHORT answer:\n{r['answer']}"}],
                add_generation_prompt=True, enable_thinking=False, tokenize=False)  # Gemma ignores enable_thinking
            for r in batch
        ]
        inputs = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        try:
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
        except torch.OutOfMemoryError:
            if len(batch) == 1:  # one row too big: record it as unparsed, do not lose hours of work
                print(f"{key}: out of memory on a single row, skipped", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
                return [""]
            out = None
        if out is None:  # retry outside the except block: inside it, the failed batch's tensors stay alive
            del inputs
            gc.collect()
            torch.cuda.empty_cache()
            half = len(batch) // 2
            print(f"{key}: out of memory at batch {len(batch)}, retrying as halves", flush=True)
            return score(batch[:half]) + score(batch[half:])
        return [tok.decode(row, skip_special_tokens=True).strip() for row in out[:, inputs["input_ids"].shape[1]:]]

    start = time.time()
    for i in range(0, len(rows), BATCH):
        batch = rows[i:i + BATCH]
        for r, raw in zip(batch, score(batch)):
            r[key] = parse(raw)
            r[key + "_raw"] = raw
        if (i // BATCH) % 5 == 0:
            done = i + len(batch)
            print(f"{key}: {done}/{len(rows)}, {done / (time.time() - start) * 60:.0f} per minute", flush=True)
    failed = sum(r[key] is None for r in rows)
    print(f"{key}: done in {(time.time() - start) / 60:.1f} min, {failed} replies not parsed", flush=True)
    del model, score
    gc.collect()  # model holds reference cycles; without this the next judge loads on top of it
    torch.cuda.empty_cache()
    if OUT_DIR == "/kaggle/working":  # Kaggle's disk cannot hold both judges' downloads at once
        shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub/models--" + model_id.replace("/", "--")),
                      ignore_errors=True)


def judge(path, limit=0):
    rows = [json.loads(line) for line in open(path)]
    rows = rows[:limit] if limit else rows
    name = os.path.splitext(os.path.basename(path))[0]
    only = os.environ.get("JUDGE_ONLY")  # e.g. JUDGE_ONLY=gemma: run one judge alone, own output file
    out = os.path.join(OUT_DIR, f"judged_{name}{'__' + only if only else ''}.jsonl")
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"{len(rows)} answers from {len({r['source'] for r in rows})} sources", flush=True)
    if os.path.exists(out):  # resume: reuse judges that already finished
        old = [json.loads(line) for line in open(out)]
        if [r["prompt"] for r in old] == [r["prompt"] for r in rows]:
            rows = old
    for key, model_id in JUDGES.items():
        if only and key != only:
            continue
        if all(key in r for r in rows):
            print(f"{key}: already judged, skipping", flush=True)
            continue
        run_judge(key, model_id, rows)
        with open(out, "w") as f:  # saved after each judge, in case the second one fails
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(f"wrote {out}")


def write_inputs(name, rows):
    folder = os.path.join(ROOT, "judge", "inputs")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {path}: {len(rows)} rows, sources {sorted({r['source'] for r in rows})}")


def inputs_train():
    rows = [json.loads(line) for line in open(os.path.join(ROOT, "out", "train_rules.jsonl"))]
    write_inputs("train.jsonl", [{"id": f"train-{i}", "source": "teacher_short", "prompt": r["prompt"],
                                  "full": r["full"], "answer": r["short"]} for i, r in enumerate(rows)])


def inputs_controls():
    rows = [json.loads(line) for line in open(os.path.join(ROOT, "out", "test_full.jsonl"))]
    rows = [r for r in rows if not r["full_truncated"]]  # a cut reference corrupts the score
    out = []
    for i, r in enumerate(rows):
        other = rows[(i + 1) % len(rows)]["short"]
        variants = {
            "real_short": r["short"],
            "full_as_answer": r["full"],
            "shuffled": other,
            "first_3_words": " ".join(r["short"].split()[:3]),
            "blank": "I don't know.",
        }
        if re.search(r"\d", r["short"]):  # wrong facts: same sentence, numbers changed (year +7, other counts +3)
            variants["wrong_number"] = re.sub(
                r"\d+", lambda m: str(int(m.group()) + (7 if len(m.group()) >= 4 else 3)), r["short"])
        for source, answer in variants.items():
            out.append({"id": f"{source}-{i}", "source": source, "prompt": r["prompt"], "full": r["full"],
                        "answer": answer})
    write_inputs("controls.jsonl", out)


def report(path):
    rows = [json.loads(line) for line in open(path)]
    keys = [k for k in JUDGES if k in rows[0]] or [k for k in ("qwen", "gemma") if k in rows[0]]
    groups = defaultdict(list)
    for r in rows:
        groups[r["source"]].append(r)
    header = ["Source", "n", "words"]
    for k in keys:
        header += [f"{k} retention", f"{k} unsupported", f"{k} kept 70%+"]
    header += ["Both 70%+ and no unsupported"] if len(keys) == 2 else []
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for source, rs in groups.items():
        n = len(rs)
        cells = [source, str(n), f"{sum(len(r['answer'].split()) for r in rs) / n:.1f}"]
        for k in keys:
            ok = [r[k] for r in rs if r[k]]
            cells.append(f"{sum(retention(s) for s in ok) / max(len(ok), 1):.2f}")
            cells.append(f"{sum(s['unsupported'] for s in ok) / max(len(ok), 1):.2f}")
            cells.append(f"{sum(bool(r[k]) and retention(r[k]) >= MIN_RETENTION for r in rs) / n:.2f}")
        if len(keys) == 2:
            cells.append(f"{sum(accepted(r, keys) for r in rs) / n:.2f}")
        print("| " + " | ".join(cells) + " |")
    print(f"replies not parsed: { {k: sum(r[k] is None for r in rows) for k in keys} }")


def merge(dst, *paths):
    """Combine files judged by different judges (same rows, same order) into one."""
    rows = [json.loads(line) for line in open(paths[0])]
    for path in paths[1:]:
        for r, extra in zip(rows, (json.loads(line) for line in open(path))):
            assert r["prompt"] == extra["prompt"] and r["source"] == extra["source"], path
            r.update({k: v for k, v in extra.items() if k in JUDGES or k.endswith("_raw")})
    with open(dst, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {dst}: {len(rows)} rows")


def accepted(r, keys=("qwen", "gemma")):
    return all(r.get(k) and retention(r[k]) >= MIN_RETENTION and r[k]["unsupported"] == 0 for k in keys)


def keep(path):
    rows = [json.loads(line) for line in open(path)]
    good = [r for r in rows if accepted(r)]
    dst = os.path.join(ROOT, "out", "train_final.jsonl")
    with open(dst, "w") as f:
        for r in good:
            f.write(json.dumps({"prompt": r["prompt"], "answer": r["answer"]}) + "\n")
    print(f"kept {len(good)} of {len(rows)} -> {dst}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "judge":
        judge(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    elif cmd == "report":
        report(sys.argv[2])
    elif cmd == "merge":
        merge(sys.argv[2], *sys.argv[3:])
    elif cmd == "keep":
        keep(sys.argv[2])
    elif cmd == "inputs-train":
        inputs_train()
    elif cmd == "inputs-controls":
        inputs_controls()
    else:
        print(__doc__)
