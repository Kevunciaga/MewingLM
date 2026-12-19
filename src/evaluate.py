"""Evaluate the student against baselines: answer length and fact retention together.

    .venv/bin/python src/evaluate.py generate [N]       # answers for the test prompts, one file per variant in out/eval/
    .venv/bin/python src/evaluate.py inputs             # -> judge/inputs/eval.jsonl (rows for src/kaggle_judge.py)
    # judge on a GPU machine:  python src/kaggle_judge.py judge judge/inputs/eval.jsonl
    .venv/bin/python src/evaluate.py report out/judged_eval.jsonl

Test prompts: the 195 held-out prompts whose teacher reference answer was not cut off.
Variants:
    base_normal   Qwen3.5-2B, prompt as is (its normal answer)
    base_brief    Qwen3.5-2B told to answer briefly (the baseline a prompt engineer would try)
    lora_1ep      Qwen3.5-2B + adapter, 1 epoch
    lora_3ep      Qwen3.5-2B + adapter, 3 epochs (overfit on purpose, for comparison)
    teacher_short the teacher's own short answer (what the student imitates, an upper reference)
Greedy decoding. Tokens are counted with the Qwen tokenizer for every variant.
With N given, only the first N prompts run and files go to out/eval_dry/.

Self-distillation run (student = the teacher model), kept apart from the 2B files:
    STUDENT=Qwen/Qwen3.5-9B TAG=9b python src/evaluate.py generate
Then the adapters are out/lora_9b/epoch1 and epoch3, and the files are out/eval_9b/ and judge/inputs/eval_9b.jsonl.
"""

import json
import math
import os
import statistics as st
import sys
from collections import defaultdict

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODEL = os.environ.get("STUDENT", "Qwen/Qwen3.5-2B")
TAG = os.environ.get("TAG", "")
SUFFIX = f"_{TAG}" if TAG else ""
BATCH = int(os.environ.get("BATCH", 16))
MAX_NEW = 300
BRIEF = ("Answer in the fewest words that keep every key fact. Use at most 20 words. "
         "Plain text, no markdown, no lists.")
if TAG:  # one 3-epoch run, adapter saved after each epoch
    ADAPTERS = {f"lora_{k}ep": os.path.join(ROOT, "out", f"lora{SUFFIX}", f"epoch{k}") for k in (1, 3)}
else:  # 2B: two separate runs, 1 and 3 epochs
    ADAPTERS = {"lora_1ep": os.path.join(ROOT, "out", "lora_1ep"), "lora_3ep": os.path.join(ROOT, "out", "lora_3ep")}
VARIANTS = ["base_normal", "base_brief", "lora_1ep", "lora_3ep"]


def test_rows():
    rows = [json.loads(line) for line in open(os.path.join(ROOT, "out", "test_full.jsonl"))]
    return [r for r in rows if not r["full_truncated"]]


def generate(limit=0):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = test_rows()
    rows = rows[:limit] if limit else rows
    folder = os.path.join(ROOT, "out", ("eval_dry" if limit else "eval") + SUFFIX)
    os.makedirs(folder, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0})
    print(f"loaded {MODEL}, {torch.cuda.memory_allocated() / 2**30:.2f} GiB on GPU", flush=True)
    model = PeftModel.from_pretrained(model, ADAPTERS["lora_1ep"], adapter_name="lora_1ep")
    model.load_adapter(ADAPTERS["lora_3ep"], adapter_name="lora_3ep")
    model.eval()

    def prompt_text(question, variant):
        messages = [{"role": "user", "content": question}]
        if variant == "base_brief":
            messages.insert(0, {"role": "system", "content": BRIEF})
        return tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, tokenize=False)

    for variant in VARIANTS:
        path = os.path.join(folder, f"{variant}.jsonl")
        if os.path.exists(path):
            print(f"{variant}: exists, skipping")
            continue
        answers = []
        for i in range(0, len(rows), BATCH):
            batch = rows[i:i + BATCH]
            texts = [prompt_text(r["prompt"], variant) for r in batch]
            inputs = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                if variant.startswith("lora"):
                    model.set_adapter(variant)
                    out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
                else:
                    with model.disable_adapter():
                        out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
            for r, ids in zip(batch, out[:, inputs["input_ids"].shape[1]:]):
                ids = ids.tolist()
                truncated = tok.eos_token_id not in ids and tok.pad_token_id not in ids
                n_tokens = len([t for t in ids if t != tok.pad_token_id])
                answers.append({"prompt": r["prompt"], "variant": variant, "truncated": truncated, "tokens": n_tokens,
                                "answer": tok.decode(ids, skip_special_tokens=True).strip()})
            print(f"{variant}: {len(answers)}/{len(rows)}", flush=True)
        with open(path, "w") as f:
            for a in answers:
                f.write(json.dumps(a) + "\n")
        print(f"{variant}: mean {st.mean(a['tokens'] for a in answers):.1f} tokens, "
              f"{sum(a['truncated'] for a in answers)} cut off", flush=True)
        for a in answers[:2]:
            print(f"  {a['prompt'][:80]!r} -> {a['answer'][:200]!r}", flush=True)


def inputs():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    refs = {r["prompt"]: r for r in test_rows()}
    out = []
    for variant in VARIANTS:
        for i, line in enumerate(open(os.path.join(ROOT, "out", "eval" + SUFFIX, f"{variant}.jsonl"))):
            a = json.loads(line)
            out.append({"id": f"{variant}-{i}", "source": variant, "prompt": a["prompt"], "full": refs[a["prompt"]]["full"],
                        "answer": a["answer"], "tokens": a["tokens"], "truncated": a["truncated"]})
    for i, r in enumerate(refs.values()):
        out.append({"id": f"teacher_short-{i}", "source": "teacher_short", "prompt": r["prompt"], "full": r["full"],
                    "answer": r["short"], "tokens": len(tok(r["short"])["input_ids"]), "truncated": False})
    folder = os.path.join(ROOT, "judge", "inputs")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, f"eval{SUFFIX}.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"wrote judge/inputs/eval{SUFFIX}.jsonl: {len(out)} rows")


def report(path):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from kaggle_judge import accepted, retention
    rows = [json.loads(line) for line in open(path)]
    keys = ("qwen", "gemma")
    groups = defaultdict(list)
    for r in rows:
        groups[r["source"]].append(r)
    budgets = (20, 40, 80)
    print("| Answer | n | tokens | cut off | retention (Qwen) | retention (Gemma) | accepted by both | "
          + " | ".join(f"accepted, {b} tokens or fewer" for b in budgets) + " |")
    print("|" + "---|" * (7 + len(budgets)))
    for source, rs in groups.items():
        n = len(rs)
        ok = [bool(accepted(r, keys)) for r in rs]
        p = sum(ok) / n
        cells = [source, str(n), f"{st.mean(r['tokens'] for r in rs):.1f}", str(sum(r["truncated"] for r in rs))]
        for k in keys:
            scored = [retention(r[k]) for r in rs if r[k]]
            cells.append(f"{st.mean(scored):.2f}" if scored else "-")
        if source == "base_normal":  # long answers always add claims beyond the reference, so "accepted" is not meaningful
            cells += ["n/a"] * (1 + len(budgets))
        else:
            cells.append(f"{p:.2f} ±{1.96 * math.sqrt(p * (1 - p) / n):.2f}")
            for b in budgets:
                cells.append(f"{sum(a and r['tokens'] <= b for a, r in zip(ok, rs)) / n:.2f}")
        print("| " + " | ".join(cells) + " |")
    print("± is a 95% range on the accepted share (normal approximation, 195 prompts). base_normal: compare retention only.")
    print(f"replies not parsed: { {k: sum(r[k] is None for r in rows) for k in keys} }")
    empty = {(s_, k): sum(not r.get(k + "_raw") for r in rs) for s_, rs in groups.items() for k in keys}
    print(f"empty replies (rows skipped for memory): { {f'{s_}/{k}': v for (s_, k), v in empty.items() if v} or 0 }")

    def paired(a_name, b_name):
        a = {r["prompt"]: r for r in groups[a_name]}
        b = {r["prompt"]: r for r in groups[b_name]}
        both = [q for q in a if q in b]
        only_a = sum(bool(accepted(a[q], keys)) and not accepted(b[q], keys) for q in both)
        only_b = sum(bool(accepted(b[q], keys)) and not accepted(a[q], keys) for q in both)
        print(f"{a_name} vs {b_name}, same {len(both)} prompts: accepted only by {a_name}: {only_a}, only by {b_name}: {only_b}")
        for k in keys:  # one judge at a time, to see whether the gap depends on the judge family
            def acc(r):
                return bool(r[k]) and retention(r[k]) >= 0.7 and r[k]["unsupported"] == 0
            print(f"  {k} alone: only {a_name}: {sum(acc(a[q]) and not acc(b[q]) for q in both)}, "
                  f"only {b_name}: {sum(acc(b[q]) and not acc(a[q]) for q in both)}")

    if "lora_1ep" in groups and "base_brief" in groups:
        paired("lora_1ep", "base_brief")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "generate":
        generate(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    elif cmd == "inputs":
        inputs()
    elif cmd == "report":
        report(sys.argv[2])
    else:
        print(__doc__)
