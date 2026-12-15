"""Mewing LM teacher: Qwen3.5-9B on a Kaggle GPU writes a full answer, then a mewing rewrite of it.

Needs prompts/few_shot.jsonl, prompts/test.jsonl and src/make_split.py next to it (see make_cell.py).

    python src/kaggle_teacher.py sample 20     # 20 training-pool prompts, to eyeball before a bulk run
    python src/kaggle_teacher.py generate 500  # training rows -> train.jsonl
    python src/kaggle_teacher.py generate 1500 800  # pool[800:1500] -> train_from800.jsonl (second machine)
    python src/kaggle_teacher.py test          # the 200 held-out prompts -> test_full.jsonl (retention reference only)

Each row: prompt, full, full_truncated, short, short_truncated, teacher. Rows append as they go;
rerunning skips prompts that are done. Truncated rows must be dropped at filter time.
"""

import json
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch loads

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_split import PROMPTS, shuffled_dolly, N_TEST  # noqa: E402

TEACHER = os.environ.get("TEACHER", "Qwen/Qwen3.5-9B")
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "out"
BATCH = int(os.environ.get("BATCH", 24))  # generation is memory-bound: bigger batch is nearly free
MAX_FULL = 300   # a full answer longer than this is cut; those rows are flagged and dropped later
MAX_SHORT = 120

FULL_SYSTEM = (
    "Answer the question accurately and helpfully, as a good assistant would, in at most 150 words. "
    "If you do not know the answer or the subject is unknown to you, say so instead of guessing."
)
SHORT_SYSTEM = (
    "You rewrite answers as short as possible. Keep every key fact of the full answer: names, numbers, "
    "causes, steps. Drop everything else: greetings, hedging, repetition, examples, articles and filler words. "
    "Fragments are fine. Never add a fact that is not in the full answer. Never answer with one or two words "
    "if the full answer holds more facts than that. Use at most 20 words, fewer when the facts fit. Output only the short answer.\n\n"
    "Style examples (question, then short answer):\n"
)


def few_shot():
    return [json.loads(line) for line in open(os.path.join(PROMPTS, "few_shot.jsonl"))]


def test_prompts():
    return [json.loads(line)["prompt"] for line in open(os.path.join(PROMPTS, "test.jsonl"))]


def pool():
    test = set(test_prompts())
    return [p for p in shuffled_dolly() if p not in test]


def full_messages(prompt):
    return [{"role": "system", "content": FULL_SYSTEM}, {"role": "user", "content": prompt}]


def short_messages(prompt, full):
    examples = "\n".join(f"Q: {e['prompt']}\nShort: {e['answer']}" for e in few_shot())
    user = f"Question: {prompt}\n\nFull answer:\n{full}\n\nShort answer:"
    return [{"role": "system", "content": SHORT_SYSTEM + examples}, {"role": "user", "content": user}]


def load_teacher():
    tok = AutoTokenizer.from_pretrained(TEACHER)
    tok.padding_side = "left"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(TEACHER, quantization_config=quant, device_map="auto")
    print(f"loaded {TEACHER}, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB GPU", flush=True)
    return tok, model


def generate(tok, model, messages_list, max_new):
    """Returns (texts, truncated flags). Truncated = the row ended without an end-of-sequence token."""
    texts = [tok.apply_chat_template(m, add_generation_prompt=True, enable_thinking=False, tokenize=False)
             for m in messages_list]
    inputs = tok(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.05)
    new = out[:, inputs["input_ids"].shape[1]:]
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    truncated = [not any(t in eos for t in row.tolist()) for row in new]
    return [tok.decode(row, skip_special_tokens=True).strip() for row in new], truncated


def answer(tok, model, batch):
    """Two stages for one batch. On CUDA out-of-memory, retry as two half batches."""
    try:
        fulls, full_cut = generate(tok, model, [full_messages(p) for p in batch], MAX_FULL)
        shorts, short_cut = generate(tok, model, [short_messages(p, a) for p, a in zip(batch, fulls)], MAX_SHORT)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(batch) == 1:
            raise
        half = len(batch) // 2
        print(f"out of memory at batch {len(batch)}, retrying as {half} + {len(batch) - half}", flush=True)
        return answer(tok, model, batch[:half]) + answer(tok, model, batch[half:])
    return [dict(zip(["prompt", "full", "full_truncated", "short", "short_truncated"], row), teacher=TEACHER)
            for row in zip(batch, fulls, full_cut, shorts, short_cut)]


def run(tok, model, prompts, path):
    done = set()
    if os.path.exists(path):
        done = {json.loads(line)["prompt"] for line in open(path)}
    todo = [p for p in prompts if p not in done]
    print(f"{len(done)} done, {len(todo)} to go -> {path}", flush=True)
    start = time.time()
    with open(path, "a") as f:
        for i in range(0, len(todo), BATCH):
            batch = todo[i:i + BATCH]
            for row in answer(tok, model, batch):
                f.write(json.dumps(row) + "\n")
            f.flush()
            n = i + len(batch)
            print(f"{n}/{len(todo)}, {n / (time.time() - start) * 60:.0f} per minute", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "sample"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 0  # first pool index; lets two machines split the pool
    tok, model = load_teacher()
    if mode == "sample":
        run(tok, model, pool()[:n], os.path.join(OUT_DIR, "sample.jsonl"))
    elif mode == "generate":
        name = "train.jsonl" if start == 0 else f"train_from{start}.jsonl"
        run(tok, model, pool()[start:n], os.path.join(OUT_DIR, name))
    elif mode == "test":
        run(tok, model, test_prompts(), os.path.join(OUT_DIR, "test_full.jsonl"))
    else:
        sys.exit(f"unknown mode {mode}, use sample, generate or test")
