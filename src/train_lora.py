"""LoRA fine-tune of a Qwen3.5 student on the filtered short answers (out/train_final.jsonl).

    .venv/bin/python src/train_lora.py                 # full run, adapter saved to out/lora
    .venv/bin/python src/train_lora.py --max-steps 5   # memory check: a few steps, prints peak GPU memory
    python src/train_lora.py --model Qwen/Qwen3.5-9B --out out/lora_9b   # self-distillation student

Plain LoRA on the bf16 base model by default; --load-4bit trains on a 4-bit base (QLoRA) if bf16 does not fit.
Loss only on the answer tokens. With --save-every-epoch the adapter after epoch k goes to <out>/epoch<k>.
Sequences are left-padded and only the last LOGITS_KEEP positions go through the output layer,
because the vocabulary has 248k entries and full-length logits would use most of the spare GPU memory.
"""

import argparse
import json
import math
import os
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LOGITS_KEEP = 48  # answers are at most 25 words, about 40 tokens with the end token
MAX_PROMPT_TOKENS = 160

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
parser.add_argument("--load-4bit", action="store_true", help="QLoRA: 4-bit base, as the teacher ran")
parser.add_argument("--save-every-epoch", action="store_true")
parser.add_argument("--data", default=os.path.join(ROOT, "out", "train_final.jsonl"))
parser.add_argument("--out", default=os.path.join(ROOT, "out", "lora"))
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--micro-batch", type=int, default=4)
parser.add_argument("--accum", type=int, default=4)  # effective batch 16
parser.add_argument("--rank", type=int, default=16)
parser.add_argument("--val-fraction", type=float, default=0.05)
parser.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (memory check)")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

random.seed(args.seed)
torch.manual_seed(args.seed)

tok = AutoTokenizer.from_pretrained(args.model)
tok.padding_side = "left"
END = "<|im_end|>"


def encode(row):
    """-> (prompt ids, answer ids). Same prompt format the student will see at evaluation time."""
    prompt = tok.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                     add_generation_prompt=True, enable_thinking=False, tokenize=False)
    p = tok(prompt, add_special_tokens=False)["input_ids"][-MAX_PROMPT_TOKENS:]
    a = tok(row["answer"] + END, add_special_tokens=False)["input_ids"][:LOGITS_KEEP]
    return p, a


rows = [json.loads(line) for line in open(args.data)]
random.shuffle(rows)
n_val = max(1, int(len(rows) * args.val_fraction))
val_rows, train_rows = rows[:n_val], rows[n_val:]
train = [encode(r) for r in train_rows]
val = [encode(r) for r in val_rows]
print(f"{len(train)} train rows, {len(val)} validation rows", flush=True)


def collate(items):
    """Left-pad. labels: the last LOGITS_KEEP positions, -100 everywhere except the answer."""
    seqs = [p + a for p, a in items]
    width = max(max(len(s) for s in seqs), LOGITS_KEEP + 1)  # at least as wide as the kept logits
    ids = torch.full((len(seqs), width), tok.pad_token_id)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    labels = torch.full((len(seqs), width), -100)
    for i, (p, a) in enumerate(items):
        s = p + a
        ids[i, width - len(s):] = torch.tensor(s)
        mask[i, width - len(s):] = 1
        labels[i, width - len(a):] = torch.tensor(a)
    return ids, mask, labels


if args.load_4bit:
    from transformers import BitsAndBytesConfig  # no prepare_model_for_kbit_training: it upcasts the 2 GB embeddings to fp32
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quant, dtype=torch.bfloat16,
                                                 device_map={"": 0})
else:
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0})
print(f"loaded {args.model}{' in 4-bit' if args.load_4bit else ' in bf16'}, "
      f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB on GPU", flush=True)
model.config.use_cache = False
# AutoModelForCausalLM loads the text model only (no vision tower). Every linear layer in the decoder except the
# two tiny gate projections of the linear-attention layers (in_proj_a, in_proj_b) and lm_head.
lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                  target_modules=r"model\.layers\.\d+\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"
                                 r"|in_proj_qkv|in_proj_z|out_proj)",
                  task_type="CAUSAL_LM")
model = get_peft_model(model, lora)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model.print_trainable_parameters()
assert any(p.requires_grad for p in model.parameters()), "LoRA matched no modules: check target_modules"


def loss_of(batch):
    ids, mask, labels = (t.to("cuda") for t in batch)
    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=LOGITS_KEEP + 1).logits
    logits = logits[:, :-1].float()  # position t predicts token t+1
    target = labels[:, -LOGITS_KEEP:]
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1), ignore_index=-100)


@torch.no_grad()
def val_loss():
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(val), args.micro_batch):
        batch = collate(val[i:i + args.micro_batch])
        n = (batch[2][:, -LOGITS_KEEP:] != -100).sum().item()
        total += loss_of(batch).item() * n
        count += n
    model.train()
    return total / count


params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
per_step = args.micro_batch * args.accum
steps_per_epoch = len(train) // per_step
total_steps = args.max_steps or steps_per_epoch * args.epochs
warmup = max(1, int(0.05 * total_steps))


def lr_at(step):
    if step < warmup:
        return args.lr * (step + 1) / warmup
    return args.lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))


print(f"{total_steps} optimizer steps, effective batch {per_step}, lr {args.lr}", flush=True)
print(f"validation loss before training: {val_loss():.3f}", flush=True)
model.train()
step, start, running = 0, time.time(), []
for epoch in range(args.epochs):
    order = list(range(len(train)))
    random.shuffle(order)
    for s in range(steps_per_epoch):
        if step >= total_steps:
            break
        chunk = order[s * per_step:(s + 1) * per_step]
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        for j in range(args.accum):
            micro = [train[k] for k in chunk[j * args.micro_batch:(j + 1) * args.micro_batch]]
            loss = loss_of(collate(micro)) / args.accum
            loss.backward()
            running.append(loss.item() * args.accum)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 10 == 0 or step == total_steps:
            print(f"step {step}/{total_steps}  loss {sum(running) / len(running):.3f}  "
                  f"{(time.time() - start) / 60:.1f} min  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
                  flush=True)
            running = []
    print(f"epoch {epoch + 1}: validation loss {val_loss():.3f}", flush=True)
    if args.save_every_epoch and not args.max_steps:
        model.save_pretrained(os.path.join(args.out, f"epoch{epoch + 1}"))
        print(f"saved adapter to {args.out}/epoch{epoch + 1}", flush=True)
    if step >= total_steps:
        break

print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
if not args.max_steps and not args.save_every_epoch:
    model.save_pretrained(args.out)
    print(f"saved adapter to {args.out}")
