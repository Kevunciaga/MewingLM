#!/usr/bin/env bash
# Self-distillation run on one rented GPU: train the Qwen3.5-9B student, generate test answers, judge them.
# Run from the repo root, with out/train_final.jsonl and out/test_full.jsonl uploaded and HF_TOKEN exported:
#     nohup bash scripts/vast_9b.sh > run_9b.log 2>&1 &
#     tail -F run_9b.log
# Every step resumes or skips work that is done, so rerunning after a crash is safe.
set -euo pipefail
export HF_XET_HIGH_PERFORMANCE=1
export PYTHONUNBUFFERED=1
STUDENT=Qwen/Qwen3.5-9B
step() { echo; echo "=== $(date +%H:%M:%S) $*"; }

step "machine"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
df -h . | tail -1
for f in out/train_final.jsonl out/test_full.jsonl; do
    [ -s "$f" ] || { echo "missing $f: upload it first"; exit 1; }
    echo "$f: $(wc -l < "$f") rows"
done
pip install -q transformers==5.27.1 peft==0.22.0 accelerate bitsandbytes datasets
python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'cuda', torch.cuda.is_available())"

for m in "$STUDENT" google/gemma-4-12B-it; do
    step "download $m"
    until python -c "from huggingface_hub import snapshot_download as s; print(s('$m'))"; do
        echo "download failed, retrying in 5 s"; sleep 5
    done
    df -h . | tail -1
done

FOUR_BIT=""
if [ -d out/lora_9b/epoch3 ]; then
    step "training: out/lora_9b/epoch3 exists, skipping"
else
    step "memory check: plain LoRA, bf16 base, 5 steps"
    if python src/train_lora.py --model "$STUDENT" --max-steps 5; then
        echo "bf16 fits"
    else
        echo "bf16 failed (see the error above), falling back to QLoRA"
        FOUR_BIT="--load-4bit"
        python src/train_lora.py --model "$STUDENT" --max-steps 5 $FOUR_BIT
    fi
    echo "${FOUR_BIT:-bf16}" > out/lora_9b_precision.txt
    step "training, 3 epochs ${FOUR_BIT:-bf16}"
    python src/train_lora.py --model "$STUDENT" --epochs 3 --save-every-epoch --out out/lora_9b $FOUR_BIT
fi

step "generate test answers"
STUDENT=$STUDENT TAG=9b BATCH=16 python src/evaluate.py generate
STUDENT=$STUDENT TAG=9b python src/evaluate.py inputs

step "judge: qwen"
JUDGE_ONLY=qwen BATCH=16 python src/kaggle_judge.py judge judge/inputs/eval_9b.jsonl
step "judge: gemma"
JUDGE_ONLY=gemma BATCH=8 python src/kaggle_judge.py judge judge/inputs/eval_9b.jsonl

step "merge and report"
python src/kaggle_judge.py merge out/judged_eval_9b.jsonl out/judged_eval_9b__qwen.jsonl out/judged_eval_9b__gemma.jsonl
STUDENT=$STUDENT TAG=9b python src/evaluate.py report out/judged_eval_9b.jsonl
step "done. Download out/judged_eval_9b.jsonl, out/eval_9b/, out/lora_9b/ and out/lora_9b_precision.txt"
