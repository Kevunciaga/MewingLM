"""Fix the Mewing LM prompt split once. Run locally; commit the output.

Writes prompts/test.jsonl: 200 Dolly prompts held out for evaluation, never trained on.
The training pool is the rest, in the same seeded order, rebuilt by pool() in kaggle_teacher.py.
"""

import json
import os
import random

# open_qa, general_qa, classification have facts to keep. creative_writing has no key facts; brainstorming is vague.
CATEGORIES = {"open_qa", "general_qa", "classification"}
N_TEST = 200
HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(HERE, "..", "prompts")


def shuffled_dolly():
    from datasets import load_dataset

    few_shot = {json.loads(line)["prompt"].lower() for line in open(os.path.join(PROMPTS, "few_shot.jsonl"))}
    rows = load_dataset("databricks/databricks-dolly-15k", split="train")
    prompts = sorted({
        r["instruction"].strip() for r in rows
        if r["category"] in CATEGORIES and not r["context"].strip()
        and 10 <= len(r["instruction"]) <= 300 and r["instruction"].strip().lower() not in few_shot
    })
    random.Random(42).shuffle(prompts)
    return prompts


if __name__ == "__main__":
    prompts = shuffled_dolly()
    test, pool = prompts[:N_TEST], prompts[N_TEST:]
    with open(os.path.join(PROMPTS, "test.jsonl"), "w") as f:
        for p in test:
            f.write(json.dumps({"prompt": p}) + "\n")
    print(f"{len(test)} test prompts, {len(pool)} in the training pool")
