# Mewing LM

Fine-tune a small model to answer in as few words as possible while keeping the key facts.

The name is a joke: when you mew, your tongue stays on the roof of your mouth, so you barely speak. The idea is the same as prompting a model to be terse, but learned by the model instead of asked for in the prompt. The goal is quality per token.

## Status

Work in progress. Training data generation is under way. No model has been trained yet and nothing is measured yet.

## Method

1. **Prompts.** Dolly-15k questions without a reference passage, in the categories `open_qa`, `general_qa` and `classification`. 200 prompts are held out as a test set (`prompts/test.jsonl`) and never trained on. The rest are the training pool.
2. **Teacher.** Qwen3.5-9B (4-bit) writes a normal answer of at most 150 words, then rewrites it in at most 20 words, keeping the key facts. The full answer is kept as the reference for what facts must survive. Ten hand-written question and short-answer pairs (`prompts/few_shot.jsonl`) go in the teacher's prompt only. They are not training data.
3. **Filter.** Keep short answers that still hold the key facts. Drop rows whose full answer was cut off.
4. **Student.** LoRA fine-tune of a small model (Qwen3.5-2B or LFM3-1.7B, not yet chosen).
5. **Evaluation.** Always length and fact retention together, never length alone:
   - average tokens per answer, with the student's own tokenizer
   - fact retention: a judge lists the key points of the full answer and checks how many survive in the short one
   - retention at a length budget
   - baselines: the base model prompted to be brief, and the base model's normal answer
   - controls that must score badly: blank answers, answers with wrong facts, padded answers

## Known limits

- Fact retention is measured against the teacher's full answer, not against the truth. The teacher sometimes invents facts about obscure subjects, and a short answer faithful to a wrong full answer still scores well. The filter needs a separate check for this.
- A test set of 200 prompts still has several points of noise.

## Files

- `src/make_split.py` fixes the prompt split.
- `src/kaggle_teacher.py` runs the teacher. Modes: `sample`, `generate`, `test`.
- `prompts/` holds the few-shot examples and the test prompts.

## Data

Prompts come from [Databricks Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k), released under CC BY-SA 3.0. Answers are written by Qwen3.5-9B (Apache 2.0), not taken from Dolly.
