# Mewing LM

Fine-tune a small model to answer in as few words as possible while keeping the key facts.

The name is a joke: when you mew, your tongue stays on the roof of your mouth, so you barely speak. The idea is the same as prompting a model to be terse, but learned by the model instead of asked for in the prompt. The goal is quality per token.

## Status

Work in progress. The training data is built and filtered (1,128 rows). No model has been trained yet and the student has not been measured.

## Method

1. **Prompts.** Dolly-15k questions without a reference passage, in the categories `open_qa`, `general_qa` and `classification`. 200 prompts are held out as a test set (`prompts/test.jsonl`) and never trained on. The rest are the training pool.
2. **Teacher.** Qwen3.5-9B (4-bit) writes a normal answer of at most 150 words, then rewrites it in at most 20 words, keeping the key facts. The full answer is kept as the reference for what facts must survive. Ten hand-written question and short-answer pairs (`prompts/few_shot.jsonl`) go in the teacher's prompt only. They are not training data.
3. **Filter.** Two steps.
   - Rules (`src/filter.py`): drop cut-off answers, answers under 3 or over 25 words, answers with markdown, and rows where the teacher said it was unsure. 1,399 of 1,500 teacher rows remain.
   - Two judges (`src/kaggle_judge.py`): Qwen3.5-9B and Gemma 4 12B, both 4-bit, from different model families. Each lists 3 to 6 key facts of the full answer, marks which the short answer states, and counts claims the short answer adds. A row is kept only if both judges find at least 70% of the facts kept and no unsupported claim. 1,128 of 1,399 rows remain.
4. **Student.** Qwen3.5-2B, plain LoRA (rank 16, alpha 32, all linear layers), loss on the answer tokens only. Trained locally on `out/train_final.jsonl`.
5. **Evaluation.** Always length and fact retention together, never length alone:
   - average tokens per answer, with the student's own tokenizer
   - fact retention: a judge lists the key points of the full answer and checks how many survive in the short one
   - retention at a length budget
   - baselines: the base model prompted to be brief, and the base model's normal answer
   - controls that must score badly: blank answers, answers with wrong facts, padded answers

## Judge check

Before judging the training rows, both judges scored 300 answers built from the test references, six kinds of answer each. A judge that cannot tell these apart is not usable. Share of answers a judge rates as keeping at least 70% of the facts:

| Answer | n | Qwen | Gemma | Both accept |
|---|---|---|---|---|
| real short answer | 58 | 0.88 | 0.90 | 0.81 |
| full answer as the answer | 58 | 1.00 | 1.00 | 1.00 |
| short answer from another question | 58 | 0.00 | 0.00 | 0.00 |
| blank ("I don't know.") | 57 | 0.04 | 0.02 | 0.00 |
| first 3 words only | 57 | 0.11 | 0.23 | 0.09 |
| real short answer, numbers changed | 12 | 0.33 | 0.33 | 0.25 |

The pass thresholds were set before looking at the results. All of them pass, except that changed numbers still get through (see below).

## Known limits

- Fact retention is measured against the teacher's full answer, not against the truth. The teacher sometimes invents facts about obscure subjects, and a short answer faithful to a wrong full answer still scores well. The two judges read the same full answer, so they cannot catch this either. Example: a row about the shipping company Navibulgar passed both judges with an invented description.
- The judges miss changed numbers. In the control run, 25% of short answers with their numbers changed were accepted by both judges. Only 12 answers had a number, so this rate is rough. Expect a few percent of the training rows to hold a wrong number.
- The 70% retention threshold and the 25-word cap are chosen by hand, not tuned.
- A test set of 200 prompts still has several points of noise.

## Files

- `src/make_split.py` fixes the prompt split.
- `src/kaggle_teacher.py` runs the teacher. Modes: `sample`, `generate`, `test`.
- `src/filter.py` applies the rule filter.
- `src/kaggle_judge.py` builds the judge inputs, runs the two judges, prints the report, merges outputs and writes the final training file.
- `prompts/` holds the few-shot examples and the test prompts.
- `judge/inputs/` holds the rows given to the judges: the training rows and the control answers.

## Data

Prompts come from [Databricks Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k), released under CC BY-SA 3.0. Answers are written by Qwen3.5-9B (Apache 2.0), not taken from Dolly.
