# Mewing LM

Fine-tune a small model to answer in as few words as possible while keeping the key facts.

The name is a joke: when you mew, your tongue stays on the roof of your mouth, so you barely speak. The idea is the same as prompting a model to be terse, but learned by the model instead of asked for in the prompt. The goal is quality per token.

## Status

Work in progress. The training data is built and filtered (1,128 rows), a first LoRA student is trained and measured. It beats the base model prompted to be brief, but not by a margin the test set can confirm (see Results).

## Method

1. **Prompts.** Dolly-15k questions without a reference passage, in the categories `open_qa`, `general_qa` and `classification`. 200 prompts are held out as a test set (`prompts/test.jsonl`) and never trained on. The rest are the training pool.
2. **Teacher.** Qwen3.5-9B (4-bit) writes a normal answer of at most 150 words, then rewrites it in at most 20 words, keeping the key facts. The full answer is kept as the reference for what facts must survive. Ten hand-written question and short-answer pairs (`prompts/few_shot.jsonl`) go in the teacher's prompt only. They are not training data.
3. **Filter.** Two steps.
   - Rules (`src/filter.py`): drop cut-off answers, answers under 3 or over 25 words, answers with markdown, and rows where the teacher said it was unsure. 1,399 of 1,500 teacher rows remain.
   - Two judges (`src/kaggle_judge.py`): Qwen3.5-9B and Gemma 4 12B, both 4-bit, from different model families. Each lists 3 to 6 key facts of the full answer, marks which the short answer states, and counts claims the short answer adds. A row is kept only if both judges find at least 70% of the facts kept and no unsupported claim. 1,128 of 1,399 rows remain.
4. **Student.** Qwen3.5-2B, plain LoRA (rank 16, alpha 32, dropout 0.05, all linear layers), loss on the answer tokens only, learning rate 2e-4, effective batch 16. Trained locally on `out/train_final.jsonl` (1,072 rows for training, 56 for validation), about 1.3 minutes per epoch on a laptop GPU.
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

## Results

The test set is the 195 held-out prompts whose teacher reference answer was not cut off. Every answer uses greedy decoding with at most 300 new tokens. Both judges score every answer against the teacher's full answer. An answer is accepted when both judges find at least 70% of the facts kept and no unsupported claim.

| Answer | tokens | cut off | retention (Qwen) | retention (Gemma) | accepted by both | accepted, 40 tokens or fewer |
|---|---|---|---|---|---|---|
| base model, normal answer | 242.5 | 119 | 0.61 | 0.62 | n/a | n/a |
| base model, told to be brief | 28.5 | 4 | 0.50 | 0.55 | 0.19 ±0.06 | 0.18 |
| LoRA, 1 epoch | 28.0 | 3 | 0.56 | 0.60 | 0.24 ±0.06 | 0.24 |
| LoRA, 3 epochs | 25.4 | 0 | 0.59 | 0.65 | 0.26 ±0.06 | 0.25 |
| teacher's short answer | 23.5 | 0 | 0.91 | 0.96 | 0.82 ±0.05 | 0.79 |

± is a 95% range. The "brief" prompt asks for the fewest words that keep every key fact, at most 20 words, plain text. The base model's normal answer is cut off at 300 tokens in 119 of 195 cases, so its length is understated and only its retention is comparable.

What this shows:

- **LoRA vs prompting.** On the same 195 prompts, 23 answers were accepted only for the 1-epoch LoRA and 13 only for the brief prompt (sign test p = 0.13). The direction holds for each judge alone (Qwen 26 to 18, Gemma 27 to 16), so it is not one judge preferring its own family. It is not significant at this test size.
- **Length.** The LoRA answers are no shorter than the brief prompt's (28.0 vs 28.5 tokens). The gain is in what the short answer keeps, not in length.
- **Epochs.** The 1-epoch adapter was chosen in advance because validation loss rose after epoch 1 (1.57, 1.66, 1.90). The 3-epoch adapter still scored slightly better and shorter. Validation loss on teacher text was a poor guide to answer quality here.
- **The student's ceiling.** The base model's own long answer keeps only about 61% of the teacher's facts. The LoRA answers keep 56% to 65% in a tenth of the tokens, close to that level. Most of the gap to the teacher (0.82) is facts the 2B model does not know, which training on short answers cannot add.
- **Teacher advantage.** The teacher's short answer is a rewrite of the reference itself, so its score is an upper bound, not a fair rival.

Token counts for the models include the end-of-turn token. The teacher's do not, about 1 token of difference.

## Known limits

- Fact retention is measured against the teacher's full answer, not against the truth. The teacher sometimes invents facts about obscure subjects, and a short answer faithful to a wrong full answer still scores well. The two judges read the same full answer, so they cannot catch this either. Example: a row about the shipping company Navibulgar passed both judges with an invented description.
- The judges miss changed numbers. In the control run, 25% of short answers with their numbers changed were accepted by both judges. Only 12 answers had a number, so this rate is rough. Expect a few percent of the training rows to hold a wrong number.
- The 70% retention threshold and the 25-word cap are chosen by hand, not tuned.
- A test set of 195 prompts has about 6 points of noise on the accepted share, more than the LoRA gain measured.
- Greedy decoding makes the 2B model repeat itself on some list questions until the token limit.
- Retention against the teacher's reference also penalises a student answer that is correct but names different facts than the teacher chose.

## Files

- `src/make_split.py` fixes the prompt split.
- `src/kaggle_teacher.py` runs the teacher. Modes: `sample`, `generate`, `test`.
- `src/filter.py` applies the rule filter.
- `src/kaggle_judge.py` builds the judge inputs, runs the two judges, prints the report, merges outputs and writes the final training file.
- `src/train_lora.py` trains the LoRA student.
- `src/evaluate.py` generates the test answers, builds the judge input and prints the results table.
- `prompts/` holds the few-shot examples and the test prompts.
- `judge/inputs/` holds the rows given to the judges: the training rows, the control answers and the test answers.

## Data

Prompts come from [Databricks Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k), released under CC BY-SA 3.0. Answers are written by Qwen3.5-9B (Apache 2.0), not taken from Dolly.
