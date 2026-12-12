# LLM

Prompted Qwen3-8B on ART. No training, no fine-tuning. Notebook: [`llm.ipynb`](llm.ipynb).

## Setup

| | |
|---|---|
| Model | [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B), thinking mode off |
| Quantization | bitsandbytes 4-bit NF4, double quant, float16 compute |
| Footprint | Batch size 1, logits only for the last position, peak ~5.9 GiB VRAM |
| Weights | Downloaded by the notebook to `weights/Qwen3-8B/` (~16 GB, ignored by git) |
| Splits | Baseline: validation, test. Prompt engineering: test only |

## Method

Every prompt is scored the same way: one forward pass, and only two output tokens count, the logits of the two answer
tokens (`"1"` / `"2"`, or `"A"` / `"B"`) at the first position of the reply. Their softmax gives `p_hypothesis_1` and
`p_hypothesis_2`, the higher one is the answer.

### Baseline

The standard prompt (version 1) contains O1, O2 and both hypotheses in one user message with a plain question.
On the validation split it shows a strong position (recency) bias: it answers "2" in 62% of the cases (labels: 49%),
with 97% accuracy when hypothesis 2 is correct, but only 72% when hypothesis 1 is.

### Prompt engineering approaches

The approach is set by hand in the prompt section of the notebook (`APPROACH = 1` … `5`), then all cells run as before:
one prompt, one W&B run per execution, test set only. The prompts were written before the runs and not tuned on the test set.

The approach only changes the prompt section, the rest of the flow stays the baseline's: `format_prompt` adds the system
prompt and, for few-shot, the demonstrations as earlier chat turns; `predict` scores a second time with swapped hypotheses
when `BOTH_ORDERS` is set.

| Approach | Name | Techniques |
|---|---|---|
| 1 | instructions | System role, definition of abductive reasoning, explicit plausibility criteria (consistent with O1, makes O2 likely, no contradictions, fewest extra assumptions), strict one-digit answer format |
| 2 | few-shot | Approach 1 + 8 solved train examples (balanced labels, seed 42) as earlier user / assistant chat turns |
| 3 | order debiasing | Approach 1, scored with the hypotheses in both orders, the probabilities per hypothesis averaged |
| 4 | story infilling | Reformulated as a three-sentence story with a missing middle sentence, options A / B instead of 1 / 2 |
| 5 | combined | Approach 1 + 2 + 3: system instructions, 8-shot, both orders |

### Hypothesis-only baseline

`INPUT = "hypothesis_only"` (next to `APPROACH`, default `"full"`) replaces the system prompt and the template with
versions without O1 and O2: the model only sees the two hypotheses. Shots and both orders stay those of `APPROACH`, so
with `APPROACH = 3` it is scored like the best prompt. It measures how much of the accuracy is reached without the
story. Not run yet.

## Logged to W&B

Project `nlp-project-02-abductive-reasoning`, group `llm-prompt-engineering`, tags `test-set`, `prompt-engineering`, `approach-<n>`
and the input (`full` or `hypothesis_only`).

- Run names: `m3-qwen3-8b-nf4-test-prompt-engineering-approach1` … `approach5`, the notes start with "On test set, prompt engineering approach n of 5".
  Hypothesis-only: `m3-qwen3-8b-nf4-test-hypothesis-only-approach<n>`, the notes start with "Hypothesis-only baseline"
- Config: model, quantization, input, approach number and name, system prompt, prompt template, answer tokens, number of shots, both orders
- Summary: `accuracy/test`, `accuracy/test_label_1`, `accuracy/test_label_2`, `accuracy/majority`, `bias/answer_2_share`, `vram/peak_gib`
- Table: `predictions/test`

The five logged runs were produced in one loop over all approaches, with the same prompts and the same scoring (checked: identical
probabilities). They additionally contain `answer_mass/mean` (probability of the two answer tokens over the whole vocabulary),
`accuracy/baseline` and `runtime/seconds`, and a `techniques` list in the config.

## Results

Baseline: validation 0.8440, test 0.7422 (run `m3-qwen3-8b-nf4-zeroshot-prompt1`). Prompt engineering, test set only
(1532 examples, majority baseline 0.5098):

| Run | Test accuracy | vs. baseline | Accuracy, H1 correct | Accuracy, H2 correct | Answers "2" | Runtime |
|---|---|---|---|---|---|---|
| baseline, zero-shot prompt 1 | 0.7422 | – | – | – | – | – |
| approach 1, instructions | 0.5849 | −15.7 pp | 0.9898 | 0.1638 | 8.6% | 337 s |
| approach 2, few-shot | 0.6860 | −5.6 pp | 0.4776 | 0.9028 | 70.9% | 791 s |
| **approach 3, order debiasing** | **0.7813** | **+3.9 pp** | 0.7849 | 0.7776 | 49.1% | 678 s |
| approach 4, story infilling | 0.6991 | −4.3 pp | 0.7081 | 0.6897 | 48.7% | 255 s |
| approach 5, combined | 0.7689 | +2.7 pp | 0.7682 | 0.7696 | 49.5% | 1638 s |

`answer_mass` is 1.0000 in every run: the reply always starts with one of the two answer tokens.

Findings:

- **Position bias dominates every single-order prompt.** The instruction prompt (approach 1) flips the baseline's lean
  towards "2" into a lean towards "1" (91% of the answers), the few-shot turns (approach 2) push it back to "2" (71%).
  Both are near perfect on the favoured slot and fall below the baseline overall.
- **Order debiasing is the most effective technique** (approach 3, +3.9 pp). With every hypothesis seen once in each slot,
  the answers are balanced and the accuracy is the same for both labels.
- **Few-shot on top of order debiasing does not help** (approach 5, 0.7689 vs. 0.7813) and takes 2.4 times as long.
  The difference of 1.2 pp is about one standard error (≈ 1.1 pp at n = 1532), so the two are on par.
- **The story reformulation removes the bias** without a second pass (49% "2"), but separates the hypotheses worse (approach 4).

## Known weak spots

- One run per approach. Scoring is deterministic, but the few-shot demonstrations are a single draw (seed 42); other
  demonstrations or another order could shift the position bias and the accuracy.
- Prompts were not tuned on the validation split, the approaches were fixed before the test runs. Only the order debiasing
  was motivated by the baseline's validation predictions.
- The approaches were compared on test only: the accuracy of the best one is a best of five on test and slightly
  optimistic
- No reasoning: thinking mode is off and only the first answer token is scored. Generating a chain of thought for every
  example is too slow on an 8 GB GPU at batch size 1.
- Batch size 1 is slow, but keeps the memory use minimal. During the long runs the GPU reached its 83 °C target temperature
  and lowered its clock by ~5%, which affects only the runtime.
