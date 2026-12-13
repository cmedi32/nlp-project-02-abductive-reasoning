# LLM

Prompted Qwen3-8B on ART, no training. Notebook: [`llm.ipynb`](llm.ipynb).

## Setup

| | |
|---|---|
| Model | [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B), thinking mode off |
| Quantization | bitsandbytes 4-bit NF4, double quant, float16 compute |
| Footprint | Batch size 1, peak ~5.8 GiB VRAM |
| Weights | `weights/Qwen3-8B/` (~16 GB, ignored by git) |
| Splits | Prompt engineering: test. Final run: validation and test |

## Method

One forward pass per prompt. The softmax over the logits of the two answer tokens (`"1"` / `"2"`, or `"A"` / `"B"`) at the
first position of the reply gives `p_hypothesis_1` and `p_hypothesis_2`, the higher one is the answer. Every reply is
therefore a valid answer, there are no parse failures.

The approach is set with `APPROACH` in the notebook, the default is `BEST_APPROACH` = 3. Final run in W&B:
`m3-qwen3-8b-nf4-valid-test-final-best-prompt-approach3-order-debiasing`.

| Approach | Name | Techniques |
|---|---|---|
| 1 | instructions | System role, definition of abductive reasoning, plausibility criteria, one-digit answer format |
| 2 | few-shot | Approach 1 + 8 solved train examples as earlier chat turns |
| 3 | order debiasing | Approach 1, scored with the hypotheses in both orders, probabilities averaged |
| 4 | story infilling | Three-sentence story with a missing middle sentence, options A / B |
| 5 | combined | Approach 1 + 2 + 3 |

Hypothesis-only baseline: `INPUT = "hypothesis_only"` leaves O1 and O2 out of the prompt, scored like `APPROACH`.