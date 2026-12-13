# Randomly initialized Transformer

RoBERTa-base architecture with **random weights**, trained from scratch on ART as a two-way multiple choice. No
pretrained weights are downloaded or loaded, so the model starts without any language knowledge. It is the control for
the [pretrained model](../pretrained/README.md): the same architecture, tokenizer, input, head and training loop, but
different starting weights and its own tuned hyperparameters. Notebook: [`random_transformer.ipynb`](random_transformer.ipynb).

## Setup

| | |
|---|---|
| Model | [`FacebookAI/roberta-base`](https://huggingface.co/FacebookAI/roberta-base) architecture (12 layers, hidden size 768, 12 heads), **random weights**, `AutoModelForMultipleChoice.from_config` |
| Head | Pooler + linear layer, one score per hypothesis, random like the rest of the model |
| Input | `full`: `<s> O1 </s></s> H O2 </s>` per hypothesis, max. 128 tokens. `hypothesis_only`: `<s> H </s>`, baseline without the observations. Steps under [Input](#input) |
| Tokenization | RoBERTa tokenizer, [`modules/tokenization.py`](../../../modules/tokenization.py), shared with the pretrained model |
| Weights | `weights/roberta-base/` holds only the tokenizer files and `config.json`, no model weights. Best checkpoint per run in `weights/<run name>-<timestamp>/` (ignored by git) |

## Random weights, roberta-base architecture

Notebook sections *Tokenizer* and *Model*:

1. **No weights downloaded.** `snapshot_download("FacebookAI/roberta-base", allow_patterns=["*.json", "*.txt"])` fetches
   the tokenizer files and `config.json`. The weight file (`*.safetensors`) does not match the pattern and is never
   downloaded. The pretrained notebook adds `"*.safetensors"` to the same call.
2. **Architecture from `config.json`.** `AutoConfig.from_pretrained("weights/roberta-base", ...)` reads only that JSON
   file: 12 layers, hidden size 768, 12 attention heads, feed-forward size 3072, vocabulary of 50,265 tokens,
   514 positions, GELU. The notebook's `config` sets the four sizes (`num_hidden_layers`, `hidden_size`,
   `num_attention_heads`, `intermediate_size`) to the same numbers and sets the dropouts.
3. **Random weights.** `AutoModelForMultipleChoice.from_config(...)` builds `RobertaForMultipleChoice` from that
   architecture and initializes every weight instead of loading a checkpoint (transformers `_init_weights`). Linear and
   embedding weights are drawn from Normal(0, 0.02) (`initializer_range` in `config.json`). Biases start at 0, LayerNorm
   weights at 1.
4. **Same start every run.** `L.seed_everything(42)` runs right before `from_config`, so every run with the same config
   starts from the same random weights.

## Comparison with the pretrained model

| | Random (this model) | [Pretrained](../pretrained/README.md) |
|---|---|---|
| Architecture | roberta-base `config.json` | same |
| Starting weights | random, `from_config` | roberta-base checkpoint, `from_pretrained`; only pooler and classifier are new |
| Downloaded files | `*.json`, `*.txt` | `*.json`, `*.txt`, `*.safetensors` |
| Tokenizer and input | `modules/tokenization.py`, max. 128 tokens | same code |
| Head, loss, training loop, evaluation | `MultipleChoiceClassifier`, `fit()`, `evaluate_splits()` | same code |
| Seed, batch size, precision | 42, 16, `16-mixed` | same |
| Optimizer | AdamW, one learning rate (5e-4), cosine schedule | AdamW, body 1e-5 and head 3e-4, linear schedule |
| Other hyperparameters | best run of its own sweep | best run of its own sweep |

## Input

The input is built in `encode()` of [`modules/tokenization.py`](../../../modules/tokenization.py). Both models call this
same function, so they get identical token ids:

1. Each ART example becomes two sequences, one per hypothesis. The first text is `O1`. The second text is `H O2`, the
   hypothesis followed by the second observation, in story order.
2. The RoBERTa tokenizer joins the two texts as `<s> O1 </s></s> H O2 </s>` (byte-level BPE, cased, no
   `token_type_ids`). Above 128 tokens, the longer text is cut first.
3. The collator pads per batch: `input_ids` and `attention_mask` have the shape (batch, 2, tokens).
4. The model scores each sequence: the vector of `<s>` goes through the pooler and the linear layer to one number. A
   softmax runs over the two numbers, and the higher one is the prediction. The loss is cross-entropy against the label.

`hypothesis_only` leaves out O1 and O2 (`<s> H </s>`) and measures how much the hypotheses alone give away.
The RoBERTa format gives the random model no advantage, because it has never seen any text. It uses the format so that
both models get exactly the same input.

## Training

- Cross-entropy over the two hypothesis scores, AdamW, cosine schedule, no warmup in the final run (`warmup_ratio` 0.0)
- Early stopping on `loss/valid`; the checkpoint with the lowest `loss/valid` is evaluated on validation and test
- Seed 42, deterministic: the same config gives the same run
- Hyperparameters in the notebook's `config` dict, the defaults are the best sweep run

## Logged to W&B

Group `random`, tags `project-2`, `random` and the input.

- Run name: `m1-random-transformer-final-best-sweep-<input>-seed42`
- History: `loss/train`, `accuracy/train`, `loss/valid`, `accuracy/valid`, learning rate `lr-AdamW`
- Summary, best checkpoint per split (`valid`, `test`): `loss/<split>`, `accuracy/<split>`, `accuracy/<split>_majority`,
  `accuracy/<split>_label_1`, `accuracy/<split>_label_2`, `bias/<split>_answer_2_share`
- Tables: `predictions/valid`, `predictions/test`, one row per example
- Charts: `confusion/valid`, `confusion/test`

## Sweep

[`sweep.yaml`](sweep.yaml): Bayesian search, 30 runs, maximizes `accuracy/valid`. Swept: `learning_rate`, `warmup_ratio`,
`weight_decay`, `dropout`, `max_epochs`. Runs are named `m1-random-bayes-<swept values>`
