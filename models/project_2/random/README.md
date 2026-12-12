# Randomly initialized Transformer

RoBERTa-base architecture with random weights, trained from scratch on ART as a two-way multiple choice.
Notebook: [`random_transformer.ipynb`](random_transformer.ipynb).

## Setup

| | |
|---|---|
| Model | Architecture from the [`FacebookAI/roberta-base`](https://huggingface.co/FacebookAI/roberta-base) `config.json`, sizes from the notebook config (`num_hidden_layers`, `hidden_size`, `num_attention_heads`, `intermediate_size`, defaults: roberta-base sizes), `AutoModelForMultipleChoice.from_config` |
| Initialization | Linear and embedding weights ~ N(0, 0.02), biases 0, LayerNorm 1 / 0, reproducible through `seed` |
| Head | Pooler + linear layer, one score per hypothesis |
| Input | `config["input"]`. `full`: one pair per hypothesis, `<s> O1 </s></s> H O2 </s>`, truncated to `max_length` tokens. `hypothesis_only`: `<s> H </s>`, baseline without the observations, see [Results](#results) |
| Tokenization | RoBERTa tokenizer, [`modules/tokenization.py`](../../../modules/tokenization.py), identical to the pretrained model |
| Weights | Only tokenizer and config downloaded to `weights/roberta-base/` (no pretrained weights), best checkpoint per run in `weights/<run name>-<timestamp>/` (weights only, ignored by git) |

Tokenizer, input and model code are the same as in the pretrained model. The optimizer differs: one learning rate and a
cosine schedule here, two learning rates and a linear schedule in the pretrained model.

## Training

- Cross-entropy over the two hypothesis scores, AdamW, cosine schedule with warmup (`get_scheduler`)
- Validation every `val_check_interval` epochs, early stopping on `loss/valid` (`patience` counts validation checks)
- The checkpoint with the lowest `loss/valid` is evaluated on validation and test
- Seeded and deterministic: `L.seed_everything(seed)` before the model, `deterministic=True` in `fit()`, the same seed
  gives the same run (checked on 2026-12-12: a repeated pretrained run gave identical probabilities on valid and test).
  Where each is set: [README, Reproducibility](../../../README.md#reproducibility)
- All hyperparameters are in the `config` dict of the notebook, the defaults of a notebook run. A sweep run replaces the
  keys listed in `sweep.yaml`, the W&B run cell prints which of the two it is and the values in use

## Logged to W&B

Group `random`, tags `project-2`, `random` and the input (`full` or `hypothesis_only`).

- Run name: `m1-random-transformer-<input>-seed<seed>`, e.g. `m1-random-transformer-full-seed42`
- History, the four training curves only: `loss/train`, `accuracy/train` (batch value every `log_every_n_steps`),
  `loss/valid`, `accuracy/valid` (every validation check)
- Summary, the best checkpoint per split (`valid`, `test`): `loss/<split>`, `accuracy/<split>`, `accuracy/<split>_majority`,
  `accuracy/<split>_label_1`, `accuracy/<split>_label_2`, `bias/<split>_answer_2_share`; `best/checkpoint`, `early_stopping/stopped_epoch`.
  There `loss/valid` and `accuracy/valid` are the best checkpoint's values, not the last point of the curve; `loss/<split>`
  is the cross-entropy without label smoothing, `accuracy/<split>_majority` the majority baseline
- Artifact: reference to the best checkpoint (path, size, checksum, no upload), alias `best`, notebook runs only
- Tables: `predictions/valid`, `predictions/test`, one row per example: `example` (position in the split), O1, O2, H1, H2, `label`,
  `p_hypothesis_1`, `p_hypothesis_2`, `answer`, `correct` (`label` and `answer`: 0 = hypothesis 1, 1 = hypothesis 2)

## Sweep

[`sweep.yaml`](sweep.yaml): Bayesian search, 30 runs, maximizes `accuracy/valid`. Swept: `learning_rate`, `warmup_ratio`,
`weight_decay`, `dropout`, `max_epochs`; fixed: `patience` and the architecture sizes; all other keys keep the notebook defaults.
The comments in `sweep.yaml` explain the learning rate range.
Runs are named `m1-random-bayes-<swept values>` and log the same metrics and tables as a notebook run. Their checkpoints
are deleted, so there is no artifact. Choose the best run by `accuracy/valid` and report its `accuracy/test`: picking by test
would make the reported test accuracy optimistic.

## Results

Pending: the full and the hypothesis-only run with the current code (seeded, new logging) have not been run to the end yet.

## Known weak spots

- 124M parameters trained on 16,801 examples
- Optimizer settings are fine-tuning defaults (AdamW betas 0.9 / 0.999), not RoBERTa's pretraining recipe (betas 0.9 / 0.98, eps 1e-6)
- 16-bit mixed precision from scratch can be less stable than bf16
- The validation split has 1000 examples: accuracy differences of 1 to 2 pp between runs are within noise
- `max_epochs` also sets the length of the learning rate schedule: when early stopping ends training, the rate has not fully decayed
- Weight decay applies to all parameters, including biases and LayerNorm
- `MultipleChoiceClassifier` reads the notebook's global `config`: checkpoints load through the trainer (`ckpt_path="best"`), not `load_from_checkpoint`
