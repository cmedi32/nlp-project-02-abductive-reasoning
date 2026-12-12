# Pretrained Transformer (fine-tuned)

RoBERTa-base fine-tuned on ART as a two-way multiple choice. Notebook: [`pretrained_transformer.ipynb`](pretrained_transformer.ipynb).

## Setup

| | |
|---|---|
| Model | [`FacebookAI/roberta-base`](https://huggingface.co/FacebookAI/roberta-base), pretrained weights, `AutoModelForMultipleChoice.from_pretrained` |
| Head | Pooler + linear layer, one score per hypothesis, newly initialized |
| Input | `config["input"]`. `full`: one pair per hypothesis, `<s> O1 </s></s> H O2 </s>`, truncated to `max_length` tokens. `hypothesis_only`: `<s> H </s>`, baseline without the observations, see [Results](#results) |
| Tokenization | [`modules/tokenization.py`](../../../modules/tokenization.py), shared with the random model, `DataCollatorForMultipleChoice` pads per batch |
| Weights | Downloaded to `weights/roberta-base/`, best checkpoint per run in `weights/<run name>-<timestamp>/` (weights only, ignored by git) |

## Training

- Cross-entropy over the two hypothesis scores, AdamW with two learning rates: `learning_rate` for the roberta-base weights
  (embeddings and encoder, not frozen), `head_learning_rate` for the newly initialized pooler and classifier
- Linear schedule with warmup (`get_scheduler`) for both learning rates
- Validation every `val_check_interval` epochs, early stopping on `loss/valid` (`patience` counts validation checks)
- The checkpoint with the lowest `loss/valid` is evaluated on validation and test
- Seeded and deterministic: `L.seed_everything(seed)` before the model, `deterministic=True` in `fit()`, the same seed
  gives the same run (checked on 2026-12-12: a repeated pretrained run gave identical probabilities on valid and test).
  Where each is set: [README, Reproducibility](../../../README.md#reproducibility)
- All hyperparameters are in the `config` dict of the notebook, the defaults of a notebook run. A sweep run replaces the
  keys listed in `sweep.yaml`, the W&B run cell prints which of the two it is and the values in use
- Model and training code are identical to the random model, only the weight loading and the second learning rate differ

## Logged to W&B

Group `pretrained`, tags `project-2`, `pretrained`, `roberta-base` and the input (`full` or `hypothesis_only`).

- Run name: `m2-pretrained-roberta-base-<input>-seed<seed>`, e.g. `m2-pretrained-roberta-base-full-seed42`
- History, the four training curves only: `loss/train`, `accuracy/train` (batch value every `log_every_n_steps`),
  `loss/valid`, `accuracy/valid` (every validation check)
- Summary, the best checkpoint per split (`valid`, `test`): `loss/<split>`, `accuracy/<split>`, `accuracy/<split>_majority`,
  `accuracy/<split>_label_1`, `accuracy/<split>_label_2`, `bias/<split>_answer_2_share`; `best/checkpoint`, `early_stopping/stopped_epoch`.
  There `loss/valid` and `accuracy/valid` are the best checkpoint's values, not the last point of the curve; `loss/<split>`
  is the cross-entropy without label smoothing, `accuracy/<split>_majority` the majority baseline
- Artifact: reference to the best checkpoint (path, size, checksum, no upload), alias `best`, notebook runs only
- Tables: `predictions/valid`, `predictions/test`, one row per example: `example` (position in the split), O1, O2, H1, H2,
  `label`, `p_hypothesis_1`, `p_hypothesis_2`, `answer`, `correct` (`label` and `answer`: 0 = hypothesis 1, 1 = hypothesis 2)

## Sweep

[`sweep.yaml`](sweep.yaml): Bayesian search, 30 runs, maximizes `accuracy/valid`. Swept: `learning_rate`, `head_learning_rate`,
`warmup_ratio`, `weight_decay`, `dropout`, `max_epochs`; fixed: `patience`; all other keys keep the notebook defaults.
The comments in `sweep.yaml` explain the learning rate ranges.
Runs are named `m2-pretrained-roberta-base-bayes-<swept values>` and log the same metrics and tables as a notebook run. Their checkpoints
are deleted, so there is no artifact. Choose the best run by `accuracy/valid` and report its `accuracy/test`: picking by test
would make the reported test accuracy optimistic.

Last sweep `gd5w0mp7` (30 runs, 2026-12-12): best run `zznuusu7`, `accuracy/valid` 0.905, with learning rate 1e-5, head 1e-3,
warmup 0.1, weight decay 0.1, 3 epochs. These are now the notebook defaults. The sweep ran before the dropout fix, so
dropout was off in every run (two runs that differ only in `dropout` have identical results): the defaults set `dropout`
and `attention_dropout` to 0.0, which repeats the best run. The top four runs lie within 0.4 pp, well inside the
noise of the 1000 validation examples.

## Results

Previous notebook defaults (learning rate 1e-5, head 1e-3, warmup 0.1, weight decay 0.01, dropout 0.1, 5 epochs), seed 42,
best checkpoint, 2026-12-12. W&B runs `kpqgbpew` (full) and `obqdgv6z` (hypothesis only). Not yet run with the current
defaults from the sweep.

| Input | valid | test |
|---|---|---|
| Majority label | 0.5080 | 0.5098 |
| Hypothesis only (baseline: the model never sees O1 and O2) | 0.7820 | 0.5927 |
| Full: O1, H, O2 | 0.8870 | 0.6384 |
| Gain from the observations | +10.5 pp | +4.6 pp |

- Most of the valid accuracy is reached without the story: the hypotheses alone are 27 pp above the majority baseline.
  The observations add 10.5 pp on valid and 4.6 pp on test.
- Test is much harder than valid for both inputs (−24.9 pp full, −18.9 pp hypothesis only): what the hypotheses alone
  give on valid carries over much less to test.
- One seed per input. The 95% interval of a single accuracy is about ±2.5 pp on valid and on test.
- Before the dropout fix (same defaults, dropout off): valid 0.8840, test 0.6116.

## Known weak spots

- Fixed on 2026-12-12: `from_pretrained` returns the model in eval mode and Lightning 2.6 keeps each module's mode, so
  dropout was off during training. All earlier runs, including the sweep, trained without dropout: the swept `dropout`
  had no effect. `fit()` now calls `model.train()`; results from before the fix are not comparable
- The validation split has 1000 examples: accuracy differences of 1 to 2 pp between runs are within noise
- `max_epochs` also sets the length of the learning rate schedule: when early stopping ends training, the rate has not fully decayed
- Weight decay applies to all parameters, including biases and LayerNorm
- `MultipleChoiceClassifier` reads the notebook's global `config`: checkpoints load through the trainer (`ckpt_path="best"`), not `load_from_checkpoint`
- The checkpoint artifact is a local reference, it cannot be downloaded on another machine
