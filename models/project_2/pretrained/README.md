# Pretrained Transformer (fine-tuned)

RoBERTa-base fine-tuned on ART as a two-way multiple choice. Notebook: [`pretrained_transformer.ipynb`](pretrained_transformer.ipynb).

## Setup

| | |
|---|---|
| Model | [`FacebookAI/roberta-base`](https://huggingface.co/FacebookAI/roberta-base), pretrained weights, `AutoModelForMultipleChoice.from_pretrained` |
| Head | Pooler + linear layer, one score per hypothesis, newly initialized |
| Input | One pair per hypothesis: `<s> O1 </s></s> H O2 </s>`, truncated to `max_length` tokens |
| Tokenization | [`modules/tokenization.py`](../../../modules/tokenization.py), shared with the random model, `DataCollatorForMultipleChoice` pads per batch |
| Weights | Downloaded to `weights/roberta-base/`, best checkpoint per run in `weights/<run name>-<timestamp>/` (weights only, ignored by git) |

## Training

- Cross-entropy over the two hypothesis scores, AdamW with two learning rates: `learning_rate` for the roberta-base weights
  (embeddings and encoder, not frozen), `head_learning_rate` for the newly initialized pooler and classifier
- Linear schedule with warmup (`get_scheduler`) for both learning rates
- Validation every `val_check_interval` epochs, early stopping on `loss/valid` (`patience` counts validation checks)
- The checkpoint with the lowest `loss/valid` is evaluated on validation and test
- All hyperparameters are in the `config` dict of the notebook, the defaults of a notebook run. A sweep run replaces the
  keys listed in `sweep.yaml`, the W&B run cell prints which of the two it is and the values in use
- Model and training code are identical to the random model, only the weight loading and the second learning rate differ

## Logged to W&B

Group `pretrained`, tags `project-2`, `pretrained`, `roberta-base`.

- Run name: `m2-pretrained-roberta-base-lr<learning rate>-bs<batch size>-ep<max epochs>`
- History: `loss/train_step`, `accuracy/train_step` (every `log_every_n_steps`), `loss/train_epoch`, `accuracy/train_epoch`,
  `loss/valid`, `accuracy/valid`, `lr-AdamW/pg1` (body), `lr-AdamW/pg2` (head); after training `loss/valid`, `accuracy/valid` of the best checkpoint and `loss/test`, `accuracy/test`
- Logged once after training (history and summary, so every chart has a point): `best/loss_valid`, `best/checkpoint`,
  `early_stopping/stopped_epoch`, `accuracy/majority`; per split (`valid`, `test`) `accuracy/<split>`, `accuracy/<split>_label_1`,
  `accuracy/<split>_label_2`, `bias/<split>_answer_2_share`
- Artifact: reference to the best checkpoint (path, size, checksum, no upload), alias `best`
- Tables: `predictions/valid`, `predictions/test`, one row per example: `example` (position in the split), O1, O2, H1, H2,
  `label`, `p_hypothesis_1`, `p_hypothesis_2`, `answer`, `correct` (`label` and `answer`: 0 = hypothesis 1, 1 = hypothesis 2)

## Sweep

[`sweep.yaml`](sweep.yaml): Bayesian search, 30 runs, maximizes `accuracy/valid`. Swept: `learning_rate`, `head_learning_rate`,
`warmup_ratio`, `weight_decay`, `dropout`, `max_epochs`; fixed: `patience`; all other keys keep the notebook defaults.
The comments in `sweep.yaml` explain the learning rate ranges.
Runs are named `m2-pretrained-roberta-base-bayes-<swept values>`, their checkpoints are deleted, no artifact and no predictions.

## Known weak spots

- The validation split has 1000 examples: accuracy differences of 1 to 2 pp between runs are within noise
- `max_epochs` also sets the length of the learning rate schedule: when early stopping ends training, the rate has not fully decayed
- Weight decay applies to all parameters, including biases and LayerNorm
- `MultipleChoiceClassifier` reads the notebook's global `config`: checkpoints load through the trainer (`ckpt_path="best"`), not `load_from_checkpoint`
- The checkpoint artifact is a local reference, it cannot be downloaded on another machine
