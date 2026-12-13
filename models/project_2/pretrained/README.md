# Pretrained Transformer (fine-tuned)

RoBERTa-base fine-tuned on ART as a two-way multiple choice. Notebook: [`pretrained_transformer.ipynb`](pretrained_transformer.ipynb).

## Setup

| | |
|---|---|
| Model | [`FacebookAI/roberta-base`](https://huggingface.co/FacebookAI/roberta-base), pretrained weights, `AutoModelForMultipleChoice.from_pretrained` |
| Head | Pooler + linear layer, one score per hypothesis, newly initialized |
| Input | `full`: `<s> O1 </s></s> H O2 </s>` per hypothesis, max. 128 tokens. `hypothesis_only`: `<s> H </s>`, baseline without the observations. Why this format fits the pretrained weights: [Input and pretraining](#input-and-pretraining) |
| Tokenization | RoBERTa tokenizer, [`modules/tokenization.py`](../../../modules/tokenization.py), shared with the random model |
| Weights | `weights/roberta-base/`, best checkpoint per run in `weights/<run name>-<timestamp>/` (ignored by git) |

## Input and pretraining

The input uses the special tokens RoBERTa saw in pretraining and the multiple-choice setup its authors used for
fine-tuning. Quotes are verbatim; the sources are listed under [References](#references).

| Fact | Source |
|---|---|
| **Pretraining data.** "We consider five English-language corpora of varying sizes and domains, totaling over 160GB of uncompressed text." These are BookCorpus plus English Wikipedia (16GB), CC-News (76GB), OpenWebText (38GB) and Stories (31GB) | Liu et al. (2019), §3.2 |
| **Pretraining input.** "Each input is packed with full sentences sampled contiguously from one or more documents" … "add an extra separator token between documents." RoBERTa is trained with "full-sentences without NSP loss" | Liu et al. (2019), §4.2 and §5 |
| **Multiple-choice fine-tuning.** "We modify RoBERTa for this task by concatenating each candidate answer with the corresponding question and passage. We then encode each of these four sequences and pass the resulting [CLS] representations through a fully-connected layer" | Liu et al. (2019), §5.3 (RACE) |
| **No segment embeddings.** "RoBERTa doesn't have token_type_ids so you don't need to indicate which token belongs to which segment. Separate your segments with the separation token tokenizer.sep_token or </s>." The roberta-base `config.json` has `type_vocab_size` 1 | Hugging Face RoBERTa docs, Notes |
| **Pair format.** For two texts, the RoBERTa tokenizer builds `<s> A </s></s> B </s>` through its post-processor `RobertaProcessing` | transformers 5.17.0, `tokenization_roberta.py`; checked with the tokenizer in `weights/roberta-base/` |

How this model uses it:

- As in RACE (§5.3), each candidate gets its own sequence, here each hypothesis. Each sequence is scored from its first
  token (`<s>`, BERT's `[CLS]`) through the pooler and a linear layer.
- `</s>` separates O1 from `H O2` and ends the sequence; it is the separator token from pretraining. There are no
  segment ids, as in pretraining.
- The pretraining data contains narrative text (BookCorpus, Stories). ART consists of short everyday stories, based on
  ROCStories ([Data](../../../README.md#data)).
- The random model gets exactly the same input
  ([comparison](../random/README.md#comparison-with-the-pretrained-model)). It differs in the starting weights and in its
  own sweep hyperparameters.

Not claimed:

- That RoBERTa saw ART or ROCStories during pretraining. The paper does not list them among its corpora.
- That RoBERTa saw this exact template in pretraining. `<s> A </s></s> B </s>` is the tokenizer's format for two texts.
  For pretraining, the paper only describes "an extra separator token between documents".

## Training

- Cross-entropy over the two hypothesis scores, AdamW with two learning rates: `learning_rate` for the pretrained body
  (not frozen), `head_learning_rate` for the new pooler and classifier; linear schedule, no warmup in the final run
  (`warmup_ratio` 0.0)
- Early stopping on `loss/valid`; the checkpoint with the lowest `loss/valid` is evaluated on validation and test
- Seed 42, deterministic: the same config gives the same run
- Hyperparameters in the notebook's `config` dict, the defaults are the best sweep run
- Same code as the random model, except the weight loading and the second learning rate

## Logged to W&B

Group `pretrained`, tags `project-2`, `pretrained`, `roberta-base` and the input.

- Run name: `m2-pretrained-roberta-base-final-best-sweep-<input>-seed42`
- History: `loss/train`, `accuracy/train`, `loss/valid`, `accuracy/valid`, learning rates `lr-AdamW/body` and `lr-AdamW/head`
- Summary, best checkpoint per split (`valid`, `test`): `loss/<split>`, `accuracy/<split>`, `accuracy/<split>_majority`,
  `accuracy/<split>_label_1`, `accuracy/<split>_label_2`, `bias/<split>_answer_2_share`
- Tables: `predictions/valid`, `predictions/test`, one row per example
- Charts: `confusion/valid`, `confusion/test`

## References

- Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019).
  *RoBERTa: A Robustly Optimized BERT Pretraining Approach*. arXiv:1907.11692. https://arxiv.org/abs/1907.11692
  (section numbers as in https://arxiv.org/html/1907.11692v1)
- Hugging Face. *RoBERTa*, Transformers documentation, section Notes.
  https://huggingface.co/docs/transformers/model_doc/roberta
