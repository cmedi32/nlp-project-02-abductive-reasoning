"""Tokenization shared by the random and the pretrained Transformer."""
from torch.utils.data import DataLoader
from transformers import DataCollatorForMultipleChoice

INPUTS = {  # config["input"] -> line for the W&B run notes
    "full": "Input: O1, H and O2, one pair per hypothesis.",
    "hypothesis_only": "Input: the hypotheses only, O1 and O2 are left out (hypothesis-only baseline).",
}


def encode(batch, tokenizer, max_length, hypothesis_only=False):
    # full: one pair per hypothesis, <s> O1 </s></s> H O2 </s>, raw text (byte-level BPE, cased)
    # hypothesis-only baseline: one text per hypothesis, <s> H </s>, the model never sees the observations
    first, second = [], []
    for o1, o2, h1, h2 in zip(batch["observation_1"], batch["observation_2"], batch["hypothesis_1"], batch["hypothesis_2"]):
        for h in (h1, h2):
            first.append(h if hypothesis_only else o1)
            second.append(f"{h} {o2}")
    # longest_first truncation, no padding: the collator pads per batch
    encoded = tokenizer(first, None if hypothesis_only else second, truncation=True, max_length=max_length)
    # 2 * n pairs -> [n][2][tokens]
    return {key: [values[i:i + 2] for i in range(0, len(values), 2)] for key, values in encoded.items()}


def encode_split(split, tokenizer, max_length, input_mode="full"):
    if input_mode not in INPUTS:
        raise ValueError(f"input {input_mode!r}, expected one of {list(INPUTS)}")
    return split.map(encode, batched=True, fn_kwargs={"tokenizer": tokenizer, "max_length": max_length,
                                                      "hypothesis_only": input_mode == "hypothesis_only"})


def make_loader(split, tokenizer, batch_size, shuffle=False):
    # the collator reads every column: model inputs + label only, the text columns stay in split
    columns = [*tokenizer.model_input_names, "label"]
    # pads to the longest pair of the batch -> input_ids, attention_mask (batch_size, 2, tokens), labels (batch_size,)
    collator = DataCollatorForMultipleChoice(tokenizer, pad_to_multiple_of=8)
    return DataLoader(split.select_columns(columns), batch_size=batch_size, shuffle=shuffle, collate_fn=collator)
