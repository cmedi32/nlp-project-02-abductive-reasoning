"""Tokenization shared by the random and the pretrained Transformer."""
from torch.utils.data import DataLoader
from transformers import DataCollatorForMultipleChoice


def encode(batch, tokenizer, max_length):
    # one pair per hypothesis: <s> O1 </s></s> H O2 </s>, raw text (byte-level BPE, cased)
    first, second = [], []
    for o1, o2, h1, h2 in zip(batch["observation_1"], batch["observation_2"], batch["hypothesis_1"], batch["hypothesis_2"]):
        for h in (h1, h2):
            first.append(o1)
            second.append(f"{h} {o2}")
    # longest_first truncation, no padding: the collator pads per batch
    encoded = tokenizer(first, second, truncation=True, max_length=max_length)
    # 2 * n pairs -> [n][2][tokens]
    return {key: [values[i:i + 2] for i in range(0, len(values), 2)] for key, values in encoded.items()}


def encode_split(split, tokenizer, max_length):
    return split.map(encode, batched=True, fn_kwargs={"tokenizer": tokenizer, "max_length": max_length})


def make_loader(split, tokenizer, batch_size, shuffle=False):
    # the collator reads every column: model inputs + label only, the text columns stay in split
    columns = [*tokenizer.model_input_names, "label"]
    # pads to the longest pair of the batch -> input_ids, attention_mask (batch_size, 2, tokens), labels (batch_size,)
    collator = DataCollatorForMultipleChoice(tokenizer, pad_to_multiple_of=8)
    return DataLoader(split.select_columns(columns), batch_size=batch_size, shuffle=shuffle, collate_fn=collator)
