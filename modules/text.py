"""Text cleaning: none. Pretrained tokenizers expect raw text, so casing, punctuation and stopwords stay as they are."""
from .data import TEXT_FIELDS


def clean(text):
    return text


def clean_split(split):
    return split.map(lambda example: {field: clean(example[field]) for field in TEXT_FIELDS})
