"""Labels: 1 / 2 in the dataset <-> 0 / 1 for the models."""


def to_index(split):
    return split.map(lambda example: {"label": example["label"] - 1})


def to_answer(index):
    return str(int(index) + 1)
