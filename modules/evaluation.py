"""Evaluation: majority baseline, the answer per example, its accuracy and the summary metrics."""
import numpy as np
import torch

from .data import TEXT_FIELDS


def majority_accuracy(y):
    return np.bincount(y).max() / len(y)


def accuracy(results):
    return (results["answer"] == results["label"]).mean()


def to_results(split, probabilities):
    results = split.to_pandas()[TEXT_FIELDS + ["label"]]
    results.insert(0, "example", np.arange(len(results)))  # position in the split, key to compare runs per example
    results["p_hypothesis_1"] = probabilities[:, 0]
    results["p_hypothesis_2"] = probabilities[:, 1]
    results["answer"] = probabilities.argmax(axis=1)
    results["correct"] = results["answer"] == results["label"]

    print(f"accuracy from the answers: {accuracy(results):.4f}")
    return results


def metrics(results, split):
    """Summary metrics of one split. Label and answer are indices: 0 = hypothesis 1, 1 = hypothesis 2."""
    if results.empty:  # sweep runs skip the predictions
        return {}
    return {
        f"accuracy/{split}": accuracy(results),
        f"accuracy/{split}_label_1": accuracy(results[results["label"] == 0]),  # hypothesis 1 correct
        f"accuracy/{split}_label_2": accuracy(results[results["label"] == 1]),  # hypothesis 2 correct
        f"bias/{split}_answer_2_share": results["answer"].mean(),  # position bias: share of answers "2"
    }


def predict_hypotheses(trainer, model, loader, split):
    probabilities = torch.cat(trainer.predict(model, dataloaders=loader, ckpt_path="best")).numpy()
    return to_results(split, probabilities)
