"""Evaluation of the best checkpoint per split: the answer per example, the summary metrics and the majority baseline."""
import numpy as np
import torch

from . import tracking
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
    p_label = np.where(results["label"] == 0, results["p_hypothesis_1"], results["p_hypothesis_2"])
    return {
        f"loss/{split}": -np.log(np.clip(p_label, 1e-12, None)).mean(),  # cross-entropy, without label smoothing
        f"accuracy/{split}": accuracy(results),
        f"accuracy/{split}_majority": majority_accuracy(results["label"]),  # baseline: always the more frequent label
        f"accuracy/{split}_label_1": accuracy(results[results["label"] == 0]),  # hypothesis 1 correct
        f"accuracy/{split}_label_2": accuracy(results[results["label"] == 1]),  # hypothesis 2 correct
        f"bias/{split}_answer_2_share": results["answer"].mean(),  # position bias: share of answers "2"
    }


def predict_hypotheses(trainer, model, loader, split):
    probabilities = torch.cat(trainer.predict(model, dataloaders=loader, ckpt_path="best")).numpy()
    return to_results(split, probabilities)


def evaluate_splits(trainer, model, run, splits):
    """Best checkpoint on every split, e.g. {"valid": (valid_loader, valid), "test": (test_loader, test)}, notebook and sweep runs alike.

    The metrics go into the W&B run summary only: there accuracy/valid, loss/valid, ... are the best checkpoint's (sweep metric,
    runs table), while the history keeps the training curves without an extra point. The answers per example go into a
    predictions/<name> table, their 2x2 counts into a confusion/<name> chart."""
    results = {}
    for name, (loader, split) in splits.items():
        results[name] = predict_hypotheses(trainer, model, loader, split)
        tracking.log_predictions(run, results[name], key=f"predictions/{name}")
        tracking.log_confusion_matrix(run, results[name], key=f"confusion/{name}")
        run.summary.update(metrics(results[name], name))
    return results
