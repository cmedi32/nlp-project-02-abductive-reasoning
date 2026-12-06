"""Evaluation: majority baseline, the answer per example and its accuracy."""
import numpy as np
import torch

from .data import TEXT_FIELDS


def majority_accuracy(y):
    return np.bincount(y).max() / len(y)


def accuracy(results):
    return (results["answer"] == results["label"]).mean()


def to_results(split, probabilities):
    results = split.to_pandas()[TEXT_FIELDS + ["label"]]
    results["p_hypothesis_1"] = probabilities[:, 0]
    results["p_hypothesis_2"] = probabilities[:, 1]
    results["answer"] = probabilities.argmax(axis=1)

    print(f"accuracy from the answers: {accuracy(results):.4f}")
    return results


def predict_hypotheses(trainer, model, test_loader, test):
    probabilities = torch.cat(trainer.predict(model, dataloaders=test_loader, ckpt_path="best")).numpy()
    return to_results(test, probabilities)
