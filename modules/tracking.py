"""Weights & Biases: credentials from .env, run init, checkpoint reference, predictions table."""
import os
import re

import wandb
from dotenv import find_dotenv, load_dotenv

DEFAULTS = {
    "WANDB_BASE_URL": "https://api.wandb.ai",
    "WANDB_ENTITY": "cmedi32-hochschule-luzern",
}

PROJECT = "nlp-project-02-abductive-reasoning"


def login():
    dotenv_path = find_dotenv(usecwd=True)
    load_dotenv(dotenv_path)
    print(f"environment loaded from: {dotenv_path or '<no .env found, using the defaults>'}")

    for name, default in DEFAULTS.items():
        os.environ[name] = os.getenv(name, default)

    wandb.login()


def _compact(value):
    if isinstance(value, float) and 0 < abs(value) < 1e-2:
        mantissa, exponent = f"{value:e}".split("e")
        return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def run_name(prefix, **parts):
    """Readable run name, e.g. run_name("m2-pretrained", lr=3e-5, seed=42) -> "m2-pretrained-lr3e-5-seed42"."""
    name = "-".join([prefix] + [f"{key}{_compact(value)}" for key, value in parts.items()])
    return re.sub(r"[^a-z0-9.-]+", "-", name.lower()).strip("-")


def init_run(name, config, notes, tags, group, job_type):
    return wandb.init(
        entity=os.environ["WANDB_ENTITY"],
        project=PROJECT,
        name=name,
        config=config,
        notes=notes,
        tags=tags,
        group=group,
        job_type=job_type,
    )


def log_best_checkpoint(run, name, checkpoint):
    # reference, no upload: W&B stores path, size, checksum and metadata, the file stays local
    artifact = wandb.Artifact(name, type="model", metadata={"loss/valid": checkpoint.best_model_score.item()})
    artifact.add_reference(f"file://{checkpoint.best_model_path}")
    run.log_artifact(artifact, aliases=["best"])


def log_predictions(run, results, key="predictions"):
    run.log({key: wandb.Table(dataframe=results)})


CLASS_NAMES = ["hypothesis 1", "hypothesis 2"]  # label and answer index 0, 1


def log_confusion_matrix(run, results, key="confusion"):
    """2x2 chart of a predictions table: Actual = correct hypothesis (label), Predicted = chosen hypothesis (answer)."""
    run.log({key: wandb.plot.confusion_matrix(y_true=results["label"].tolist(), preds=results["answer"].tolist(),
                                              class_names=CLASS_NAMES, title=key)})
