"""Weights & Biases: credentials from .env, run init, checkpoint artifact."""
import os

import wandb
from dotenv import find_dotenv, load_dotenv

DEFAULTS = {
    "WANDB_BASE_URL": "https://api.wandb.ai",
    "WANDB_ENTITY": "cmedi32-hochschule-luzern",
}

PROJECT = "nlp-project-02-art"


def login():
    dotenv_path = find_dotenv(usecwd=True)
    load_dotenv(dotenv_path)
    print(f"environment loaded from: {dotenv_path or '<no .env found, using the defaults>'}")

    for name, default in DEFAULTS.items():
        os.environ[name] = os.getenv(name, default)

    wandb.login()


def run_name(prefix, **parts):
    return "-".join([prefix] + [f"{key}{value:g}" if isinstance(value, float) else f"{key}{value}" for key, value in parts.items()])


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
    artifact = wandb.Artifact(name, type="model", metadata={"loss/valid": checkpoint.best_model_score.item()})
    artifact.add_file(checkpoint.best_model_path)
    run.log_artifact(artifact, aliases=["best"])


def log_predictions(run, results):
    run.log({"predictions": wandb.Table(dataframe=results)})
