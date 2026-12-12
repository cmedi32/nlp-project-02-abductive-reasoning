"""W&B sweep run: executes a Transformer notebook with the values of one sweep run.

    cd models/project_2/pretrained   # or models/project_2/random
    wandb sweep sweep.yaml
    wandb agent <sweep path>
"""
import json
import os
import shutil
import sys
from pathlib import Path

import wandb
import yaml

if "WANDB_SWEEP_ID" not in os.environ or len(sys.argv) != 2:
    sys.exit("start this script with `wandb agent` from the folder of a Transformer notebook")

NOTEBOOK = Path(sys.argv[1]).resolve()
SWEEP = yaml.safe_load((NOTEBOOK.parent / "sweep.yaml").read_text())
PARAMETERS = list(SWEEP["parameters"])
SWEPT = [key for key in PARAMETERS if "value" not in SWEEP["parameters"][key]]  # single values are the same in every run, not in the name
SHORT = {"learning_rate": "lr", "head_learning_rate": "head-lr", "batch_size": "batch", "warmup_ratio": "warmup", "weight_decay": "wd",
         "dropout": "dropout", "lr_scheduler": "schedule", "max_epochs": "epochs"}  # run name, e.g. ...-lr2e-5-head-lr3e-4-warmup0.06

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules import tracking, training  # noqa: E402  swapped below, before the notebook imports from them

init_run = tracking.init_run
weights_dir = training.weights_dir
checkpoint_dirs = []


def sweep_init_run(name, config, notes, tags, group, job_type):
    missing = [key for key in PARAMETERS if key not in config]
    if missing:
        raise KeyError(f"sweep.yaml parameters {missing} are no keys of the notebook config")
    run = init_run(name, config, notes=notes, tags=[*tags, "sweep"], group=group, job_type="sweep")
    for key in PARAMETERS:
        config[key] = run.config[key]  # the notebook reads the plain dict, not run.config
    run.name = tracking.run_name(SWEEP["name"], **{SHORT.get(key, key): config[key] for key in SWEPT})  # not RUN_NAME: it holds the notebook defaults
    return run


def sweep_weights_dir(model, run_name):
    path = weights_dir(model, f"sweep/{wandb.run.sweep_id}/{wandb.run.name}")
    checkpoint_dirs.append(path)
    return path


def skip_checkpoint(*args, **kwargs):  # valid and test are evaluated as in a notebook run, accuracy/valid stays the sweep metric
    print("sweep run, no checkpoint reference: the checkpoint is deleted after the run")


tracking.init_run = sweep_init_run
tracking.log_best_checkpoint = skip_checkpoint
training.weights_dir = sweep_weights_dir

namespace = {"__name__": "__main__"}
try:
    for index, cell in enumerate(json.loads(NOTEBOOK.read_text())["cells"]):
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or source.lstrip().startswith(("%", "!")):
            continue
        exec(compile(source, f"{NOTEBOOK.name} cell {index}", "exec"), namespace)
finally:  # sweep checkpoints are not reused, also deleted after a failed cell
    for path in checkpoint_dirs:
        shutil.rmtree(path, ignore_errors=True)
        print(f"sweep run, checkpoint deleted: {path}")
