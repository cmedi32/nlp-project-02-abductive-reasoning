"""Training: Lightning trainer with early stopping on loss/valid, keeps the best checkpoint, deterministic."""
from datetime import datetime
from pathlib import Path

import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

MODELS_DIR = Path(__file__).resolve().parents[1] / "models" / "project_2"

def weights_dir(model, run_name):
    path = MODELS_DIR / model / "weights" / f"{run_name}-{datetime.now():%Y%m%d-%H%M%S}"
    path.mkdir(parents=True)
    return path


def fit(model, train_loader, valid_loader, checkpoint_dir, max_epochs, patience, gradient_clip_val=None, precision="32-true",
        accumulate_grad_batches=1, val_check_interval=1.0, log_every_n_steps=50):
    early_stopping = EarlyStopping(monitor="loss/valid", mode="min", patience=patience, verbose=True)
    checkpoint = ModelCheckpoint(dirpath=checkpoint_dir, filename="best-{epoch}-{step}", monitor="loss/valid", mode="min", save_top_k=1,
                                 save_weights_only=True)  # no optimizer state: training is never resumed

    trainer = L.Trainer(
        max_epochs=max_epochs,
        gradient_clip_val=gradient_clip_val,
        precision=precision,
        accumulate_grad_batches=accumulate_grad_batches,
        val_check_interval=val_check_interval,
        log_every_n_steps=log_every_n_steps,
        accelerator="auto",
        devices=1,
        deterministic=True,  # with L.seed_everything: same seed, same run (deterministic CUDA kernels, CUBLAS_WORKSPACE_CONFIG)
        logger=WandbLogger(),
        callbacks=[early_stopping, checkpoint],
    )
    model.train()  # from_pretrained returns eval mode and Lightning keeps each module's mode: without this, dropout stays off
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=valid_loader)
    return trainer


def training_summary(trainer):
    """For the W&B run summary, not the history: single values, no chart."""
    checkpoint = trainer.checkpoint_callback
    return {
        "best/checkpoint": f"{Path(checkpoint.best_model_path).parent.name}/{Path(checkpoint.best_model_path).name}",
        "early_stopping/stopped_epoch": trainer.early_stopping_callback.stopped_epoch,
    }
