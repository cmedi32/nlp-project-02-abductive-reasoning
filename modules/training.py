"""Training: Lightning trainer with early stopping on loss/valid, keeps the best checkpoint."""
from datetime import datetime
from pathlib import Path

import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from .evaluation import majority_accuracy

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
        logger=WandbLogger(),
        callbacks=[early_stopping, checkpoint, LearningRateMonitor(logging_interval="step")],  # lr-AdamW
    )
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=valid_loader)
    return trainer


def evaluate_best(trainer, model, valid_loader, test_loader):
    trainer.validate(model, dataloaders=valid_loader, ckpt_path="best")
    trainer.test(model, dataloaders=test_loader, ckpt_path="best")


def training_summary(trainer, y_test):
    checkpoint = trainer.checkpoint_callback
    return {
        "accuracy/majority": majority_accuracy(y_test),
        "best/loss_valid": checkpoint.best_model_score.item(),
        "best/checkpoint": f"{Path(checkpoint.best_model_path).parent.name}/{Path(checkpoint.best_model_path).name}",
        "early_stopping/stopped_epoch": trainer.early_stopping_callback.stopped_epoch,
    }
