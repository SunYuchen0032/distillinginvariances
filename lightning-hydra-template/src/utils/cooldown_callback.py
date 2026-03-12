import time

from lightning import Callback, LightningModule, Trainer


class CooldownCallback(Callback):
    """Sleep after each train/validation epoch to reduce thermal throttling."""

    def __init__(self, train_sleep: float = 1.5, val_sleep: float = 0.5) -> None:
        self.train_sleep = train_sleep
        self.val_sleep = val_sleep

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        time.sleep(self.train_sleep)

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        time.sleep(self.val_sleep)
