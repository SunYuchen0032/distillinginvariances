from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.classification.accuracy import Accuracy


class FitNetsModule(LightningModule):
    def __init__(
        self,
        teacher: torch.nn.Module,
        student: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        teacher_ckpt: str,
        stage: str = "hint",
        temperature: float = 3.5,
        alpha: float = 0.0,
        beta: float = 0.0,
        student_ckpt: Optional[str] = None,
        compile: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["teacher", "student"])
        self.teacher = teacher
        self.student = student

        ckpt = torch.load(teacher_ckpt, map_location="cpu", weights_only=False)
        teacher_weights = {
            k[4:]: v for k, v in ckpt["state_dict"].items() if k.startswith("net.")
        }
        self.teacher.load_state_dict(teacher_weights)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

        # Regressor: maps student guided dim -> teacher hint dim (FitNets Sec. 3)
        guided_dim = student.layers[1]   # dim after guided_idx activation
        hint_dim = teacher.phi_layers[-1]  # aggregation output dim
        if guided_dim != hint_dim:
            self.regressor = nn.Linear(guided_dim, hint_dim)
        else:
            self.regressor = nn.Identity()

        if stage == "kd" and student_ckpt is not None:
            ckpt = torch.load(student_ckpt, map_location="cpu", weights_only=False)
            student_weights = {
                k[8:]: v
                for k, v in ckpt["state_dict"].items()
                if k.startswith("student.")
            }
            self.student.load_state_dict(student_weights)
            reg_weights = {
                k[10:]: v
                for k, v in ckpt["state_dict"].items()
                if k.startswith("regressor.")
            }
            if reg_weights:
                self.regressor.load_state_dict(reg_weights)

        self.mse = nn.MSELoss()
        self.ce = nn.CrossEntropyLoss()
        self.kl = nn.KLDivLoss(reduction="batchmean", log_target=True)

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()

        if stage == "kd":
            self.train_acc = Accuracy(task="multiclass", num_classes=5)
            self.val_acc = Accuracy(task="multiclass", num_classes=5)
            self.val_acc_best = MaxMetric()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.student(x)

    def on_train_start(self) -> None:
        self.val_loss.reset()
        if self.hparams.stage == "kd":
            self.val_acc.reset()
            self.val_acc_best.reset()

    def model_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        x, y = batch

        if self.hparams.stage == "hint":
            student_logits, guided = self.student.forward_with_guided(x)
            guided = self.regressor(guided)
            with torch.no_grad():
                _, hint = self.teacher.forward_with_hint(x)
            loss = self.mse(guided, hint)
            return loss, None, None

        T = self.hparams.temperature
        beta = self.hparams.beta
        student_logits, guided = self.student.forward_with_guided(x)
        guided = self.regressor(guided)
        with torch.no_grad():
            teacher_logits, hint = self.teacher.forward_with_hint(x)
        kd_loss = (T ** 2) * self.kl(
            F.log_softmax(student_logits / T, dim=1),
            F.log_softmax(teacher_logits / T, dim=1),
        )
        ce_loss = self.ce(student_logits, y)
        hint_loss = self.mse(guided, hint)
        kd_total = kd_loss + self.hparams.alpha * ce_loss
        if beta > 0 and hint_loss > 0:
            scale = kd_total.detach() / hint_loss.detach()
            loss = (1 - beta) * kd_total + beta * scale * hint_loss
        else:
            loss = kd_total
        preds = torch.argmax(student_logits, dim=1)
        targets = torch.argmax(y, dim=1)
        return loss, preds, targets

    def training_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        loss, preds, targets = self.model_step(batch)
        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        if self.hparams.stage == "kd":
            self.train_acc(preds, targets)
            self.log("train/acc", self.train_acc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_train_epoch_end(self) -> None:
        pass

    def validation_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        loss, preds, targets = self.model_step(batch)
        self.val_loss(loss)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        if self.hparams.stage == "kd":
            self.val_acc(preds, targets)
            self.log("val/acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self) -> None:
        if self.hparams.stage == "kd":
            acc = self.val_acc.compute()
            self.val_acc_best(acc)
            self.log("val/acc_best", self.val_acc_best.compute(), sync_dist=True, prog_bar=True)

    def test_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        pass

    def on_test_epoch_end(self) -> None:
        pass

    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit":
            self.student = torch.compile(self.student)

    def configure_optimizers(self) -> Dict[str, Any]:
        params = list(self.student.parameters()) + list(self.regressor.parameters())
        optimizer = self.hparams.optimizer(params=params)
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        return {"optimizer": optimizer}
