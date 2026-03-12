from typing import Optional

import hydra
import numpy as np
import rootutils
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassCalibrationError

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.jetid_datamodule import JetIDDataModule
from src.utils import pylogger

log = pylogger.RankedLogger(__name__, rank_zero_only=True)


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> dict:
    model.to(device)
    model.eval()
    nll_fn = nn.NLLLoss().to(device)
    ece_fn = MulticlassCalibrationError(num_classes=5).to(device)

    accu_sum = 0.0
    nlll_sum = 0.0
    ecel_sum = 0.0
    perm_sum = 0.0
    n_batches = 0

    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            targets = torch.argmax(y, dim=1)
            preds = torch.argmax(logits, dim=1)

            accu = (preds == targets).float().mean()
            log_probs = F.log_softmax(logits, dim=1)
            nlll = nll_fn(log_probs, targets)
            ecel = ece_fn(logits, targets)
            perm = _test_perm_inv(model, x)

            accu_sum += accu.item()
            nlll_sum += nlll.item()
            ecel_sum += ecel.item()
            perm_sum += perm.item()
            n_batches += 1

    return {
        "accu": accu_sum / n_batches,
        "nlll": nlll_sum / n_batches,
        "ecel": ecel_sum / n_batches,
        "perm": perm_sum / n_batches,
    }


def _test_perm_inv(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        y_normal = F.softmax(model(x), dim=1)
        permutation = torch.randperm(x.size(1))
        x_perm = x[:, permutation]
        y_perm = F.softmax(model(x_perm), dim=1)
    return torch.sum(torch.norm(y_normal - y_perm, dim=1))


def compute_fidelity(
    student: nn.Module,
    teacher: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> dict:
    student.to(device)
    student.eval()
    teacher.to(device)
    teacher.eval()
    kl_fn = nn.KLDivLoss(reduction="batchmean", log_target=True)

    top1_agreements = []
    kldivs = []

    with torch.no_grad():
        for x, _ in dataloader:
            x = x.to(device)
            s_logits = student(x)
            t_logits = teacher(x)
            agreement = (
                torch.argmax(s_logits, dim=1) == torch.argmax(t_logits, dim=1)
            ).float().mean()
            kldiv = kl_fn(
                F.log_softmax(s_logits, dim=1),
                F.log_softmax(t_logits, dim=1),
            )
            top1_agreements.append(agreement.item())
            kldivs.append(kldiv.item())

    return {
        "top1_agreement": float(np.mean(top1_agreements)),
        "teach_stu_kldiv": float(np.mean(kldivs)),
    }


def _load_net_from_ckpt(net: nn.Module, ckpt_path: str, key_prefix: str) -> nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    prefix_len = len(key_prefix)
    weights = {
        k[prefix_len:]: v
        for k, v in ckpt["state_dict"].items()
        if k.startswith(key_prefix)
    }
    net.load_state_dict(weights)
    return net


def _print_metrics(name: str, metrics: dict) -> None:
    log.info(f"\n=== {name} ===")
    for key, val in metrics.items():
        log.info(f"  {key}: {val:.6f}")


@hydra.main(version_base="1.3", config_path="../configs", config_name="eval_jetid.yaml")
def main(cfg: DictConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dm: JetIDDataModule = hydra.utils.instantiate(cfg.data)
    dm.prepare_data()
    dm.setup("test")
    val_loader = dm.val_dataloader()

    teacher_net: nn.Module = hydra.utils.instantiate(cfg.teacher_net)
    teacher_net = _load_net_from_ckpt(teacher_net, cfg.teacher_ckpt, "net.")

    baseline_net: nn.Module = hydra.utils.instantiate(cfg.baseline_net)
    baseline_net = _load_net_from_ckpt(baseline_net, cfg.baseline_ckpt, "net.")

    student_net: nn.Module = hydra.utils.instantiate(cfg.student_net)
    student_net = _load_net_from_ckpt(student_net, cfg.student_ckpt, "student.")

    teacher_metrics = validate(teacher_net, val_loader, device)
    _print_metrics("Teacher (DeepSets)", teacher_metrics)

    baseline_metrics = validate(baseline_net, val_loader, device)
    _print_metrics("Baseline MLP", baseline_metrics)

    student_metrics = validate(student_net, val_loader, device)
    fidelity_metrics = compute_fidelity(student_net, teacher_net, val_loader, device)
    student_metrics.update(fidelity_metrics)
    _print_metrics("Student MLP (FitNets KD)", student_metrics)

    results = [
        ("Teacher (DeepSets)", teacher_metrics),
        ("Baseline MLP", baseline_metrics),
        ("Student MLP (FitNets KD)", student_metrics),
    ]

    # Optional: evaluate beta experiment if checkpoint exists
    beta_ckpt = cfg.get("student_beta_ckpt")
    if beta_ckpt:
        import os
        if os.path.isfile(beta_ckpt):
            beta_val = cfg.get("student_beta", "?")
            beta_label = f"Student MLP (FitNets KD + beta={beta_val} hint)"
            student_beta_net: nn.Module = hydra.utils.instantiate(cfg.student_beta_net)
            student_beta_net = _load_net_from_ckpt(student_beta_net, beta_ckpt, "student.")
            student_beta_metrics = validate(student_beta_net, val_loader, device)
            fidelity_beta_metrics = compute_fidelity(student_beta_net, teacher_net, val_loader, device)
            student_beta_metrics.update(fidelity_beta_metrics)
            _print_metrics(beta_label, student_beta_metrics)
            results.append((beta_label, student_beta_metrics))
        else:
            log.warning(f"student_beta_ckpt not found, skipping: {beta_ckpt}")

    output_path = cfg.paths.output_dir + "/metrics.log"
    with open(output_path, "w") as f:
        for name, metrics in results:
            f.write(f"=== {name} ===\n")
            for key, val in metrics.items():
                f.write(f"  {key}: {val:.6f}\n")
            f.write("\n")

    log.info(f"Metrics saved to {output_path}")


if __name__ == "__main__":
    main()
