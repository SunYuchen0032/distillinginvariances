from typing import Any, Dict, Optional

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, IterableDataset

from src.data.components.hls4ml_dataset import HLS4MLData150


class GPUBatchDataset(IterableDataset):
    """Pre-batched dataset on GPU. Yields whole batches via tensor slicing,
    bypassing DataLoader's per-sample __getitem__ + collate overhead."""

    def __init__(
        self, x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool = False
    ):
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        n = self.x.size(0)
        if self.shuffle:
            idx = torch.randperm(n, device=self.x.device)
            x, y = self.x[idx], self.y[idx]
        else:
            x, y = self.x, self.y
        for i in range(0, n, self.batch_size):
            yield x[i : i + self.batch_size], y[i : i + self.batch_size]

    def __len__(self):
        return (self.x.size(0) + self.batch_size - 1) // self.batch_size


class JetIDDataModule(LightningDataModule):
    def __init__(
        self,
        data_dir: str = "data/hls4ml/",
        nconst: int = 16,
        feats: str = "ptetaphi",
        norm: str = "robust",
        batch_size: int = 1024,
        num_workers: int = 0,
        pin_memory: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self._x_train: Optional[torch.Tensor] = None
        self._y_train: Optional[torch.Tensor] = None
        self._x_val: Optional[torch.Tensor] = None
        self._y_val: Optional[torch.Tensor] = None
        self.batch_size_per_device = batch_size

    @property
    def num_classes(self) -> int:
        return 5

    def prepare_data(self) -> None:
        # Trigger download + processing, then free memory (setup() will reload).
        HLS4MLData150(
            self.hparams.data_dir,
            self.hparams.nconst,
            self.hparams.feats,
            self.hparams.norm,
            train=True,
        )
        import gc; gc.collect()
        HLS4MLData150(
            self.hparams.data_dir,
            self.hparams.nconst,
            self.hparams.feats,
            self.hparams.norm,
            train=False,
        )
        import gc; gc.collect()

    def setup(self, stage: Optional[str] = None) -> None:
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by "
                    f"the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = (
                self.hparams.batch_size // self.trainer.world_size
            )

        if self._x_train is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            train_ds = HLS4MLData150(
                self.hparams.data_dir,
                self.hparams.nconst,
                self.hparams.feats,
                self.hparams.norm,
                train=True,
            )
            x, y = train_ds.get_torch_tensors()
            self._x_train = x.to(device)
            self._y_train = y.to(device)
            del train_ds, x, y

            val_ds = HLS4MLData150(
                self.hparams.data_dir,
                self.hparams.nconst,
                self.hparams.feats,
                self.hparams.norm,
                train=False,
            )
            x, y = val_ds.get_torch_tensors()
            self._x_val = x.to(device)
            self._y_val = y.to(device)
            del val_ds, x, y

    def train_dataloader(self) -> DataLoader[Any]:
        dataset = GPUBatchDataset(
            self._x_train, self._y_train, self.batch_size_per_device, shuffle=True
        )
        return DataLoader(dataset, batch_size=None, num_workers=0)

    def val_dataloader(self) -> DataLoader[Any]:
        dataset = GPUBatchDataset(
            self._x_val, self._y_val, self.batch_size_per_device, shuffle=False
        )
        return DataLoader(dataset, batch_size=None, num_workers=0)

    def test_dataloader(self) -> DataLoader[Any]:
        return self.val_dataloader()

    def teardown(self, stage: Optional[str] = None) -> None:
        pass

    def state_dict(self) -> Dict[str, Any]:
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        pass
