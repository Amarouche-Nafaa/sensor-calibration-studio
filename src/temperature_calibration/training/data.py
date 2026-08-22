from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from temperature_calibration.schemas import WindowedDataset


class WindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, data: WindowedDataset) -> None:
        self.x = torch.as_tensor(data.x, dtype=torch.float32)
        self.y = torch.as_tensor(data.y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]


def make_loader(
    data: WindowedDataset,
    batch_size: int = 128,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    return DataLoader(WindowDataset(data), batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)
