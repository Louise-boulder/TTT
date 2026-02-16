import torch
import h5py
from torch.utils.data import Dataset
from .base import BaseDataset

class Poisson1DDataset(BaseDataset):

    def __init__(self, path: str, split: str, device="cpu"):
        with h5py.File(path, "r") as f:
            data = torch.tensor(f[split][:], dtype=torch.float32)

        self.inputs = data[:, 0, :].to(device)
        self.targets = data[:, 1, :].to(device)

    def __len__(self):
        return self.inputs.shape[0]

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]

    def get_metadata(self):
        return {"split": "poisson"}
