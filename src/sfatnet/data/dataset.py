import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from .preprocessing import load_fixed


class SpoofDataset(Dataset):
    """manifest CSV: path,label[,condition]. indices: posizioni nel manifest
    (con ripetizioni = oversampling). labels_prefix: es. data/processed/train_dev."""
    def __init__(self, manifest, indices, cfg, labels_prefix=None):
        df = pd.read_csv(manifest)
        self.paths, self.y = df["path"].values, df["label"].values
        self.idx, self.cfg = np.asarray(indices), cfg
        self.F = np.load(labels_prefix + "_F.npy", mmap_mode="r") if labels_prefix else None
        self.V = np.load(labels_prefix + "_V.npy", mmap_mode="r") if labels_prefix else None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        item = {"wav": torch.from_numpy(load_fixed(self.paths[j], self.cfg)),
                "y": torch.tensor(int(self.y[j]))}
        if self.F is not None:
            item["F"] = torch.from_numpy(np.array(self.F[j]))
            item["V"] = torch.from_numpy(np.array(self.V[j]))
        return item