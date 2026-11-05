import random
from types import SimpleNamespace
import numpy as np
import torch
import yaml


def load_config(path):
    with open(path) as f:
        return SimpleNamespace(**yaml.safe_load(f))


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"