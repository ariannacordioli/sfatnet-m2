import random
from types import SimpleNamespace
import numpy as np
import torch
import yaml


def _ns(d):
    return SimpleNamespace(**{k: _ns(v) if isinstance(v, dict) else v for k, v in d.items()})


def load_config(path):
    """YAML -> namespace; le sezioni annidate diventano namespace (cfg.augment.enabled)."""
    with open(path) as f:
        return _ns(yaml.safe_load(f))


def cfg_to_dict(ns):
    """Namespace -> dizionario serializzabile (per run.json)."""
    return {k: cfg_to_dict(v) if isinstance(v, SimpleNamespace) else v for k, v in vars(ns).items()}


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"
