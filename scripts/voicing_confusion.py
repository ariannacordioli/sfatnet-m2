"""Matrice di confusione per frame del voicing sulla validazione (stesso split di train_gap2.py)."""
import argparse
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sfatnet.utils import load_config, get_device
from sfatnet.data.dataset import SpoofDataset
from sfatnet.models.sfatnet4 import SFATNet4
from sfatnet.gap2 import voicing_confusion, confusion_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/gap2_vus.yaml")
ap.add_argument("--ckpt", default="outputs/G2_vus/best.pt")
ap.add_argument("--labels", default="data/processed/train_dev_vus")
ap.add_argument("--manifest", default="data/manifests/train_dev.csv")
ap.add_argument("--name", default="G2_vus", help="prefisso del file in results/")
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()

cfg, dev = load_config(a.config), get_device()
C = cfg.voicing.num_classes
names = ["unvoiced", "voiced", "silence"][:C]

# split di validazione identico a scripts/train_gap2.py (primo uso del generatore)
N = len(pd.read_csv(a.manifest))
rng = np.random.default_rng(cfg.seed)
perm = rng.permutation(N)
val_idx = perm[:int(0.1 * N)]
print(f"validazione: {len(val_idx)} file su {N}", flush=True)

model = SFATNet4(cfg).to(dev)
model.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=True))
dl = DataLoader(SpoofDataset(a.manifest, val_idx, cfg, a.labels), cfg.micro_batch, num_workers=a.workers)
cm = voicing_confusion(model, dl, dev, C)
cm["all"] = cm["real"] + cm["fake"]

rows = []
for g in ("all", "real", "fake"):
    prec, rec, f1, acc = confusion_metrics(cm[g])
    for i, n in enumerate(names):
        rows.append({"group": g, "true": n, **{f"pred_{m}": int(cm[g][i, j]) for j, m in enumerate(names)},
                     "n_frames": int(cm[g][i].sum()), "precision_%": round(prec[i], 2),
                     "recall_%": round(rec[i], 2), "f1_%": round(f1[i], 2), "accuracy_%": round(acc, 2)})
df = pd.DataFrame(rows)
os.makedirs("results", exist_ok=True)
df.to_csv(f"results/{a.name}_voicing_confusion.csv", index=False)
print(df.to_string(index=False))
