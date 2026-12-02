import argparse
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sfatnet.utils import load_config, get_device
from sfatnet.data.dataset import SpoofDataset
from sfatnet.data.augment import DegradedDataset
from sfatnet.models.sfatnet4 import SFATNet4
from sfatnet.metrics import eer_auc

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/gap1_robustness.yaml", help="usalo anche per la baseline")
ap.add_argument("--manifest", default="data/manifests/eval.csv")
ap.add_argument("--ckpt", default="outputs/gap1/best.pt")
ap.add_argument("--name", default="gap1")
ap.add_argument("--n", type=int, default=10000, help="campioni del sottoinsieme 'clean' (seed del config)")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--conds", nargs="*", default=["clean", "addc:all:0", "addc:all:1", "addc:all:5", "addc:all:10",
                "addc:all:20", "rawboost:5", "snr:20", "snr:10", "snr:5", "snr:0"])
a = ap.parse_args()

cfg, dev = load_config(a.config), get_device()
model = SFATNet4(cfg).to(dev)
model.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=True))
model.eval()

df = pd.read_csv(a.manifest)
if "condition" in df:
    df = df[df["condition"] == "clean"]
sub = df.sample(min(a.n, len(df)), random_state=cfg.seed)        # stesso sottoinsieme per ogni condizione
rows = []
for spec in a.conds:
    ds = (SpoofDataset(a.manifest, sub.index.values, cfg) if spec == "clean"
          else DegradedDataset(a.manifest, sub.index.values, cfg, spec))
    dl = DataLoader(ds, cfg.micro_batch, num_workers=a.workers)
    with torch.no_grad():
        s = torch.cat([torch.sigmoid(model(b["wav"].to(dev))["y_logit"]).cpu() for b in dl]).numpy()
    eer, auc, thr = eer_auc(sub["label"].values, s)
    rows.append({"condition": spec, "n": len(sub), "EER": round(eer, 2), "AUC": round(auc, 2)})
    print(rows[-1], flush=True)
r = pd.DataFrame(rows)
d = r[r["condition"] != "clean"]["EER"]
print(f"EER medio degradato {d.mean():.2f} | caso peggiore {d.max():.2f}")
os.makedirs("results", exist_ok=True)
r.to_csv(f"results/{a.name}_synth.csv", index=False)