import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sfatnet.utils import load_config, get_device
from sfatnet.data.dataset import SpoofDataset
from sfatnet.models.sfatnet4 import SFATNet4
from sfatnet.metrics import eer_auc
from sfatnet.explain import voiced_unvoiced_reliance

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/baseline.yaml")
ap.add_argument("--manifest", default="data/manifests/eval.csv")
ap.add_argument("--ckpt", default="outputs/baseline/best.pt")
ap.add_argument("--workers", type=int, default=16)
a = ap.parse_args()

cfg, dev = load_config(a.config), get_device()
model = SFATNet4(cfg).to(dev)
model.load_state_dict(torch.load(a.ckpt, map_location=dev))
model.eval()

df = pd.read_csv(a.manifest)
groups = dict(tuple(df.groupby("condition"))) if "condition" in df else {"all": df}

for name, sub in groups.items():             # 'clean' = in-domain; altri = codec (Tab. 2)
    dl = DataLoader(SpoofDataset(a.manifest, sub.index.values, cfg),
                    cfg.batch_size, num_workers=a.workers)
    with torch.no_grad():
        s = torch.cat([torch.sigmoid(model(b["wav"].to(dev))["y_logit"]).cpu()
                       for b in dl]).numpy()
    eer, auc, thr = eer_auc(sub["label"].values, s)
    print(f"[{name}] EER {eer:.2f}%  AUC {auc:.2f}%")
    if name in ("clean", "all"):
        print(voiced_unvoiced_reliance(model, dl, thr, dev))