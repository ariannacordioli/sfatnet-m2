import argparse
import os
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
ap.add_argument("--name", default="baseline", help="prefisso dei file in results/")
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()

cfg, dev = load_config(a.config), get_device()
model = SFATNet4(cfg).to(dev)
model.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=True))
model.eval()

df = pd.read_csv(a.manifest)
groups = dict(tuple(df.groupby("condition"))) if "condition" in df else {"all": df}
os.makedirs("results", exist_ok=True)
rows, rel, scored = [], [], []

for name, sub in groups.items():             # 'clean' = in-domain; gli altri = codec (Tab. 2)
    dl = DataLoader(SpoofDataset(a.manifest, sub.index.values, cfg),
                    cfg.micro_batch, num_workers=a.workers)
    with torch.no_grad():
        s = torch.cat([torch.sigmoid(model(b["wav"].to(dev))["y_logit"]).cpu()
                       for b in dl]).numpy()
    eer, auc, thr = eer_auc(sub["label"].values, s)
    rows.append({"condition": name, "n": len(sub), "EER": round(eer, 2),
                 "AUC": round(auc, 2), "thr": round(thr, 4)})
    print(rows[-1], flush=True)
    scored.append(sub.assign(score=s))
    if name in ("clean", "all"):
        for cls, v in voiced_unvoiced_reliance(model, dl, thr, dev).items():
            rel.append({"condition": name, "class": cls, **{k: round(x, 2) for k, x in v.items()}})

pd.DataFrame(rows).to_csv(f"results/{a.name}_eval.csv", index=False)
if rel:
    pd.DataFrame(rel).to_csv(f"results/{a.name}_reliance.csv", index=False)
    print(pd.DataFrame(rel).to_string(index=False))
pd.concat(scored).to_csv(f"{os.path.dirname(a.ckpt)}/eval_scores.csv", index=False)
