"""Gap 2, analisi post-hoc della baseline (nessun training): quota di attenzione
su frame voiced, unvoiced e silenzio, per real e fake, sull'eval clean."""
import argparse
import os
import pandas as pd
from torch.utils.data import DataLoader
from sfatnet.utils import load_config, get_device
from sfatnet.data.dataset import SpoofDataset
from sfatnet.explain import reliance_vus
from sfatnet.gap2 import clean_subset, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/baseline.yaml", help="config del modello analizzato")
ap.add_argument("--vus-config", default="configs/gap2_vus.yaml", help="da qui si legge voicing.silence_db")
ap.add_argument("--manifest", default="data/manifests/eval.csv")
ap.add_argument("--ckpt", default="outputs/baseline/best.pt")
ap.add_argument("--name", default="baseline")
ap.add_argument("--n", type=int, default=10000, help="sottoinsieme clean (seed del config); 0 = tutto")
ap.add_argument("--db", type=float, nargs="+", default=None, help="soglie di silenzio; default silence_db")
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()

cfg, dev = load_config(a.config), get_device()
dbs = a.db or [load_config(a.vus_config).voicing.silence_db]
model = load_model(cfg, a.ckpt, dev)

df = clean_subset(a.manifest, a.n, cfg.seed)   # stesso sottoinsieme di silence_removal.py
dl = DataLoader(SpoofDataset(a.manifest, df.index.values, cfg), cfg.micro_batch, num_workers=a.workers)

rows = []
for db in dbs:
    res, eer, auc, thr = reliance_vus(model, dl, dev, cfg, db)
    for r in res:
        rows.append({"silence_db": db, "n_files": len(df), "EER": eer, "AUC": auc, "thr": thr, **r})

os.makedirs("results", exist_ok=True)
out = pd.DataFrame(rows).round(3)
out.to_csv(f"results/{a.name}_vus_reliance.csv", index=False)
print(out.to_string(index=False))
