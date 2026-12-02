"""Gap 2, fase 3: uscite del modello su un dataset fuori dominio (In-the-Wild; poi FoR, TIMIT-TTS).
"""
import argparse
import os
import numpy as np
from torch.utils.data import DataLoader
from sfatnet.utils import load_config, get_device
from sfatnet.data.dataset import SpoofDataset
from sfatnet.metrics import eer_auc
from sfatnet.gap2 import clean_subset, load_model, ood_outputs

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/baseline.yaml", help="config del modello")
ap.add_argument("--vus-config", default="configs/gap2_vus.yaml", help="da qui si legge voicing.silence_db")
ap.add_argument("--ckpt", default="outputs/baseline/best.pt")
ap.add_argument("--manifest", default="data/manifests/itw.csv")
ap.add_argument("--name", required=True, help="nome del file: <out-dir>/<name>.npz")
ap.add_argument("--n", type=int, default=10000, help="sottoinsieme (seed del config), come analyze_vus.py; 0 = tutti")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--out-dir", default="results/ood")
a = ap.parse_args()

cfg, dev = load_config(a.config), get_device()
db = load_config(a.vus_config).voicing.silence_db
model = load_model(cfg, a.ckpt, dev)

df = clean_subset(a.manifest, a.n, cfg.seed)   # stesso sottoinsieme di analyze_vus.py
dl = DataLoader(SpoofDataset(a.manifest, df.index.values, cfg), cfg.micro_batch, num_workers=a.workers)
res = ood_outputs(model, dl, dev, cfg, db)

os.makedirs(a.out_dir, exist_ok=True)
out = os.path.join(a.out_dir, f"{a.name}.npz")
np.savez_compressed(out, path=df["path"].values.astype(str), label=df["label"].values.astype(np.int8), **res)

d = np.load(out)                               # metriche dagli score salvati
eer, auc, thr = eer_auc(d["label"], d["score"])
y = d["label"]
print(f"{a.name}: {len(y)} file (real {(y == 0).sum()}, fake {(y == 1).sum()}) | silence_db {db:g} | {dev}")
print(f"EER {eer:.3f} | AUC {auc:.3f} | thr {thr:.4f}")
print(f"salvato: {out}")
