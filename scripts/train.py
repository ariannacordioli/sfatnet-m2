import argparse, os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sfatnet.utils import load_config, set_seed, get_device
from sfatnet.data.dataset import SpoofDataset
from sfatnet.data.labels import formant_stats
from sfatnet.models.sfatnet4 import SFATNet4
from sfatnet.losses import sfatnet_loss

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/baseline.yaml")
ap.add_argument("--manifest", default="data/manifests/train_dev.csv")
ap.add_argument("--labels", default="data/processed/train_dev")
ap.add_argument("--out", default="outputs/baseline")
ap.add_argument("--workers", type=int, default=16)
a = ap.parse_args()

cfg, dev = load_config(a.config), get_device()
set_seed(cfg.seed)
rng = np.random.default_rng(cfg.seed)
os.makedirs(a.out, exist_ok=True)

labels = pd.read_csv(a.manifest)["label"].values
F_all, V_all = np.load(a.labels + "_F.npy"), np.load(a.labels + "_V.npy")

# split 90/10 su train+dev uniti (prima dell'oversampling)
perm = rng.permutation(len(labels))
n_val = int(0.1 * len(labels))
val_idx, tr_idx = perm[:n_val], perm[n_val:]

mean, std = formant_stats(F_all[tr_idx], V_all[tr_idx])
torch.save({"mean": mean, "std": std}, f"{a.out}/formant_stats.pt")
mean, std = mean.to(dev), std.to(dev)

# oversampling della classe minoritaria nel solo train
lab = labels[tr_idx]
minor = 0 if (lab == 0).sum() < (lab == 1).sum() else 1
i_min, i_maj = tr_idx[lab == minor], tr_idx[lab != minor]
tr_idx = np.concatenate([i_maj, i_min, rng.choice(i_min, len(i_maj) - len(i_min))])


def loader(idx, train):
    ds = SpoofDataset(a.manifest, idx, cfg, a.labels)
    return DataLoader(ds, cfg.batch_size, shuffle=train, drop_last=train,
                      num_workers=a.workers, pin_memory=True, persistent_workers=True)


tr_dl, val_dl = loader(tr_idx, True), loader(val_idx, False)
model = SFATNet4(cfg).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=cfg.lr_patience)


def loss_of(b):
    out = model(b["wav"].to(dev))
    return sfatnet_loss(out, b["y"].to(dev), b["F"].to(dev), b["V"].to(dev),
                        mean, std, cfg.loss_w)


best, bad = float("inf"), 0
for ep in range(cfg.epochs):
    model.train()
    for b in tr_dl:
        loss = loss_of(b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.eval(); tot = 0.0
    with torch.no_grad():
        for b in val_dl:
            tot += loss_of(b).item() * len(b["y"])
    val = tot / len(val_idx)
    sched.step(val)
    print(f"epoch {ep:3d}  val_loss {val:.4f}  lr {opt.param_groups[0]['lr']:.1e}")

    if val < best:
        best, bad = val, 0
        torch.save(model.state_dict(), f"{a.out}/best.pt")
    else:
        bad += 1
        if bad >= cfg.es_patience:
            print("early stopping"); break