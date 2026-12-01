"""Diagnostica del conflitto di gradiente pulito/degradato (Truong et al.). Solo analisi: non modifica i modelli.
Per ogni famiglia di degradazione e ogni checkpoint: coseno tra il gradiente della loss sul batch pulito
e quello sul batch degradato corrispondente (stessi campioni, etichette F/V del pulito come in train_gap1.py)."""
import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
from torch.utils.data import DataLoader
from sfatnet.utils import load_config, set_seed, get_device
from sfatnet.overrides import apply_overrides
from sfatnet.data.augment import PairedSpoofDataset
from sfatnet.data.labels import formant_stats
from sfatnet.models.sfatnet4 import SFATNet4
from sfatnet.losses import sfatnet_loss

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/gap1_robustness.yaml")
ap.add_argument("--manifest", default="data/manifests/train_dev.csv")
ap.add_argument("--labels", default="data/processed/train_dev")
ap.add_argument("--ckpt", nargs="+", required=True, help="nome=percorso, es. R_mix50=outputs/R_mix50/best.pt")
ap.add_argument("--families", nargs="+", default=["addc", "rawboost", "noise"])
ap.add_argument("--batches", type=int, default=50)
ap.add_argument("--batch", type=int, default=64, help="coppie per batch (= micro-batch di R5_full)")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--out", default="results/grad_conflict.csv")
a = ap.parse_args()

cfg, dev = load_config(a.config), get_device()
set_seed(cfg.seed)

# split IDENTICO al training (seed 0, 90/10, stesso ordine di chiamate a rng): uso solo la validazione
rng = np.random.default_rng(cfg.seed)
labels = pd.read_csv(a.manifest)["label"].values
perm = rng.permutation(len(labels))
n_val = int(0.1 * len(labels))
val_idx, tr_idx = perm[:n_val], perm[n_val:]
F_all, V_all = np.load(a.labels + "_F.npy", mmap_mode="r"), np.load(a.labels + "_V.npy", mmap_mode="r")
mean, std = formant_stats(F_all[tr_idx], V_all[tr_idx])          # come nel training: solo train, prima dell'oversampling
mean, std = mean.to(dev), std.to(dev)
sub = val_idx[:a.batches * a.batch]                              # sottoinsieme fisso della validazione

# tutti i modelli in memoria: ogni batch (e ogni codec) si calcola una volta sola
models = {}
for spec in a.ckpt:
    name, path = spec.split("=", 1)
    m = SFATNet4(cfg).to(dev)
    m.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
    models[name] = m.eval()                                      # nessun dropout nel modello: eval = train
print("modelli:", list(models), "| campioni per famiglia:", len(sub), flush=True)


def grads(model, x, y, F, V):
    """Gradiente (appiattito, fp32) della loss di task completa e della sola classificazione."""
    params = [p for p in model.parameters() if p.requires_grad]
    out = model(x)
    total, _ = sfatnet_loss(out, y, F, V, mean, std, cfg.loss_w)
    l_p = Fn.binary_cross_entropy_with_logits(out["y_logit"], y.float())
    g_t = torch.autograd.grad(total, params, retain_graph=True, allow_unused=True)
    g_p = torch.autograd.grad(l_p, params, allow_unused=True)
    flat = lambda g: torch.cat([(t if t is not None else torch.zeros_like(p)).reshape(-1) for t, p in zip(g, params)])
    return flat(g_t), flat(g_p)


rows = []
for fam in a.families:
    c = apply_overrides(load_config(a.config), [f"augment.families=[{fam}]", "augment.p=1.0", "augment.paired=true"])
    ds = PairedSpoofDataset(a.manifest, sub, c, a.labels, train=False)   # degradazione deterministica per campione
    dl = DataLoader(ds, a.batch, shuffle=False, num_workers=a.workers)
    for i, b in enumerate(dl):
        y, F, V = b["y"].to(dev), b["F"].to(dev), b["V"].to(dev)
        xc, xd = b["wav"].to(dev), b["wav_deg"].to(dev)
        for name, m in models.items():
            gc_t, gc_p = grads(m, xc, y, F, V)
            gd_t, gd_p = grads(m, xd, y, F, V)
            rows.append({"model": name, "family": fam, "batch": i,
                         "cos_task": Fn.cosine_similarity(gc_t, gd_t, dim=0).item(),
                         "cos_cls": Fn.cosine_similarity(gc_p, gd_p, dim=0).item(),
                         "norm_ratio": (gd_t.norm() / (gc_t.norm() + 1e-12)).item()})
        print(f"{fam}: batch {i + 1}/{len(dl)}", flush=True)

df = pd.DataFrame(rows)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
df.to_csv(a.out, index=False)
summ = df.groupby(["family", "model"]).agg(cos_task=("cos_task", "mean"), cos_task_sd=("cos_task", "std"),
                                           neg_task=("cos_task", lambda s: (s < 0).mean()),
                                           cos_cls=("cos_cls", "mean"), neg_cls=("cos_cls", lambda s: (s < 0).mean()),
                                           norm_ratio=("norm_ratio", "mean")).round(3)
summ.to_csv(a.out.replace(".csv", "_summary.csv"))
print(summ.to_string())