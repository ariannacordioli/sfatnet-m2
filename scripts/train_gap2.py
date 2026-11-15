import argparse
import csv
import json
import os
import subprocess
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sfatnet.utils import load_config, set_seed, get_device, cfg_to_dict
from sfatnet.data.dataset import SpoofDataset
from sfatnet.data.labels import formant_stats
from sfatnet.models.sfatnet4 import SFATNet4
from sfatnet.losses import sfatnet_loss
from sfatnet.overrides import apply_overrides

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/gap2_vus.yaml")
ap.add_argument("--manifest", default="data/manifests/train_dev.csv")
ap.add_argument("--labels", default="data/processed/train_dev_vus")
ap.add_argument("--out", default="outputs/G2_vus")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--epochs", type=int, default=None, help="default: valore del config; 0 = solo validazione iniziale (con --init)")
ap.add_argument("--amp", action="store_true", help="precisione mista fp16 (NON è nel paper)")
ap.add_argument("--init", default=None, help="best.pt della baseline: chiavi con forma diversa reinizializzate")
ap.add_argument("--set", nargs="*", default=[], help="override del config, es. voicing.num_classes=2")
a = ap.parse_args()

cfg, dev = apply_overrides(load_config(a.config), a.set), get_device()
# config del gap 2 anche nel controllo a 2 classi (--set voicing.num_classes=2 --labels data/processed/train_dev)
assert hasattr(cfg.voicing, "silence_db"), "serve un config gap2 (voicing.silence_db)"
epochs = cfg.epochs if a.epochs is None else a.epochs
accum = cfg.batch_size // cfg.micro_batch              # 256 // 128 = 2
set_seed(cfg.seed)
rng = np.random.default_rng(cfg.seed)
os.makedirs(a.out, exist_ok=True)


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {msg}"
    print(line, flush=True)
    with open(f"{a.out}/train.log", "a") as f:
        f.write(line + "\n")


def git_info():
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return h, dirty
    except Exception:
        return "n/a", None


def save_atomic(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)         # il file non è mai scritto a metà


labels = pd.read_csv(a.manifest)["label"].values
F_all, V_all = np.load(a.labels + "_F.npy"), np.load(a.labels + "_V.npy")

# coerenza etichette/config: 3 classi -> V in {0,1,2}; 2 classi -> V bool
n_cls = cfg.voicing.num_classes
if n_cls == 3 and (V_all.dtype == bool or not set(np.unique(V_all)) <= {0, 1, 2}):
    raise SystemExit(f"num_classes=3 ma {a.labels}_V.npy non ha valori in {{0,1,2}} (dtype {V_all.dtype}): "
                     "usa --labels data/processed/train_dev_vus")
if n_cls == 2 and V_all.dtype != bool:
    raise SystemExit(f"num_classes=2 ma {a.labels}_V.npy non è bool (dtype {V_all.dtype}): "
                     "usa --labels data/processed/train_dev")

# split 90/10 su train+dev uniti (deterministico: stesso risultato a ogni ripresa)
perm = rng.permutation(len(labels))
n_val = int(0.1 * len(labels))
val_idx, tr_idx = perm[:n_val], perm[n_val:]

mean, std = formant_stats(F_all[tr_idx], V_all[tr_idx])
torch.save({"mean": mean, "std": std}, f"{a.out}/formant_stats.pt")
mean, std = mean.to(dev), std.to(dev)

# oversampling della classe minoritaria nel solo train
lab = labels[tr_idx]
n_real, n_fake = int((lab == 0).sum()), int((lab == 1).sum())
minor = 0 if n_real < n_fake else 1
i_min, i_maj = tr_idx[lab == minor], tr_idx[lab != minor]
tr_idx = np.concatenate([i_maj, i_min, rng.choice(i_min, len(i_maj) - len(i_min))])
log(f"train {len(tr_idx)} campioni (dopo oversampling; real {n_real}, fake {n_fake}) | val {len(val_idx)}")
log(f"config effettivo: num_classes={n_cls} silence_db={cfg.voicing.silence_db} lr={cfg.lr} epochs={epochs} labels={a.labels}")

# scheda del run: con quale codice e configurazione è stato prodotto
if not os.path.exists(f"{a.out}/run.json"):
    h, dirty = git_info()
    meta = {"args": vars(a), "config": cfg_to_dict(cfg), "git": h, "git_dirty": dirty,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "n_train_real": n_real, "n_train_fake": n_fake,
            "n_train_after_oversampling": int(len(tr_idx)), "n_val": int(len(val_idx))}
    with open(f"{a.out}/run.json", "w") as f:
        json.dump(meta, f, indent=2)


def loader(idx, train):
    ds = SpoofDataset(a.manifest, idx, cfg, a.labels)
    return DataLoader(ds, cfg.micro_batch, shuffle=train, drop_last=train,
                      num_workers=a.workers, pin_memory=True, persistent_workers=True)


tr_dl, val_dl = loader(tr_idx, True), loader(val_idx, False)

model = SFATNet4(cfg).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=cfg.lr_patience)
scaler = torch.amp.GradScaler("cuda", enabled=a.amp)
if a.init:
    # pesi della baseline; con 3 classi V_dec.lin ha forma diversa e resta reinizializzato
    sd, own = torch.load(a.init, map_location=dev, weights_only=True), model.state_dict()
    skip = [n for n, t in sd.items() if n in own and own[n].shape != t.shape]
    model.load_state_dict({n: t for n, t in sd.items() if n not in skip}, strict=False)
    log(f"pesi iniziali da {a.init} | reinizializzate: {skip or 'nessuna'}")


def loss_of(b):
    with torch.autocast("cuda", dtype=torch.float16, enabled=a.amp):
        out = model(b["wav"].to(dev))
    out = {k: v.float() for k, v in out.items()}
    return sfatnet_loss(out, b["y"].to(dev), b["F"].to(dev), b["V"].to(dev),
                        mean, std, cfg.loss_w)


# ripresa automatica dall'ultimo checkpoint
start, best, bad = 0, float("inf"), 0
last = f"{a.out}/last.pt"
if os.path.exists(last):
    ck = torch.load(last, map_location=dev, weights_only=True)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
    start, best, bad = ck["epoch"] + 1, ck["best"], ck["bad"]
    torch.manual_seed(cfg.seed + start)        # ordine dei batch diverso da quello dell'epoca 0
    log(f"ripresa dall'epoca {start}")
    if bad >= cfg.es_patience:
        log("training già concluso (early stopping)"); raise SystemExit

keys = ["loss", "P", "V", "F"]


def validate():
    model.eval(); va = dict.fromkeys(keys, 0.0)
    with torch.no_grad():
        for b in val_dl:
            loss, parts = loss_of(b); n = len(b["y"])
            va["loss"] += loss.item() * n
            for k, v in parts.items():
                va[k] += v * n
    return {k: v / len(val_idx) for k, v in va.items()}


if a.init and start == 0:           # perdita di partenza (con 2 classi: deve coincidere con il best della baseline)
    v0 = validate()
    log(f"VAL INIZIALE (pesi di {a.init}) | val {v0['loss']:.4f} (P {v0['P']:.3f} V {v0['V']:.3f} F {v0['F']:.3f})")

for ep in range(start, epochs):
    t0 = time.time()
    model.train(); opt.zero_grad(set_to_none=True)
    tr = dict.fromkeys(keys, 0.0)
    for i, b in enumerate(tr_dl):
        loss, parts = loss_of(b)
        scaler.scale(loss / accum).backward()
        tr["loss"] += loss.item()
        for k, v in parts.items():
            tr[k] += v
        if (i + 1) % accum == 0:                       # un passo ogni 256 campioni
            scaler.step(opt); scaler.update()
            opt.zero_grad(set_to_none=True)
    tr = {k: v / len(tr_dl) for k, v in tr.items()}

    va = validate()
    sched.step(va["loss"])
    lr = opt.param_groups[0]["lr"]

    if va["loss"] < best:
        best, bad = va["loss"], 0
        save_atomic(model.state_dict(), f"{a.out}/best.pt")
    else:
        bad += 1
    save_atomic({"model": model.state_dict(), "opt": opt.state_dict(),
                 "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": ep, "best": best, "bad": bad}, last)

    mins = (time.time() - t0) / 60
    log(f"epoch {ep:3d} | train {tr['loss']:.4f} (P {tr['P']:.3f} V {tr['V']:.3f} F {tr['F']:.3f}) "
        f"| val {va['loss']:.4f} (P {va['P']:.3f} V {va['V']:.3f} F {va['F']:.3f}) "
        f"| lr {lr:.1e} | {mins:.1f} min | senza miglioramenti: {bad}")

    csv_path = f"{a.out}/log.csv"
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["epoch", "train_loss", "train_P", "train_V", "train_F",
                        "val_loss", "val_P", "val_V", "val_F", "lr", "minutes"])
        w.writerow([ep] + [f"{tr[k]:.5f}" for k in keys] + [f"{va[k]:.5f}" for k in keys]
                   + [lr, f"{mins:.1f}"])

    if bad >= cfg.es_patience:
        log("early stopping"); break
