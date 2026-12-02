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
from sfatnet.data.augment import PairedSpoofDataset
from sfatnet.data.labels import formant_stats
from sfatnet.models.sfatnet4 import SFATNet4
from sfatnet.losses import sfatnet_loss
from sfatnet.consistency import FeatureTap, consistency_loss, ramp
from sfatnet.overrides import apply_overrides
from sfatnet.gap2 import load_partial

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/gap1_robustness.yaml")
ap.add_argument("--manifest", default="data/manifests/train_dev.csv")
ap.add_argument("--labels", default="data/processed/train_dev")
ap.add_argument("--out", default="outputs/gap1")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--epochs", type=int, default=None, help="default: valore del config; 0 = solo validazione iniziale (con --init)")
ap.add_argument("--amp", action="store_true", help="precisione mista fp16 (come la baseline)")
ap.add_argument("--init", default=None, help="best.pt della baseline: fine-tuning invece di training da zero")
ap.add_argument("--set", nargs="*", default=[], help="override del config, es. augment.paired=false cons.att=0 lr=3e-5")
a = ap.parse_args()

cfg, dev = apply_overrides(load_config(a.config), a.set), get_device()
assert cfg.augment.enabled, "serve un config gap1 (augment.enabled: true)"
paired = cfg.augment.paired
micro = cfg.micro_batch // 2 if paired else cfg.micro_batch      # paired: 2 x micro campioni per forward
accum = cfg.batch_size // micro                                  # un passo ogni batch_size campioni PULITI
epochs = cfg.epochs if a.epochs is None else a.epochs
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
        return h, bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except Exception:
        return "n/a", None


def save_atomic(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


# --- split e oversampling IDENTICI alla baseline (stesso seed, stesso ordine di chiamate a rng) ---
labels = pd.read_csv(a.manifest)["label"].values
F_all, V_all = np.load(a.labels + "_F.npy"), np.load(a.labels + "_V.npy")
# coerenza etichette/config: 2 classi -> V bool (paper); 3 classi -> V int8 in {0,1,2} (gap 2)
if (V_all.dtype == bool) != (cfg.voicing.num_classes == 2):
    raise SystemExit(f"num_classes={cfg.voicing.num_classes} ma {a.labels}_V.npy ha dtype {V_all.dtype}")
perm = rng.permutation(len(labels))
n_val = int(0.1 * len(labels))
val_idx, tr_idx = perm[:n_val], perm[n_val:]
mean, std = formant_stats(F_all[tr_idx], V_all[tr_idx])
torch.save({"mean": mean, "std": std}, f"{a.out}/formant_stats.pt")
mean, std = mean.to(dev), std.to(dev)
lab = labels[tr_idx]
n_real, n_fake = int((lab == 0).sum()), int((lab == 1).sum())
minor = 0 if n_real < n_fake else 1
i_min, i_maj = tr_idx[lab == minor], tr_idx[lab != minor]
tr_idx = np.concatenate([i_maj, i_min, rng.choice(i_min, len(i_maj) - len(i_min))])
log(f"train {len(tr_idx)} campioni | val {len(val_idx)} | paired={paired} micro={micro} accum={accum}")

if not os.path.exists(f"{a.out}/run.json"):
    h, dirty = git_info()
    with open(f"{a.out}/run.json", "w") as f:
        json.dump({"args": vars(a), "config": cfg_to_dict(cfg), "git": h, "git_dirty": dirty,
                   "torch": torch.__version__,
                   "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"}, f, indent=2)


def loader(idx, train):
    ds = PairedSpoofDataset(a.manifest, idx, cfg, a.labels, train)
    return DataLoader(ds, micro, shuffle=train, drop_last=train, num_workers=a.workers,
                      pin_memory=True, persistent_workers=a.workers > 0)


tr_dl, val_dl = loader(tr_idx, True), loader(val_idx, False)
aug = tr_dl.dataset.aug
log(f"famiglie: {aug.fam} | codec attivi: { {k: m.names for k, m in aug.mods.items()} }")
log(f"config effettivo: p={cfg.augment.p} paired={paired} lr={cfg.lr} cons=(feat {cfg.cons.feat}, kd {cfg.cons.kd}, att {cfg.cons.att}, ramp {cfg.cons.ramp})")

model = SFATNet4(cfg).to(dev)
tap = FeatureTap(model)
opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=cfg.lr_patience)
scaler = torch.amp.GradScaler("cuda", enabled=a.amp)
if a.init:
    # gap12: con 3 classi V_dec.lin ha forma diversa e resta reinizializzato (come train_gap2.py);
    # con 2 classi non salta nessuna chiave: comportamento identico a prima
    sd = torch.load(a.init, map_location=dev, weights_only=True)
    assert set(sd) == set(model.state_dict()), "il checkpoint non ha le stesse chiavi del modello"
    skip = load_partial(model, sd)
    log(f"pesi iniziali da {a.init} | reinizializzate: {skip or 'nessuna'}")


def run(x):
    with torch.autocast("cuda", dtype=torch.float16, enabled=a.amp):
        out = model(x.to(dev))
    return {k: v.float() for k, v in out.items()}


def step_loss(b):
    """Ritorna (perdita di task, consistenza o 0, componenti per il log). Etichette F/V: SEMPRE quelle del pulito."""
    y, Fg, Vg = b["y"].to(dev), b["F"].to(dev), b["V"].to(dev)
    if not paired:                                        # A1: la baseline vede solo il segnale degradato
        l, p = sfatnet_loss(run(b["wav_deg"]), y, Fg, Vg, mean, std, cfg.loss_w)
        return l, 0.0, {**p, "C": float(l)}
    n = len(y)
    out = run(torch.cat([b["wav"], b["wav_deg"]]))
    oc, od = {k: v[:n] for k, v in out.items()}, {k: v[n:] for k, v in out.items()}
    lc, pc = sfatnet_loss(oc, y, Fg, Vg, mean, std, cfg.loss_w)
    ld, pd_ = sfatnet_loss(od, y, Fg, Vg, mean, std, cfg.loss_w)
    cons = consistency_loss(oc, od, tap.z[:n], tap.z[n:], cfg.cons)
    parts = {k: 0.5 * (pc[k] + pd_[k]) for k in pc}
    parts["C"] = float(lc)                                # perdita sul solo pulito (confrontabile con la baseline)
    return 0.5 * (lc + ld), cons, parts


# ripresa automatica
start, best, bad = 0, float("inf"), 0
last = f"{a.out}/last.pt"
if os.path.exists(last):
    ck = torch.load(last, map_location=dev, weights_only=True)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
    start, best, bad = ck["epoch"] + 1, ck["best"], ck["bad"]
    torch.manual_seed(cfg.seed + start)
    log(f"ripresa dall'epoca {start}")
    if bad >= cfg.es_patience:
        log("training già concluso (early stopping)"); raise SystemExit

keys = ["loss", "P", "V", "F", "C", "cons"]


def validate():
    model.eval(); va = dict.fromkeys(keys, 0.0)
    with torch.no_grad():
        for b in val_dl:
            task, cons, parts = step_loss(b); n = len(b["y"])
            va["loss"] += task.item() * n; va["cons"] += float(cons) * n
            for k, v in parts.items():
                va[k] += v * n
    return {k: v / len(val_idx) for k, v in va.items()}


if a.init and start == 0:           # test di fedeltà: con p=0 e paired=false deve coincidere con il val_loss migliore della baseline
    v0 = validate()
    log(f"VAL INIZIALE (pesi di {a.init}) | val {v0['loss']:.4f} (clean {v0['C']:.4f})")

for ep in range(start, epochs):
    t0, w = time.time(), ramp(ep, *cfg.cons.ramp) if paired else 0.0
    model.train(); opt.zero_grad(set_to_none=True)
    tr = dict.fromkeys(keys, 0.0)
    for i, b in enumerate(tr_dl):
        task, cons, parts = step_loss(b)
        scaler.scale((task + w * cons) / accum).backward()
        tr["loss"] += task.item(); tr["cons"] += float(cons)
        for k, v in parts.items():
            tr[k] += v
        if (i + 1) % accum == 0:
            scaler.step(opt); scaler.update()
            opt.zero_grad(set_to_none=True)
    tr = {k: v / len(tr_dl) for k, v in tr.items()}

    va = validate()
    sched.step(va["loss"])                                # criterio: perdita di task su (pulito + degradato), senza consistenza
    lr = opt.param_groups[0]["lr"]

    if va["loss"] < best:
        best, bad = va["loss"], 0
        save_atomic(model.state_dict(), f"{a.out}/best.pt")
    else:
        bad += 1
    save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                 "scaler": scaler.state_dict(), "epoch": ep, "best": best, "bad": bad}, last)

    mins = (time.time() - t0) / 60
    log(f"epoch {ep:3d} | train {tr['loss']:.4f} (clean {tr['C']:.3f} cons {tr['cons']:.3f} w {w:.2f}) "
        f"| val {va['loss']:.4f} (clean {va['C']:.3f}) | lr {lr:.1e} | {mins:.1f} min | senza miglioramenti: {bad}")

    csv_path = f"{a.out}/log.csv"
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["epoch"] + [f"train_{k}" for k in keys] + [f"val_{k}" for k in keys] + ["lr", "minutes"])
        wr.writerow([ep] + [f"{tr[k]:.5f}" for k in keys] + [f"{va[k]:.5f}" for k in keys] + [lr, f"{mins:.1f}"])

    if bad >= cfg.es_patience:
        log("early stopping"); break
    