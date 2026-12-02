"""Gap 2, fase 2: test di rimozione del silenzio in valutazione (nessun training).

Sottoinsieme clean dell'eval identico a analyze_vus.py. Per ogni file, sulla finestra preprocessata:
  (a) original         finestra invariata;
  (b) silence_removed  segmenti di silenzio rimossi (regola delle etichette, silence_db);
  (c) random_control   stesso numero di segmenti NON di silenzio rimossi, a blocchi casuali
                       con le stesse lunghezze dei run di silenzio (rng = seed_base + indice del file).
Score = P(fake) = sigmoid(y_logit), come evaluate.py; modelli in fp32.
Modelli in più (es. il combinato R12_mix50): --extra NOME CKPT CONFIG, ripetibile; con --prefix i file
di output non sovrascrivono quelli della fase 2 (default "gap2" = nomi originali).
    python scripts/silence_removal.py --extra R12_mix50 outputs/R12_mix50/best.pt configs/gap2_vus.yaml --prefix gap12
"""
import argparse
import os
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sfatnet.utils import load_config, get_device
from sfatnet.data.preprocessing import load_fixed
from sfatnet.metrics import eer_auc
from sfatnet.gap2 import (clean_subset, load_model, silence_segments, remove_segments,
                          random_block_mask, true_runs, paired_bootstrap_delta)

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/baseline.yaml", help="preprocessing e seed del sottoinsieme; config di baseline e G2_control")
ap.add_argument("--vus-config", default="configs/gap2_vus.yaml", help="config di G2_vus; da qui si legge voicing.silence_db")
ap.add_argument("--manifest", default="data/manifests/eval.csv")
ap.add_argument("--ckpt-baseline", default="outputs/baseline/best.pt")
ap.add_argument("--ckpt-control", default="outputs/G2_control/best.pt")
ap.add_argument("--ckpt-vus", default="outputs/G2_vus/best.pt")
ap.add_argument("--n", type=int, default=10000, help="sottoinsieme clean (seed del config), come analyze_vus.py")
ap.add_argument("--limit", type=int, default=0, help="solo i primi N file del sottoinsieme (prova veloce); 0 = tutti")
ap.add_argument("--db", type=float, default=None, help="soglia del silenzio; default voicing.silence_db (30)")
ap.add_argument("--seed-base", type=int, default=0, help="rng del controllo = seed_base + indice del file")
ap.add_argument("--n-boot", type=int, default=1000)
ap.add_argument("--batch-size", type=int, default=128, help="file per batch (micro_batch, come analyze_vus.py)")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--out-dir", default="results")
ap.add_argument("--extra", nargs=3, action="append", default=[], metavar=("NOME", "CKPT", "CONFIG"),
                help="modello in più (ripetibile); il CONFIG deve avere lo stesso preprocessing di --config")
ap.add_argument("--prefix", default="gap2",
                help="prefisso dei file di output; gap2 = nomi della fase 2, altrimenti <prefix>_silence_removal*")
a = ap.parse_args()

cfg, vcfg, dev = load_config(a.config), load_config(a.vus_config), get_device()
db = vcfg.voicing.silence_db if a.db is None else a.db
CONDS = ["original", "silence_removed", "random_control"]
models = {"baseline": load_model(cfg, a.ckpt_baseline, dev),
          "G2_control": load_model(cfg, a.ckpt_control, dev),      # 2 classi: stessa architettura della baseline
          "G2_vus": load_model(vcfg, a.ckpt_vus, dev)}
PREP = ("sr", "n_fft", "hop", "n_samples", "L", "M", "trim_db")         # devono coincidere: stesse finestre per tutti
for name, ckpt, conf in a.extra:
    ecfg = load_config(conf)
    diff = [k for k in PREP if getattr(ecfg, k) != getattr(cfg, k)]
    if name in models or diff:
        raise SystemExit(f"--extra {name}: nome già usato o preprocessing diverso da {a.config} ({diff})")
    models[name] = load_model(ecfg, ckpt, dev)
print("modelli: " + ", ".join(models), flush=True)

df = clean_subset(a.manifest, a.n, cfg.seed)
if a.limit > 0:
    df = df.iloc[:a.limit]
print(f"{len(df)} file (real {(df['label'] == 0).sum()}, fake {(df['label'] == 1).sum()}) | silence_db {db:g} | {dev}",
      flush=True)


class Conditions(Dataset):
    """Le tre finestre (a, b, c) di un file e i dati delle maschere."""
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = load_fixed(self.paths[i], cfg)
        sil = silence_segments(x, cfg, db)
        ctrl, n_split, exhausted = random_block_mask(sil, np.random.default_rng(a.seed_base + i))
        masks = (np.zeros_like(sil), sil, ctrl)
        return {"wav": torch.from_numpy(np.stack([remove_segments(x, m, cfg) for m in masks])),
                "frac": torch.tensor([m.mean() for m in masks]),
                "runs": torch.tensor([len(true_runs(m)) for m in masks]),
                "split": n_split, "exhausted": exhausted}


dl = DataLoader(Conditions(df["path"].values), a.batch_size, num_workers=a.workers)
scores = {m: [] for m in models}
frac, runs, split, exh = [], [], [], []
t0 = time.time()
with torch.no_grad():
    for k, b in enumerate(dl):
        for m, model in models.items():
            # (B, 3, N) -> uno score per condizione
            s = [torch.sigmoid(model(b["wav"][:, c].to(dev))["y_logit"]).float().cpu() for c in range(3)]
            scores[m].append(torch.stack(s, 1))
        frac.append(b["frac"]); runs.append(b["runs"]); split.append(b["split"]); exh.append(b["exhausted"])
        if (k + 1) % 10 == 0 or k + 1 == len(dl):
            el = time.time() - t0
            print(f"batch {k + 1}/{len(dl)} | {el / 60:.1f} min | ETA {el / (k + 1) * (len(dl) - k - 1) / 60:.1f} min",
                  flush=True)

scores = {m: torch.cat(v).numpy() for m, v in scores.items()}         # (n, 3)
frac, runs = torch.cat(frac).numpy(), torch.cat(runs).numpy()          # (n, 3)
split, exh = torch.cat(split).numpy(), torch.cat(exh).numpy()          # (n,)
y = df["label"].values

# a) score per file
rows = []
for m, s in scores.items():
    for c, cond in enumerate(CONDS):
        rows.append(pd.DataFrame({"file": df["path"].values, "label": y, "model": m, "condition": cond,
                                  "score": s[:, c], "frac_removed": frac[:, c], "n_runs": runs[:, c],
                                  "n_split_blocks": split if c == 2 else 0}))
os.makedirs(a.out_dir, exist_ok=True)
pd.concat(rows).to_csv(f"{a.out_dir}/{a.prefix}_silence_removal_scores.csv", index=False, lineterminator="\n")

# b) riepilogo per modello x condizione; IC bootstrap appaiato (stessi indici per tutti)
summ = []
for m, s in scores.items():
    eer0 = eer_auc(y, s[:, 0])[0]
    for c, cond in enumerate(CONDS):
        eer, auc, _ = eer_auc(y, s[:, c])
        lo, hi = paired_bootstrap_delta(y, s[:, 0], s[:, c], a.n_boot, seed=0) if c else (np.nan, np.nan)
        summ.append({"model": m, "condition": cond, "silence_db": db, "n": len(y),
                     "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
                     "EER": eer, "AUC": auc, "delta_EER": eer - eer0, "delta_EER_ci_lo": lo, "delta_EER_ci_hi": hi,
                     "frac_removed_real_%": 100 * frac[y == 0, c].mean(),
                     "frac_removed_fake_%": 100 * frac[y == 1, c].mean(),
                     "n_no_silence": int((frac[:, 1] == 0).sum()),
                     "n_split_blocks": int(split.sum()) if c == 2 else 0,
                     "n_exhausted": int(exh.sum()) if c == 2 else 0})
    print(f"{m}: bootstrap fatto", flush=True)
summ = pd.DataFrame(summ).round(3)
summ.to_csv(f"{a.out_dir}/{a.prefix}_silence_removal.csv", index=False, lineterminator="\n")
print(summ.to_string(index=False))

# c) figura: ΔEER per modello, (b) e (c) con IC 95%
plt.rcParams.update({"font.size": 14, "axes.labelsize": 15, "legend.fontsize": 14})
COLORS = {"silence_removed": "#0072B2", "random_control": "#E69F00"}   # Okabe-Ito blu e arancio
LABELS = {"silence_removed": "silence removed", "random_control": "random control (same amount)"}
fig, ax = plt.subplots(figsize=(10, 5.5))
x, w = np.arange(len(models)), 0.36
ci = summ[["delta_EER_ci_lo", "delta_EER_ci_hi"]].to_numpy()
off = 0.03 * (np.nanmax(ci) - np.nanmin(ci) + 1e-9)                    # distanza etichetta-barra d'errore
for j, cond in enumerate(CONDS[1:]):
    d = summ[summ["condition"] == cond].set_index("model").loc[list(models)]
    v = d["delta_EER"].values
    err = np.vstack([v - d["delta_EER_ci_lo"].values, d["delta_EER_ci_hi"].values - v])
    pos = x + (j - 0.5) * (w + 0.02)
    ax.bar(pos, v, w, color=COLORS[cond], label=LABELS[cond])
    ax.errorbar(pos, v, yerr=err, fmt="none", ecolor="#222222", elinewidth=1.4, capsize=6)
    for p, val, lo, hi in zip(pos, v, d["delta_EER_ci_lo"].values, d["delta_EER_ci_hi"].values):
        top = hi if val >= 0 else lo
        ax.text(p, top + (off if val >= 0 else -off), f"{val:+.2f}", ha="center",
                va="bottom" if val >= 0 else "top", fontsize=13, color="#222222")
ax.axhline(0, color="#222222", linewidth=1.0)
ax.set_xticks(x, list(models))
ax.set_ylabel("ΔEER vs original (pp)")
ax.yaxis.grid(True, color="#DDDDDD", linewidth=0.8)
ax.set_axisbelow(True)
ax.margins(y=0.15)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2)
fig.tight_layout()
os.makedirs(f"{a.out_dir}/figures", exist_ok=True)
base = f"{a.out_dir}/figures/" + ("" if a.prefix == "gap2" else f"{a.prefix}_") + "silence_removal_delta_eer"
fig.savefig(base + ".png", dpi=300, bbox_inches="tight")
fig.savefig(base + ".pdf", bbox_inches="tight")
print(f"salvati: {a.out_dir}/{a.prefix}_silence_removal_scores.csv, {a.out_dir}/{a.prefix}_silence_removal.csv, "
      f"{base}.png/.pdf")
