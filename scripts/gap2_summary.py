"""Gap 2, fase 1: tabella riassuntiva e figure per il report (solo lettura dei CSV in results/, nessuna GPU).

  (a) results/gap2_summary.csv e .tex: EER/AUC di baseline, G2_control, G2_vus su ASVspoof 5 (clean e media
      dei codec C01-C11), In-the-Wild e FakeOrReal; con --extra anche altri modelli (es. R12_mix50) se i CSV esistono.
  (b) results/figures/g2_vus_confusion.png/.pdf: matrice di confusione 3x3 del voicing di G2_vus, normalizzata per riga.
  (c) results/figures/g2_training_curves.png/.pdf: loss di detection (P) in training e validazione per epoca,
      G2_control contro G2_vus, con l'epoca di best.pt (minimo della val loss totale).
    python scripts/gap2_summary.py
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["baseline", "G2_control", "G2_vus"])
ap.add_argument("--res", default="results")
a = ap.parse_args()
R, F = a.res, os.path.join(a.res, "figures")
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 15, "legend.fontsize": 13})
CODECS = [f"C{i:02d}" for i in range(1, 12)]


def row(path, cond):
    if not os.path.isfile(path):
        return np.nan, np.nan
    d = pd.read_csv(path).set_index("condition")
    return (d.loc[cond, "EER"], d.loc[cond, "AUC"]) if cond in d.index else (np.nan, np.nan)


# (a) tabella
rows = []
for m in a.models:
    e = pd.read_csv(f"{R}/{m}_eval.csv").set_index("condition")
    itw, fr = row(f"{R}/itw_{m}_eval.csv", "all"), row(f"{R}/for_{m}_eval.csv", "all")
    rows.append({"model": m, "asv5_clean_EER": e.loc["clean", "EER"], "asv5_clean_AUC": e.loc["clean", "AUC"],
                 "asv5_codec_mean_EER": round(e.loc[CODECS, "EER"].mean(), 2),
                 "itw_EER": itw[0], "itw_AUC": itw[1], "for_EER": fr[0], "for_AUC": fr[1]})
t = pd.DataFrame(rows)
t.to_csv(f"{R}/gap2_summary.csv", index=False, lineterminator="\n")
print(t.to_string(index=False))
with open(f"{R}/gap2_summary.tex", "w", newline="\n") as f:
    f.write("\\begin{tabular}{lccccccc}\n\\toprule\n"
            " & \\multicolumn{3}{c}{ASVspoof 5} & \\multicolumn{2}{c}{In-the-Wild} & \\multicolumn{2}{c}{FakeOrReal} \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
            "Model & EER$\\downarrow$ & AUC$\\uparrow$ & codec EER$\\downarrow$ & EER$\\downarrow$ & AUC$\\uparrow$ & EER$\\downarrow$ & AUC$\\uparrow$ \\\\\n\\midrule\n")
    for r in rows:
        v = [r["asv5_clean_EER"], r["asv5_clean_AUC"], r["asv5_codec_mean_EER"], r["itw_EER"], r["itw_AUC"],
             r["for_EER"], r["for_AUC"]]
        f.write(r["model"].replace("_", "\\_") + " & " + " & ".join("--" if pd.isna(x) else f"{x:.2f}" for x in v)
                + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# (b) matrice di confusione normalizzata (G2_vus, tutti i file della validazione)
c = pd.read_csv(f"{R}/G2_vus_voicing_confusion.csv")
c = c[c["group"] == "all"].set_index("true").loc[["voiced", "unvoiced", "silence"]]
M = c[["pred_voiced", "pred_unvoiced", "pred_silence"]].to_numpy(float)
P = 100 * M / M.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(6.4, 5.4))
im = ax.imshow(P, cmap="Blues", vmin=0, vmax=100)
lab = ["voiced", "unvoiced", "silence"]
ax.set_xticks(range(3), lab); ax.set_yticks(range(3), lab)
ax.set_xlabel("predicted"); ax.set_ylabel("true (pYIN + RMS)")
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{P[i, j]:.1f}%", ha="center", va="center", fontsize=15,
                color="white" if P[i, j] > 60 else "#222222")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% of true-class frames")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{F}/g2_vus_confusion.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)
print("matrice (righe = vero, %):\n" + pd.DataFrame(P.round(2), index=lab, columns=lab).to_string())

# (c) curve di training (loss di detection P: confrontabile tra 2 e 3 classi; la loss totale no)
COL = {"G2_control": "#E69F00", "G2_vus": "#0072B2"}                   # Okabe-Ito
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True)
for m, col in COL.items():
    lg = pd.read_csv(f"{R}/{m}_train_log.csv")
    best = int(lg.loc[lg["val_loss"].idxmin(), "epoch"])
    axs[0].plot(lg["epoch"], lg["train_P"], "-o", ms=4, color=col, label=m)
    axs[1].plot(lg["epoch"], lg["val_P"], "-o", ms=4, color=col, label=f"{m} (best.pt: epoch {best})")
    axs[1].plot(best, lg.loc[lg["epoch"] == best, "val_P"], "*", ms=16, color=col, markeredgecolor="#222222")
    print(f"{m}: best.pt all'epoca {best} (val_loss {lg['val_loss'].min():.4f})")
for ax, tt in zip(axs, ["training", "validation"]):
    ax.set_title(f"detection loss (BCE), {tt}")
    ax.set_xlabel("epoch"); ax.yaxis.grid(True, color="#DDDDDD"); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axs[0].set_ylabel("loss"); axs[1].legend(frameon=False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{F}/g2_training_curves.{ext}", dpi=300, bbox_inches="tight")
print(f"salvati: {R}/gap2_summary.csv, {R}/gap2_summary.tex, {F}/g2_vus_confusion.*, {F}/g2_training_curves.*")
