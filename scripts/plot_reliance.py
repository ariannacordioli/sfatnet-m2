"""Figure a barre della reliance a 3 classi (voiced / unvoiced / silence) dai CSV di analyze_vus.py.

Per ogni classe (real, fake) confronta la quota di attenzione del modello con la quota di frame.
Una riga di pannelli per modello. Esempi:
    python scripts/plot_reliance.py --models baseline --db 30
    python scripts/plot_reliance.py --models baseline G2_control G2_vus --db 30
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["baseline"])
ap.add_argument("--db", type=float, default=30.0, help="soglia del silenzio (colonna silence_db)")
ap.add_argument("--out-dir", default="results/figures")
a = ap.parse_args()

PARTS = ["voiced", "unvoiced", "silence"]
CLASSES = ["real", "fake"]
BLUE = "#0072B2"  # Okabe-Ito blue: stessa tinta, la quota di frame è più chiara e tratteggiata
plt.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 15,
                     "legend.fontsize": 14, "hatch.color": BLUE, "hatch.linewidth": 1.0})


def csv_path(model):
    return "results/baseline_vus_reliance.csv" if model == "baseline" else f"results/{model}_vus_reliance.csv"


def load(model, db):
    """Righe real e fake del modello alla soglia db; errore chiaro se la soglia o una classe manca."""
    path = csv_path(model)
    if not os.path.exists(path):
        raise SystemExit(f"errore: {path} non esiste (modello '{model}')")
    df = pd.read_csv(path)
    sel = df[np.isclose(df["silence_db"], db)]
    if sel.empty:
        raise SystemExit(f"errore: soglia {db:g} dB assente in {path} "
                         f"(disponibili: {sorted(df['silence_db'].unique().tolist())})")
    missing = set(CLASSES) - set(sel["class"])
    if missing:
        raise SystemExit(f"errore: classi {sorted(missing)} assenti in {path} a {db:g} dB")
    return sel.set_index("class")


def fmt(v):
    return "<0.1" if v < 0.1 else f"{v:.1f}"


data = {m: load(m, a.db) for m in a.models}

# tabella di controllo dei valori disegnati
rows = []
for m, d in data.items():
    for c in CLASSES:
        r = d.loc[c]
        rows.append({"model": m, "dB": a.db, "class": c, "n_correct": int(r["n_correct"]),
                     **{f"attn_{p[0].upper()}": r[f"attn_{p}_%"] for p in PARTS},
                     **{f"frames_{p[0].upper()}": r[f"frames_{p}_%"] for p in PARTS}})
print(pd.DataFrame(rows).to_string(index=False))

n = len(a.models)
fig, axes = plt.subplots(n, 2, figsize=(12, 5.2 * n), sharey=True, squeeze=False)
x, w = np.arange(len(PARTS)), 0.38
for i, (m, d) in enumerate(data.items()):
    for j, c in enumerate(CLASSES):
        ax, r = axes[i, j], d.loc[c]
        att = [r[f"attn_{p}_%"] for p in PARTS]
        frm = [r[f"frames_{p}_%"] for p in PARTS]
        b1 = ax.bar(x - w / 2 - 0.01, att, w, color=BLUE, label="attention share")
        b2 = ax.bar(x + w / 2 + 0.01, frm, w, color="#BFDCEF", edgecolor=BLUE, hatch="//",
                    linewidth=1.0, label="frame share")
        for bars, vals in ((b1, att), (b2, frm)):
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.5, fmt(v), ha="center", va="bottom",
                        fontsize=13, color="#222222")
        title = f"{c} (n = {int(r['n_correct'])} correct)"
        ax.set_title(title if n == 1 else f"{m} - {title}")
        ax.set_xticks(x, PARTS)
        ax.set_ylim(0, 100)
        ax.yaxis.grid(True, color="#DDDDDD", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[i, 0].set_ylabel("share (%)")

h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 1 - 0.07 / n))

os.makedirs(a.out_dir, exist_ok=True)
stem = f"{a.models[0]}_vus_reliance" if n == 1 else "vus_reliance_comparison"
base = os.path.join(a.out_dir, f"{stem}_{a.db:g}db")
fig.savefig(base + ".png", dpi=300, bbox_inches="tight")
fig.savefig(base + ".pdf", bbox_inches="tight")
print(f"salvate: {base}.png, {base}.pdf")
