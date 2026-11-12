import argparse
import sys
import numpy as np
import pandas as pd
from sfatnet.metrics import eer_auc

# Famiglie della Tab. 2 del paper -> condizioni ASVspoof 5 (Wang et al., Tab. 3).
FAMILY = {"clean": "clean", "C01": "Opus", "C02": "AMR", "C03": "Speex", "C04": "Encodec",
          "C05": "MP3", "C07": "MP3", "C06": "M4A",
          "C08": "NB-Opus", "C09": "NB-AMR", "C10": "NB-Speex", "C11": "NB-misto"}

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True, help="nome=percorso di eval_scores.csv (copiato dopo ogni evaluate.py)")
ap.add_argument("--by", choices=["condition", "family"], default="condition")
ap.add_argument("--map", nargs="*", default=[], help="COND=Famiglia, aggiunge/sovrascrive l'associazione")
ap.add_argument("--boot", type=int, default=0, help="ricampionamenti bootstrap per l'intervallo al 95% dell'EER (0 = nessuno)")
ap.add_argument("--out", default="results/table.csv")
a = ap.parse_args()
fam = {**FAMILY, **dict(m.split("=") for m in a.map)}
rng = np.random.default_rng(0)

rows = {}
for spec in a.runs:
    name, path = spec.split("=", 1)
    df = pd.read_csv(path)
    df["group"] = df["condition"] if a.by == "condition" else df["condition"].map(fam)
    if df["group"].isna().any():
        sys.exit(f"{name}: condizioni senza famiglia: {sorted(df.loc[df.group.isna(), 'condition'].unique())} -> usate --map")
    for g, sub in df.groupby("group"):
        y, s = sub["label"].values, sub["score"].values
        eer, auc, _ = eer_auc(y, s)
        cell = f"{eer:.2f}"
        if a.boot:
            b = []
            for _ in range(a.boot):
                i = rng.integers(0, len(y), len(y))
                if 0 < y[i].sum() < len(y):
                    b.append(eer_auc(y[i], s[i])[0])
            cell += f" [{np.percentile(b, 2.5):.1f}-{np.percentile(b, 97.5):.1f}]"
        rows.setdefault(g, {})[name] = cell + f" / AUC {auc:.2f}"
tab = pd.DataFrame(rows).T[[r.split("=")[0] for r in a.runs]]
print(tab.to_string())
tab.to_csv(a.out)