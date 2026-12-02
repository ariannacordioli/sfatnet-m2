"""Gap 2: etichette V a 3 classi (0 unvoiced, 1 voiced, 2 silenzio) dalle V bool già estratte.
F non cambia: <out>_F.npy è un link simbolico a train_dev_F.npy (la home della VM ha poco spazio)."""
import argparse
import os
import numpy as np
import pandas as pd
from sfatnet.utils import load_config
from sfatnet.gap2 import extract_vus

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/gap2_vus.yaml")
ap.add_argument("--manifest", default="data/manifests/train_dev.csv")
ap.add_argument("--labels", default="data/processed/train_dev")
ap.add_argument("--out", default="data/processed/train_dev_vus")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--block", type=int, default=10000)
a = ap.parse_args()
cfg = load_config(a.config)

if __name__ == "__main__":
    df = pd.read_csv(a.manifest)
    V = np.load(a.labels + "_V.npy")
    assert V.dtype == bool and len(V) == len(df), "servono le V bool di extract_labels.py, stesso manifest"
    V3 = extract_vus(df["path"].tolist(), V, cfg, a.out, a.workers, a.block)

    assert len(V3) == len(df) and V3.dtype == np.int8
    assert set(np.unique(V3)) <= {0, 1, 2}
    assert ((V3 == 1) == V).all(), "il voiced deve restare quello di pYIN"
    np.save(a.out + "_V.npy", V3)

    link = a.out + "_F.npy"
    if not os.path.lexists(link):
        # link relativo: solo il nome del file, nella stessa cartella
        os.symlink(os.path.basename(a.labels + "_F.npy"), link)

    y = df["label"].to_numpy()
    for c, name in ((0, "real"), (1, "fake")):
        m = V3[y == c]
        print(f"{name}: unvoiced {100 * (m == 0).mean():.2f}% | voiced {100 * (m == 1).mean():.2f}% "
              f"| silenzio {100 * (m == 2).mean():.2f}% ({int((y == c).sum())} file)")
    print("salvato:", a.out + "_V.npy", V3.shape, "| link:", link, "->", os.readlink(link))
